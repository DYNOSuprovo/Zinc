//! PLE gathers on a real token stream (~/.zinc/calib.txt through the real n-gram hashes):
//! row cache hit rates over the whole stream (no reads), then timed prefill chunks and
//! decode tokens with the checkpoint's pages dropped before each mode, then (given a
//! partial `zn ple-extract --rows N` file) random row reads, checkpoint vs extract.
//! Args: [model dir] [chunks] [decode tokens] [gap ms] [extract file] [extract rows].
//! chunks 0: the hash-only parts alone (no table reads, no pages dropped), with misses a
//! decode token and a verify round, and a draft's rows read a step early (docs/36).
const std = @import("std");
const vmem = @import("sys/vmem.zig");
const libc = @import("sys/pc.zig").c;
const linux = std.os.linux;
const engine = @import("engine/model.zig");
const ple = @import("engine/ple.zig");
const pf = @import("engine/ple_file.zig");
const Warm = @import("engine/ple_warm.zig").Warm;
const LayerState = @import("engine/state.zig").LayerState;
const bpe = @import("tok/bpe.zig");
const config = @import("config.zig");

var io: std.Io = undefined;
var files: std.ArrayList(std.posix.fd_t) = .empty;

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    io = init.io;
    var args = init.minimal.args.iterate();
    _ = args.next();
    const home = @import("config.zig").homeDir();
    const data = try std.fmt.allocPrint(a, "{s}/{s}", .{ home, config.dataDirName(io, home) });
    const dir = args.next() orelse try std.fmt.allocPrint(a, "{s}/models/raw", .{data});
    const chunks = if (args.next()) |s| try std.fmt.parseInt(usize, s, 10) else 16;
    const n_dec = if (args.next()) |s| try std.fmt.parseInt(usize, s, 10) else 256;
    const gap = if (args.next()) |s| try std.fmt.parseInt(u64, s, 10) else 3;
    const ext = args.next();
    const ext_rows = if (args.next()) |s| try std.fmt.parseInt(usize, s, 10) else 0;

    var ckpt = try engine.Checkpoint.openDir(io, init.gpa, dir);
    defer ckpt.deinit();
    const cwd = std.Io.Dir.cwd();
    const cfg = try cwd.readFileAlloc(io, try std.fmt.allocPrint(a, "{s}/config.json", .{dir}), a, .limited(1 << 20));
    var m = try engine.Model.init(init.gpa, &ckpt, cfg);
    defer m.deinit();
    const c = &m.cfg;
    var it = try cwd.openDir(io, dir, .{ .iterate = true });
    var di = it.iterate();
    while (try di.next(io)) |e| if (std.mem.endsWith(u8, e.name, ".safetensors")) {
        try files.append(a, (try it.openFile(io, e.name, .{})).handle);
    };
    const pool = try engine.Pool.create(init.gpa, io, @max(1, (std.Thread.getCpuCount() catch 2) / 2));
    defer pool.destroy();

    var st: engine.State = undefined; // what gatherChunk and Warm read of a State
    st.pool = pool;
    st.weight_probe = null;
    st.trace = null;
    st.layers = try a.alloc(LayerState, m.layers.len);
    var p: *ple.Ple = undefined;
    for (m.layers, st.layers) |*l, *ls| {
        ls.* = .{};
        if (l.ple) |*q| {
            p = q;
            ls.ple = .{ .hist = try a.alloc(u32, c.ngram_size - 1), .ring = &.{} };
        }
    }
    const ps = for (st.layers) |*ls| {
        if (ls.ple) |*x| break x;
    } else return error.NoPle;

    const tj = try cwd.readFileAlloc(io, try std.fmt.allocPrint(a, "{s}/models/tokenizer.json", .{data}), a, .limited(256 << 20));
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(a, tj);
    const text = try cwd.readFileAlloc(io, try std.fmt.allocPrint(a, "{s}/calib.txt", .{data}), a, .limited(64 << 20));
    const toks = try tok.encode(a, text);
    const rb = p.shards[0].rowBytes();
    std.debug.print("{d} tokens, {d} rows each ({d} B)\nhit rate over the stream (no reads):\n", .{ toks.len, p.n_heads, rb });

    for ([_]usize{ 64, 128, 256, 512 }) |mb| {
        const cc = (try ple.RowCache.create(mb << 20, rb, 0)).?;
        defer cc.destroy();
        var h: [ple.max_hist]u32 = @splat(0);
        var zero: [ple.max_row_bytes]u8 = @splat(0);
        var hits: usize = 0;
        var n: usize = 0;
        for (toks) |t| {
            var ids = ple.RowIds.init(c, p, h[0 .. c.ngram_size - 1], t);
            while (ids.next()) |r| : (n += 1) {
                if (cc.has(r)) hits += 1 else cc.put(r, zero[0..rb]);
            }
            ple.push(h[0 .. c.ngram_size - 1], t);
        }
        std.debug.print("  {d} MB: {d:.1}%\n", .{ mb, pct(hits, n) });
    }
    try draftModel(a, c, p, toks, rb);
    if (chunks == 0) return;

    const n_pre = @min(toks.len, chunks *| 512);
    const pre = toks[0..n_pre];
    const emb = try a.alloc(f32, 512 * c.ple_embed_dim);
    std.debug.print("prefill, {d} chunks of 512 (pages dropped first), ms a chunk:\n", .{n_pre / 512});
    const Mode = struct { name: []const u8, cache: bool, ahead: bool };
    for ([_]Mode{
        .{ .name = "no cache", .cache = false, .ahead = false },
        .{ .name = "cache", .cache = true, .ahead = false },
        .{ .name = "read-ahead (main)", .cache = false, .ahead = true },
        .{ .name = "read-ahead + cache", .cache = true, .ahead = true },
    }) |md| {
        if (md.cache) try ple.attachCache(io, c, p, 512 << 20);
        defer ple.release(p);
        const ms = try prefill(&m, &st, p, ps, pre, emb, if (md.ahead) gap *| 40 else null);
        std.debug.print("  {s}: {d:.1}{s}\n", .{ md.name, ms, hitNote(p) });
        if (!md.cache or !md.ahead) continue;
        const again = try prefill(&m, &st, p, ps, pre, emb, gap *| 40);
        std.debug.print("  the same again, pages dropped, cache kept: {d:.1}{s}\n", .{ again, hitNote(p) });
    }

    const dec = toks[n_pre..@min(toks.len, n_pre +| n_dec)];
    std.debug.print("decode, {d} tokens, {d} ms between prefetch and gather (layer 0), ms a token:\n", .{ dec.len, gap });
    for ([_][]const u8{ "madvise(WILLNEED)", "cache + helper threads" }, 0..) |name, mode| {
        if (mode == 1) try ple.attachCache(io, c, p, 512 << 20);
        defer ple.release(p);
        drop(p);
        @memset(ps.hist, 0);
        var pre_ms: f64 = 0;
        var gat: f64 = 0;
        for (dec) |t| {
            const t0 = now();
            ple.prefetch(c, p, ps, t);
            pre_ms += since(t0);
            try std.Io.sleep(io, .fromMilliseconds(@intCast(gap)), .awake);
            const t1 = now();
            ple.gather(c, &st, p, ps, t, emb[0..c.ple_embed_dim]);
            gat += since(t1);
        }
        const k: f64 = @floatFromInt(@max(dec.len, 1));
        std.debug.print("  {s}: prefetch call {d:.2}, gather {d:.2}{s}\n", .{ name, pre_ms / k, gat / k, hitNote(p) });
    }

    const path = ext orelse return;
    try extractBench(a, p, path, ext_rows);
}

/// Rows a decode step must read (not cached when it starts) with a 512 MB row cache: today
/// (posted at step start), summed over verify rounds of 2 and 4 tokens (no read-ahead
/// today), and with a draft's rows read a step early: right with chance `acc` (an MTP-like
/// acceptance), else a random stream token's rows, read in vain.
fn draftModel(a: std.mem.Allocator, c: *const engine.Config, p: *const ple.Ple, toks: []const u32, rb: usize) !void {
    std.debug.print("rows a step must read, 512 MB cache (mean | p50 p90 p99 | steps over 8):\n", .{});
    const miss = try a.alloc(u8, toks.len);
    var zero: [ple.max_row_bytes]u8 = @splat(0);
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    for ([_]f32{ 0, 0.5, 0.8 }) |acc| {
        const cc = (try ple.RowCache.create(512 << 20, rb, 0)).?;
        defer cc.destroy();
        var h: [ple.max_hist]u32 = @splat(0);
        const hn = h[0 .. c.ngram_size - 1];
        var wasted: usize = 0;
        for (toks, 0..) |t, i| {
            var m: u8 = 0;
            var ids = ple.RowIds.init(c, p, hn, t);
            while (ids.next()) |r| if (!cc.has(r)) {
                m += 1;
                cc.put(r, zero[0..rb]);
            };
            miss[i] = m;
            ple.push(hn, t);
            if (acc == 0 or i + 1 == toks.len) continue;
            const ok = rnd.float(f32) < acc;
            const d = if (ok) toks[i + 1] else toks[rnd.uintLessThan(usize, toks.len)];
            var di = ple.RowIds.init(c, p, hn, d);
            while (di.next()) |r| if (!cc.has(r)) {
                cc.put(r, zero[0..rb]);
                wasted += @intFromBool(!ok);
            };
        }
        for ([_]usize{ 1, 2, 4 }) |k| {
            if (acc > 0 and k > 1) continue;
            const n = toks.len / k;
            if (n == 0) continue;
            const sums = try a.alloc(u16, n);
            for (sums, 0..) |*s, j| {
                s.* = 0;
                for (miss[j * k ..][0..k]) |m| s.* += m;
            }
            var mean: f64 = 0;
            var over: usize = 0;
            for (sums) |s| {
                mean += @floatFromInt(s);
                over += @intFromBool(s > 8);
            }
            std.mem.sort(u16, sums, {}, std.sort.asc(u16));
            const what = if (k > 1) "round of" else if (acc > 0) "draft-ahead, acc" else "decode, today";
            std.debug.print("  {s} {d}: {d:.2} | {d} {d} {d} | {d:.1}%", .{ what, if (k > 1) @as(f32, @floatFromInt(k)) else acc, mean / @as(f64, @floatFromInt(n)), sums[n / 2], sums[n * 9 / 10], sums[n * 99 / 100], pct(over, n) });
            if (acc > 0) std.debug.print("; {d:.2} rows a token read in vain", .{@as(f64, @floatFromInt(wasted)) / @as(f64, @floatFromInt(toks.len))});
            std.debug.print("\n", .{});
        }
    }
}

/// Mean ms a chunk gathering `pre` 512 at a time, pages dropped first; with read-ahead
/// threads given `layers_ms` before each chunk (the layers before PLE) if not null.
fn prefill(m: *const engine.Model, st: *engine.State, p: *ple.Ple, ps: *ple.PleState, pre: []const u32, emb: []f32, layers_ms: ?u64) !f64 {
    const c = &m.cfg;
    drop(p);
    @memset(ps.hist, 0);
    var w: Warm = undefined;
    const warming = layers_ms != null and w.begin(m, st, pre, 512);
    defer if (warming) w.stop();
    var total: f64 = 0;
    var done: usize = 0;
    while (done < pre.len) : (done += 512) {
        if (warming) {
            w.advance(done);
            try std.Io.sleep(io, .fromMilliseconds(@intCast(layers_ms.?)), .awake);
        }
        const t0 = now();
        const ch = pre[done..@min(pre.len, done + 512)];
        ple.gatherChunk(c, st, p, ps, ch, emb[0 .. ch.len * c.ple_embed_dim]);
        total += since(t0);
    }
    return total / @as(f64, @floatFromInt(@max(1, (pre.len + 511) / 512)));
}

/// Random rows below `rows` from the checkpoint and from a partial extract, cold.
fn extractBench(a: std.mem.Allocator, p: *ple.Ple, path: []const u8, rows: usize) !void {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    try files.append(a, f.handle);
    const len: usize = @intCast((try f.stat(io)).size);
    const map = try vmem.mmap(null, len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, f.handle, 0);
    const rb = p.shards[0].rowBytes();
    const n_sh = rows / p.rows_per_shard;
    if (n_sh == 0 or len < pf.header_size + n_sh * p.rows_per_shard * rb) return error.ExtractTooShort;
    const shards = try a.alloc(@import("engine/mat.zig").Mat, n_sh);
    const per = p.rows_per_shard * rb;
    for (shards, 0..) |*s, i| {
        s.* = .{ .enc = p.shards[0].enc, .rows = p.rows_per_shard, .cols = p.row_dim, .data = map[pf.header_size + i * per ..][0..per] };
        s.randomAccess();
    }
    var q = p.*;
    q.shards = shards;
    const ids = try a.alloc(usize, 8192);
    var prng = std.Random.DefaultPrng.init(1);
    for (ids) |*r| r.* = prng.random().uintLessThan(usize, n_sh * p.rows_per_shard);
    std.debug.print("8192 random rows below {d}, cold, 8 threads, ms:\n", .{n_sh * p.rows_per_shard});
    for ([_]*const ple.Ple{ p, &q }, [_][]const u8{ "checkpoint (zstd btrfs)", "extract (uncompressed)" }) |src, name| {
        drop(p);
        drop(&q);
        const Ctx = struct {
            p: *const ple.Ple,
            ids: []const usize,
            fn work(x: *anyopaque, t: usize) void {
                const j: *@This() = @ptrCast(@alignCast(x));
                for (j.ids[t * 1024 ..][0..1024]) |r| {
                    const b = ple.rowBytes(j.p, r);
                    std.mem.doNotOptimizeAway(b[0] ^ b[b.len - 1]);
                }
            }
        };
        var ctx: Ctx = .{ .p = src, .ids = ids };
        var ts: [8]std.Thread = undefined;
        const t0 = now();
        for (&ts, 0..) |*t, i| t.* = try std.Thread.spawn(.{}, Ctx.work, .{ @as(*anyopaque, &ctx), i });
        for (ts) |t| t.join();
        std.debug.print("  {s}: {d:.1}\n", .{ name, since(t0) });
    }
}

/// Drop p's table pages from this process and the page cache (clean file pages only).
fn drop(p: *const ple.Ple) void {
    const page = std.heap.pageSize();
    for (p.shards) |s| {
        const lo = std.mem.alignBackward(usize, @intFromPtr(s.data.ptr), page);
        const hi = std.mem.alignForward(usize, @intFromPtr(s.data.ptr) + s.data.len, page);
        _ = linux.madvise(@ptrFromInt(lo), hi - lo, linux.MADV.DONTNEED);
    }
    for (files.items) |fd| _ = linux.fadvise(fd, 0, 0, linux.POSIX_FADV.DONTNEED);
}

var note: [64]u8 = undefined;
fn hitNote(p: *const ple.Ple) []const u8 {
    const cc = p.cache orelse return "";
    const h = cc.hits.load(.monotonic);
    return std.fmt.bufPrint(&note, " (cache hits {d:.1}%)", .{pct(h, h + cc.misses.load(.monotonic))}) catch "";
}

fn pct(a: usize, b: usize) f64 {
    return 100 * @as(f64, @floatFromInt(a)) / @as(f64, @floatFromInt(@max(b, 1)));
}

fn now() std.Io.Timestamp {
    return std.Io.Clock.awake.now(io);
}

fn since(t: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t.durationTo(now()).nanoseconds)) / 1e6;
}
