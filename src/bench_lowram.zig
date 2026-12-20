//! Synthetic benches for running in little RAM (files in $ZINC_SCRATCH, default
//! ~/data/zinc-scratch; never /tmp, a ramdisk). `zig build bench-lowram -- MODE [GiB]`:
//!   ple      a token's 16 PLE rows (136 B, q8g32) by direct pread on 16 threads vs mmap
const std = @import("std");
const dio = @import("sys/dio.zig");
const os = @import("sys/os.zig");
const px = @import("engine/ple_extract.zig");

var scratch: []const u8 = undefined;

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    var args = init.minimal.args.iterate();
    _ = args.next();
    const mode = args.next() orelse "ple";
    const gib = if (args.next()) |s| try std.fmt.parseInt(u64, s, 10) else 4;
    scratch = if (std.c.getenv("ZINC_SCRATCH")) |s| std.mem.span(s) else try std.fmt.allocPrint(a, "{s}/data/zinc-scratch", .{std.mem.span(std.c.getenv("HOME") orelse return error.HomeUnset)});
    if (std.mem.eql(u8, mode, "ple")) return ple(a, gib);
    if (std.mem.eql(u8, mode, "experts")) return experts(a, gib);
    if (std.mem.eql(u8, mode, "resume")) return @"resume"(a, gib);
    if (std.mem.eql(u8, mode, "spill")) return spill(a, gib);
    std.debug.print("modes: ple, experts, resume, spill\n", .{});
}

/// KV spill: `gib` GiB of 512 KiB pages written out, then a token's selected groups (8 KiB:
/// 4 rows of 2 KiB) read back at 1, 8 and 16 in flight, for 5% and 100% of 5120 groups cold.
fn spill(a: std.mem.Allocator, gib: u64) !void {
    const Spill = @import("kv/spill.zig").Spill;
    const page = 512 << 10;
    const s = try Spill.create(std.heap.page_allocator, scratch, page);
    defer s.destroy();
    const buf = try std.heap.page_allocator.alloc(u8, page);
    var rng = std.Random.DefaultPrng.init(5);
    const n_pages: u32 = @intCast((gib << 30) / page);
    const t0 = os.monoNs();
    for (0..n_pages) |_| {
        rng.random().bytes(buf[0..4096]);
        _ = try s.put(buf);
    }
    std.debug.print("spilled {d} pages of 512 KiB in {d:.2} s\n", .{ n_pages, @as(f64, @floatFromInt(os.monoNs() - t0)) / 1e9 });
    const group = 8192;
    const outs = try a.alloc(u8, 5120 * group);
    const items = try a.alloc(Spill.Item, 5120);
    for ([_]usize{ 256, 5120 }) |n| for ([_]usize{ 1, 8, 16 }) |qd| {
        for (items[0..n], 0..) |*it, i| it.* = .{ .slot = rng.random().uintLessThan(u32, n_pages), .off = rng.random().uintLessThan(usize, page / group) * group, .out = outs[i * group ..][0..group] };
        const t1 = os.monoNs();
        try s.getMany(items[0..n], qd);
        const ms = @as(f64, @floatFromInt(os.monoNs() - t1)) / 1e6;
        std.debug.print("{d} groups cold, {d} in flight: {d:.1} ms a token ({d:.1} us a group)\n", .{ n, qd, ms, ms * 1e3 / @as(f64, @floatFromInt(n)) });
    };
}

const xbytes = 1_622_016; // an expert (Qwen4, 4-bit rows)

/// Cold experts: 1.6 MB faulted in from a file mapping (the tier's cold path) and read
/// directly, at 1, 4 and 8 in flight; then modelled tok/s by resident fraction.
fn experts(a: std.mem.Allocator, gib: u64) !void {
    const path = try makeFile(a, "experts-synth.bin", gib);
    const f = try dio.File.open(path);
    defer f.close();
    const m = try std.posix.mmap(null, f.size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, f.fd, 0);
    defer std.posix.munmap(m);
    const n_exp = f.size / xbytes;
    var fault_gb_s: f64 = 0;
    for ([_]usize{ 1, 4, 8 }) |qd| for ([_]bool{ false, true }) |direct| {
        dropCache(path);
        const W = struct {
            fn run(file: dio.File, map: []const u8, ne: u64, n: usize, seed: u64, d: bool) void {
                const buf = std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(dio.page), 2 << 20) catch return;
                defer std.heap.page_allocator.free(buf);
                var rng = std.Random.DefaultPrng.init(seed);
                var s: u64 = 0;
                for (0..n) |_| {
                    const off = rng.random().uintLessThan(u64, ne) * xbytes;
                    if (d) {
                        const lo = std.mem.alignBackward(u64, off, dio.page);
                        _ = file.readPages(lo, buf[0..std.mem.alignForward(usize, xbytes + (off - lo), dio.page)]) catch 0;
                    } else {
                        // the prefetcher's hint first: one large read instead of 4 KiB faults
                        const lo = std.mem.alignBackward(usize, @intFromPtr(map.ptr) + off, dio.page);
                        std.posix.madvise(@ptrFromInt(lo), xbytes + dio.page, std.posix.MADV.WILLNEED) catch {};
                        var i: usize = 0;
                        while (i < xbytes) : (i += dio.page) s +%= map[off + i];
                    }
                }
                std.mem.doNotOptimizeAway(s);
            }
        };
        const per = 64 / qd;
        var ts: [8]std.Thread = undefined;
        const t0 = os.monoNs();
        for (ts[0..qd], 0..) |*t, i| t.* = try std.Thread.spawn(.{}, W.run, .{ f, m, n_exp, per, 11 + i * 7 + @intFromBool(direct), direct });
        for (ts[0..qd]) |t| t.join();
        const secs = @as(f64, @floatFromInt(os.monoNs() - t0)) / 1e9;
        const gbs = @as(f64, @floatFromInt(per * qd * xbytes)) / 1e9 / secs;
        if (!direct and qd == 1) fault_gb_s = gbs;
        std.debug.print("{s} {d} in flight: {d:.2} GB/s, {d:.2} ms an expert\n", .{ if (direct) "direct" else "faults", qd, gbs, secs * 1e3 / @as(f64, @floatFromInt(per)) });
    };
    dropCache(path);
    const xm = @import("engine/xtier_model.zig");
    std.debug.print("modelled decode (base 42.5 tok/s, misses read serially at {d:.2} GB/s):\n", .{fault_gb_s});
    for ([_]f64{ 1, 0.9, 0.75, 0.6, 0.5, 0.4, 0.25, 0.1, 0 }) |r|
        std.debug.print("  resident {d:>3.0}%: hit {d:>5.1}%, {d:>5.1} tok/s\n", .{ r * 100, xm.hitRate(r) * 100, xm.tokS(.{ .resident = r, .read_gb_s = fault_gb_s }) });
}

/// Resume after a release: experts moved back into RAM (warm.moveChunk, 4 threads) from
/// the SSD (cold) and from the page cache (the idle release leaves it there).
fn @"resume"(a: std.mem.Allocator, gib: u64) !void {
    const warm = @import("engine/warm.zig");
    const xt = @import("engine/xtier.zig");
    const filemap = @import("engine/filemap.zig");
    const path = try makeFile(a, "experts-synth.bin", gib);
    const f = try dio.File.open(path);
    defer f.close();
    const m = try std.posix.mmap(null, f.size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, f.fd, 0);
    defer std.posix.munmap(m);
    filemap.add(m, f.fd, 0);
    defer filemap.remove(m);
    for ([_]bool{ false, true }) |cached| {
        dropCache(path);
        if (cached) {
            std.posix.madvise(m.ptr, m.len, 22) catch {}; // MADV_POPULATE_READ: what idle leaves
        }
        const t0 = os.monoNs();
        warm.threads = 4;
        _ = warm.swapIn(m);
        const secs = @as(f64, @floatFromInt(os.monoNs() - t0)) / 1e9;
        std.debug.print("resume {d} GiB from {s}: {d:.2} s ({d:.2} GB/s)\n", .{ gib, if (cached) "page cache" else "SSD", secs, @as(f64, @floatFromInt(m.len)) / 1e9 / secs });
        const t1 = os.monoNs();
        _ = xt.unmove(@intFromPtr(m.ptr), m.len);
        std.debug.print("  release (file mapped back): {d:.1} ms\n", .{@as(f64, @floatFromInt(os.monoNs() - t1)) / 1e6});
    }
    dropCache(path);
}

/// A file of `gib` GiB of random bytes, not compressed (O_DIRECT needs plain extents).
pub fn makeFile(a: std.mem.Allocator, name: []const u8, gib: u64) ![:0]const u8 {
    const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ scratch, name }, 0);
    if (dio.File.open(path)) |f| {
        defer f.close();
        if (f.size == gib << 30) return path;
    } else |_| {}
    const fd = std.c.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(c_uint, 0o600));
    if (fd < 0) return error.Open;
    defer _ = std.c.close(fd);
    _ = px.noCompress(fd);
    const buf = try std.heap.page_allocator.alloc(u8, 8 << 20);
    defer std.heap.page_allocator.free(buf);
    var rng = std.Random.DefaultPrng.init(1);
    for (0..gib << 7) |_| {
        rng.random().bytes(buf);
        if (std.c.write(fd, buf.ptr, buf.len) != buf.len) return error.Write;
    }
    _ = std.c.fsync(fd);
    std.debug.print("wrote {s} ({d} GiB)\n", .{ path, gib });
    return path;
}

pub fn dropCache(path: [*:0]const u8) void {
    const fd = std.c.open(path, .{});
    if (fd < 0) return;
    _ = posix_fadvise(fd, 0, 0, 4);
    _ = std.c.close(fd);
}
extern "c" fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) c_int;

/// MiB of m (a file mapping) in the page cache (mincore).
pub fn residentMiB(m: []align(std.heap.page_size_min) const u8) u64 {
    const np = (m.len + dio.page - 1) / dio.page;
    const vec = std.heap.page_allocator.alloc(u8, np) catch return 0;
    defer std.heap.page_allocator.free(vec);
    if (mincore(@constCast(m.ptr), m.len, vec.ptr) != 0) return 0;
    var n: u64 = 0;
    for (vec) |v| n += v & 1;
    return n * dio.page >> 20;
}
extern "c" fn mincore(addr: *anyopaque, len: usize, vec: [*]u8) c_int;

const rows_tok = 16;
const row_bytes = 136;
const n_threads = 16;

/// Workers that each read one row of the current token (blocking pread).
const Pool = struct {
    f: dio.File,
    map: ?[]const u8,
    ids: [rows_tok]u64 = undefined,
    next: std.atomic.Value(u32) = .init(rows_tok),
    done: std.atomic.Value(u32) = .init(0),
    stop: std.atomic.Value(bool) = .init(false),
    sink: std.atomic.Value(u64) = .init(0),

    fn worker(p: *Pool) void {
        var tmp: [2 * dio.page]u8 align(dio.page) = undefined;
        var row: [row_bytes]u8 = undefined;
        while (!p.stop.load(.acquire)) {
            const i = p.next.load(.acquire);
            if (i >= rows_tok or p.next.cmpxchgWeak(i, i + 1, .acq_rel, .acquire) != null) {
                std.Thread.yield() catch {};
                continue;
            }
            const off = dio.page + p.ids[i] * row_bytes;
            if (p.map) |m| @memcpy(&row, m[off..][0..row_bytes]) else _ = p.f.readAt(off, &row, &tmp);
            _ = p.sink.fetchAdd(row[0], .monotonic);
            _ = p.done.fetchAdd(1, .acq_rel);
        }
    }

    /// One token: its rows' latency in ns.
    fn token(p: *Pool, rng: std.Random, rows: u64) u64 {
        for (&p.ids) |*r| r.* = rng.uintLessThan(u64, rows);
        p.done.store(0, .release);
        const t0 = os.monoNs();
        p.next.store(0, .release);
        while (p.done.load(.acquire) < rows_tok) std.atomic.spinLoopHint();
        return os.monoNs() - t0;
    }
};

fn ple(a: std.mem.Allocator, gib: u64) !void {
    const path = try makeFile(a, "ple-synth.bin", gib);
    const f = try dio.File.open(path);
    defer f.close();
    if (f.size < dio.page + row_bytes) return error.ScratchTooSmall;
    const rows = (f.size - dio.page) / row_bytes;
    std.debug.print("{s}: {d} rows of {d} B, O_DIRECT {}\n", .{ path, rows, row_bytes, f.direct });
    const pr = try dio.probe(f, f.size, 4096, 16);
    std.debug.print("probe: 4 KiB random reads at QD16 {d:.0} MB/s, p50 {d:.0} us, p99 {d:.0} us\n", .{ pr.mb_s, pr.p50_us, pr.p99_us });
    const m = try std.posix.mmap(null, f.size, .{ .READ = true }, .{ .TYPE = .SHARED }, f.fd, 0);
    defer std.posix.munmap(m);
    std.posix.madvise(m.ptr, m.len, std.posix.MADV.RANDOM) catch {};
    const n_tok = 4000;
    for ([_]bool{ true, false }) |direct| {
        dropCache(path);
        var p: Pool = .{ .f = f, .map = if (direct) null else m };
        var ts: [n_threads]std.Thread = undefined;
        for (&ts) |*t| t.* = try std.Thread.spawn(.{}, Pool.worker, .{&p});
        var rng = std.Random.DefaultPrng.init(7);
        const lat = try a.alloc(u64, n_tok);
        for (lat, 0..) |*l, i| {
            l.* = p.token(rng.random(), rows);
            if (i % 400 == 399) sleepUs(500); // a gap, as between decode tokens
        }
        p.stop.store(true, .release);
        for (ts) |t| t.join();
        std.mem.sort(u64, lat, {}, std.sort.asc(u64));
        const grew = residentMiB(m);
        std.debug.print("{s}: a token's 16 rows p50 {d:.0} us, p90 {d:.0} us, p99 {d:.0} us, max {d:.1} ms; page cache +{d} MiB over {d} tokens\n", .{ if (direct) "direct" else "mmap (no drop)", us(lat[n_tok / 2]), us(lat[n_tok * 9 / 10]), us(lat[n_tok * 99 / 100]), us(lat[n_tok - 1]) / 1e3, grew, n_tok });
    }
    // idle gaps: the first token after 300 ms, without and with the keep-alive
    for ([_]bool{ false, true }) |keep| {
        var k: dio.KeepAlive = .{ .f = f, .period_ms = 200 };
        if (keep) k.start();
        var p: Pool = .{ .f = f, .map = null };
        var ts: [n_threads]std.Thread = undefined;
        for (&ts) |*t| t.* = try std.Thread.spawn(.{}, Pool.worker, .{&p});
        var rng = std.Random.DefaultPrng.init(9);
        var worst: u64 = 0;
        var sum: u64 = 0;
        for (0..10) |_| {
            sleepUs(300_000);
            const l = p.token(rng.random(), rows);
            worst = @max(worst, l);
            sum += l;
        }
        p.stop.store(true, .release);
        for (ts) |t| t.join();
        if (keep) k.stop();
        std.debug.print("after 300 ms idle, keep-alive {s}: mean {d:.0} us, worst {d:.0} us\n", .{ if (keep) "on " else "off", us(sum / 10), us(worst) });
    }
    dropCache(path);
}

fn us(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1e3;
}

pub fn sleepUs(n: u64) void {
    var ts: std.c.timespec = .{ .sec = @intCast(n / 1_000_000), .nsec = @intCast((n % 1_000_000) * 1000) };
    _ = std.c.nanosleep(&ts, &ts);
}
