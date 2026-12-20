//! PLE row gathering for a prefill chunk over a real checkpoint's n-gram table. Each rep
//! uses fresh random tokens, so nearly every row misses the page cache (the table is far
//! larger than RAM). Times gatherChunk cold, then after ple_warm read ahead for `gap` ms
//! (the layers before PLE), then on cached rows as bf16 / q8 / q4 (ZINC_PLE_CODEC).
//! Reads only the table, ~0.5 GB a rep. Args: [model dir] [chunk] [gap ms] [reps].
const std = @import("std");
const libc = @import("sys/pc.zig").c;
const engine = @import("engine/model.zig");
const ple = @import("engine/ple.zig");
const Warm = @import("engine/ple_warm.zig").Warm;
const rowq = @import("quant/rowq.zig");
const LayerState = @import("engine/state.zig").LayerState;

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const io = init.io;
    var args = init.minimal.args.iterate();
    _ = args.next();
    const home = @import("config.zig").homeDir();
    const dir = args.next() orelse try std.fmt.allocPrint(a, "{s}/.q4z/models/raw", .{home});
    const n = if (args.next()) |s| try std.fmt.parseInt(usize, s, 10) else 512;
    const gap = if (args.next()) |s| try std.fmt.parseInt(u64, s, 10) else 50;
    const reps = if (args.next()) |s| try std.fmt.parseInt(usize, s, 10) else 3;

    var ckpt = try engine.Checkpoint.openDir(io, init.gpa, dir);
    defer ckpt.deinit();
    const cfg = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.allocPrint(a, "{s}/config.json", .{dir}), a, .limited(1 << 20));
    var m = try engine.Model.init(init.gpa, &ckpt, cfg);
    defer m.deinit();
    const c = &m.cfg;
    const threads = @max(1, (std.Thread.getCpuCount() catch 2) / 2);
    const pool = try engine.Pool.create(init.gpa, io, threads);
    defer pool.destroy();

    // just what gatherChunk and Warm read of a State
    var st: engine.State = undefined;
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
            @memset(ls.ple.?.hist, 0);
        }
    }
    const ps = for (st.layers) |*ls| {
        if (ls.ple) |*x| break x;
    } else return error.NoPle;
    const emb = try a.alloc(f32, n * c.ple_embed_dim);
    const toks = try a.alloc(u32, n);
    var prng = std.Random.DefaultPrng.init(@intCast(std.Io.Clock.awake.now(io).nanoseconds));
    const rand = prng.random();
    std.debug.print("{d} tokens a chunk, {d} rows each, {d} threads; ms a chunk:\n", .{ n, p.n_heads, threads });

    for (0..reps) |_| {
        for (toks) |*t| t.* = rand.uintLessThan(u32, @intCast(c.vocab_size));
        var t0 = std.Io.Clock.awake.now(io);
        ple.gatherChunk(c, &st, p, ps, toks, emb);
        const cold = ms(io, t0);

        for (toks) |*t| t.* = rand.uintLessThan(u32, @intCast(c.vocab_size));
        var saved: [ple.max_hist]u32 = undefined;
        @memcpy(saved[0..ps.hist.len], ps.hist);
        var w: Warm = undefined;
        t0 = std.Io.Clock.awake.now(io);
        const on = w.begin(&m, &st, toks, n);
        std.Io.sleep(io, .fromMilliseconds(@intCast(gap)), .awake) catch |e| {
            if (on) w.stop();
            return e;
        };
        const t1 = std.Io.Clock.awake.now(io);
        ple.gatherChunk(c, &st, p, ps, toks, emb);
        const after = ms(io, t1);
        if (on) w.stop() else std.debug.print("  (no read-ahead threads)\n", .{});
        const total = ms(io, t0);

        var cached: [3]f64 = undefined;
        for ([_]?rowq.Codec{ null, .q8g128, .q4g32 }, &cached) |cd, *r| {
            try ple.setRecode(p, cd);
            @memcpy(ps.hist, saved[0..ps.hist.len]); // the same rows again
            const t2 = std.Io.Clock.awake.now(io);
            ple.gatherChunk(c, &st, p, ps, toks, emb);
            r.* = ms(io, t2);
        }
        try ple.setRecode(p, null);
        std.debug.print("  cold {d:.1} | warm {d} ms ahead: {d:.1} left (all {d:.1}) | cached bf16 {d:.1} q8 {d:.1} q4 {d:.1}\n", .{ cold, gap, after, total, cached[0], cached[1], cached[2] });
    }
}

fn ms(io: std.Io, t: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
}
