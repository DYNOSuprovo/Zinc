//! `zn bench defer`: a decode layer's critical path with expert deferral (engine/defer.zig),
//! no model: random bitplane experts in the real shapes (~350 MB), the GPU phase a spin of
//! its measured length. Per layer: GPU phase (the deferred experts of the layer before run
//! beside it), the 8 - k immediate experts on the pool, the wait for the deferred ones, and
//! their kick. Median of 5 interleaved rounds.
const std = @import("std");
const bpx = @import("../engine/bpx.zig");
const Pool = @import("../engine/pool.zig").Pool;
const Gpu = @import("../engine/gpu.zig").Gpu;
const Runner = @import("../engine/defer_run.zig").Runner;
const eb = @import("expert_bench.zig");
const decode = @import("expert_decode.zig");

const K = 8;
const rounds = 5;
const steps = 400; // layers a timing
const n_layers = 40; // the real model's, for ms a token

pub fn run(io: std.Io, gpa: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    var threads: usize = 8;
    var gpu_us = [_]u64{ 150, 270 };
    var n_gpu: usize = 2;
    var i: usize = 0;
    while (i + 1 < args.len) : (i += 2) {
        const v = std.fmt.parseInt(u64, args[i + 1], 10) catch return 1;
        if (std.mem.eql(u8, args[i], "--threads")) threads = v else if (std.mem.eql(u8, args[i], "--gpu-us")) {
            gpu_us[0] = v;
            n_gpu = 1;
        } else return @import("cli_io.zig").badFlag(out, "bench defer", args[i], "usage: zn bench defer [--threads N] [--gpu-us N]\n");
    }
    if (i != args.len) return @import("cli_io.zig").badFlagFromArgs(out, "bench defer", args, "usage: zn bench defer [--threads N] [--gpu-us N]\n");
    var prng = std.Random.DefaultPrng.init(5);
    const rnd = prng.random();
    var bytes_e: usize = 0;
    const ls = try eb.randomLayers(gpa, rnd, &bytes_e);
    const H = eb.H;
    const I = eb.I;
    const x = try gpa.alloc(f32, H);
    for (x) |*v| v.* = rnd.floatNorm(f32);
    const aq = try gpa.alignedAlloc(i8, .@"64", H);
    const sum = try gpa.alloc(i32, H / bpx.ag);
    const sc = try gpa.alloc(f32, H / bpx.ag);
    bpx.quantAct(x, aq, sum, sc);
    const gu = try gpa.alloc(f32, K * 2 * I);
    const y = try gpa.alloc(f32, K * H);
    const pool = try Pool.create(gpa, io, threads);
    defer pool.destroy();
    const Cfg = struct { k: usize, dt: usize };
    // dt: the runner's own threads, 0 for the pool's idle workers
    const cfgs = [_]Cfg{ .{ .k = 0, .dt = 0 }, .{ .k = 1, .dt = 0 }, .{ .k = 2, .dt = 0 }, .{ .k = 3, .dt = 0 }, .{ .k = 4, .dt = 0 }, .{ .k = 2, .dt = 2 }, .{ .k = 3, .dt = 2 }, .{ .k = 4, .dt = 2 }, .{ .k = 4, .dt = 4 } };
    const runners: [3]*Runner = .{ try Runner.create(gpa, io, 0, H, I), try Runner.create(gpa, io, 2, H, I), try Runner.create(gpa, io, 4, H, I) };
    defer for (runners) |r| r.destroy();
    runners[0].pool = pool;
    try out.print("expert deferral, critical path a layer: {d} pool threads, {d} experts a layer ({d:.2} MB each); median of {d}\n", .{ threads, K, @as(f64, @floatFromInt(bytes_e)) / 1e6, rounds });
    for (gpu_us[0..n_gpu]) |g| {
        var us: [cfgs.len][rounds]f64 = undefined;
        var wait: [cfgs.len][rounds]f64 = undefined;
        for (0..rounds) |r| for (cfgs, 0..) |c, ci| {
            const run_ = runners[@min(2, c.dt / 2)];
            var sel: [K]u32 = undefined;
            var t0: u64 = 0;
            var waited: u64 = 0;
            for (0..steps + 10) |li| {
                if (li == 10) {
                    t0 = Gpu.now();
                    waited = 0;
                }
                const s0 = Gpu.now(); // the GPU phase
                while (Gpu.now() - s0 < g * 1000) std.atomic.spinLoopHint();
                decode.pick(rnd, ls[0].gu.len, &sel);
                const l = ls[rnd.uintLessThan(usize, decode.L)];
                bpx.experts(pool, l, sel[0 .. K - c.k], aq, sum, sc, I, H, 2, gu, y);
                const w0 = Gpu.now();
                run_.join();
                waited += Gpu.now() - w0;
                if (c.k > 0) try run_.kick(l, sel[K - c.k ..], x);
            }
            run_.join();
            us[ci][r] = @as(f64, @floatFromInt(Gpu.now() - t0)) / 1e3 / steps;
            wait[ci][r] = @as(f64, @floatFromInt(waited)) / 1e3 / steps;
        };
        for (&us, &wait) |*u, *w| {
            std.mem.sort(f64, u, {}, std.sort.asc(f64));
            std.mem.sort(f64, w, {}, std.sort.asc(f64));
        }
        const base = us[0][rounds / 2];
        try out.print("  GPU phase {d} us:\n", .{g});
        for (cfgs, us, wait) |c, u, w| {
            const m = u[rounds / 2];
            const cpu = m - @as(f64, @floatFromInt(g));
            try out.print("    k {d}, {s}: {d:>6.1} us a layer (CPU part {d:>5.1}, waiting on deferred {d:>4.1}); saves {d:>5.1} us = {d:.2} ms a token at {d} layers\n", .{ c.k, if (c.dt == 0) "pool     " else if (c.dt == 2) "2 threads" else "4 threads", m, cpu, w[rounds / 2], base - m, (base - m) * n_layers / 1e3, n_layers });
        }
    }
    try out.flush();
    return 0;
}
