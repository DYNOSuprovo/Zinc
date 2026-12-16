//! `zn bench step defer|streams` on step_bench's synthetic model: the device step with
//! expert deferral k = 0..4, and two streams in one batched round against ping-pong
//! (batch_pp.zig). Rounds interleaved (the GPU and CPU are shared), medians.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const engine = @import("../engine/model.zig");
const Defer = @import("../engine/defer.zig").Defer;
const BatchDev = @import("../engine/batch_dev.zig").BatchDev;
const Gpu = engine.Gpu;

const rounds = 15;

fn ms(ns: u64, n: usize) f64 {
    return @as(f64, @floatFromInt(ns)) / 1e6 / @as(f64, @floatFromInt(n));
}

fn median(x: []f64) f64 {
    std.mem.sort(f64, x, {}, std.sort.asc(f64));
    return x[x.len / 2];
}

/// Wall and CPU-expert ns of n device steps.
fn steps(model: *const engine.Model, st: *engine.State, n: usize, salt: usize) ![2]u64 {
    const m0 = st.step_prof.moe;
    const t0 = Gpu.now();
    for (0..n) |i| _ = try model.step(st, @intCast((i * 104729 + salt) % model.cfg.vocab_size), true);
    return .{ Gpu.now() - t0, st.step_prof.moe - m0 };
}

/// ms a token at k = 0..4 deferred experts (ZINC_DEFER_THREADS, default 2), each against
/// k = 0 in the same round.
pub fn deferSweep(gpa: std.mem.Allocator, model: *const engine.Model, st: *engine.State, dev: *engine.devstep.Dev, reps: usize, out: *std.Io.Writer) !void {
    const keep = dev.dfr;
    defer dev.dfr = keep;
    var fs: [5]?*Defer = @splat(null);
    defer for (fs) |f| if (f) |x| x.deinit(dev);
    const th: usize = if (libc.getenv("ZINC_DEFER_THREADS")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch 2 else 2;
    for (fs[1..], 1..) |*f, k| f.* = try Defer.create(gpa, k, 0, th);
    var t: [5][rounds]f64 = undefined;
    var e: [5][rounds]f64 = undefined;
    var g: [5][rounds]f64 = undefined;
    for (0..rounds) |r| for (0..5) |k| {
        dev.dfr = fs[k];
        _ = try steps(model, st, 4, 1); // graphs recorded again
        const w = try steps(model, st, reps, 7 + r);
        t[k][r] = ms(w[0], reps);
        e[k][r] = ms(w[1], reps);
    };
    for (0..5) |k| for (0..rounds) |r| {
        g[k][r] = t[0][r] - t[k][r];
    };
    for (0..5) |k| {
        var wins: usize = 0;
        for (g[k]) |x| wins += @intFromBool(x > 0);
        const f = fs[k];
        try out.print("deferral k {d}: {d:.3} ms a token (CPU experts {d:.3}), faster by {d:.3} (in {d} of {d}); {d} of {d} routed deferred\n", .{ k, median(&t[k]), median(&e[k]), median(&g[k]), wins, rounds, if (f) |x| x.deferred else 0, if (f) |x| x.routed else 0 });
    }
}

/// Two streams: one batched round of both against ping-pong; one stream alone for scale.
pub fn streams(gpa: std.mem.Allocator, model: *const engine.Model, dev: *engine.devstep.Dev, pool: *engine.Pool, reps: usize, out: *std.Io.Writer) !void {
    const gpu = dev.gpu;
    var bd = BatchDev.init(gpa, dev, model);
    defer bd.deinit();
    bd.margin = 0;
    const V = model.cfg.vocab_size;
    var sts: [2]engine.State = undefined;
    var n_init: usize = 0;
    defer for (sts[0..n_init]) |*st| st.deinit();
    var prompt: [32]u32 = undefined;
    for (&sts, 0..) |*st, i| {
        st.* = try engine.State.init(gpa, model);
        n_init += 1;
        st.gpu = gpu;
        st.pool = pool;
        for (&prompt, 0..) |*p, j| p.* = @intCast((j * 7919 + i * 31) % V);
        _ = try model.prefill(st, &prompt, false, null);
        try bd.attach(st);
    }
    defer for (&sts) |*st| bd.detach(st) catch {};
    const logits = try gpa.alloc(f32, 2 * V);
    defer gpa.free(logits);
    const names = [_][]const u8{ "one stream alone", "two, one batched round", "two, batched, shared expert before the wait", "two, ping-pong" };
    var t: [4][rounds]f64 = undefined;
    var toks = [2]u32{ 1, 2 };
    const ser = engine.devstep.serial_shared;
    defer engine.devstep.serial_shared = ser;
    for (0..rounds) |r| for (0..4) |mode| {
        bd.pingpong = mode == 3;
        engine.devstep.serial_shared = mode == 2;
        for (0..reps + 4) |i| {
            if (i == 4) t[mode][r] = @floatFromInt(Gpu.now());
            toks = .{ @intCast((i * 104729 + r) % V), @intCast((i * 7907 + r) % V) };
            if (mode == 0) _ = try bd.single(model, &sts[0], toks[0], false) else try bd.step(model, &.{ &sts[0], &sts[1] }, &toks, logits);
        }
        const per: f64 = if (mode == 0) 1 else 2;
        t[mode][r] = (@as(f64, @floatFromInt(Gpu.now())) - t[mode][r]) / 1e6 / @as(f64, @floatFromInt(reps)) / per;
    };
    bd.pingpong = false;
    engine.devstep.serial_shared = ser;
    for (&t, names) |*x, nm| {
        const v = median(x);
        try out.print("{s}: {d:.3} ms a token, {d:.0} tokens/s\n", .{ nm, v, 1e3 / v });
    }
    try out.print("ping-pong rounds {d}\n", .{bd.pp_rounds});
}
