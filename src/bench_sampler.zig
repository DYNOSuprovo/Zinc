//! Time per sampled token at top_p = 1, top_k off: the full sort against the head path.
const std = @import("std");
const sampler = @import("tok/sampler.zig");

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const alloc = init.arena.allocator();
    const vocab = 248320;
    const calls = 200;
    var prng = std.Random.DefaultPrng.init(7);
    const xs = try alloc.alloc(f32, vocab);
    // an LM-like row: a few strong tokens over a long Gaussian tail
    for (xs) |*v| v.* = prng.random().floatNorm(f32) * 2.5;
    for (0..40) |i| xs[i * 997] = 14 + @as(f32, @floatFromInt(i % 5));
    for ([_]f32{ 0.7, 1.0 }) |t| {
        const p: sampler.SampleParams = .{ .temperature = t, .top_p = 1.0, .top_k = 0 };
        var agree: usize = 0;
        var ns = [2]i96{ 0, 0 };
        for (0..calls) |c| {
            var r1 = std.Random.DefaultPrng.init(c);
            var r2 = std.Random.DefaultPrng.init(c);
            var t0 = std.Io.Clock.awake.now(io);
            const a = try sampler.sampleSorted(alloc, xs, p, r1.random());
            ns[0] += t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds;
            t0 = std.Io.Clock.awake.now(io);
            const b = try sampler.sample(alloc, xs, p, r2.random());
            ns[1] += t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds;
            if (a == b) agree += 1;
        }
        std.debug.print("t={d:.1}: full sort {d:.1} us/call, head path {d:.1} us/call, same token {d}/{d}\n", .{ t, @as(f64, @floatFromInt(ns[0])) / calls / 1e3, @as(f64, @floatFromInt(ns[1])) / calls / 1e3, agree, calls });
    }
}
