//! Prefill asks the expert cache (hal.oom_hook) only for VRAM it will take, as decode's
//! rounds do (D5): not again for the chunk buffers, F16 copy, GDN scratch or a kept
//! slice's K/V it holds. GPU tier, tiny model; free VRAM mocked at 0 so every ask shows.
const std = @import("std");
const testing = std.testing;
const hal = @import("../gpu/hal.zig");
const Gpu = @import("gpu.zig").Gpu;
const mz = @import("model.zig");
const pd = @import("prefill_dev.zig");

const Asks = struct {
    var n: usize = 0;
    var bytes: usize = 0;
    fn f(b: usize) bool {
        n += 1;
        bytes += b;
        return false;
    }
    fn reset() void {
        n = 0;
        bytes = 0;
    }
};

const Tiny = struct {
    ckpt: mz.Checkpoint,
    model: mz.Model,
    toks: []u32,

    fn init(t: *Tiny, gpu: *Gpu, n: usize) !void {
        const gpa = testing.allocator;
        t.ckpt = mz.Checkpoint.init(gpa);
        errdefer t.ckpt.deinit();
        try t.ckpt.addSafetensors(@import("testdata.zig").model);
        t.model = try mz.Model.init(gpa, &t.ckpt, @import("testdata.zig").config);
        errdefer t.model.deinit();
        _ = try mz.offload.upload(gpu, &t.model, .{ .reserve = 0 });
        t.toks = try gpa.alloc(u32, n);
        var prng = std.Random.DefaultPrng.init(21);
        for (t.toks) |*x| x.* = prng.random().uintLessThan(u32, @intCast(t.model.cfg.vocab_size));
    }

    fn deinit(t: *Tiny) void {
        testing.allocator.free(t.toks);
        t.model.deinit();
        t.ckpt.deinit();
    }

    fn state(t: *Tiny, gpu: *Gpu, dev: *mz.devstep.Dev, chunk: usize) !mz.State {
        var g = try mz.State.init(testing.allocator, &t.model);
        g.gpu = gpu;
        g.trunk = dev;
        g.prefill_chunk = chunk;
        return g;
    }
};

test "prefill VRAM: the cache is asked for new chunk buffers once, not again for those held" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var t: Tiny = undefined;
    try t.init(gpu, 300);
    defer t.deinit();
    const dev = try mz.devstep.Dev.init(testing.allocator, gpu, &t.model);
    defer dev.deinit();
    dev.xpf_off = true; // (the streamer asks for itself, through xpf.planner)
    hal.oom_hook = Asks.f;
    defer hal.oom_hook = null;
    hal.fake_free = 0;
    defer hal.fake_free = null;
    dev.pf.free(dev);
    gpu.dropBq();
    dev.dropScratch();
    var asked: [3]usize = undefined;
    // 128-token chunks with nothing held, again, then 192-token chunks
    for ([_]usize{ 128, 128, 192 }, &asked) |chunk, *a| {
        Asks.reset();
        var g = try t.state(gpu, dev, chunk);
        defer g.deinit();
        _ = try t.model.prefill(&g, t.toks, true, null);
        a.* = Asks.bytes;
        try testing.expect(Asks.n <= 1);
    }
    std.debug.print("prefill VRAM asks: {d} KiB, then {d} KiB, then {d} KiB\n", .{ asked[0] >> 10, asked[1] >> 10, asked[2] >> 10 });
    try testing.expect(asked[0] > 0);
    try testing.expectEqual(@as(usize, 0), asked[1]); // all held: nothing asked
    // a new set 1.5x as long, no more (a GEMM may have grown the F16 copy past it already)
    try testing.expect(asked[2] > asked[0] and asked[2] <= asked[0] / 2 * 3);
    try testing.expect(!gpu.failed);
}

test "prefill VRAM: a long prompt's next slice keeps its K/V and asks the cache for nothing" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var t: Tiny = undefined;
    try t.init(gpu, 2048);
    defer t.deinit();
    const dev = try mz.devstep.Dev.init(testing.allocator, gpu, &t.model);
    defer dev.deinit();
    dev.xpf_off = true;
    pd.pin = 1024;
    defer pd.pin = null;
    var cpu = try mz.State.init(testing.allocator, &t.model);
    defer cpu.deinit();
    const want = try testing.allocator.dupe(f32, (try t.model.prefill(&cpu, t.toks, true, null)).?);
    defer testing.allocator.free(want);
    var g = try t.state(gpu, dev, 1024);
    defer g.deinit();
    g.pf_ahead = 1024;
    _ = try t.model.prefill(&g, t.toks[0..1024], false, null);
    if (dev.pfa == null) return @import("../testkit.zig").skip("no VRAM for the prompt's K/V", .{});
    // the second slice: everything it needs is held
    hal.oom_hook = Asks.f;
    defer hal.oom_hook = null;
    hal.fake_free = 0;
    defer hal.fake_free = null;
    Asks.reset();
    g.pf_ahead = 0;
    const got = (try t.model.prefill(&g, t.toks[1024..], true, null)).?;
    std.debug.print("prefill VRAM, kept slice: {d} asks, {d} MiB\n", .{ Asks.n, Asks.bytes >> 20 });
    try testing.expectEqual(@as(usize, 0), Asks.n);
    for (want, got) |x, y| try testing.expectApproxEqAbs(x, y, 2e-3 * (1 + @abs(x)));
    try testing.expect(!gpu.failed);
}
