//! The expert cache beside four decoding streams (D5): zn's own VRAM is not pressure,
//! another program's is. GPU tier: the widened tiny model, a 40 MiB slot a layer, the
//! governor's VRAM poll as serve runs it, the card filled to leave 1 GiB free.
const std = @import("std");
const testing = std.testing;
const hal = @import("../gpu/hal.zig");
const Slots = @import("slots.zig").Slots;
const Scheduler = @import("scheduler.zig").Scheduler;
const Gpu = @import("../engine/gpu.zig").Gpu;
const offload = @import("../engine/offload.zig");
const devstep = @import("../engine/devstep.zig");
const xcache = @import("../engine/xcache.zig");
const xadapt = @import("../engine/xadapt.zig");
const placement = @import("../engine/placement.zig");
const gov = @import("../gov/governor.zig");
const dt = @import("../engine/determinism_test.zig");
const sch = @import("scheduler_test.zig");

// another program's VRAM: the driver's own allocator, not the HAL's (no ledger entry)
extern "c" fn zinc_cuda_buf_alloc(bytes: usize) u64;
extern "c" fn zinc_cuda_buf_free(p: u64) void;

const MiB: u64 = 1 << 20;

/// Budget -> slots a layer by the cache's real stride (no resident layers).
const Lin = struct {
    var per: u64 = 1;
    var max: usize = 0;
    fn f(_: placement.Sizes, b: u64, _: placement.Want) placement.Split {
        return .{ .slots = @intCast(@min(max, b / per)) };
    }
};

fn free() u64 {
    return hal.Backend.memInfo().?.free;
}

/// Wait up to `ms` for the cache to reach `cond` against `q` slots a layer.
fn waitQuota(x: *const xcache.XCache, comptime cond: enum { eq, lt }, q: usize, ms: u64) bool {
    var waited: u64 = 0;
    while (waited < ms) : (waited += 50) {
        if (if (cond == .eq) x.quota == q else x.quota < q) return true;
        std.Io.sleep(testing.io, .fromMilliseconds(50), .awake) catch {};
    }
    return false;
}

test "VRAM: four streams keep the expert cache's slots; another program's VRAM takes them, its release gives them back" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.vulkan() or hal.metal or hal.hip or hal.Backend.vmmGranularity() == 0) return @import("../testkit.zig").skip("CUDA's driver allocator and virtual memory", .{});
    xcache.slot_stride = 8 * MiB;
    xcache.slab_bytes = 2 << 20;
    defer xcache.slot_stride = null;
    defer xcache.slab_bytes = 64 << 20;
    var w: dt.Wide = undefined;
    try w.init();
    defer w.deinit();
    const m = &w.model;
    _ = try offload.upload(gpu, m, .{ .reserve = 0 });
    defer devstep.gpu_attn = false;
    devstep.gpu_attn = true;
    const dev = try devstep.Dev.init(gpa, gpu, m);
    defer dev.deinit();
    const x = dev.xc orelse return error.SkipZigTest;
    Lin.per = x.layers * x.stride;
    Lin.max = x.experts;
    xadapt.policy = Lin.f;
    defer xadapt.policy = placement.split;
    const saved_plan = placement.current;
    defer placement.current = saved_plan;
    placement.current = null;
    const a = try xadapt.Adapt.create(gpa, x, m, 0, .{ .calm_ms = 1000, .headroom = 512 * MiB });
    defer a.destroy();
    a.max_layers = 0;
    a.setCap(0);
    xadapt.active = a;
    defer xadapt.active = null;
    hal.oom_hook = xadapt.oomHook;
    defer hal.oom_hook = null;

    const set: @import("slots.zig").Settings = .{ .max_context = 4096, .gpu = gpu, .dev = dev, .prefill_chunk = 4 };
    var slots = try Slots.init(gpa, m, set, 4, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 5 });
    defer s.destroy();
    try s.start();
    defer s.stop();
    { // kernels load at their first launch (the driver's VRAM): before the card is filled
        var one = [_]sch.Client{.{ .prompt = sch.long[0..6], .max = 8 }};
        defer one[0].got.deinit(gpa);
        try sch.runAll(s, m, &one);
    }
    // the rest of the card is another program's, but for 1 GiB
    const f0 = free();
    if (f0 < 1536 * MiB) return @import("../testkit.zig").skip("needs 1.5 GiB of free VRAM", .{});
    const filler = zinc_cuda_buf_alloc(f0 - 1024 * MiB);
    if (filler == 0) return error.SkipZigTest;
    defer zinc_cuda_buf_free(filler);
    var g = gov.Governor.init(testing.io, .{ .vram_adapt = a.hook(), .psi_trigger = false, .period_ms = 3_600_000, .vram_ms = 50 });
    slots.hook = g.hook();
    defer slots.hook = null;
    g.start();
    defer g.deinit();
    // every slot fits with room to spare (320 MiB of 1 GiB)
    try testing.expect(waitQuota(x, .eq, x.experts, 3000));
    const full = x.quota;

    const st0 = a.st;
    for (0..3) |_| {
        var one = [_]sch.Client{.{ .prompt = sch.long[0..8], .max = 64 }};
        defer one[0].got.deinit(gpa);
        try sch.runAll(s, m, &one);
    }
    std.debug.print("VRAM own: 1 stream: slots {d} -> {d}, shrinks {d}, oom retries {d}\n", .{ full, x.quota, a.st.shrinks - st0.shrinks, a.st.oom - st0.oom });
    for (0..3) |_| {
        var cs: [4]sch.Client = undefined;
        for (&cs, 0..) |*c, i| c.* = .{ .prompt = sch.long[0 .. 6 + i * 3], .max = 64 };
        defer for (&cs) |*c| c.got.deinit(gpa);
        try sch.runAll(s, m, &cs);
        for (&cs) |*c| try testing.expectEqual(@as(?anyerror, null), c.err);
    }
    std.debug.print("VRAM own: +4 streams: slots {d} -> {d}, shrinks {d}, oom retries {d}, max batch {d}\n", .{ full, x.quota, a.st.shrinks - st0.shrinks, a.st.oom - st0.oom, s.max_batch });
    try testing.expect(s.max_batch >= 2 and s.bd.?.steps > 0); // they decoded together on the device
    try testing.expectEqual(st0.shrinks, a.st.shrinks); // not even for a moment
    try testing.expectEqual(st0.oom, a.st.oom);
    try testing.expectEqual(full, x.quota);

    // another program takes VRAM down to 96 MiB under keep: the cache gives it back
    const other = zinc_cuda_buf_alloc(free() -| (512 - 96) * MiB);
    try testing.expect(other != 0);
    var freed = false;
    defer if (!freed) zinc_cuda_buf_free(other);
    try testing.expect(waitQuota(x, .lt, full, 2000));
    std.debug.print("VRAM own: another program: slots {d} -> {d}\n", .{ full, x.quota });
    // it leaves: after the calm, the slots come back
    zinc_cuda_buf_free(other);
    freed = true;
    try testing.expect(waitQuota(x, .eq, full, 5000));
}
