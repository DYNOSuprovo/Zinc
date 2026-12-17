//! ZINC_MLP_FORK: the MoE block's independent chains on side streams give the same
//! logits, streams and tokens as the serial order, with graphs and with plain launches.
//! The widened tiny model (hidden 128) has whole 64-value x groups, so its layers are
//! resident and the fork's conditions hold.
const std = @import("std");
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const hal = @import("../gpu/hal.zig");
const offload = @import("offload.zig");
const model_zig = @import("model.zig");
const xcache = @import("xcache.zig");
const bpx = @import("bpx.zig");
const dt = @import("determinism_test.zig");

const ntok = 8;

fn gpuOrSkip() !*Gpu {
    return Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
}

const Run = struct {
    logits: [ntok][]f32,
    streams: [ntok][]f32,
    ids: [ntok]u32,
    replays: u64,
    rerecords: u64,
    forked: bool, // a side stream was made: the fork path ran
};

fn freeRun(a: std.mem.Allocator, r: *const Run) void {
    for (r.logits) |x| a.free(x);
    for (r.streams) |x| a.free(x);
}

fn run(a: std.mem.Allocator, fork: bool, graphs: bool) !Run {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var w: dt.Wide = undefined;
    try w.init();
    defer w.deinit();
    _ = try offload.upload(gpu, &w.model, .{ .reserve = 0 });
    const dev = try model_zig.devstep.Dev.init(a, gpu, &w.model);
    defer dev.deinit();
    // every layer's experts in VRAM (as determinism_test's all-resident runs)
    if (dev.xc) |x| x.deinit();
    dev.xc = null;
    const c = &w.model.cfg;
    dev.xc = try xcache.XCache.init(a, gpu, w.model.layers.len, c.num_experts, c.hidden_size, c.moe_inter, 0, c.top_k, .{});
    for (w.model.layers, 0..) |*l, li| if (bpx.cacheable(l.moe.bp.?)) try dev.xc.?.makeResident(li, l.moe.bp.?, .experts);
    if (w.model.layers[0].moe.bp.?.rot != null) {
        dev.xc.?.rot = try @import("xrot.zig").XRot.init(a, gpu, c.hidden_size, c.moe_inter) orelse return error.SkipZigTest;
    }
    gpu.fork_on = fork;
    gpu.graphs_on = graphs and hal.Backend.graphsAvailable();
    dev.want_streams = true; // the final streams come down each step

    var st = try model_zig.State.init(a, &w.model);
    defer st.deinit();
    st.gpu = gpu;
    try dev.push(&st);
    st.dev = dev;

    const toks = dt.tokens();
    var r: Run = undefined;
    for (0..ntok) |t| {
        const lg = (try w.model.step(&st, toks[t], true)).?;
        r.logits[t] = try a.dupe(f32, lg);
        r.streams[t] = try a.dupe(f32, st.streams);
        var best: u32 = 0;
        for (lg, 0..) |v, i| {
            if (v > lg[best]) best = @intCast(i);
        }
        r.ids[t] = best;
    }
    r.replays = gpu.replays;
    r.rerecords = gpu.rerecords;
    r.forked = gpu.side[0] != null;
    return r;
}

test "the MoE fork gives the same logits, streams and tokens (graphs and direct)" {
    if (hal.api != .cuda or hal.hip) return error.SkipZigTest; // the fork is CUDA's (devstep)
    const a = testing.allocator;
    for ([_]bool{ true, false }) |graphs| {
        const off = try run(a, false, graphs);
        defer freeRun(a, &off);
        const on = try run(a, true, graphs);
        defer freeRun(a, &on);
        try testing.expect(!off.forked);
        try testing.expect(on.forked); // the fork path ran (not switched off)
        for (0..ntok) |t| {
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(off.logits[t]), std.mem.sliceAsBytes(on.logits[t]));
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(off.streams[t]), std.mem.sliceAsBytes(on.streams[t]));
            try testing.expectEqual(off.ids[t], on.ids[t]);
        }
        if (graphs and hal.Backend.graphsAvailable()) try testing.expect(on.replays > 0);
    }
}

test "a failed second fork runs the serial order: same logits, streams and tokens" {
    if (hal.api != .cuda or hal.hip) return error.SkipZigTest; // the fork is CUDA's (devstep)
    const a = testing.allocator;
    for ([_]bool{ true, false }) |graphs| {
        const off = try run(a, false, graphs);
        defer freeRun(a, &off);
        @import("gpu.zig").test_fork_fail = 1;
        defer @import("gpu.zig").test_fork_fail = null;
        const on = try run(a, true, graphs);
        defer freeRun(a, &on);
        try testing.expect(on.forked); // side 0 was used
        for (0..ntok) |t| {
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(off.logits[t]), std.mem.sliceAsBytes(on.logits[t]));
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(off.streams[t]), std.mem.sliceAsBytes(on.streams[t]));
            try testing.expectEqual(off.ids[t], on.ids[t]);
        }
    }
}
