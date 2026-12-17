//! A failed device round (decode.test_fault: the round runs, then fails) leaves no mark on
//! the replies: each stream is rebuilt from its history and goes on, token for token what an
//! undisturbed run gives (greedy). Out of memory keeps the GPU; a dead device retires it.
const std = @import("std");
const testing = std.testing;
const hal = @import("../gpu/hal.zig");
const devstep = @import("../engine/devstep.zig");
const Slots = @import("slots.zig").Slots;
const Scheduler = @import("scheduler.zig").Scheduler;
const decode = @import("decode.zig");
const st = @import("scheduler_test.zig");
const Rig = st.Rig;
const Client = st.Client;

const Mode = struct { gpu: bool, spec: bool = false, err: anyerror, skip: u32 = 3, n: u32 = 1 };

fn run(m: Mode) !void {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, m.gpu);
    defer rig.deinit();
    defer devstep.gpu_attn = false;
    devstep.gpu_attn = m.gpu;
    var set = rig.settings();
    set.lookup_depth = if (m.spec) 3 else 0;
    var slots = try Slots.init(gpa, &rig.model, set, 4, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 5 });
    defer s.destroy();
    if (s.bd) |*b| b.margin = 0;
    try s.start();
    defer s.stop();
    defer hal.resetForTest();
    defer decode.test_fault = .{};
    var rep: [24]u32 = undefined;
    for (&rep, 0..) |*t, i| t.* = @intCast(10 + i % 6);
    var cs = [_]Client{
        .{ .prompt = &rep, .max = 40 },
        .{ .prompt = st.long[0..14], .max = 36 },
        .{ .prompt = &.{ 11, 22, 33, 11, 22, 33, 11, 22 }, .max = 30 },
        .{ .prompt = &.{200}, .max = 24 },
    };
    defer for (&cs) |*c| c.got.deinit(gpa);
    decode.test_fault = .{ .skip = m.skip, .n = m.n, .err = m.err };
    try st.runAll(s, &rig.model, &cs);
    decode.test_fault = .{};
    try testing.expect(s.replays >= 1);
    for (&cs) |*c| {
        try testing.expectEqual(@as(?anyerror, null), c.err);
        const up = m.gpu and m.err == error.GpuOom; // a retired device: the reference runs on the host
        const want = try st.aloneOn(gpa, &rig.model, if (up) rig.gpu else null, if (up) rig.dev else null, c);
        defer gpa.free(want);
        try testing.expectEqualSlices(u32, want, c.got.items);
    }
    if (m.gpu) try testing.expectEqual(m.err == error.GpuOom, s.bd != null); // OOM keeps the GPU
    for (slots.busy) |b| try testing.expect(!b);
    // and the next request is whole
    var one = [_]Client{.{ .prompt = st.long[0..12], .max = 20 }};
    defer one[0].got.deinit(gpa);
    try st.runAll(s, &rig.model, &one);
    try testing.expectEqual(@as(?anyerror, null), one[0].err);
}

test "replay: a failed round on the host path rebuilds each stream and the replies are unchanged" {
    try run(.{ .gpu = false, .err = error.GpuOom });
    try run(.{ .gpu = false, .err = error.GpuSyncFailed });
    try run(.{ .gpu = false, .err = error.GpuOom, .skip = 0, .n = 2 }); // twice: still within the bound
}

test "replay: with drafts in the rounds" {
    try run(.{ .gpu = false, .spec = true, .err = error.GpuOom, .skip = 2 });
}

test "replay: past its bound a request ends with the GPU error, the others and later ones go on" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 4, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 5 });
    defer s.destroy();
    try s.start();
    defer s.stop();
    defer decode.test_fault = .{};
    decode.test_fault = .{ .skip = 2, .n = 1000, .err = error.GpuOom };
    var one = [_]Client{.{ .prompt = st.long[0..10], .max = 30 }};
    defer one[0].got.deinit(gpa);
    try st.runAll(s, &rig.model, &one);
    decode.test_fault = .{};
    try testing.expectEqual(@as(?anyerror, error.GpuOom), one[0].err);
    try testing.expectEqual(@as(u64, 2), s.replays); // and no third
    for (slots.busy) |b| try testing.expect(!b);
    try st.expectAlone(s, &rig, .{ .prompt = st.long[0..12], .max = 20 });
}

test "replay: the GPU trunk, out of memory keeps the device (plain, batched, drafts)" {
    try run(.{ .gpu = true, .err = error.GpuOom });
    try run(.{ .gpu = true, .spec = true, .err = error.GpuOom, .skip = 2 });
    try run(.{ .gpu = true, .err = error.GpuOom, .skip = 0, .n = 2 });
}

test "replay: the GPU trunk, a dead device retires it and every stream goes on on the host" {
    try run(.{ .gpu = true, .err = error.GpuSyncFailed });
    try run(.{ .gpu = true, .spec = true, .err = error.GpuTransferFailed, .skip = 2 });
}
