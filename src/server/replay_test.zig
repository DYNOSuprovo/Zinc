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

const Mode = struct { gpu: bool, spec: bool = false, err: anyerror, skip: u32 = 3, n: u32 = 1, keep: bool = false, plain: bool = false };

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
    decode.test_fault = .{ .skip = m.skip, .n = m.n, .err = m.err, .keep = m.keep, .plain = m.plain };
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

/// Four clients, spec rounds with seeded sampling and penalties, once undisturbed and once
/// with `fault`: the same tokens (the walk's sampler state is spent once, not twice).
fn same(on_gpu: bool, fault: @TypeOf(decode.test_fault), in_batch: bool) !void {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, on_gpu);
    defer rig.deinit();
    defer devstep.gpu_attn = false;
    devstep.gpu_attn = on_gpu;
    var mtp: @import("../engine/session.zig").TinyMtp = undefined;
    try mtp.init(gpa, &rig.model);
    defer mtp.deinit(gpa);
    if (on_gpu) mtp.head.useGpu(rig.gpu.?);
    var set = rig.settings();
    set.speculative = .{ .drafter = mtp.drafter.drafter(), .max_draft = 3 };
    var slots = try Slots.init(gpa, &rig.model, set, 4, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 5, .mtp = &mtp.head });
    defer s.destroy();
    if (s.bd) |*b| b.margin = 0;
    try s.start();
    defer s.stop();
    defer hal.resetForTest();
    defer decode.test_fault = .{};
    var rep: [24]u32 = undefined;
    for (&rep, 0..) |*t, i| t.* = @intCast(10 + i % 6);
    const pen: @import("../tok/sampler.zig").SampleParams = .{ .temperature = 0.8, .top_k = 20, .presence_penalty = 0.5, .frequency_penalty = 0.3, .repetition_penalty = 1.1 };
    var got: [2][5]Client = undefined;
    for (&got, 0..) |*round, i| {
        round.* = .{
            .{ .prompt = &rep, .max = 40 },
            .{ .prompt = st.long[0..14], .max = 36, .params = pen, .seed = 9 },
            .{ .prompt = &.{ 11, 22, 33, 11, 22, 33, 11, 22 }, .max = 30, .params = .{ .presence_penalty = 0.5, .frequency_penalty = 0.3, .repetition_penalty = 1.1 } },
            .{ .prompt = &.{200}, .max = 24, .params = .{ .temperature = 0.7 }, .seed = 3 },
            // alone, as the rounds with drafts run (batched rounds draft none here)
            .{ .prompt = &rep, .max = 30 },
        };
        decode.test_fault = if (i == 1 and (!fault.keep or in_batch)) fault else .{};
        try st.runAll(s, &rig.model, round[0..4]);
        decode.test_fault = if (i == 1 and fault.keep and !in_batch) fault else .{};
        try st.runAll(s, &rig.model, round[4..5]);
        decode.test_fault = .{};
    }
    defer for (&got) |*r| for (r) |*c| c.got.deinit(gpa);
    try testing.expect(s.drafted > 0);
    for (got[1]) |b| try testing.expectEqual(@as(?anyerror, null), b.err);
    try testing.expect(s.replays >= 1);
    for (got[0], got[1]) |a, b| {
        try testing.expectEqualSlices(u32, a.got.items, b.got.items);
    }
}

test "replay: a cut-back that fails after the walk (drafts, seeded sampling, penalties) changes no token" {
    try same(false, .{ .skip = 0, .n = 2, .err = error.GpuSyncFailed, .keep = true }, false);
}

test "replay: the GPU trunk, a failed keep after the walk changes no token" {
    try same(true, .{ .skip = 1, .n = 2, .err = error.GpuOom, .keep = true }, false);
    try same(true, .{ .skip = 1, .n = 1, .err = error.GpuTransferFailed, .keep = true }, false);
    try same(true, .{ .skip = 1, .n = 1, .err = error.GpuOom }, false);
    // a dead device in a batch: the members after the failed keep finish with it gone, drafts all accepted or not
    try same(true, .{ .skip = 0, .n = 1, .err = error.GpuTransferFailed, .keep = true }, true);
}

test "replay: out of memory again and again retires the device, every stream ends cleanly, the host serves" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, true);
    defer rig.deinit();
    defer devstep.gpu_attn = false;
    devstep.gpu_attn = true;
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 4, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 5 });
    defer s.destroy();
    if (s.bd) |*b| b.margin = 0;
    try s.start();
    defer s.stop();
    defer hal.resetForTest();
    defer decode.test_fault = .{};
    decode.test_fault = .{ .n = 1000, .err = error.GpuOom };
    var cs = [_]Client{
        .{ .prompt = st.long[0..14], .max = 36 },
        .{ .prompt = &.{ 11, 22, 33, 44, 55 }, .max = 30 },
        .{ .prompt = &.{200}, .max = 24 },
    };
    defer for (&cs) |*c| c.got.deinit(gpa);
    try st.runAll(s, &rig.model, &cs);
    decode.test_fault = .{};
    for (&cs) |*c| try testing.expectEqual(@as(?anyerror, error.GpuOom), c.err);
    try testing.expect(s.bd == null);
    for (slots.busy) |b| try testing.expect(!b);
    var one = [_]Client{.{ .prompt = st.long[0..12], .max = 20 }};
    defer one[0].got.deinit(gpa);
    try st.runAll(s, &rig.model, &one);
    try testing.expectEqual(@as(?anyerror, null), one[0].err);
    try testing.expectEqual(@as(usize, 20), one[0].got.items.len);
}

test "replay: a plain batch, one member's cut-back fails after the round: the others finish after the device died and still give the undisturbed text" {
    try run(.{ .gpu = true, .err = error.GpuTransferFailed, .skip = 4, .keep = true, .plain = true });
    try run(.{ .gpu = false, .err = error.GpuSyncFailed, .skip = 4, .keep = true, .plain = true });
}
