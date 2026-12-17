//! Sizes and numbers read from a model's files that must be refused, not trusted (triage 12-17).
const std = @import("std");
const t = std.testing;
const Config = @import("config.zig").Config;
const vision = @import("vision.zig");
const dflash = @import("dflash.zig");
const disk_cache = @import("disk_cache.zig");
const model_zig = @import("model.zig");
const testdata = @import("testdata.zig");

const tiny = @embedFile("../testdata/qwen4_tiny/config.json");

fn swap(a: std.mem.Allocator, from: []const u8, to: []const u8) ![]u8 {
    return std.mem.replaceOwned(u8, a, tiny, from, to);
}

test "config.json: past 1 MiB or an eos id outside the vocab is refused" {
    const a = t.allocator;
    const big = try a.alloc(u8, (1 << 20) + 1);
    defer a.free(big);
    @memset(big, ' ');
    try t.expectError(error.InvalidConfig, Config.parse(a, big));
    const eos = try swap(a, "\"eos_token_id\": 7", "\"eos_token_id\": 320");
    defer a.free(eos);
    try t.expectError(error.InvalidConfig, Config.parse(a, eos));
    const ok = try swap(a, "\"eos_token_id\": 7", "\"eos_token_id\": 319");
    defer a.free(ok);
    const c = try Config.parse(a, ok);
    a.free(c.layer_kinds);
    a.free(c.ple_layer_ids);
}

test "vision_config: sizes the CPU/GPU towers and the preprocessor cannot take are refused" {
    const a = t.allocator;
    const cases = [_]struct { json: []const u8, ok: bool }{
        .{ .json = "{}", .ok = true },
        .{ .json = "{\"patch_size\":32}", .ok = false },
        .{ .json = "{\"patch_size\":14}", .ok = false },
        .{ .json = "{\"spatial_merge_size\":1}", .ok = false },
        .{ .json = "{\"spatial_merge_size\":4}", .ok = false },
        .{ .json = "{\"hidden_size\":1120,\"num_heads\":16}", .ok = false }, // head dim 70: rope needs a multiple of 4
        .{ .json = "{\"intermediate_size\":9000}", .ok = false }, // wider than qmat's 8192 stack rows
        .{ .json = "{\"hidden_size\":4096,\"num_heads\":32}", .ok = false }, // x merge^2 = 16384
    };
    for (cases) |c| {
        const txt = try std.fmt.allocPrint(a, "{{\"vision_config\":{s}}}", .{c.json});
        defer a.free(txt);
        var p = try std.json.parseFromSlice(std.json.Value, a, txt, .{});
        defer p.deinit();
        try t.expectEqual(c.ok, vision.VConfig.parse(p.value) != null);
    }
}

test "dflash: a drafter rope_theta of zero or below is refused" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const good = try dflash.tinyConfig(a, 64, 320, &.{ 1, 2 });
    _ = try dflash.parseConfig(a, good);
    for ([_][]const u8{ "0", "-5" }) |th| {
        const bad = try std.mem.replaceOwned(u8, a, good, "\"rope_theta\":10000000", try std.fmt.allocPrint(a, "\"rope_theta\":{s}", .{th}));
        try t.expectError(error.UnsupportedDFlash, dflash.parseConfig(a, bad));
    }
}

test "saved states: a group size other than the config's is refused" {
    var ckpt = model_zig.Checkpoint.init(t.allocator);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(t.allocator, &ckpt, testdata.config);
    defer model.deinit();
    var st = try model_zig.State.init(t.allocator, &model);
    defer st.deinit();
    const g = model.cfg.idx_group;
    try disk_cache.checkGroups(&st, 3 * g + 1, 3, 1);
    // 2 groups of 2g: still divides heads x group, a different ratio's file
    try t.expectError(error.BadState, disk_cache.checkGroups(&st, 4 * g, 2, 0));
}
