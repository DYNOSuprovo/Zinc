//! The allocation workflow end to end on the widened tiny model, through the commands:
//! reference, error table, base file, sensitivities, plan, mixed GPTQ file, KL.
const std = @import("std");
const testing = std.testing;
const engine = @import("../engine/model.zig");
const tiny = engine.testdata;

fn cmd(comptime f: anytype, out: *std.Io.Writer.Allocating, args: []const []const u8) !void {
    var ar = std.heap.ArenaAllocator.init(testing.allocator);
    defer ar.deinit();
    out.writer.end = 0;
    const code = try f(testing.io, testing.allocator, ar.allocator(), args, &out.writer);
    if (code != 0) std.debug.print("{s}\n", .{out.written()});
    try testing.expectEqual(@as(u8, 0), code);
}

test "zn alloc workflow: errors, sensitivities, plan, mixed file" {
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var cfg = try std.mem.replaceOwned(u8, a, tiny.config, "\"hidden_size\": 48", "\"hidden_size\": 128");
    cfg = try std.mem.replaceOwned(u8, a, cfg, "\"moe_intermediate_size\": 20", "\"moe_intermediate_size\": 128");
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = try @import("../engine/determinism_test.zig").widen(a) });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data =
        \\{"model":{"type":"BPE","vocab":{"a":231,"b":101,"c":88,"d":175,"e":303,"f":257,"g":283,"h":173},"merges":[]}}
    });
    var prng = std.Random.DefaultPrng.init(5);
    var text: [600]u8 = undefined;
    for (&text) |*c| c.* = "abcdefgh"[prng.random().uintLessThan(usize, 8)];
    try tmp.dir.writeFile(io, .{ .sub_path = "calib.txt", .data = &text });
    for (&text) |*c| c.* = "abcdefgh"[prng.random().uintLessThan(usize, 8)];
    try tmp.dir.writeFile(io, .{ .sub_path = "kl.txt", .data = &text });
    const dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ testing.TmpDir.parent_dir_path, tmp.sub_path });
    const p = struct {
        fn f(al: std.mem.Allocator, d: []const u8, n: []const u8) []const u8 {
            return std.fs.path.join(al, &.{ d, n }) catch unreachable;
        }
    }.f;
    var out: std.Io.Writer.Allocating = .init(a);
    const kld = @import("kld.zig").run;
    const quant = @import("quant.zig").run;
    const alloc = @import("alloc.zig").run;
    const common = [_][]const u8{ "--threads", "1", "--gpu", "off" };
    try cmd(kld, &out, &(.{ "--model", dir, "--text", p(a, dir, "kl.txt"), "--save", p(a, dir, "ref"), "--tokens", "64" } ++ common));
    try cmd(quant, &out, &(.{ "--gptq", "--bitplane", "--model", dir, "--text", p(a, dir, "calib.txt"), "--errors", p(a, dir, "errs.json"), "--tokens", "512", "--min-tokens", "4" } ++ common));
    try cmd(quant, &out, &.{ "--bitplane", "--model", dir, "--out", p(a, dir, "base.q4zb"), "--threads", "1" });
    try cmd(kld, &out, &(.{ "--model", dir, "--experts", p(a, dir, "base.q4zb"), "--ref", p(a, dir, "ref"), "--xsens", p(a, dir, "sens.json"), "--xsens-layers", "1-2" } ++ common));
    try testing.expect(std.mem.indexOf(u8, out.written(), "layer 2 down q4 -> bp3") != null);
    // resumes: nothing left to run
    try cmd(kld, &out, &(.{ "--model", dir, "--experts", p(a, dir, "base.q4zb"), "--ref", p(a, dir, "ref"), "--xsens", p(a, dir, "sens.json"), "--xsens-layers", "1-2" } ++ common));
    try testing.expect(std.mem.indexOf(u8, out.written(), "4 runs done") != null and std.mem.indexOf(u8, out.written(), "layer 1") == null);
    // below the default bp3/q4 size (the 8 GB case, item 1): with cacheable-only
    // options the allocator demotes cold layers instead of promoting past bp3/q4
    var l: engine.bpx.Layout = .{ .layers = 5, .experts = 8, .hidden = 128, .inter = 128 };
    const budget = l.fileBytes() - 6 * engine.xalloc.unitBytes(l);
    const gib = try std.fmt.allocPrint(a, "{d:.12}", .{@as(f64, @floatFromInt(budget)) / (1 << 30)});
    try cmd(alloc, &out, &.{ "--errors", p(a, dir, "errs.json"), "--sens", p(a, dir, "sens.json"), "--budget-gib", gib, "--out", p(a, dir, "plan.json") });
    try testing.expect(std.mem.indexOf(u8, out.written(), "predicted KL") != null);
    const plan = try engine.xalloc.parsePlan(a, try tmp.dir.readFileAlloc(io, "plan.json", a, .limited(1 << 16)), 5, 8);
    l.plan = plan;
    try testing.expect(l.fileBytes() <= budget);
    try testing.expect(!plan.legacy(5));
    try cmd(alloc, &out, &.{ "--errors", p(a, dir, "errs.json"), "--budget-gib", gib }); // proxy-only
    try testing.expect(std.mem.indexOf(u8, out.written(), "proxy units") != null);
    try cmd(quant, &out, &(.{ "--gptq", "--bitplane", "--model", dir, "--text", p(a, dir, "calib.txt"), "--alloc", p(a, dir, "plan.json"), "--out", p(a, dir, "mixed.q4zb"), "--tokens", "512", "--min-tokens", "4" } ++ common));
    try cmd(kld, &out, &(.{ "--model", dir, "--experts", p(a, dir, "mixed.q4zb"), "--ref", p(a, dir, "ref") } ++ common));
    try testing.expect(std.mem.indexOf(u8, out.written(), "per-layer formats") != null);
}

test "zn alloc refuses a bad budget and an error table with no layout, saying why" {
    const io = testing.io;
    var ar = std.heap.ArenaAllocator.init(testing.allocator);
    defer ar.deinit();
    const a = ar.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const row = "{\"gate_up\":[1,1,1,1,1],\"down\":[1,1,1,1,1],\"gate_up_rtn\":[1,1,1,1,1],\"down_rtn\":[1,1,1,1,1]}";
    const table = "{{\"layers\":2,\"experts\":4,\"hidden\":{d},\"inter\":128,\"rotated\":false,\"samples\":1,\"rows\":[{s},{s}]}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "ok.json", .data = try std.fmt.allocPrint(a, table, .{ 128, row, row }) });
    try tmp.dir.writeFile(io, .{ .sub_path = "odd.json", .data = try std.fmt.allocPrint(a, table, .{ 100, row, row }) });
    const dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ testing.TmpDir.parent_dir_path, tmp.sub_path });
    const run = @import("alloc.zig").run;
    var out: std.Io.Writer.Allocating = .init(a);
    const ok = try std.fs.path.join(a, &.{ dir, "ok.json" });
    for ([_][]const u8{ "-1", "nan", "inf", "1e300", "0" }) |b| {
        out.writer.end = 0;
        try testing.expectEqual(@as(u8, 1), try run(io, testing.allocator, a, &.{ "--errors", ok, "--budget-gib", b }, &out.writer));
        try testing.expect(std.mem.indexOf(u8, out.written(), "--budget-gib must be a positive number") != null);
    }
    out.writer.end = 0;
    const odd = try std.fs.path.join(a, &.{ dir, "odd.json" });
    try testing.expectEqual(@as(u8, 4), try run(io, testing.allocator, a, &.{ "--errors", odd, "--budget-gib", "1" }, &out.writer));
    try testing.expect(std.mem.indexOf(u8, out.written(), "no valid layout") != null);
}
