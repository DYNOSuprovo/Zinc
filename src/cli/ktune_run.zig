//! `zn tune`: time every eligible kernel variant once on this GPU (real weights in
//! VRAM), cache the winners in ~/.zinc/cache/tune/, print what was picked.
//! ZINC_TUNE=0 keeps today's choices and does nothing, as does a run without a GPU.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const engine = @import("../engine/model.zig");

pub fn run(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    if (try @import("cli_io.zig").badIfAny(out, "tune", args, "usage: zn tune (no arguments)\n")) |c| return c;
    _ = io;
    if (libc.getenv("ZINC_TUNE")) |v| if (std.mem.eql(u8, std.mem.span(v), "0")) {
        try out.print("zn tune: ZINC_TUNE=0, today's choices kept\n", .{});
        try out.flush();
        return 0;
    };
    const gpu = engine.Gpu.init(gpa, 0) catch {
        try out.print("zn tune: no GPU ({s})\n", .{engine.diag.last});
        try out.flush();
        return 1;
    };
    defer gpu.deinit();
    gpu.act8 = true;
    const picked = gpu.ktTuneAll(&engine.descr.qwen4_35b_a3b) catch |e| {
        try out.print("zn tune: failed ({s})\n", .{@errorName(e)});
        try out.flush();
        return 1;
    };
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const p = gpu.ktunePath(&buf) catch "(no cache)";
    try out.print("zn tune: {d} picks -> {s}\n", .{ picked, p });
    try out.flush();
    _ = arena;
    return 0;
}

test "tune: an unknown flag names the flag, shows usage, exits nonzero" {
    const testing = std.testing;
    var out: std.Io.Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    const code = try run(testing.io, testing.allocator, testing.allocator, &.{"--bogus"}, &out.writer);
    try testing.expectEqual(@as(u8, @backingInt(@import("../config.zig").ExitCode.usage)), code);
    try testing.expect(std.mem.indexOf(u8, out.written(), "zn tune: unknown flag '--bogus'\n") != null);
    try testing.expect(std.mem.indexOf(u8, out.written(), "usage: zn tune") != null);
}
