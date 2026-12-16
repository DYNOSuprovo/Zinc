const std = @import("std");
const testing = std.testing;
const b = @import("xtier_bench.zig");

test "bench xtier rejects no source" {
    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try testing.expectEqual(@as(u8, 2), try b.run(testing.io, testing.allocator, &.{}, &w));
}
