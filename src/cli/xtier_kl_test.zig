const std = @import("std");
const testing = std.testing;
const kl = @import("xtier_kl.zig");

test "cold-copy KL probe runs on the tiny model" {
    var buf: [1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try testing.expectEqual(@as(u8, 0), try kl.run(testing.allocator, &w));
    try testing.expect(std.mem.indexOf(u8, w.buffered(), "mean KL") != null);
}
