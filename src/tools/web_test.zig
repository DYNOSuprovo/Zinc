//! web.get against the loopback fake server: redirects, the size cap, the deadline, the guard.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const testing = std.testing;
const web = @import("web.zig");
const Server = @import("fake_server.zig").Server;

test "get follows redirects, caps the size, gives up on a server that never answers" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const big = try a.alloc(u8, 300_000);
    @memset(big, 'x');
    var s: Server = .{ .sock = -1, .port = 0, .replies = &.{
        .{ .path = "/page", .body = "<p>hello</p>" },
        .{ .path = "/r1", .status = "302 Found", .extra = "Location: /r2\r\n" },
        .{ .path = "/r2", .status = "301 Moved", .extra = "Location: page\r\n" },
        .{ .path = "/big", .ctype = "text/plain", .body = big },
        .{ .path = "/slow", .hang = true },
    } };
    try s.start();
    defer s.stop();
    var b: [128]u8 = undefined;
    const o: web.Options = .{ .allow_private = true, .timeout_ms = 3000, .max_bytes = 100_000 };
    const p = try web.get(a, testing.io, s.url(&b, "/r1"), o);
    try testing.expectEqual(@as(u16, 200), p.status);
    try testing.expectEqualStrings("<p>hello</p>", p.body);
    try testing.expect(std.mem.endsWith(u8, p.url, "/page"));
    const g = try web.get(a, testing.io, s.url(&b, "/big"), o);
    try testing.expect(g.cut and g.body.len == 100_000);
    var slow = o;
    slow.timeout_ms = 300;
    try testing.expectError(error.Timeout, web.get(a, testing.io, s.url(&b, "/slow"), slow));
    // a host that sends no first byte is cut at first_byte_ms, not the whole deadline
    var fb = o;
    fb.timeout_ms = 3000;
    fb.first_byte_ms = 250;
    const ft0 = nowMs();
    try testing.expectError(error.FirstByteTimeout, web.get(a, testing.io, s.url(&b, "/slow"), fb));
    try testing.expect(nowMs() - ft0 < 1500);
    // the deadline still applies once bytes flow
    var dl = o;
    dl.timeout_ms = 250;
    dl.first_byte_ms = 2500;
    try testing.expectError(error.Timeout, web.get(a, testing.io, s.url(&b, "/slow"), dl));
    // without the test override, loopback is refused
    try testing.expectError(error.PrivateAddress, web.get(a, testing.io, s.url(&b, "/page"), .{}));
    // a name that passed the check but connects to loopback (DNS rebinding) is refused too
    try testing.expectError(error.PrivateAddress, web.get(a, testing.io, s.url(&b, "/page"), .{ .name_check = false }));
    try testing.expectError(error.UnsupportedScheme, web.get(a, testing.io, "file:///etc/passwd", o));
}

fn nowMs() i64 {
    var ts: libc.timespec = undefined;
    _ = libc.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, @intCast(ts.sec)) * 1000 + @divTrunc(@as(i64, @intCast(ts.nsec)), 1_000_000);
}
