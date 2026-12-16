//! Startup phases: ZINC_STARTUP_PROF=1 prints "startup: open 0.01s, model 0.20s, ...";
//! long phases draw a progress line on stderr when it is a terminal.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;

const max = 32;
var names: [max][]const u8 = undefined;
var secs: [max]f64 = undefined;
var n: usize = 0;
var t0: u64 = 0;
var last: u64 = 0;

pub fn now() u64 {
    return @import("../sys/os.zig").monoNs();
}

pub fn begin() void {
    t0 = now();
    last = t0;
    n = 0;
}

/// The phase that ended now (since the last mark), named `name` (a literal).
pub fn mark(name: []const u8) void {
    const t = now();
    if (t0 == 0) t0 = t;
    if (last == 0) last = t;
    defer last = t;
    for (names[0..n], secs[0..n]) |nm, *s| if (std.mem.eql(u8, nm, name)) {
        s.* += @as(f64, @floatFromInt(t - last)) / 1e9;
        return;
    };
    if (n == max) return;
    names[n] = name;
    secs[n] = @as(f64, @floatFromInt(t - last)) / 1e9;
    n += 1;
}

pub fn on() bool {
    return libc.getenv("ZINC_STARTUP_PROF") != null;
}

/// "startup: a 0.10s, b 2.00s, total 2.10s" (ZINC_STARTUP_PROF=1 only).
pub fn report(out: *std.Io.Writer) void {
    if (!on() or n == 0) return;
    format(out) catch {};
    out.flush() catch {};
}

fn format(out: *std.Io.Writer) !void {
    try out.writeAll("startup:");
    var total: f64 = 0;
    for (names[0..n], secs[0..n]) |nm, s| {
        try out.print(" {s} {d:.2}s,", .{ nm, s });
        total += s;
    }
    try out.print(" total {d:.2}s\n", .{total});
}

/// A "\r<what> 42% (1.2/2.9 GiB)" line on stderr, at most every 0.2 s, while a phase runs;
/// done == total clears it. Only on a terminal.
pub const Progress = struct {
    what: []const u8,
    total: u64,
    shown: u64 = 0,
    start: u64 = 0,

    pub fn update(p: *Progress, done: u64) void {
        if (libc.isatty(2) != 1 or p.total == 0) return;
        const t = now();
        if (p.start == 0) p.start = t;
        const end = done >= p.total;
        if (!end and (t - p.start < 500 * std.time.ns_per_ms or t - p.shown < 200 * std.time.ns_per_ms)) return;
        p.shown = t;
        var buf: [160]u8 = undefined;
        const gib = 1024.0 * 1024.0 * 1024.0;
        const line = if (end)
            std.fmt.bufPrint(&buf, "\r\x1b[K", .{}) catch return
        else
            std.fmt.bufPrint(&buf, "\r{s} {d}% ({d:.1}/{d:.1} GiB)\x1b[K", .{ p.what, done * 100 / p.total, @as(f64, @floatFromInt(done)) / gib, @as(f64, @floatFromInt(p.total)) / gib }) catch return;
        _ = libc.write(2, line.ptr, line.len);
    }
};

test "phases add up by name and print in order" {
    begin();
    mark("a");
    mark("b");
    mark("a");
    try std.testing.expectEqual(@as(usize, 2), n);
    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try format(&w);
    try std.testing.expect(std.mem.startsWith(u8, w.buffered(), "startup: a "));
    try std.testing.expect(std.mem.indexOf(u8, w.buffered(), ", b ") != null);
    n = 0;
}
