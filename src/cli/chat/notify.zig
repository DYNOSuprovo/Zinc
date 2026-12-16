//! A desktop notification when a reply took long (the terminal is likely in the
//! background): notify-send on a desktop session, else the terminal's own escape
//! (OSC 777 for foot and rxvt, OSC 9 elsewhere; wrapped for tmux).
const std = @import("std");
const libc = @import("../../sys/pc.zig").c;

/// Replies quicker than this notify nobody.
pub const min_ns = 10 * std.time.ns_per_s;

pub const Env = struct {
    notify_send: ?[]const u8 = null, // its path, if on PATH
    desktop: bool = false, // DISPLAY or WAYLAND_DISPLAY set
    term: []const u8 = "",
    tmux: bool = false,
};

pub const Plan = union(enum) {
    argv: [5][]const u8,
    osc: []u8,
};

/// What to run or print for `title` and `body` (owned by `a` with the escape).
pub fn plan(a: std.mem.Allocator, env: Env, title: []const u8, body: []const u8) !Plan {
    if (env.notify_send) |p| if (env.desktop) return .{ .argv = .{ p, "--app-name=zn", "--", title, body } };
    const t = try clean(a, title);
    defer a.free(t);
    const b = try clean(a, body);
    defer a.free(b);
    const seven = std.mem.indexOf(u8, env.term, "foot") != null or std.mem.indexOf(u8, env.term, "rxvt") != null;
    const seq = if (seven)
        try std.fmt.allocPrint(a, "\x1b]777;notify;{s};{s}\x1b\\", .{ t, b })
    else
        try std.fmt.allocPrint(a, "\x1b]9;{s}: {s}\x1b\\", .{ t, b });
    if (!env.tmux) return .{ .osc = seq };
    defer a.free(seq);
    // tmux passes a DCS through with its escapes doubled
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "\x1bPtmux;");
    for (seq) |c| {
        if (c == 0x1b) try out.append(a, 0x1b);
        try out.append(a, c);
    }
    try out.appendSlice(a, "\x1b\\");
    return .{ .osc = try out.toOwnedSlice(a) };
}

/// Text safe inside an escape: no control bytes, no field separator.
fn clean(a: std.mem.Allocator, s: []const u8) ![]u8 {
    const out = try a.dupe(u8, s);
    for (out) |*c| {
        if (c.* < 0x20 or c.* == 0x7f) c.* = ' ' else if (c.* == ';') c.* = ',';
    }
    return out;
}

fn getenv(name: [*:0]const u8) ?[]const u8 {
    return if (libc.getenv(name)) |v| std.mem.span(v) else null;
}

/// The environment as it is (notify-send looked up on PATH).
pub fn current(io: std.Io, a: std.mem.Allocator) Env {
    var env: Env = .{
        .desktop = getenv("DISPLAY") != null or getenv("WAYLAND_DISPLAY") != null,
        .term = getenv("TERM") orelse "",
        .tmux = getenv("TMUX") != null,
    };
    var it = std.mem.tokenizeScalar(u8, getenv("PATH") orelse "", ':');
    while (it.next()) |dir| {
        const p = std.fmt.allocPrint(a, "{s}/notify-send", .{dir}) catch break;
        if (std.Io.Dir.cwd().access(io, p, .{ .execute = true })) |_| {
            env.notify_send = p;
            break;
        } else |_| a.free(p);
    }
    return env;
}

/// Best effort: errors are dropped.
pub fn send(io: std.Io, a: std.mem.Allocator, title: []const u8, body: []const u8) void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const x = arena.allocator();
    switch (plan(x, current(io, x), title, body) catch return) {
        .argv => |argv| {
            var child = std.process.spawn(io, .{ .argv = &argv, .stdin = .ignore, .stdout = .ignore, .stderr = .ignore }) catch return;
            _ = child.wait(io) catch {};
        },
        .osc => |seq| {
            const tty = std.Io.Dir.cwd().openFile(io, "/dev/tty", .{ .mode = .write_only }) catch return;
            defer tty.close(io);
            tty.writeStreamingAll(io, seq) catch {};
        },
    }
}

test "notify: notify-send on a desktop, else the terminal's escape, cleaned" {
    const a = std.testing.allocator;
    const ns: Env = .{ .notify_send = "/usr/bin/notify-send", .desktop = true };
    const p = try plan(a, ns, "zn chat", "-rf; done");
    try std.testing.expectEqualStrings("--", p.argv[2]);
    try std.testing.expectEqualStrings("-rf; done", p.argv[4]); // after --: never an option
    // no desktop (ssh): the escape, with separators and controls gone
    const o = try plan(a, .{ .notify_send = "/usr/bin/notify-send", .term = "xterm-256color" }, "zn", "a;b\x07c\x1b");
    defer a.free(o.osc);
    try std.testing.expectEqualStrings("\x1b]9;zn: a,b c \x1b\\", o.osc);
    const f = try plan(a, .{ .term = "foot" }, "zn", "ok");
    defer a.free(f.osc);
    try std.testing.expectEqualStrings("\x1b]777;notify;zn;ok\x1b\\", f.osc);
    const t = try plan(a, .{ .term = "screen", .tmux = true }, "zn", "ok");
    defer a.free(t.osc);
    try std.testing.expectEqualStrings("\x1bPtmux;\x1b\x1b]9;zn: ok\x1b\x1b\\\x1b\\", t.osc);
}
