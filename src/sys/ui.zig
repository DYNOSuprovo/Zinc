//! Terminal look shared by serve's startup, request lines and chat: color only on a TTY
//! (NO_COLOR and pipes get plain ASCII), the three glyphs with ASCII fallbacks.
const std = @import("std");
const libc = @import("pc.zig").c;

/// Set by --ascii-only / --ascii-output: plain glyphs even on a UTF-8 terminal.
pub var force_ascii = false;
/// --no-color
pub var no_color = false;
/// --verbose / ZINC_VERBOSE=1: every startup line as it always was.
pub var verbose_flag = false;

pub fn verbose() bool {
    if (verbose_flag) return true;
    const v = std.c.getenv("ZINC_VERBOSE") orelse return false;
    return v[0] != 0 and v[0] != '0';
}

pub const Kind = enum { ok, warn, fail };

pub const Style = struct {
    color: bool = false,
    uni: bool = false,

    pub fn detect(fd: libc.fd_t) Style {
        if (!libIsatty(fd)) return .{};
        const term = std.mem.span(libc.getenv("TERM") orelse "");
        const color = !no_color and libc.getenv("NO_COLOR") == null and term.len > 0 and !std.mem.eql(u8, term, "dumb");
        return .{ .color = color, .uni = color and !force_ascii and utf8Locale() };
    }

    fn libIsatty(fd: libc.fd_t) bool {
        return libc.isatty(fd) == 1;
    }

    fn glyph(s: Style, k: Kind) []const u8 {
        return switch (k) {
            .ok => if (s.uni) "\u{2713}" else "ok",
            .warn => "!",
            .fail => if (s.uni) "\u{00d7}" else "x",
        };
    }

    fn code(k: Kind) []const u8 {
        return switch (k) {
            .ok => "\x1b[32m",
            .warn => "\x1b[33m",
            .fail => "\x1b[31m",
        };
    }

    /// The glyph, padded to two columns, in its color.
    pub fn mark(s: Style, w: *std.Io.Writer, k: Kind) !void {
        if (s.color) try w.writeAll(code(k));
        const g = s.glyph(k);
        try w.writeAll(g);
        if (s.color) try w.writeAll("\x1b[0m");
        if (g.len == 1 or s.uni) try w.writeByte(' ');
    }

    pub fn on(s: Style, w: *std.Io.Writer, esc: []const u8) !void {
        if (s.color) try w.writeAll(esc);
    }

    pub fn off(s: Style, w: *std.Io.Writer) !void {
        if (s.color) try w.writeAll("\x1b[0m");
    }
};

pub const dim = "\x1b[2m";
pub const bold = "\x1b[1m";
pub const yellow = "\x1b[33m";

fn utf8Locale() bool {
    for ([_][*:0]const u8{ "LC_ALL", "LC_CTYPE", "LANG" }) |k| {
        const v = std.c.getenv(k) orelse continue;
        const s = std.mem.span(v);
        if (s.len == 0) continue;
        for ([_][]const u8{ "UTF-8", "utf-8", "UTF8", "utf8" }) |enc| if (std.mem.indexOf(u8, s, enc) != null) return true;
        return false;
    }
    return false;
}

/// 85 -> "85", 1536 -> "1.5K", 32768 -> "32K", 1048576 -> "1M".
pub fn count(buf: []u8, n: usize) []const u8 {
    const f: f64 = @floatFromInt(n);
    const r = if (n < 1024)
        std.fmt.bufPrint(buf, "{d}", .{n})
    else if (n < 10 * 1024)
        std.fmt.bufPrint(buf, "{d:.1}K", .{f / 1024})
    else if (n < 1 << 20)
        std.fmt.bufPrint(buf, "{d:.0}K", .{f / 1024})
    else
        std.fmt.bufPrint(buf, "{d:.0}M", .{f / (1 << 20)});
    const t = r catch return "?";
    return if (std.mem.endsWith(u8, t, ".0K")) blk: {
        buf[t.len - 3] = 'K';
        break :blk t[0 .. t.len - 2];
    } else t;
}

test "counts" {
    var b: [16]u8 = undefined;
    try std.testing.expectEqualStrings("85", count(&b, 85));
    try std.testing.expectEqualStrings("1.5K", count(&b, 1536));
    try std.testing.expectEqualStrings("32K", count(&b, 32768));
    try std.testing.expectEqualStrings("2K", count(&b, 2048));
    try std.testing.expectEqualStrings("1M", count(&b, 1 << 20));
}

test "plain style has ASCII glyphs and no escapes" {
    var buf: [64]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    const s: Style = .{};
    try s.mark(&w, .ok);
    try s.mark(&w, .warn);
    try s.mark(&w, .fail);
    try std.testing.expectEqualStrings("ok! x ", w.buffered());
}

/// One write to stderr. std.debug.print panics in a `zn` child whose ZINC_PARENT_PID was
/// unset (sys/child.zig leaves holes in the environment block it reads).
pub fn writeErr(text: []const u8) void {
    _ = libc.write(2, text.ptr, text.len);
}

/// Tests only: with ZINC_UI_DEMO=FILE, append "@@TAG@@ text @@END@@" to FILE (for captures).
pub fn demo(tag: []const u8, text: []const u8) void {
    const path = libc.getenv("ZINC_UI_DEMO") orelse return;
    const fd = libc.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true, .APPEND = true }, @as(libc.mode_t, 0o644));
    if (fd < 0) return;
    defer _ = libc.close(fd);
    for ([_][]const u8{ "@@", tag, "@@\n", text, "@@END@@\n" }) |part| _ = libc.write(fd, part.ptr, part.len);
}
