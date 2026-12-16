//! Draws the edit buffer: prompt, continuation prompts after newlines, soft wrap at the
//! terminal width, then the cursor put back where it belongs.
const std = @import("std");
const text = @import("text.zig");

pub const View = struct {
    /// Rows from the first row of the drawing down to the cursor, from the last draw.
    cursor_row: usize = 0,
    width: usize = 80,
    prompt: []const u8 = "› ",
    cont: []const u8 = "· ",
    color: bool = true,
    /// Ctrl+R reverse-search indicator ("(reverse-i-search) `q': match")
    searching: bool = false,
    search_query: []const u8 = "",

    const Pos = struct { row: usize, col: usize };

    /// Where byte `upto` of `buf` lands, prompt included.
    fn locate(v: *const View, buf: []const u8, upto: usize) Pos {
        var p: Pos = .{ .row = 0, .col = text.width(v.prompt) };
        var i: usize = 0;
        while (i < upto) {
            if (buf[i] == '\n') {
                p = .{ .row = p.row + 1, .col = text.width(v.cont) };
                i += 1;
                continue;
            }
            const n = text.next(buf, i) - i;
            const w = cellWidth(buf[i..][0..n]);
            if (p.col + w > v.width) p = .{ .row = p.row + 1, .col = 0 };
            p.col += w;
            i += n;
        }
        if (p.col >= v.width) p = .{ .row = p.row + 1, .col = 0 };
        return p;
    }

    fn cellWidth(s: []const u8) usize {
        return if (s[0] == '\t') 1 else text.seqWidth(s);
    }

    pub fn draw(v: *View, w: *std.Io.Writer, buf: []const u8, cur: usize) !void {
        if (v.cursor_row > 0) try w.print("\x1b[{d}A", .{v.cursor_row});
        try w.writeAll("\r\x1b[J");
        if (v.searching) {
            if (v.color) try w.writeAll("\x1b[2m");
            try w.print("(reverse-i-search) `{s}': ", .{v.search_query});
            if (v.color) try w.writeAll("\x1b[0m");
        }
        try v.styled(w, v.prompt);
        var col = text.width(v.prompt);
        var i: usize = 0;
        while (i < buf.len) {
            if (buf[i] == '\n') {
                try w.writeAll("\r\n");
                try v.styled(w, v.cont);
                col = text.width(v.cont);
                i += 1;
                continue;
            }
            const n = text.next(buf, i) - i;
            const cw = cellWidth(buf[i..][0..n]);
            if (col + cw > v.width) {
                try w.writeAll("\r\n");
                col = 0;
            }
            try w.writeAll(if (buf[i] == '\t') " " else buf[i..][0..n]);
            col += cw;
            i += n;
        }
        const end = v.locate(buf, buf.len);
        if (col >= v.width) try w.writeAll("\r\n"); // leave no pending wrap
        const at = v.locate(buf, cur);
        if (end.row > at.row) try w.print("\x1b[{d}A", .{end.row - at.row});
        try w.writeAll("\r");
        if (at.col > 0) try w.print("\x1b[{d}C", .{at.col});
        v.cursor_row = at.row;
    }

    /// Cursor to after the drawing, on a fresh line; the next draw starts there.
    pub fn finish(v: *View, w: *std.Io.Writer, buf: []const u8) !void {
        const end = v.locate(buf, buf.len);
        if (end.row > v.cursor_row) try w.print("\x1b[{d}B", .{end.row - v.cursor_row});
        try w.writeAll("\r\n");
        v.cursor_row = 0;
    }

    fn styled(v: *const View, w: *std.Io.Writer, s: []const u8) !void {
        if (v.color) try w.writeAll("\x1b[1;36m");
        try w.writeAll(s);
        if (v.color) try w.writeAll("\x1b[0m");
    }
};

test "wrapped and multi-line buffers put the cursor back" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var v: View = .{ .width = 10, .prompt = "> ", .cont = ". ", .color = false };
    try v.draw(&out.writer, "abcdefghijkl\nxy", 3);
    try std.testing.expectEqualStrings("\r\x1b[J> abcdefgh\r\nijkl\r\n. xy\x1b[2A\r\x1b[5C", out.written());
    try std.testing.expectEqual(@as(usize, 0), v.cursor_row);
    out.clearRetainingCapacity();
    try v.draw(&out.writer, "abcdefghijkl\nxy", 15);
    try std.testing.expectEqual(@as(usize, 2), v.cursor_row);
    try std.testing.expect(std.mem.endsWith(u8, out.written(), "\r\x1b[4C"));
}
