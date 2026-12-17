//! The line editor as a pure state machine: bytes in, buffer/cursor/history changes and
//! actions out. Drawing is view.zig's; the terminal is term.zig's.
const std = @import("std");
const keys = @import("keys.zig");
const text = @import("text.zig");
pub const History = @import("history.zig").History;

pub const Action = enum { none, submit, eof, cancel, complete, clear_screen, search, expand, escape };

pub const Editor = struct {
    gpa: std.mem.Allocator,
    buf: std.ArrayList(u8) = .empty,
    cur: usize = 0,
    hist: *History,
    /// Browsing history: the entry shown (null: the line being typed, kept in `stash`).
    hist_pos: ?usize = null,
    stash: std.ArrayList(u8) = .empty,
    pasting: bool = false,
    searching: bool = false,
    search_query: std.ArrayList(u8) = .empty,
    search_saved: std.ArrayList(u8) = .empty,
    search_idx: usize = 0, // history index to search below (older matches)
    parser: keys.Parser = .{},

    pub fn init(gpa: std.mem.Allocator, hist: *History) Editor {
        return .{ .gpa = gpa, .hist = hist };
    }

    pub fn deinit(e: *Editor) void {
        e.buf.deinit(e.gpa);
        e.stash.deinit(e.gpa);
        e.search_query.deinit(e.gpa);
        e.search_saved.deinit(e.gpa);
    }

    pub fn line(e: *const Editor) []const u8 {
        return e.buf.items;
    }

    /// Start a fresh line (after a submit or cancel).
    pub fn reset(e: *Editor) void {
        e.buf.clearRetainingCapacity();
        e.cur = 0;
        e.hist_pos = null;
        e.pasting = false;
        e.searching = false;
        e.search_query.clearRetainingCapacity();
    }

    pub fn feed(e: *Editor, b: u8) !Action {
        const k = e.parser.feed(b) orelse return .none;
        return e.apply(k);
    }

    pub fn feedAll(e: *Editor, s: []const u8) !Action {
        var last: Action = .none;
        for (s) |b| {
            last = try e.feed(b);
            if (last != .none) return last;
        }
        return last;
    }

    pub fn setLine(e: *Editor, s: []const u8) !void {
        e.buf.clearRetainingCapacity();
        try e.buf.appendSlice(e.gpa, s);
        e.cur = s.len;
    }

    pub fn insert(e: *Editor, s: []const u8) !void {
        try e.buf.insertSlice(e.gpa, e.cur, s);
        e.cur += s.len;
    }

    pub fn apply(e: *Editor, k: keys.Key) !Action {
        if (e.searching) return e.applySearch(k);
        if (e.pasting) switch (k) {
            .enter, .newline, .newline_ctrl => {
                try e.insert("\n");
                return .none;
            },
            .tab => {
                try e.insert("    ");
                return .none;
            },
            .char, .paste_end => {},
            else => return .none, // control keys pasted as text are not commands
        };
        switch (k) {
            .char => try e.insert(k.bytes()),
            .paste_begin => e.pasting = true,
            .paste_end => e.pasting = false,
            .newline, .newline_ctrl => try e.insert("\n"),
            .enter => {
                // a trailing backslash continues the message on a new line
                if (e.cur == e.buf.items.len and std.mem.endsWith(u8, e.buf.items, "\\")) {
                    e.buf.items[e.buf.items.len - 1] = '\n';
                    return .none;
                }
                return .submit;
            },
            .backspace => if (e.cur > 0) {
                const p = text.prev(e.buf.items, e.cur);
                e.remove(p, e.cur);
                e.cur = p;
            },
            .delete => if (e.cur < e.buf.items.len) e.remove(e.cur, text.next(e.buf.items, e.cur)),
            .eof => {
                if (e.buf.items.len == 0) return .eof;
                if (e.cur < e.buf.items.len) e.remove(e.cur, text.next(e.buf.items, e.cur));
            },
            .left => e.cur = text.prev(e.buf.items, e.cur),
            .right => e.cur = text.next(e.buf.items, e.cur),
            .home => e.cur = e.lineStart(e.cur),
            .end => e.cur = e.lineEnd(e.cur),
            .word_left => e.cur = e.wordLeft(),
            .word_right => e.cur = e.wordRight(),
            .kill_end => e.remove(e.cur, e.lineEnd(e.cur)),
            .kill_start => {
                const s = e.lineStart(e.cur);
                e.remove(s, e.cur);
                e.cur = s;
            },
            .kill_word => {
                const s = e.wordLeft();
                e.remove(s, e.cur);
                e.cur = s;
            },
            .up => if (!e.vertical(-1)) try e.historyMove(-1),
            .down => if (!e.vertical(1)) try e.historyMove(1),
            .tab => return .complete,
            .clear_screen => return .clear_screen,
            .history_search => {
                e.searching = true;
                e.search_query.clearRetainingCapacity();
                e.search_idx = e.hist.items.items.len;
                e.search_saved.clearRetainingCapacity();
                try e.search_saved.appendSlice(e.gpa, e.buf.items);
                return .search;
            },
            .expand_last => return .expand,
            .escape => return .escape,
            .interrupt => {
                e.reset();
                return .cancel;
            },
        }
        return .none;
    }

    /// Ctrl+R: type to filter history (newest first); Enter keeps the match, Esc/Ctrl+C restores.
    fn applySearch(e: *Editor, k: keys.Key) !Action {
        switch (k) {
            .escape, .interrupt => {
                e.searching = false;
                try e.setLine(e.search_saved.items);
                try e.search_saved.appendSlice(e.gpa, "");
                return .search;
            },
            .enter, .newline, .newline_ctrl => {
                e.searching = false;
                return .search;
            },
            .backspace => {
                if (e.search_query.items.len == 0) return .search; // nothing to delete: the match stays
                const p = text.prev(e.search_query.items, e.search_query.items.len);
                e.search_query.items.len = p;
                e.search_idx = e.hist.items.items.len;
            },
            .paste_end => {
                e.pasting = false;
                return .search;
            },
            .char => {
                try e.search_query.appendSlice(e.gpa, k.bytes());
                e.search_idx = e.hist.items.items.len;
            },
            .history_search, .up => return e.searchStep(true),
            .down => return e.searchStep(false),
            else => return .search,
        }
        if (k == .char or k == .backspace) return e.searchStep(false);
        return .search;
    }

    fn searchStep(e: *Editor, older: bool) !Action {
        const q = e.search_query.items;
        var i = @min(e.search_idx, e.hist.items.items.len);
        if (!older) i = e.hist.items.items.len;
        while (i > 0) {
            i -= 1;
            const item = e.hist.items.items[i];
            if (q.len == 0 or std.mem.indexOf(u8, item, q) != null) {
                e.search_idx = i;
                try e.setLine(item);
                e.hist_pos = null;
                return .search;
            }
        }
        return .search;
    }

    fn remove(e: *Editor, from: usize, to: usize) void {
        if (to <= from) return;
        const items = e.buf.items;
        std.mem.copyForwards(u8, items[from..], items[to..]);
        e.buf.shrinkRetainingCapacity(items.len - (to - from));
    }

    fn lineStart(e: *const Editor, i: usize) usize {
        return if (std.mem.lastIndexOfScalar(u8, e.buf.items[0..i], '\n')) |n| n + 1 else 0;
    }

    fn lineEnd(e: *const Editor, i: usize) usize {
        return if (std.mem.indexOfScalarPos(u8, e.buf.items, i, '\n')) |n| n else e.buf.items.len;
    }

    fn isWord(b: u8) bool {
        return std.ascii.isAlphanumeric(b) or b == '_' or b >= 0x80;
    }

    fn wordLeft(e: *const Editor) usize {
        var i = e.cur;
        const s = e.buf.items;
        while (i > 0 and !isWord(s[i - 1])) i -= 1;
        while (i > 0 and isWord(s[i - 1])) i -= 1;
        return i;
    }

    fn wordRight(e: *const Editor) usize {
        var i = e.cur;
        const s = e.buf.items;
        while (i < s.len and !isWord(s[i])) i += 1;
        while (i < s.len and isWord(s[i])) i += 1;
        return i;
    }

    /// Up/Down inside a multi-line buffer; false at its first/last line.
    fn vertical(e: *Editor, dir: i2) bool {
        const s = e.lineStart(e.cur);
        const col = text.width(e.buf.items[s..e.cur]);
        const target = if (dir < 0) blk: {
            if (s == 0) return false;
            break :blk e.lineStart(s - 1);
        } else blk: {
            const end = e.lineEnd(e.cur);
            if (end == e.buf.items.len) return false;
            break :blk end + 1;
        };
        const tend = e.lineEnd(target);
        var i = target;
        while (i < tend and text.width(e.buf.items[target..text.next(e.buf.items, i)]) <= col) i = text.next(e.buf.items, i);
        e.cur = i;
        return true;
    }

    fn historyMove(e: *Editor, dir: i2) !void {
        const n = e.hist.items.items.len;
        if (n == 0) return;
        if (dir < 0) {
            const pos = if (e.hist_pos) |p| (if (p == 0) return else p - 1) else blk: {
                e.stash.clearRetainingCapacity();
                try e.stash.appendSlice(e.gpa, e.buf.items);
                break :blk n - 1;
            };
            e.hist_pos = pos;
            try e.setLine(e.hist.items.items[pos]);
        } else {
            const p = e.hist_pos orelse return;
            if (p + 1 < n) {
                e.hist_pos = p + 1;
                try e.setLine(e.hist.items.items[p + 1]);
            } else {
                e.hist_pos = null;
                try e.setLine(e.stash.items);
            }
        }
    }
};

const T = struct {
    hist: History,
    ed: Editor,
    fn init(self: *T) void {
        self.hist = History.init(std.testing.allocator, 100);
        self.ed = Editor.init(std.testing.allocator, &self.hist);
    }
    fn deinit(self: *T) void {
        self.ed.deinit();
        self.hist.deinit();
    }
};

test "editing keys move the cursor and change the buffer" {
    var t: T = undefined;
    t.init();
    defer t.deinit();
    const e = &t.ed;
    try std.testing.expectEqual(Action.none, try e.feedAll("héllo wörld"));
    try std.testing.expectEqual(@as(usize, 13), e.cur);
    _ = try e.feedAll("\x1b[1;5D"); // Ctrl+Left
    try std.testing.expectEqual(@as(usize, 7), e.cur);
    _ = try e.feedAll("\x7f\x7f"); // two Backspaces: " " and "o"
    try std.testing.expectEqualStrings("héllwörld", e.line());
    _ = try e.feedAll("\x01\x1b[3~"); // Home, Delete
    try std.testing.expectEqualStrings("éllwörld", e.line());
    _ = try e.feedAll("\x1b[F\x17"); // End, Ctrl+W
    try std.testing.expectEqualStrings("", e.line());
    _ = try e.feedAll("ab\x1b[D\x1b[DX\x0b"); // Left Left X Ctrl+K
    try std.testing.expectEqualStrings("X", e.line());
    try std.testing.expectEqual(Action.cancel, try e.feedAll("\x03"));
    try std.testing.expectEqualStrings("", e.line());
    try std.testing.expectEqual(Action.eof, try e.feedAll("\x04"));
}

test "multi-line input: Alt+Enter, trailing backslash, bracketed paste" {
    var t: T = undefined;
    t.init();
    defer t.deinit();
    const e = &t.ed;
    try std.testing.expectEqual(Action.none, try e.feedAll("one\x1b\rtwo\\\r"));
    try std.testing.expectEqualStrings("one\ntwo\n", e.line());
    try std.testing.expectEqual(Action.none, try e.feedAll("\x1b[200~a\rb\r\x1b[201~"));
    try std.testing.expectEqualStrings("one\ntwo\na\nb\n", e.line());
    try std.testing.expectEqual(Action.submit, try e.feedAll("c\r"));
    try std.testing.expectEqualStrings("one\ntwo\na\nb\nc", e.line());
    // Up inside the buffer moves a line, Home/End stay on it
    _ = try e.feedAll("\x1b[A\x05");
    try std.testing.expectEqual(@as(usize, 11), e.cur);
}

test "history: Up/Down walk it and restore the typed line" {
    var t: T = undefined;
    t.init();
    defer t.deinit();
    try t.hist.add("first");
    try t.hist.add("second");
    const e = &t.ed;
    _ = try e.feedAll("draft");
    _ = try e.feedAll("\x1b[A");
    try std.testing.expectEqualStrings("second", e.line());
    _ = try e.feedAll("\x1b[A\x1b[A");
    try std.testing.expectEqualStrings("first", e.line());
    _ = try e.feedAll("\x1b[B\x1b[B");
    try std.testing.expectEqualStrings("draft", e.line());
    try std.testing.expectEqual(Action.complete, try e.feedAll("\t"));
}

test "Ctrl+J inserts a newline, Esc is its own action, Ctrl+R filters history" {
    var t: T = undefined;
    t.init();
    defer t.deinit();
    const e = &t.ed;
    _ = try e.feedAll("one");
    _ = try e.feedAll("\n"); // Ctrl+J byte
    try std.testing.expectEqualStrings("one\n", e.line());
    _ = e.parser.timeout();
    // that key is .escape (handled by loop on timeout); text continues
    _ = try e.feedAll("two");
    try std.testing.expectEqualStrings("one\ntwo", e.line());
    try t.hist.add("alpha first");
    try t.hist.add("beta second");
    try std.testing.expectEqual(Action.search, try e.feedAll("\x12"));
    // feedAll stops at the first .search, so feed the query bytes one by one
    for ("alp") |b| _ = try e.feed(b);
    try std.testing.expectEqualStrings("alpha first", e.line());
    // Enter keeps the match and leaves search mode
    _ = try e.feed('\r');
    try std.testing.expectEqualStrings("alpha first", e.line());
    _ = try e.feedAll("\x12");
    _ = try e.feed('b');
    try std.testing.expectEqualStrings("beta second", e.line());
    _ = try e.feed(0x1b);
    const esc = e.parser.timeout().?;
    try std.testing.expectEqual(Action.search, try e.apply(esc));
    try std.testing.expectEqualStrings("alpha first", e.line());
}

test "control bytes inside a bracketed paste are text, not commands" {
    var t: T = undefined;
    t.init();
    defer t.deinit();
    const e = &t.ed;
    _ = try e.feedAll("\x1b[200~ab\x03cd\x12ef\x04\x17gh\x1b[201~");
    try std.testing.expectEqualStrings("abcdefgh", e.line());
    try std.testing.expect(!e.pasting and !e.searching);
}

test "Backspace on an empty search query keeps the match" {
    var t: T = undefined;
    t.init();
    defer t.deinit();
    const e = &t.ed;
    try t.hist.add("a");
    try t.hist.add("b");
    _ = try e.feedAll("\x12"); // Ctrl+R, then Up twice: the newest, then "a"
    _ = try e.feedAll("\x1b[A");
    try std.testing.expectEqualStrings("b", e.line());
    _ = try e.feedAll("\x1b[A");
    try std.testing.expectEqualStrings("a", e.line());
    _ = try e.feedAll("\x7f");
    try std.testing.expectEqualStrings("a", e.line());
}
