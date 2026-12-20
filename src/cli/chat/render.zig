//! Streaming Markdown-ish rendering: headings, **bold**, `code`, fenced blocks, lists and
//! quotes, word-wrapped at the terminal width. Works a codepoint at a time, so how the
//! text is split into tokens never changes the output. Without color it drops control bytes and passes the rest through.
const std = @import("std");
const wrap = @import("wrap.zig");
const text = @import("text.zig");

const reset = "\x1b[0m";
const dim = "\x1b[2m";

pub const Renderer = struct {
    out: *std.Io.Writer,
    color: bool = true,
    width: usize = 80,
    /// false: plain wrapped text in `base` style (thinking), no Markdown
    markdown: bool = true,
    base: []const u8 = "",

    u: [4]u8 = undefined,
    un: usize = 0,
    c2: bool = false, // without color: a chunk ended in 0xC2
    head: [64]u8 = undefined,
    hn: usize = 0,
    line_start: bool = true,
    fenced: bool = false,
    lang: [32]u8 = undefined,
    langn: usize = 0,
    kind: enum { para, code, table } = .para,
    codebuf: [1024]u8 = undefined,
    cbn: usize = 0,
    line_style: []const u8 = "",
    bold: bool = false,
    code: bool = false,
    star: bool = false,
    word: [256]u8 = undefined,
    wn: usize = 0,
    ww: usize = 0,
    spaces: usize = 0,
    col: usize = 0,
    wrap: [48]u8 = undefined, // what a wrapped line starts with
    wrapn: usize = 0,
    wrapw: usize = 0,

    pub fn feed(r: *Renderer, bytes: []const u8) !void {
        if (!r.color) {
            if (bytes.len == 0) return;
            r.line_start = bytes[bytes.len - 1] == '\n';
            var from: usize = 0;
            var i: usize = 0;
            if (r.c2) { // a C1 lead byte held from the last chunk
                r.c2 = false;
                if (text.c1(bytes[0])) {
                    from = 1;
                    i = 1;
                } else try r.out.writeAll("\xc2");
            }
            while (i < bytes.len) : (i += 1) {
                if (bytes[i] == 0xc2 and i + 1 == bytes.len) {
                    try r.out.writeAll(bytes[from..i]);
                    r.c2 = true;
                    return;
                }
                const n: usize = if (control(bytes[i])) 1 else if (bytes[i] == 0xc2 and text.c1(bytes[i + 1])) 2 else continue;
                try r.out.writeAll(bytes[from..i]);
                i += n - 1;
                from = i + 1;
            }
            return r.out.writeAll(bytes[from..]);
        }
        for (bytes) |b| {
            if (control(b)) continue;
            if (r.un == 0 and b < 0x80) {
                try r.cp(&.{b});
                continue;
            }
            if (r.un > 0 and b & 0xc0 != 0x80) r.un = 0; // broken sequence: drop it
            r.u[r.un] = b;
            r.un += 1;
            if (r.un >= text.seqLen(r.u[0])) {
                const n = r.un;
                r.un = 0;
                if (n == 2 and r.u[0] == 0xc2 and text.c1(r.u[1])) continue;
                try r.cp(r.u[0..n]);
            }
        }
    }

    /// ESC, CR and the other controls but newline and tab: model text (steered by a web
    /// page) must not drive the terminal (OSC 52 clipboard, title, overwrites).
    fn control(b: u8) bool {
        return (b < 0x20 and b != '\n' and b != '\t') or b == 0x7f;
    }

    /// End of the stream: flush what is held, reset styles, end the line.
    pub fn finish(r: *Renderer) !void {
        if (!r.color) {
            r.c2 = false; // a lone lead byte: dropped
            if (!r.line_start) try r.out.writeAll("\n");
            r.line_start = true;
            return;
        }
        if (r.line_start and r.hn > 0) try r.decide(true);
        try r.endLine(false);
    }

    fn cp(r: *Renderer, s: []const u8) !void {
        // control bytes (an ESC from the model, \r) never reach the terminal: no stray
        // styles or cursor moves, and the columns stay counted
        if (s.len == 1 and ((s[0] < 0x20 and s[0] != '\n' and s[0] != '\t') or s[0] == 0x7f)) return;
        if (s.len == 2 and s[0] == 0xc2 and s[1] < 0xa0) return; // C1 controls
        if (r.line_start) {
            if (s[0] == '\n') {
                if (r.hn > 0) try r.decide(true);
                return r.endLine(true);
            }
            if (r.hn + s.len > r.head.len) { // undecided this long: plain text
                try r.decide(true);
                if (r.line_start) try r.start(r.head[0..r.hn], 0, "", "", 0);
                return r.cp(s);
            }
            @memcpy(r.head[r.hn..][0..s.len], s);
            r.hn += s.len;
            return r.decide(false);
        }
        if (s[0] == '\n') {
            if (r.kind == .code) try r.flushCode();
            if (r.kind == .table) try r.flushTable();
            return r.endLine(true);
        }
        if (r.kind == .code) {
            try r.codeFeed(s);
            return;
        }
        if (r.kind == .table) {
            try r.tableFeed(s);
            return;
        }
        try r.inline_(s);
    }

    /// Classify the line from its first bytes once they say enough (or the line ended).
    fn decide(r: *Renderer, complete: bool) !void {
        const h = r.head[0..r.hn];
        const sp = std.mem.indexOfNone(u8, h, " ") orelse h.len;
        const rest = h[sp..];
        if (!r.markdown) return r.start(h, 0, "", "", 0);
        if (rest.len == 0) return if (complete) r.start(h, 0, "", "", 0) else {};
        if (r.fenced) {
            if (std.mem.startsWith(u8, rest, "```")) {
                if (!complete) return;
                if (std.mem.trim(u8, rest[3..], " \t").len == 0) {
                    r.fenced = false;
                    try r.out.print("{s}╰─{s}", .{ dim, reset });
                    r.hn = 0;
                    r.line_start = false;
                    r.kind = .code;
                    return;
                }
            } else if (!complete and std.mem.startsWith(u8, "```", rest)) return;
            try r.out.print("{s}│{s} ", .{ dim, reset });
            r.kind = .code;
            r.line_start = false;
            r.hn = 0;
            try r.codeFeed(h);
            return;
        }
        if (std.mem.startsWith(u8, rest, "```")) {
            if (!complete) return;
            const lang = std.mem.trim(u8, rest[3..], " \t");
            const ln = @min(lang.len, r.lang.len);
            @memcpy(r.lang[0..ln], lang[0..ln]);
            r.langn = ln;
            try r.out.print("{s}╭─ {s}{s}", .{ dim, if (lang.len > 0) lang else "code", reset });
            r.fenced = true;
            r.kind = .code;
            r.line_start = false;
            r.hn = 0;
            return;
        }
        if (!complete and std.mem.startsWith(u8, "```", rest)) return;
        switch (rest[0]) {
            '#' => {
                const n = std.mem.indexOfNone(u8, rest, "#") orelse rest.len;
                if (n == rest.len and n <= 6 and !complete) return;
                if (n <= 6 and n < rest.len and rest[n] == ' ')
                    return r.start(h, sp + n + 1, "", if (n == 1) "\x1b[1;4;35m" else "\x1b[1;35m", 0);
            },
            '-', '*', '+' => {
                if (rest.len == 1 and !complete) return;
                if (rest.len > 1 and rest[1] == ' ') {
                    var pre: [40]u8 = undefined;
                    const p = try std.fmt.bufPrint(&pre, "{s}\x1b[36m•{s} ", .{ h[0..@min(sp, 16)], reset });
                    return r.start(h, sp + 2, p, "", @min(sp, 16) + 2);
                }
            },
            '0'...'9' => {
                const n = std.mem.indexOfNone(u8, rest, "0123456789") orelse rest.len;
                if (n == rest.len and n < 4 and !complete) return;
                if (n < 4 and n + 1 == rest.len and (rest[n] == '.' or rest[n] == ')') and !complete) return;
                if (n < 4 and n + 1 < rest.len and (rest[n] == '.' or rest[n] == ')') and rest[n + 1] == ' ') {
                    var pre: [48]u8 = undefined;
                    const p = try std.fmt.bufPrint(&pre, "{s}\x1b[36m{s}{s} ", .{ h[0..@min(sp, 16)], rest[0 .. n + 1], reset });
                    return r.start(h, sp + n + 2, p, "", @min(sp, 16) + n + 2);
                }
            },
            '>' => {
                if (rest.len == 1 and !complete) return;
                const skip: usize = if (rest.len > 1 and rest[1] == ' ') 2 else 1;
                return r.start(h, sp + skip, dim ++ "│" ++ reset ++ " ", "", 2);
            },
            '|' => {
                if (!r.fenced) {
                    r.line_start = false;
                    r.kind = .table;
                    r.hn = 0;
                    r.col = 0;
                    try r.tableFeed(h);
                    return;
                }
            },
            else => {},
        }
        return r.start(h, 0, "", "", 0);
    }

    /// Write the line's prefix, then the head bytes after the marker as ordinary text.
    fn start(r: *Renderer, h: []const u8, skip: usize, prefix: []const u8, style: []const u8, indent: usize) !void {
        r.line_start = false;
        r.kind = .para;
        r.line_style = style;
        try r.out.writeAll(prefix);
        r.col = indent;
        // a wrapped line starts with the indent (and a quote's bar)
        r.wrapn = 0;
        if (std.mem.indexOf(u8, prefix, "│") != null) {
            @memcpy(r.wrap[0..prefix.len], prefix);
            r.wrapn = prefix.len;
        } else {
            @memset(r.wrap[0..@min(indent, r.wrap.len)], ' ');
            r.wrapn = @min(indent, r.wrap.len);
        }
        r.wrapw = indent;
        try r.applyStyle();
        var copy: [64]u8 = undefined;
        const tail = copy[0 .. h.len - skip];
        @memcpy(tail, h[skip..]);
        r.hn = 0;
        var i: usize = 0;
        while (i < tail.len) {
            const n = text.next(tail, i) - i;
            try r.inline_(tail[i..][0..n]);
            i += n;
        }
    }

    /// Buffer a table row; flushed whole on newline (cells joined, cut to width).
    fn tableFeed(r: *Renderer, s: []const u8) !void {
        if (r.cbn + s.len > r.codebuf.len) {
            // over-long row: flush what is buffered, then the rest plain
            try r.flushTable();
            return r.out.writeAll(s);
        }
        @memcpy(r.codebuf[r.cbn..][0..s.len], s);
        r.cbn += s.len;
    }

    fn flushTable(r: *Renderer) !void {
        if (r.cbn == 0) return;
        const line = std.mem.trim(u8, r.codebuf[0..r.cbn], " \t");
        r.cbn = 0;
        var cells: [16][]const u8 = undefined;
        var n: usize = 0;
        var it = std.mem.splitScalar(u8, line, '|');
        while (it.next()) |c| {
            if (n < cells.len) {
                cells[n] = std.mem.trim(u8, c, " \t");
                n += 1;
            }
        }
        while (n > 0 and cells[n - 1].len == 0) n -= 1;
        var lo: usize = 0;
        while (lo < n and cells[lo].len == 0) lo += 1;
        // separator row (--- | :---:): dim dashes per cell
        var sep = n > lo;
        for (cells[lo..n]) |c| {
            if (c.len == 0 or std.mem.indexOfNone(u8, c, "-:") != null) sep = false;
        }
        var col: usize = 0;
        for (cells[lo..n], 0..) |c, idx| {
            if (idx > 0) {
                if (col + 3 > r.width) return;
                try r.out.print("{s}│{s} ", .{ dim, reset });
                col += 3;
            }
            if (sep) {
                const wdt = @max(text.width(c), 3);
                if (col + wdt > r.width) return;
                try r.out.print("{s}", .{dim});
                for (0..wdt) |_| try r.out.writeAll("─");
                try r.out.print("{s}", .{reset});
                col += wdt;
            } else {
                var cut: [512]u8 = undefined;
                const room = r.width -| col;
                const cell = wrap.truncate(&cut, c, room);
                try r.out.writeAll(cell);
                col += text.width(cell);
                if (text.width(cell) < text.width(c)) return;
            }
        }
        r.col = col;
    }

    fn codeFeed(r: *Renderer, s: []const u8) !void {
        if (r.cbn + s.len > r.codebuf.len) try r.flushCode();
        const n = @min(s.len, r.codebuf.len - r.cbn);
        @memcpy(r.codebuf[r.cbn..][0..n], s[0..n]);
        r.cbn += n;
        if (n < s.len) try r.out.writeAll(s[n..]);
    }

    /// One code line, lightly highlighted by language family (keywords cyan, strings
    /// amber, comments/numbers dim); unknown languages pass through plain.
    fn flushCode(r: *Renderer) !void {
        if (r.cbn == 0) return;
        const line = r.codebuf[0..r.cbn];
        r.cbn = 0;
        const l = r.lang[0..r.langn];
        const hi = l.len > 0 and !std.mem.eql(u8, l, "code");
        if (!hi) return r.out.writeAll(line);
        var i: usize = 0;
        var word_start = true;
        while (i < line.len) {
            const b = line[i];
            if (b == '/' and i + 1 < line.len and line[i + 1] == '/') { // comment to EOL
                try r.out.print("\x1b[2m{s}\x1b[0m", .{line[i..]});
                return;
            }
            if (b == '#') { // python/shell comment (also preproc)
                try r.out.print("\x1b[2m{s}\x1b[0m", .{line[i..]});
                return;
            }
            if (b == '"' or b == '\'') {
                var j = i + 1;
                while (j < line.len and line[j] != b) : (j += 1) {
                    if (line[j] == '\\' and j + 1 < line.len) j += 1;
                }
                const end = @min(j + 1, line.len);
                try r.out.print("\x1b[38;5;214m{s}\x1b[0m", .{line[i..end]});
                i = end;
                word_start = true;
                continue;
            }
            if (std.ascii.isDigit(b) and word_start) {
                var j = i;
                while (j < line.len and (std.ascii.isDigit(line[j]) or line[j] == '.' or line[j] == '_')) j += 1;
                try r.out.print("\x1b[38;5;81m{s}\x1b[0m", .{line[i..j]});
                i = j;
                word_start = false;
                continue;
            }
            if (std.ascii.isAlphabetic(b) or b == '_') {
                var j = i;
                while (j < line.len and (std.ascii.isAlphanumeric(line[j]) or line[j] == '_')) j += 1;
                const w = line[i..j];
                if (isKeyword(w)) try r.out.print("\x1b[36m{s}\x1b[0m", .{w}) else try r.out.writeAll(w);
                i = j;
                word_start = false;
                continue;
            }
            try r.out.writeByte(b);
            word_start = !(std.ascii.isAlphanumeric(b) or b == '_');
            i += 1;
        }
    }

    fn isKeyword(w: []const u8) bool {
        const kws = [_][]const u8{ "const", "fn", "pub", "var", "let", "mut", "if", "else", "for", "while", "return", "struct", "enum", "union", "import", "from", "class", "def", "print", "try", "catch", "defer", "switch", "case", "break", "continue", "new", "function", "void", "int", "char", "unsigned", "static", "sizeof", "typedef", "namespace", "template", "auto", "ref", "this", "self", "impl", "match", "async", "await", "yield", "in", "of", "is", "not", "and", "or", "comptime", "test", "usingnamespace", "extern", "inline", "noinline", "export", "errdefer", "unreachable", "asm", "volatile", "do", "goto" };
        for (kws) |k| if (std.mem.eql(u8, w, k)) return true;
        return false;
    }

    fn styleSeq(r: *const Renderer, buf: []u8) []const u8 {
        return std.fmt.bufPrint(buf, "{s}{s}{s}{s}", .{
            reset,                                                           r.base, r.line_style,
            if (r.code) "\x1b[38;5;214m" else if (r.bold) "\x1b[1m" else "",
        }) catch reset;
    }

    fn applyStyle(r: *Renderer) !void {
        var buf: [64]u8 = undefined;
        try r.out.writeAll(r.styleSeq(&buf));
    }

    fn inline_(r: *Renderer, s: []const u8) !void {
        if (r.star) {
            r.star = false;
            if (s[0] == '*') {
                r.bold = !r.bold;
                return r.styleToWord();
            }
            try r.wordAdd("*", 1);
        }
        if (r.markdown) {
            if (s[0] == '*' and !r.code) {
                r.star = true;
                return;
            }
            if (s[0] == '`') {
                r.code = !r.code;
                return r.styleToWord();
            }
        }
        if (s[0] == ' ' or s[0] == '\t') {
            try r.flushWord();
            r.spaces += 1;
            return;
        }
        try r.wordAdd(s, text.seqWidth(s));
    }

    fn styleToWord(r: *Renderer) !void {
        var buf: [64]u8 = undefined;
        const seq = r.styleSeq(&buf);
        if (r.wn + seq.len > r.word.len) try r.flushWord();
        @memcpy(r.word[r.wn..][0..seq.len], seq);
        r.wn += seq.len;
    }

    fn wordAdd(r: *Renderer, s: []const u8, w: usize) !void {
        if (r.wn + s.len > r.word.len) try r.flushWord();
        if (r.ww > 0 and r.ww + w > r.width -| r.wrapw) try r.flushWord(); // wider than a line: break it
        @memcpy(r.word[r.wn..][0..s.len], s);
        r.wn += s.len;
        r.ww += w;
    }

    fn flushWord(r: *Renderer) !void {
        if (r.wn == 0) return;
        if (r.ww > 0 and r.col > r.wrapw and r.col + r.spaces + r.ww > r.width) {
            try r.out.writeAll(reset ++ "\n");
            try r.out.writeAll(r.wrap[0..r.wrapn]);
            try r.applyStyle();
            r.col = r.wrapw;
        } else if (r.spaces > 0) {
            try r.out.splatByteAll(' ', r.spaces);
            r.col += r.spaces;
        }
        r.spaces = 0;
        try r.out.writeAll(r.word[0..r.wn]);
        r.col += r.ww;
        r.wn = 0;
        r.ww = 0;
    }

    fn endLine(r: *Renderer, newline: bool) !void {
        if (r.kind == .code) try r.flushCode();
        if (r.kind == .table) try r.flushTable();
        if (r.star) {
            r.star = false;
            try r.wordAdd("*", 1);
        }
        try r.flushWord();
        const styled = r.bold or r.code or r.line_style.len > 0 or r.base.len > 0 or r.kind == .code;
        if (styled or !newline) try r.out.writeAll(reset);
        if (newline or r.col > 0 or !r.line_start) try r.out.writeAll("\n");
        r.bold = false;
        r.code = false;
        r.spaces = 0;
        r.col = 0;
        r.line_start = true;
        r.line_style = "";
        r.kind = .para;
        r.hn = 0;
    }
};

fn renderChunks(a: std.mem.Allocator, src: []const u8, chunk: usize, color: bool) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    var r: Renderer = .{ .out = &out.writer, .color = color, .width = 24 };
    var i: usize = 0;
    while (i < src.len) : (i += chunk) try r.feed(src[i..@min(src.len, i + chunk)]);
    try r.finish();
    return out.toOwnedSlice();
}

fn visible(a: std.mem.Allocator, s: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < s.len) {
        if (s[i] == 0x1b) {
            i += 2; // ESC [
            while (i < s.len and !std.ascii.isAlphabetic(s[i])) i += 1;
            i += 1;
            continue;
        }
        try out.append(a, s[i]);
        i += 1;
    }
    return out.toOwnedSlice(a);
}

const sample =
    "# Título\nSome **bold** and `côde` text that is long enough to wrap twice here.\n" ++
    "- one 日本語\n12. two\n> quoted line\n```zig\nconst x = \"**no bold**\";\n```\n* * end*";

test "output does not depend on how the stream is split, UTF-8 included" {
    const a = std.testing.allocator;
    const whole = try renderChunks(a, sample, sample.len, true);
    defer a.free(whole);
    for ([_]usize{ 1, 2, 3, 5, 7 }) |n| {
        const got = try renderChunks(a, sample, n, true);
        defer a.free(got);
        try std.testing.expectEqualStrings(whole, got);
    }
    try std.testing.expect(std.unicode.utf8ValidateSlice(whole));
}

test "markdown styling, code fences and wrapping" {
    const a = std.testing.allocator;
    const out = try renderChunks(a, sample, 1, true);
    defer a.free(out);
    const vis = try visible(a, out);
    defer a.free(vis);
    try std.testing.expect(std.mem.indexOf(u8, vis, "**") != null); // inside the code block only
    try std.testing.expect(std.mem.indexOf(u8, vis, "**bold**") == null);
    try std.testing.expect(std.mem.indexOf(u8, out, "\x1b[1mbold") != null);
    try std.testing.expect(std.mem.indexOf(u8, vis, "╭─ zig") != null);
    try std.testing.expect(std.mem.indexOf(u8, vis, "│ const x = \"**no bold**\";") != null);
    try std.testing.expect(std.mem.indexOf(u8, vis, "```") == null);
    try std.testing.expect(std.mem.indexOf(u8, vis, "• one 日本語") != null);
    try std.testing.expect(std.mem.indexOf(u8, vis, "12. two") != null);
    try std.testing.expect(std.mem.indexOf(u8, vis, "│ quoted line") != null);
    try std.testing.expect(std.mem.indexOf(u8, vis, "# ") == null);
    var lines = std.mem.splitScalar(u8, vis, '\n');
    while (lines.next()) |l| if (std.mem.indexOf(u8, l, "const x") == null) try std.testing.expect(text.width(l) <= 24);
}

test "long words break at the width; list items wrap with a hanging indent" {
    const a = std.testing.allocator;
    const src = "see " ++ "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxx" ++ " ok\n- a list item that is long enough to wrap\n";
    for ([_]usize{ 1, 4, src.len }) |chunk| {
        const out = try renderChunks(a, src, chunk, true);
        defer a.free(out);
        const vis = try visible(a, out);
        defer a.free(vis);
        try std.testing.expectEqualStrings("see\n" ++ "xxxxxxxxxxxxxxxxxxxxxxxx" ++ "\n" ++ "xxxxxx" ++ " ok\n" ++
            "• a list item that is\n  long enough to wrap\n", vis);
    }
}

test "without color the text passes through untouched" {
    const a = std.testing.allocator;
    const out = try renderChunks(a, sample, 3, false);
    defer a.free(out);
    try std.testing.expectEqualStrings(sample ++ "\n", out);
}

test "terminal controls in model text are dropped, with color or without" {
    const a = std.testing.allocator;
    const src = "a\x1b]52;c;ZXZpbA==\x07b\rc\x7f\td\n";
    for ([_]bool{ true, false }) |color| {
        const out = try renderChunks(a, src, 2, color);
        defer a.free(out);
        try std.testing.expect(std.mem.indexOf(u8, out, "]52") != null); // the text stays
        try std.testing.expect(std.mem.indexOfAny(u8, out, "\x07\r\x7f") == null);
        if (!color) try std.testing.expect(std.mem.indexOfScalar(u8, out, 0x1b) == null);
    }
}

test "C1 controls in UTF-8 (OSC, CSI as U+009D, U+009B) are dropped, at any split" {
    const a = std.testing.allocator;
    const src = "x\xc2\x9d52;c;ZXZpbA==\xc2\x9c y\xc2\x9b2J \xc3\xa9\xc2\xa0z\n";
    for ([_]bool{ true, false }) |color| for ([_]usize{ 1, 2, 3, 64 }) |chunk| {
        const out = try renderChunks(a, src, chunk, color);
        defer a.free(out);
        for ([_][]const u8{ "\xc2\x9d", "\xc2\x9c", "\xc2\x9b" }) |c| try std.testing.expect(std.mem.indexOf(u8, out, c) == null);
        try std.testing.expect(std.mem.indexOf(u8, out, "52;c;") != null and std.mem.indexOf(u8, out, "2J") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "\xc3\xa9\xc2\xa0z") != null); // é and NBSP stay
    };
}

fn renderAt(a: std.mem.Allocator, src: []const u8, width: usize) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    var r: Renderer = .{ .out = &out.writer, .width = width, .markdown = false, .base = "\x1b[2;3m" };
    for (src) |b| try r.feed(&.{b});
    try r.finish();
    return out.toOwnedSlice();
}

test "thinking wraps at word boundaries; wide characters and escapes keep the columns" {
    const a = std.testing.allocator;
    const src = "思考は日本語で続きます、とても長い文です。 then English words 🙂🙂 mixed in, " ++
        "an escape \x1b[31mred\x1b[0m and a\rcarriage return, e\u{301}tude.";
    for ([_]usize{ 12, 17, 30 }) |w| {
        const out = try renderAt(a, src, w);
        defer a.free(out);
        // only the renderer's own styles: the model's ESC was dropped
        try std.testing.expect(std.mem.indexOf(u8, out, "\x1b[31m") == null);
        try std.testing.expect(std.mem.indexOfScalar(u8, out, '\r') == null);
        const vis = try visible(a, out);
        defer a.free(vis);
        try std.testing.expect(std.mem.indexOf(u8, vis, "red") != null);
        var lines = std.mem.splitScalar(u8, vis, '\n');
        while (lines.next()) |l| {
            try std.testing.expect(text.width(l) <= w);
            try std.testing.expect(!std.mem.startsWith(u8, l, " ")); // breaks eat the space
        }
    }
}

test "a narrower width takes effect mid-stream" {
    const a = std.testing.allocator;
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    var r: Renderer = .{ .out = &out.writer, .width = 60, .markdown = false };
    try r.feed("one two three four five six seven eight nine ten\n");
    r.width = 12;
    try r.feed("one two three four five six seven eight nine ten");
    try r.finish();
    const vis = try visible(a, out.written());
    defer a.free(vis);
    var lines = std.mem.splitScalar(u8, vis, '\n');
    var n: usize = 0;
    while (lines.next()) |l| : (n += 1) if (n >= 1) try std.testing.expect(text.width(l) <= 12);
    try std.testing.expect(n >= 6);
}

test "pipe tables render rows and a dash separator, cut to width" {
    const a = std.testing.allocator;
    const src = "| name | value |\n| --- | --- |\n| x | 42 |\n| a fairly long cell here | 99 |\n";
    const out = try renderChunks(a, src, 3, true);
    defer a.free(out);
    const vis = try visible(a, out);
    defer a.free(vis);
    try std.testing.expect(std.mem.indexOf(u8, vis, "name│ value") != null);
    try std.testing.expect(std.mem.indexOf(u8, vis, "───│ ───") != null);
    try std.testing.expect(std.mem.indexOf(u8, vis, "42") != null);
    var lines = std.mem.splitScalar(u8, vis, '\n');
    while (lines.next()) |l| try std.testing.expect(text.width(l) <= 24);
}

test "code blocks highlight keywords, strings and comments by language" {
    const a = std.testing.allocator;
    const src = "```zig\nconst x = \"hi\"; // note\n```\n";
    const out = try renderChunks(a, src, 2, true);
    defer a.free(out);
    try std.testing.expect(std.mem.indexOf(u8, out, "\x1b[36mconst") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "\x1b[38;5;214m\"hi\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "// note") != null);
    const plain = try renderChunks(a, "```\nconst x = 1;\n```\n", 9, true);
    defer a.free(plain);
    try std.testing.expect(std.mem.indexOf(u8, plain, "\x1b[36mconst") == null); // no language: plain
}
