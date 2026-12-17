//! HTML tags one at a time, no DOM: name, attributes, where each starts and ends, and the
//! matching close of an element. Comments come back as "!--"; script and style bodies are
//! inside their open tag's span.
const std = @import("std");

pub const Tag = struct {
    name: []const u8,
    attrs: []const u8 = "",
    start: usize, // '<'
    end: usize, // after '>' (script/style: after their close tag)
    closing: bool = false,
    self_close: bool = false,
    raw: bool = false,

    pub fn is(t: Tag, n: []const u8) bool {
        return std.ascii.eqlIgnoreCase(t.name, n);
    }

    pub fn isAny(t: Tag, list: []const []const u8) bool {
        for (list) |n| if (t.is(n)) return true;
        return false;
    }

    /// 1..6 for h1..h6.
    pub fn heading(t: Tag) ?u8 {
        if (t.name.len != 2 or (t.name[0] | 0x20) != 'h' or t.name[1] < '1' or t.name[1] > '6') return null;
        return t.name[1] - '0';
    }

    /// An attribute's raw value ("" for a bare one).
    pub fn attr(t: Tag, n: []const u8) ?[]const u8 {
        var it: Attrs = .{ .s = t.attrs };
        while (it.next()) |kv| if (std.ascii.eqlIgnoreCase(kv.k, n)) return kv.v;
        return null;
    }

    pub fn has(t: Tag, n: []const u8) bool {
        return t.attr(n) != null;
    }
};

const Attrs = struct {
    s: []const u8,
    i: usize = 0,

    fn next(it: *Attrs) ?struct { k: []const u8, v: []const u8 } {
        const s = it.s;
        while (it.i < s.len and (std.ascii.isWhitespace(s[it.i]) or s[it.i] == '/')) it.i += 1;
        if (it.i >= s.len) return null;
        const kb = it.i;
        while (it.i < s.len and !std.ascii.isWhitespace(s[it.i]) and s[it.i] != '=' and s[it.i] != '/') it.i += 1;
        const k = s[kb..it.i];
        while (it.i < s.len and std.ascii.isWhitespace(s[it.i])) it.i += 1;
        if (it.i >= s.len or s[it.i] != '=') return .{ .k = k, .v = "" };
        it.i += 1;
        while (it.i < s.len and std.ascii.isWhitespace(s[it.i])) it.i += 1;
        if (it.i < s.len and (s[it.i] == '"' or s[it.i] == '\'')) {
            const q = s[it.i];
            const e = std.mem.indexOfScalarPos(u8, s, it.i + 1, q) orelse s.len;
            const v = s[it.i + 1 .. e];
            it.i = @min(e + 1, s.len);
            return .{ .k = k, .v = v };
        }
        const vb = it.i;
        while (it.i < s.len and !std.ascii.isWhitespace(s[it.i])) it.i += 1;
        return .{ .k = k, .v = s[vb..it.i] };
    }
};

pub const Iter = struct {
    s: []const u8,
    i: usize = 0,

    pub fn next(it: *Iter) ?Tag {
        const s = it.s;
        while (std.mem.indexOfScalarPos(u8, s, it.i, '<')) |lt| {
            if (std.mem.startsWith(u8, s[lt..], "<!--")) {
                const e = if (std.mem.indexOfPos(u8, s, lt + 4, "-->")) |x| x + 3 else s.len;
                it.i = e;
                return .{ .name = "!--", .start = lt, .end = e };
            }
            var j = lt + 1;
            const closing = j < s.len and s[j] == '/';
            if (closing) j += 1;
            const nb = j;
            while (j < s.len and (std.ascii.isAlphanumeric(s[j]) or s[j] == '!' or s[j] == '?' or s[j] == '-' or s[j] == ':')) j += 1;
            if (j == nb or (!closing and std.ascii.isDigit(s[nb]))) { // a lone '<' ("I <3 this") in text
                it.i = lt + 1;
                continue;
            }
            const gt = endOfTag(s, j) orelse s.len;
            var t: Tag = .{ .name = s[nb..j], .attrs = s[j..gt], .start = lt, .end = @min(gt + 1, s.len), .closing = closing };
            t.self_close = gt > 0 and gt < s.len and s[gt - 1] == '/';
            if (!closing and (t.is("script") or t.is("style")) and endsName(s, j)) {
                var close: [10]u8 = undefined;
                const c = std.fmt.bufPrint(&close, "</{s}", .{t.name}) catch unreachable;
                var from = t.end;
                // "</scriptx>" is not the close tag: the name must end there
                const at = while (indexOfIgnoreCase(s, from, c)) |x| : (from = x + 1) {
                    if (endsName(s, x + c.len)) break x;
                } else null;
                t.end = if (at) |x| (if (std.mem.indexOfScalarPos(u8, s, x, '>')) |g| g + 1 else s.len) else s.len;
                t.raw = true;
            }
            it.i = t.end;
            return t;
        }
        it.i = s.len;
        return null;
    }
};

/// A tag name ends at `i`: end of input, whitespace, '/' or '>'.
fn endsName(s: []const u8, i: usize) bool {
    return i >= s.len or std.ascii.isWhitespace(s[i]) or s[i] == '/' or s[i] == '>';
}

/// The '>' that ends a tag, past quoted attribute values.
fn endOfTag(s: []const u8, from: usize) ?usize {
    var i = from;
    var q: u8 = 0;
    while (i < s.len) : (i += 1) {
        const ch = s[i];
        if (q != 0) {
            if (ch == q) q = 0;
        } else if (ch == '"' or ch == '\'') {
            var k = i;
            while (k > from and std.ascii.isWhitespace(s[k - 1])) k -= 1;
            if (k > from and s[k - 1] == '=') q = ch;
        } else if (ch == '>') return i;
    }
    return null;
}

pub fn indexOfIgnoreCase(s: []const u8, from: usize, needle: []const u8) ?usize {
    if (needle.len > s.len) return null;
    var i = from;
    while (i + needle.len <= s.len) : (i += 1) if (std.ascii.eqlIgnoreCase(s[i..][0..needle.len], needle)) return i;
    return null;
}

const void_names = [_][]const u8{ "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr", "param" };

/// Just past the close tag matching `open` (same name, nesting counted); null when unclosed.
pub fn span(s: []const u8, open: Tag) ?usize {
    if (open.raw) return open.end;
    if (open.self_close or open.isAny(&void_names)) return open.end;
    var depth: usize = 1;
    var it: Iter = .{ .s = s, .i = open.end };
    while (it.next()) |t| {
        if (!t.is(open.name)) continue;
        if (t.closing) {
            depth -= 1;
            if (depth == 0) return t.end;
        } else if (!t.self_close) depth += 1;
    }
    return null;
}

/// Half-open byte range [start, end) of an element's span.
pub const Range = struct { start: usize, end: usize };

/// One-pass table of every open tag's element end (past its matching close),
/// keyed by the open tag's start. Unclosed opens have no entry. Raw, self-closing
/// and void tags end at their own end. Same answers as `span`, in one pass.
pub fn spans(a: std.mem.Allocator, s: []const u8) !std.AutoHashMap(usize, Range) {
    var out = std.AutoHashMap(usize, Range).init(a);
    errdefer out.deinit();
    var open: std.StringHashMapUnmanaged(std.ArrayList(usize)) = .empty;
    defer {
        var it = open.iterator();
        while (it.next()) |e| {
            a.free(e.key_ptr.*);
            e.value_ptr.deinit(a);
        }
        open.deinit(a);
    }
    var it: Iter = .{ .s = s };
    while (it.next()) |t| {
        if (!t.closing and (t.raw or t.self_close or t.isAny(&void_names))) {
            try out.put(t.start, .{ .start = t.start, .end = t.end });
            continue;
        }
        // lowercase the name (tags may be any case); a new stack's key is an owned copy
        var buf: [64]u8 = undefined;
        const name: []const u8 = if (t.name.len <= buf.len) std.ascii.lowerString(&buf, t.name) else blk: {
            const b = try a.alloc(u8, t.name.len);
            @memcpy(b, t.name);
            for (b) |*c| c.* = std.ascii.toLower(c.*);
            break :blk b;
        };
        defer if (t.name.len > buf.len) a.free(@constCast(name));
        const gop = try open.getOrPut(a, name);
        if (!gop.found_existing) {
            gop.key_ptr.* = try a.dupe(u8, name);
            gop.value_ptr.* = .empty;
        }
        const stack = gop.value_ptr;
        if (t.closing) {
            if (stack.pop()) |start| try out.put(start, .{ .start = start, .end = t.end });
        } else {
            try stack.append(a, t.start);
        }
    }
    return out;
}

fn checkTable(a: std.mem.Allocator, pg: []const u8) !void {
    var tab = try spans(a, pg);
    defer tab.deinit();
    var it: Iter = .{ .s = pg };
    while (it.next()) |t| {
        if (t.closing) continue;
        const want = span(pg, t);
        const got = tab.get(t.start);
        if (want) |w| {
            try std.testing.expect(got != null);
            try std.testing.expectEqual(w, got.?.end);
        } else try std.testing.expect(got == null);
    }
}

test "one-pass spans table agrees with span (oracle)" {
    const a = std.testing.allocator;
    for ([_][]const u8{
        "<div><div></div></div><p>x",
        "<DIV><div></div></DIV>",
        "<span/><br><img src=x><p>hi</p>",
        "<script>if(a<b)'</div>'</script><div>x</div>",
        "<style>a{}</style>text",
        "</stray><div>unclosed",
        "<article><article></article></article>",
        "<unknown-long-tag-name-over-sixty-four-chacters-long-xyz><unknown-long-tag-name-over-sixty-four-chacters-long-xyz></unknown-long-tag-name-over-sixty-four-chacters-long-xyz></unknown-long-tag-name-over-sixty-four-chacters-long-xyz>",
        "<div title='</div>'><div>i</div></div>",
        "",
        "no tags at all",
    }) |pg| try checkTable(a, pg);
    // random tag soups: small name set, random nesting, unclosed and stray closes
    var rng = std.Random.DefaultPrng.init(0xC0FFEE);
    const rnd = rng.random();
    var soup: std.ArrayList(u8) = .empty;
    defer soup.deinit(a);
    const names = [_][]const u8{ "div", "span", "p", "ARC", "script", "br", "unknown-long-name" };
    var iter: usize = 0;
    while (iter < 2000) : (iter += 1) {
        soup.clearRetainingCapacity();
        const ntags = rnd.intRangeLessThan(usize, 0, 60);
        var k: usize = 0;
        while (k < ntags) : (k += 1) {
            const roll = rnd.intRangeLessThan(u32, 0, 100);
            const nm = names[rnd.intRangeLessThan(usize, 0, names.len)];
            if (roll < 45) {
                try soup.appendSlice(a, "<");
                try soup.appendSlice(a, nm);
                try soup.appendSlice(a, ">");
            } else if (roll < 70) {
                try soup.appendSlice(a, "</");
                try soup.appendSlice(a, nm);
                try soup.appendSlice(a, ">");
            } else if (roll < 85) {
                try soup.appendSlice(a, "<");
                try soup.appendSlice(a, nm);
                try soup.appendSlice(a, "/>");
            } else try soup.appendSlice(a, "text < notatag ");
        }
        try checkTable(a, soup.items);
    }
}

test "tags, attributes, spans" {
    const s = "<!-- <div> --><DIV class='a b' data-x=1 hidden><div>in</div><script>if (a<b) '</div>'</script></div><p>t";
    var it: Iter = .{ .s = s };
    try std.testing.expectEqualStrings("!--", it.next().?.name);
    const d = it.next().?;
    try std.testing.expect(d.is("div") and !d.closing);
    try std.testing.expectEqualStrings("a b", d.attr("class").?);
    try std.testing.expectEqualStrings("1", d.attr("data-x").?);
    try std.testing.expect(d.has("hidden") and !d.has("x"));
    try std.testing.expectEqual(std.mem.indexOf(u8, s, "<p>").?, span(s, d).?);
    _ = it.next(); // inner div
    _ = it.next();
    const sc = it.next().?;
    try std.testing.expect(sc.raw and std.mem.endsWith(u8, s[0..sc.end], "</script>"));
    try std.testing.expectEqual(@as(?u8, 2), (Tag{ .name = "H2", .start = 0, .end = 0 }).heading());
    // tools1 #30 #31: "<3" is text; "</scriptx>" does not close a script; "<script_x>" is no script
    var lt: Iter = .{ .s = "I <3 this <b>x" };
    try std.testing.expectEqualStrings("b", lt.next().?.name);
    var rs: Iter = .{ .s = "<script>a</scriptx>b</script>c" };
    try std.testing.expectEqualStrings("c", rs.s[rs.next().?.end..]);
    var sx: Iter = .{ .s = "<script_x>a</script_x>" };
    try std.testing.expect(!sx.next().?.raw);
    var un: Iter = .{ .s = "<div><div></div>" };
    try std.testing.expect(span(un.s, un.next().?) == null);
}
