//! HTML -> readable text: <main>/<article> when present, scripts and page chrome dropped,
//! blocks as lines, headings and list items marked, entities decoded, spaces collapsed.
const std = @import("std");

const skip = [_][]const u8{ "script", "style", "noscript", "svg", "template", "nav", "footer", "aside", "form", "iframe", "button", "select", "head" };
const blocks = [_][]const u8{ "p", "div", "br", "tr", "section", "article", "table", "ul", "ol", "blockquote", "pre", "hr", "main", "header", "dd", "dt", "figcaption" };

pub fn title(page: []const u8) ?[]const u8 {
    const at = indexOfIgnoreCase(page, 0, "<title") orelse return null;
    const gt = std.mem.indexOfScalarPos(u8, page, at, '>') orelse return null;
    const end = indexOfIgnoreCase(page, gt, "</title") orelse return null;
    return std.mem.trim(u8, page[gt + 1 .. end], " \t\r\n");
}

fn indexOfIgnoreCase(s: []const u8, from: usize, needle: []const u8) ?usize {
    if (needle.len > s.len) return null;
    var i = from;
    while (i + needle.len <= s.len) : (i += 1) if (std.ascii.eqlIgnoreCase(s[i..][0..needle.len], needle)) return i;
    return null;
}

/// The inside of the first <tag>...</tag>, if it holds a fair share of the page.
fn region(page: []const u8, tag: []const u8) ?[]const u8 {
    var open: [16]u8 = undefined;
    var close: [16]u8 = undefined;
    const o = std.fmt.bufPrint(&open, "<{s}", .{tag}) catch return null;
    const c = std.fmt.bufPrint(&close, "</{s}>", .{tag}) catch return null;
    const at = indexOfIgnoreCase(page, 0, o) orelse return null;
    if (at + o.len < page.len and std.ascii.isAlphanumeric(page[at + o.len])) return null;
    const end = std.mem.lastIndexOf(u8, page, c) orelse return null;
    if (end <= at or (end - at) * 8 < page.len) return null;
    return page[at..end];
}

pub fn text(a: std.mem.Allocator, page: []const u8) ![]const u8 {
    const body = region(page, "main") orelse region(page, "article") orelse page;
    var out: std.ArrayList(u8) = .empty;
    if (body.ptr != page.ptr) if (title(page)) |t| {
        try entities(a, t, &out);
        try out.appendSlice(a, "\n\n");
    };
    var i: usize = 0;
    var no_close: [skip.len]bool = @splat(false); // a name with no closing tag after here has none after a later one either
    while (i < body.len) {
        const lt = std.mem.indexOfScalarPos(u8, body, i, '<') orelse body.len;
        try entities(a, body[i..lt], &out);
        if (lt >= body.len) break;
        if (std.mem.startsWith(u8, body[lt..], "<!--")) {
            i = (std.mem.indexOfPos(u8, body, lt, "-->") orelse body.len - 3) + 3;
            continue;
        }
        const gt = std.mem.indexOfScalarPos(u8, body, lt, '>') orelse body.len;
        const tag = body[lt + 1 .. gt];
        i = @min(gt + 1, body.len);
        const closing = tag.len > 0 and tag[0] == '/';
        const name_start: usize = @intFromBool(closing);
        var ne = name_start;
        while (ne < tag.len and std.ascii.isAlphanumeric(tag[ne])) ne += 1;
        var nb: [16]u8 = undefined;
        if (ne - name_start > nb.len) continue;
        const name = std.ascii.lowerString(&nb, tag[name_start..ne]);
        if (!closing and isIn(name, &skip) and tag[tag.len -| 1] != '/') {
            var cb: [24]u8 = undefined;
            const c = std.fmt.bufPrint(&cb, "</{s}", .{name}) catch continue;
            const k = for (skip, 0..) |x, k| {
                if (std.mem.eql(u8, x, name)) break k;
            } else unreachable;
            if (no_close[k]) continue;
            const end = indexOfIgnoreCase(body, i, c) orelse { // never closed: keep what follows
                no_close[k] = true;
                continue;
            };
            i = @min((std.mem.indexOfScalarPos(u8, body, end, '>') orelse body.len) + 1, body.len);
            continue;
        }
        if (name.len == 2 and name[0] == 'h' and name[1] >= '1' and name[1] <= '6') {
            try lineBreak(a, &out, 2);
            if (!closing) try out.appendNTimes(a, '#', name[1] - '0');
            if (!closing) try out.append(a, ' ');
        } else if (std.mem.eql(u8, name, "li")) {
            if (!closing) try out.appendSlice(a, "\n- ");
        } else if (std.mem.eql(u8, name, "td") or std.mem.eql(u8, name, "th")) {
            if (!closing) try out.appendSlice(a, " | ");
        } else if (isIn(name, &blocks)) try lineBreak(a, &out, if (std.mem.eql(u8, name, "br")) 1 else 2);
    }
    return tidy(a, out.items);
}

fn isIn(name: []const u8, list: []const []const u8) bool {
    for (list) |x| if (std.mem.eql(u8, x, name)) return true;
    return false;
}

fn lineBreak(a: std.mem.Allocator, out: *std.ArrayList(u8), n: usize) !void {
    for (0..n) |_| try out.append(a, '\n');
}

/// Spaces collapsed, at most one blank line, lines trimmed.
fn tidy(a: std.mem.Allocator, s: []const u8) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    var lines = std.mem.splitScalar(u8, s, '\n');
    var blank: usize = 0;
    while (lines.next()) |raw| {
        var line: std.ArrayList(u8) = .empty;
        var it = std.mem.tokenizeAny(u8, raw, " \t\r\x0b\x0c");
        while (it.next()) |w| {
            if (line.items.len > 0) try line.append(a, ' ');
            try line.appendSlice(a, w);
        }
        if (line.items.len == 0 or std.mem.eql(u8, line.items, "|")) {
            blank += 1;
            continue;
        }
        if (out.items.len > 0) try out.appendSlice(a, if (blank > 0) "\n\n" else "\n");
        blank = 0;
        try out.appendSlice(a, line.items);
    }
    return out.items;
}

const named = std.StaticStringMap([]const u8).initComptime(.{
    .{ "amp", "&" },           .{ "lt", "<" },           .{ "gt", ">" },           .{ "quot", "\"" },
    .{ "apos", "'" },          .{ "nbsp", " " },         .{ "mdash", "\u{2014}" }, .{ "ndash", "\u{2013}" },
    .{ "hellip", "\u{2026}" }, .{ "rsquo", "\u{2019}" }, .{ "lsquo", "\u{2018}" }, .{ "ldquo", "\u{201c}" },
    .{ "rdquo", "\u{201d}" },  .{ "copy", "\u{a9}" },    .{ "middot", "\u{b7}" },  .{ "laquo", "\u{ab}" },
    .{ "raquo", "\u{bb}" },
});

fn entityName(e: []const u8) bool {
    if (e.len == 0) return false;
    for (e, 0..) |c, k| if (!(std.ascii.isAlphanumeric(c) or (k == 0 and c == '#'))) return false;
    return true;
}

/// `s` with &name; and &#N; decoded, appended to `out`.
pub fn entities(a: std.mem.Allocator, s: []const u8, out: *std.ArrayList(u8)) !void {
    var i: usize = 0;
    while (std.mem.indexOfScalarPos(u8, s, i, '&')) |amp| {
        try out.appendSlice(a, s[i..amp]);
        const semi = std.mem.indexOfScalarPos(u8, s[0..@min(s.len, amp + 12)], amp, ';') orelse {
            try out.append(a, '&');
            i = amp + 1;
            continue;
        };
        const e = s[amp + 1 .. semi];
        if (!entityName(e)) { // "R&D &amp;": this '&' is just text; the real entity is still ahead
            try out.append(a, '&');
            i = amp + 1;
            continue;
        }
        i = semi + 1;
        if (e.len > 1 and e[0] == '#') {
            const cp = (if (e[1] == 'x' or e[1] == 'X') std.fmt.parseInt(u21, e[2..], 16) else std.fmt.parseInt(u21, e[1..], 10)) catch 0xfffd;
            var buf: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(cp, &buf) catch std.unicode.utf8Encode(0xfffd, &buf) catch unreachable;
            try out.appendSlice(a, buf[0..n]);
        } else if (named.get(e)) |r| try out.appendSlice(a, r) else try out.appendSlice(a, s[amp..i]);
    }
    try out.appendSlice(a, s[i..]);
}

test "an unclosed skip element keeps what follows; a bare & does not swallow the next entity (tools2 #2 #16)" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const t = try text(a, "<head><title>t</title><body><p>after the head</p>");
    try std.testing.expect(std.mem.indexOf(u8, t, "after the head") != null);
    var out: std.ArrayList(u8) = .empty;
    try entities(a, "R&D &amp; Sales", &out);
    try std.testing.expectEqualStrings("R&D & Sales", out.items);
}

test "many unclosed skip elements do not rescan the page each time (review 4)" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var big: std.ArrayList(u8) = .empty;
    for (0..150_000) |_| try big.appendSlice(a, "<style>x");
    try big.appendSlice(a, "<p>end</p>");
    const t = try text(a, big.items);
    try std.testing.expect(std.mem.indexOf(u8, t, "end") != null);
}

test "readable text from a page" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const page =
        \\<html><head><title>T &amp; U</title><style>p{}</style></head><body><nav>menu</nav>
        \\<main><h1>Big   news</h1><p>One &mdash; two&#33;<br>three</p><script>x()</script>
        \\<ul><li>a</li><li>b &#x263A;</li></ul><!-- c --><table><tr><td>x</td><td>y</td></tr></table></main>
        \\<footer>foot</footer></body></html>
    ;
    const t = try text(arena.allocator(), page);
    try std.testing.expectEqualStrings("T & U\n\n# Big news\n\nOne \u{2014} two!\nthree\n\n- a\n- b \u{263a}\n\n| x | y", t);
    try std.testing.expectEqualStrings("T &amp; U", title(page).?);
}
