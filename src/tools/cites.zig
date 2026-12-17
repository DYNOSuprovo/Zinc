//! A turn's sources: one [n] per page across its searches and fetches, keyed by canonical URL.
const std = @import("std");

pub const Source = struct {
    n: usize = 0,
    title: []const u8,
    url: []const u8, // exactly as shown to the model (fetch_url's allow list matches it)
    domain: []const u8 = "",
    date: []const u8 = "", // published, YYYY-MM-DD when known
    /// "/zinc/favicon/<domain>" when that site's icon is cached, else null (absent in JSON).
    icon: ?[]const u8 = null,

    pub fn jsonStringify(s: Source, j: anytype) !void {
        try j.beginObject();
        try j.objectField("n");
        try j.write(s.n);
        try j.objectField("title");
        try j.write(s.title);
        try j.objectField("url");
        try j.write(s.url);
        try j.objectField("domain");
        try j.write(s.domain);
        try j.objectField("date");
        try j.write(s.date);
        if (s.icon) |ic| if (ic.len > 0) {
            try j.objectField("icon");
            try j.write(ic);
        };
        try j.endObject();
    }
};

pub const Cites = struct {
    base: usize = 1,
    list: std.ArrayList(Source) = .empty,
    keys: std.ArrayList([]const u8) = .empty,
    /// The turn's searches (normalized) and the numbers each showed.
    searches: std.ArrayList(Search) = .empty,

    pub const Search = struct { query: []const u8, ns: []const usize };

    /// `s` numbered: the page's earlier entry (title and date filled in if missing), else a new one.
    pub fn add(c: *Cites, a: std.mem.Allocator, s: Source) !Source {
        const k = try key(a, s.url);
        for (c.keys.items, c.list.items) |x, *e| if (std.mem.eql(u8, x, k)) {
            // Copy: s may point into a worker arena freed after the round (the new-entry path dupes too).
            if (e.title.len == 0 or std.mem.eql(u8, e.title, e.url)) e.title = try a.dupe(u8, s.title);
            if (e.date.len == 0) e.date = try a.dupe(u8, s.date);
            if (e.icon == null and s.icon != null) e.icon = try a.dupe(u8, s.icon.?);
            return e.*;
        };
        var n = s;
        n.n = c.next();
        if (n.domain.len == 0) n.domain = domain(s.url);
        // Own the strings: a parallel call's arena dies with the call (loop.runRound).
        n.title = try a.dupe(u8, n.title);
        n.url = try a.dupe(u8, n.url);
        n.domain = try a.dupe(u8, n.domain);
        n.date = try a.dupe(u8, n.date);
        if (n.icon) |ic| n.icon = try a.dupe(u8, ic);
        try c.list.append(a, n);
        try c.keys.append(a, k);
        return n;
    }

    pub const Merged = struct { text: []const u8, preview: []const u8, sources: []Source };

    /// A call's own numbers (it numbers alone, so calls can run at once) made the turn's, on
    /// the loop's thread in call order: a known page keeps its number, a new one takes the
    /// next. The "[n] " opening a source's line in `text`, and "[n]" in `preview`, follow.
    /// Sources keep the URL the call showed (the fetch allow list matches it).
    pub fn merge(c: *Cites, a: std.mem.Allocator, text: []const u8, preview: []const u8, sources: []const Source, search: []const u8) !Merged {
        const out = try a.alloc(Source, sources.len);
        const from = try a.alloc(usize, sources.len);
        for (sources, out, from) |s, *o, *f| {
            const g = try c.add(a, s);
            f.* = s.n;
            o.* = s;
            o.n = g.n;
            if (o.domain.len == 0) o.domain = g.domain;
            if (o.date.len == 0) o.date = g.date;
            if (o.icon == null) o.icon = g.icon;
        }
        if (search.len > 0) {
            const ns = try a.alloc(usize, out.len);
            for (out, ns) |s, *n| n.* = s.n;
            try c.searched(a, search, ns);
        }
        return .{ .text = try renumber(a, text, from, out, true), .preview = try renumber(a, preview, from, out, false), .sources = out };
    }

    pub fn next(c: *const Cites) usize {
        var n = c.base;
        for (c.list.items) |s| n = @max(n, s.n + 1);
        return n;
    }

    /// The numbers an identical earlier search showed.
    pub fn repeated(c: *const Cites, query: []const u8) ?[]const usize {
        var b: [512]u8 = undefined;
        const q = norm(&b, query);
        if (q.len == 0) return null;
        for (c.searches.items) |s| if (std.mem.eql(u8, s.query, q)) return s.ns;
        return null;
    }

    pub fn searched(c: *Cites, a: std.mem.Allocator, query: []const u8, ns: []const usize) !void {
        var b: [512]u8 = undefined;
        try c.searches.append(a, .{ .query = try a.dupe(u8, norm(&b, query)), .ns = try a.dupe(usize, ns) });
    }

    /// The last search's query: what fetch_url looks for when not told.
    pub fn lastQuery(c: *const Cites) []const u8 {
        return if (c.searches.items.len > 0) c.searches.items[c.searches.items.len - 1].query else "";
    }
};

/// `s` with "[from[i]]" as "[to[i].n]": in `lines` mode only a "[k] " that opens a line,
/// once per source (the tool's own markers, not page text), else every one.
fn renumber(a: std.mem.Allocator, s: []const u8, from: []const usize, to: []const Source, lines: bool) ![]const u8 {
    for (from, to) |f, t| {
        if (f != t.n) break;
    } else return s;
    const done = try a.alloc(bool, from.len);
    @memset(done, false);
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < s.len) {
        if (s[i] == '[' and (!lines or i == 0 or s[i - 1] == '\n')) if (std.mem.indexOfScalarPos(u8, s[0..@min(s.len, i + 8)], i, ']')) |e| {
            const k = std.fmt.parseInt(usize, s[i + 1 .. e], 10) catch 0;
            const spaced = e + 1 < s.len and s[e + 1] == ' ';
            const hit: ?usize = for (from, done, 0..) |f, d, j| {
                if (k > 0 and f == k and !d and (spaced or !lines)) break j;
            } else null;
            if (hit) |j| {
                try out.print(a, "[{d}]", .{to[j].n});
                done[j] = lines;
                i = e + 1;
            } else {
                try out.append(a, s[i]);
                i += 1;
            }
            continue;
        };
        try out.append(a, s[i]);
        i += 1;
    }
    return out.items;
}

/// Lower case, single spaces, punctuation dropped: a near-duplicate query
/// ("Newest LLM research!" vs "newest llm research") is the same search. Non-ASCII bytes,
/// '+' and '#' are word characters ("C++" is not "C#"). Empty when nothing is left or the
/// query overflows `buf`: no key, so never a repeat.
fn norm(buf: []u8, s: []const u8) []const u8 {
    var n: usize = 0;
    for (s) |ch| {
        if (std.ascii.isAlphanumeric(ch) or ch >= 0x80 or ch == '+' or ch == '#') {
            if (n + 1 > buf.len) return "";
            buf[n] = std.ascii.toLower(ch);
            n += 1;
        } else if (n > 0 and buf[n - 1] != ' ') {
            if (n + 1 > buf.len) return "";
            buf[n] = ' ';
            n += 1;
        }
    }
    return std.mem.trimEnd(u8, buf[0..n], " ");
}

/// `norm` into a caller buffer (the loop's same-round duplicate check).
pub fn normQuery(buf: []u8, s: []const u8) []const u8 {
    return norm(buf, s);
}

/// The host without "www.".
pub fn domain(url: []const u8) []const u8 {
    const after = if (std.mem.indexOf(u8, url, "://")) |i| url[i + 3 ..] else url;
    const end = std.mem.indexOfAny(u8, after, "/?#") orelse after.len;
    var h = after[0..end];
    if (std.mem.lastIndexOfScalar(u8, h, '@')) |at| h = h[at + 1 ..];
    if (h.len > 0 and h[0] == '[') {
        if (std.mem.indexOfScalar(u8, h, ']')) |e| h = h[0 .. e + 1];
    } else if (std.mem.indexOfScalar(u8, h, ':')) |c| h = h[0..c];
    return if (std.ascii.startsWithIgnoreCase(h, "www.")) h[4..] else h;
}

const tracking = [_][]const u8{ "utm_", "fbclid", "gclid", "mc_cid", "mc_eid", "ref", "ref_src", "spm" };

/// The dedupe key: no scheme, lower-case host without www., no fragment, no tracking
/// parameters, no trailing slash, arXiv /pdf/ and versions folded into /abs/.
pub fn key(a: std.mem.Allocator, url: []const u8) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    const d = domain(url);
    const after = if (std.mem.indexOf(u8, url, "://")) |i| url[i + 3 ..] else url;
    const hend = std.mem.indexOfAny(u8, after, "/?#") orelse after.len;
    var hp = after[0..hend]; // host and port
    if (std.mem.lastIndexOfScalar(u8, hp, '@')) |at| hp = hp[at + 1 ..];
    if (std.ascii.startsWithIgnoreCase(hp, "www.")) hp = hp[4..];
    for (hp) |ch| try out.append(a, std.ascii.toLower(ch));
    const rest = after[hend..];
    const no_frag = rest[0 .. std.mem.indexOfScalar(u8, rest, '#') orelse rest.len];
    const qi = std.mem.indexOfScalar(u8, no_frag, '?') orelse no_frag.len;
    var path = std.mem.trimEnd(u8, no_frag[0..qi], "/");
    if (std.ascii.eqlIgnoreCase(d, "arxiv.org")) path = try arxiv(a, path);
    try out.appendSlice(a, path);
    var sep: u8 = '?';
    var it = std.mem.splitScalar(u8, if (qi < no_frag.len) no_frag[qi + 1 ..] else "", '&');
    while (it.next()) |p| {
        if (p.len == 0) continue;
        const name = p[0 .. std.mem.indexOfScalar(u8, p, '=') orelse p.len];
        const drop = for (tracking) |t| (if (if (t[t.len - 1] == '_') std.mem.startsWith(u8, name, t) else std.mem.eql(u8, name, t)) break true) else false;
        if (drop) continue;
        try out.append(a, sep);
        try out.appendSlice(a, p);
        sep = '&';
    }
    return out.items;
}

/// /pdf/2612.11711v2 and /html/2612.11711v1 -> /abs/2612.11711
fn arxiv(a: std.mem.Allocator, path: []const u8) ![]const u8 {
    for ([_][]const u8{ "/abs/", "/pdf/", "/html/" }) |p| if (std.mem.startsWith(u8, path, p)) {
        var id = path[p.len..];
        if (std.mem.endsWith(u8, id, ".pdf")) id = id[0 .. id.len - 4];
        if (std.mem.lastIndexOfScalar(u8, id, 'v')) |v| if (v > 0 and v + 1 < id.len and std.ascii.isDigit(id[v - 1]) and allDigits(id[v + 1 ..])) {
            id = id[0..v];
        };
        return std.fmt.allocPrint(a, "/abs/{s}", .{id});
    };
    return path;
}

fn allDigits(s: []const u8) bool {
    for (s) |ch| if (!std.ascii.isDigit(ch)) return false;
    return s.len > 0;
}

test "one number per page across calls; tracking and arXiv versions folded" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c: Cites = .{};
    const x = try c.add(a, .{ .title = "A", .url = "https://www.Example.com/post/?utm_source=x#top" });
    const y = try c.add(a, .{ .title = "B", .url = "http://example.com/post" });
    const z = try c.add(a, .{ .title = "P", .url = "https://arxiv.org/pdf/2612.11711v2" });
    const w = try c.add(a, .{ .title = "P2", .url = "https://arxiv.org/abs/2612.11711", .date = "2026-12-07" });
    try std.testing.expectEqual(@as(usize, 1), x.n);
    try std.testing.expectEqual(@as(usize, 1), y.n);
    try std.testing.expectEqualStrings("https://www.Example.com/post/?utm_source=x#top", y.url); // the first URL stays
    try std.testing.expectEqualStrings("Example.com", x.domain);
    try std.testing.expectEqual(@as(usize, 2), z.n);
    try std.testing.expectEqual(@as(usize, 2), w.n);
    try std.testing.expectEqualStrings("2026-12-07", c.list.items[1].date);
    try std.testing.expectEqual(@as(usize, 3), c.next());
    try std.testing.expectEqualStrings("example.com/a?id=3", try key(a, "https://example.com/a/?id=3&utm_medium=m&ref=hn"));
    try c.searched(a, "Newest  LLM research", &.{ 1, 2 });
    try std.testing.expectEqual(@as(usize, 2), c.repeated("newest llm RESEARCH").?.len);
    try std.testing.expect(c.repeated("  newest LLM research!! ") != null); // punctuation/space near-duplicate
    try std.testing.expect(c.repeated("newest, llm research.") != null);
    try std.testing.expect(c.repeated("newest llm papers") == null);
    try std.testing.expect(c.repeated("other") == null);
    try std.testing.expectEqualStrings("newest llm research", c.lastQuery());
    try std.testing.expectEqualStrings("host.org", domain("https://user@host.org:8080/x"));
}

test "add: a known URL's filled-in title/date outlive the caller's arena" {
    const a = std.testing.allocator;
    var c: Cites = .{};
    var turn_arena = std.heap.ArenaAllocator.init(a);
    defer turn_arena.deinit();
    const ta = turn_arena.allocator();
    _ = try c.add(ta, .{ .title = "", .url = "https://example.org/p" });
    var call_arena = std.heap.ArenaAllocator.init(a);
    const ca = call_arena.allocator();
    const title = try ca.dupe(u8, "Real Title");
    const date = try ca.dupe(u8, "2026-01-02");
    const title_ptr = title.ptr;
    const date_ptr = date.ptr;
    _ = try c.add(ta, .{ .title = title, .date = date, .url = "https://www.example.org/p" });
    call_arena.deinit();
    // Reuse the freed block and poison it: a borrowed slice would now read garbage
    // (the allocator is the test one, so the arena's blocks come back to it).
    const reuse = try a.alloc(u8, 64);
    defer a.free(reuse);
    @memset(reuse, 'X');
    const e = c.list.items[0];
    // The stored slices must not be the freed call-arena ones...
    try std.testing.expect(e.title.ptr != title_ptr);
    try std.testing.expect(e.date.ptr != date_ptr);
    try std.testing.expectEqualStrings("Real Title", e.title);
    try std.testing.expectEqualStrings("2026-01-02", e.date);
}

test "merge: a call's own numbers become the turn's; only its markers follow" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c: Cites = .{};
    _ = try c.merge(a, "[1] A\n", "[1] A", &.{.{ .n = 1, .title = "A", .url = "https://a.org/" }}, "Q one");
    // the next call numbered from 2 alone: B is new, A is known
    const m = try c.merge(a, "Results\n\n[2] B\nhttps://b.org/\n[3] A again\nhttps://www.a.org\n[3] stays, see [2]\n", "[2] B (b.org) \u{b7} [3] A (a.org)", &.{
        .{ .n = 2, .title = "B", .url = "https://b.org/" },
        .{ .n = 3, .title = "A", .url = "https://www.a.org" },
    }, "");
    try std.testing.expectEqualStrings("Results\n\n[2] B\nhttps://b.org/\n[1] A again\nhttps://www.a.org\n[3] stays, see [2]\n", m.text);
    try std.testing.expectEqualStrings("[2] B (b.org) \u{b7} [1] A (a.org)", m.preview);
    try std.testing.expectEqual(@as(usize, 1), m.sources[1].n);
    try std.testing.expectEqualStrings("https://www.a.org", m.sources[1].url); // as shown
    try std.testing.expectEqual(@as(usize, 3), c.next());
    try std.testing.expectEqualStrings("q one", c.lastQuery());
}

test "icon: kept across calls, absent from JSON when none" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c: Cites = .{};
    const m = try c.merge(a, "[1] A\n", "[1] A", &.{.{ .n = 1, .title = "A", .url = "https://a.org/", .icon = "/zinc/favicon/a.org" }}, "");
    try std.testing.expectEqualStrings("/zinc/favicon/a.org", m.sources[0].icon.?);
    const m2 = try c.merge(a, "[1] A\n", "[1] A", &.{.{ .n = 1, .title = "A", .url = "https://www.a.org/" }}, "");
    try std.testing.expectEqualStrings("/zinc/favicon/a.org", m2.sources[0].icon.?); // the turn's entry fills it in
    const js = try std.json.Stringify.valueAlloc(a, &.{.{ .n = 1, .title = "A", .url = "https://a.org/", .domain = "a.org" }}, .{});
    try std.testing.expect(std.mem.indexOf(u8, js, "icon") == null);
    const js2 = try std.json.Stringify.valueAlloc(a, m.sources, .{});
    try std.testing.expect(std.mem.indexOf(u8, js2, "\"icon\":\"/zinc/favicon/a.org\"") != null);
}

test "repeated: distinct queries that share only ASCII letters are not repeats (tools1 #3)" {
    var c: Cites = .{};
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try c.searched(a, "C++ 23 compiler", &.{1});
    try std.testing.expect(c.repeated("C# 23 compiler") == null);
    try std.testing.expect(c.repeated("c++ 23  Compiler!") != null);
    try c.searched(a, "Zig 0.17 リリース", &.{2});
    try std.testing.expect(c.repeated("Zig 0.17 ニュース") == null);
    try c.searched(a, "リリース", &.{3});
    try std.testing.expect(c.repeated("ニュース") == null);
    var long: [601]u8 = @splat('x');
    long[600] = 'a';
    try c.searched(a, &long, &.{4});
    long[600] = 'b';
    try std.testing.expect(c.repeated(&long) == null);
}
