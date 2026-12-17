//! Search hits before the model sees them: listing, login and search pages dropped, the same
//! page once, at most two a site; then the engine's order, nudged by BM25 of title and
//! snippet against the query, a date and a substantial snippet.
const std = @import("std");
const bm25 = @import("bm25.zig");
const cites = @import("cites.zig");
const Hit = @import("ddg.zig").Hit;

pub const Out = struct { hits: []Hit, junk: usize = 0, dupes: usize = 0 };

const login = [_][]const u8{ "login", "log-in", "signin", "sign-in", "signup", "sign-up", "register", "account", "accounts", "auth", "logout", "subscribe", "checkout", "cart" };
const lists = [_][]const u8{ "tag", "tags", "category", "categories", "topic", "topics", "subjects", "author", "authors", "archive", "archives", "list", "lists", "feed", "rss", "search", "collections", "label" };
const search_params = [_][]const u8{ "q", "query", "s", "search", "keyword", "keywords", "searchtype" };
const bad_titles = [_][]const u8{ "log in", "login", "sign in", "sign up", "create an account", "page not found", "404", "access denied", "just a moment", "attention required", "subscribe to" };

/// A page that is not an answer: a listing (tags, categories, archives, arXiv /list/), a
/// search results page, a login or feed.
pub fn junk(url: []const u8, title: []const u8) bool {
    var tb: [32]u8 = undefined;
    const tl = std.ascii.lowerString(&tb, title[0..@min(title.len, tb.len)]);
    for (bad_titles) |b| if (std.mem.startsWith(u8, tl, b)) return true;
    const after = if (std.mem.indexOf(u8, url, "://")) |i| url[i + 3 ..] else url;
    const p0 = std.mem.indexOfAny(u8, after, "/?#") orelse return false;
    const rest = after[p0..];
    const path = rest[0 .. std.mem.indexOfAny(u8, rest, "?#") orelse rest.len];
    if (std.mem.endsWith(u8, path, ".xml") or std.mem.endsWith(u8, path, ".rss")) return true;
    var segs = std.mem.tokenizeScalar(u8, path, '/');
    var prev: []const u8 = "";
    while (segs.next()) |seg| {
        var sb: [32]u8 = undefined;
        if (seg.len > sb.len) { // too long to be a word we know, but "Category:Long_name" still shows its prefix
            const head = std.ascii.lowerString(&sb, seg[0..sb.len]);
            for ([_][]const u8{ "category:", "special:", "portal:", "tag:" }) |w| if (std.mem.startsWith(u8, head, w)) return true;
            prev = "";
            continue;
        }
        const s = std.ascii.lowerString(&sb, seg);
        for (login) |w| if (std.mem.eql(u8, s, w)) return true;
        for (lists) |w| if (std.mem.eql(u8, s, w)) return true;
        for ([_][]const u8{ "category:", "special:", "portal:", "tag:" }) |w| if (std.mem.startsWith(u8, s, w)) return true;
        if (std.mem.eql(u8, prev, "page") and allDigits(s)) return true;
        prev = if (std.mem.eql(u8, s, "page")) "page" else "";
    }
    if (std.mem.indexOfScalar(u8, rest, '?')) |q| {
        var ps = std.mem.tokenizeScalar(u8, rest[q + 1 ..], '&');
        while (ps.next()) |kv| {
            const k = kv[0 .. std.mem.indexOfScalar(u8, kv, '=') orelse kv.len];
            for (search_params) |w| if (std.ascii.eqlIgnoreCase(k, w)) return true;
        }
    }
    return false;
}

fn allDigits(s: []const u8) bool {
    for (s) |ch| if (!std.ascii.isDigit(ch)) return false;
    return s.len > 0;
}

fn isRoot(url: []const u8) bool {
    const after = if (std.mem.indexOf(u8, url, "://")) |i| url[i + 3 ..] else url;
    const p0 = std.mem.indexOfAny(u8, after, "/?#") orelse return true;
    return std.mem.eql(u8, std.mem.trimEnd(u8, after[p0..], "/"), "");
}

/// The best `n` of `hits` for `query`. Filtering never empties the list: junk comes back
/// when nothing else is left.
pub fn rerank(a: std.mem.Allocator, hits: []const Hit, query: []const u8, n: usize) !Out {
    var out: Out = .{ .hits = &.{} };
    var keep: std.ArrayList(Hit) = .empty;
    var keys: std.ArrayList([]const u8) = .empty;
    var prior: std.ArrayList(f32) = .empty;
    for (0..2) |pass| {
        for (hits, 0..) |h, i| {
            const bad = junk(h.url, h.title);
            if (pass == 0 and bad) {
                out.junk += 1;
                continue;
            }
            if (pass == 1 and !bad) continue;
            const k = try cites.key(a, h.url);
            const dup = for (keys.items) |x| (if (std.mem.eql(u8, x, k)) break true) else false;
            if (dup) {
                out.dupes += 1;
                continue;
            }
            try keys.append(a, k);
            try keep.append(a, h);
            try prior.append(a, 1 / (1 + 0.25 * @as(f32, @floatFromInt(i))));
        }
        if (keep.items.len > 0) break;
        out.junk = 0;
    }
    // BM25 over title + snippet, operators (site:, -word) left out
    var q: std.ArrayList(u8) = .empty;
    var words = std.mem.tokenizeAny(u8, query, " \t");
    while (words.next()) |w| if (std.mem.indexOfScalar(u8, w, ':') == null and w[0] != '-') {
        try q.appendSlice(a, w);
        try q.append(a, ' ');
    };
    const chunks = try a.alloc(bm25.Chunk, keep.items.len);
    for (keep.items, chunks, 0..) |h, *c, i| c.* = .{ .doc = "", .text = try std.fmt.allocPrint(a, "{s} {s}", .{ h.title, h.snippet }), .line = i };
    const top = try bm25.search(a, chunks, q.items, chunks.len);
    const lex = try a.alloc(f32, keep.items.len);
    @memset(lex, 0);
    const best = if (top.len > 0) top[0].score else 1;
    for (top) |c| lex[c.line] = c.score / best;
    const Scored = struct { h: Hit, s: f32 };
    const scored = try a.alloc(Scored, keep.items.len);
    for (keep.items, scored, 0..) |h, *s, i| {
        var v = 0.6 * prior.items[i] + 0.4 * lex[i];
        if (h.date.len > 0) v += 0.1;
        if (h.snippet.len >= 120) v += 0.05;
        if (isRoot(h.url)) v -= 0.15;
        s.* = .{ .h = h, .s = v };
    }
    const S = struct {
        fn gt(_: void, x: Scored, y: Scored) bool {
            return x.s > y.s;
        }
    };
    std.mem.sort(Scored, scored, {}, S.gt);
    var picked: std.ArrayList(Hit) = .empty;
    for (scored) |s| {
        if (picked.items.len >= n) break;
        var same: usize = 0;
        for (picked.items) |p| same += @intFromBool(std.ascii.eqlIgnoreCase(cites.domain(p.url), cites.domain(s.h.url)));
        if (same >= 2) {
            out.dupes += 1;
            continue;
        }
        try picked.append(a, s.h);
    }
    out.hits = picked.items;
    return out;
}

test "listing, tag, login and search pages are junk; articles are not" {
    for ([_][]const u8{ "https://arxiv.org/list/cs.AI/recent", "https://x.com/tag/llm/", "https://accounts.x.com/login?next=/", "https://x.com/search?q=llm", "https://blog.x.com/page/3/", "https://en.wikipedia.org/wiki/Category:AI", "https://x.com/feed.xml", "https://x.com/?s=llm" }) |u|
        if (!junk(u, "")) {
            std.debug.print("not junk: {s}\n", .{u});
            return error.TestUnexpectedResult;
        };
    for ([_][]const u8{ "https://arxiv.org/abs/2612.01234", "https://x.com/2026/12/llm-research-roundup/", "https://x.com/", "https://x.com/blog/listing-rules-explained" }) |u|
        try std.testing.expect(!junk(u, "A title"));
    try std.testing.expect(junk("https://x.com/a", "Sign in - X"));
    try std.testing.expect(junk("https://en.wikipedia.org/wiki/Category:Articles_with_short_description", "")); // tools2 #28
}

test "rerank: junk and duplicates out, two a site, the relevant and dated first" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const hits = try @import("ddg.zig").parse(a, @embedFile("testdata/web/ddg_llm.html"), 30);
    const r = try rerank(a, hits, "newest large language model research", 10);
    try std.testing.expectEqual(@as(usize, 3), r.junk);
    for (r.hits) |h| try std.testing.expect(!junk(h.url, h.title));
    var research: usize = 0;
    var wiki: usize = 0;
    for (r.hits) |h| {
        research += @intFromBool(std.mem.indexOf(u8, h.url, "research.example.org") != null);
        wiki += @intFromBool(std.mem.indexOf(u8, h.url, "wikipedia") != null);
    }
    try std.testing.expectEqual(@as(usize, 2), research);
    try std.testing.expectEqual(@as(usize, 1), wiki); // #History is the same page
    try std.testing.expect(std.mem.indexOf(u8, r.hits[r.hits.len - 1].url, "blog.example.net") != null); // a home page last
    // only junk: it comes back rather than nothing
    const only = try rerank(a, hits[2..5], "llm", 5);
    try std.testing.expectEqual(@as(usize, 3), only.hits.len);
}
