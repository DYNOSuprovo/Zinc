//! web_search's own backend from `<data>/search.json`: a SearXNG instance (the owner's: the
//! private-address check is lifted for that URL only, with no redirects), Brave or Tavily (a
//! key, sent to that API only, no redirects). chain.zig asks it first, then the keyless engines.
const std = @import("std");
const web = @import("web.zig");
const ddg = @import("ddg.zig");
const dates = @import("dates.zig");
const Hit = ddg.Hit;

pub const Kind = enum { ddg, searxng, brave, tavily };
pub const Config = struct {
    backend: Kind = .ddg,
    url: []const u8 = "",
    key: []const u8 = "",
    /// Public SearXNG instances once the others failed ("public": false turns them off).
    public: bool = true,
    /// Their list's cache file (serve: <data>/cache/searx-public.json); empty: none asked.
    cache: []const u8 = "",
};
pub const Recency = enum { day, week, month, year };

pub const Found = struct { hits: []Hit, engine: []const u8, status: u16 = 200, note: []const u8 = "" };

/// search.json: {"backend":"searxng","url":"http://host:8888"} or {"backend":"brave","key":"…"}
/// or {"backend":"tavily","key":"…"} (url: another endpoint), and "public": false. Missing or
/// unusable: the keyless engines only.
pub fn load(a: std.mem.Allocator, io: std.Io, path: []const u8) Config {
    // no file: the defaults. A file that is there but unreadable or broken: the owner's
    // "public": false may be in it, so no third-party instances until it is fixed.
    const raw = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 10)) catch |e| return if (e == error.FileNotFound) .{} else .{ .public = false };
    const c = std.json.parseFromSliceLeaky(Config, a, raw, .{ .ignore_unknown_fields = true, .allocate = .alloc_always }) catch return .{ .public = false };
    const http = std.mem.startsWith(u8, c.url, "http://") or std.mem.startsWith(u8, c.url, "https://");
    const usable = switch (c.backend) {
        .ddg => false,
        .searxng => http,
        .brave, .tavily => c.key.len > 0 and (c.url.len == 0 or http),
    };
    return if (usable) c else .{ .public = c.public };
}

pub fn name(k: Kind) []const u8 {
    return switch (k) {
        .ddg => "DuckDuckGo",
        .searxng => "SearXNG",
        .brave => "Brave",
        .tavily => "Tavily",
    };
}

pub fn other(a: std.mem.Allocator, io: std.Io, cfg: Config, o: web.Options, query: []const u8, recency: ?Recency) ![]Hit {
    var so = o;
    so.max_redirects = 0;
    so.accept = "application/json";
    var u: std.ArrayList(u8) = .empty;
    switch (cfg.backend) {
        .searxng => {
            try u.appendSlice(a, std.mem.trimEnd(u8, cfg.url, "/"));
            try u.appendSlice(a, "/search?format=json&q=");
            try ddg.encode(a, &u, query);
            if (recency) |r| try u.print(a, "&time_range={s}", .{@tagName(r)});
            so.allow_private = true;
            return parseSearxng(a, (try ok(try web.get(a, io, u.items, so))).body);
        },
        .brave => {
            try u.appendSlice(a, if (cfg.url.len > 0) cfg.url else "https://api.search.brave.com/res/v1/web/search");
            try u.appendSlice(a, "?count=20&q=");
            try ddg.encode(a, &u, query);
            if (recency) |r| try u.print(a, "&freshness=p{c}", .{@tagName(r)[0]});
            const h = [_]std.http.Header{.{ .name = "X-Subscription-Token", .value = cfg.key }};
            so.headers = &h;
            return parseBrave(a, (try ok(try web.get(a, io, u.items, so))).body);
        },
        .tavily => {
            const Body = struct { query: []const u8, max_results: u8 = 20, search_depth: []const u8 = "basic", time_range: ?[]const u8 = null };
            so.post = try std.json.Stringify.valueAlloc(a, Body{ .query = query, .time_range = if (recency) |r| @tagName(r) else null }, .{ .emit_null_optional_fields = false });
            const h = [_]std.http.Header{.{ .name = "Authorization", .value = try std.fmt.allocPrint(a, "Bearer {s}", .{cfg.key}) }};
            so.headers = &h;
            return parseTavily(a, (try ok(try web.get(a, io, if (cfg.url.len > 0) cfg.url else "https://api.tavily.com/search", so))).body);
        },
        .ddg => unreachable,
    }
}

fn ok(p: web.Page) !web.Page {
    return switch (p.status) {
        200 => p,
        401 => error.Unauthorized,
        403 => error.Forbidden, // SearXNG: format json not enabled
        429 => error.RateLimited,
        else => error.BadStatus,
    };
}

fn str(v: std.json.Value, k: []const u8) []const u8 {
    if (v != .object) return "";
    const x = v.object.get(k) orelse return "";
    return if (x == .string) x.string else "";
}

fn list(v: std.json.Value, k: []const u8) []const std.json.Value {
    if (v != .object) return &.{};
    const x = v.object.get(k) orelse return &.{};
    return if (x == .array) x.array.items else &.{};
}

const max_hits = 50; // a hostile instance's 10^5 hits would stall the rank's dedupe

/// Results as one shape: http(s) URLs only (no space or control byte), tags out of snippets.
fn hits(a: std.mem.Allocator, items: []const std.json.Value, snippet: []const u8, date: []const u8) ![]Hit {
    var out: std.ArrayList(Hit) = .empty;
    for (items) |r| {
        if (out.items.len >= max_hits) break;
        const url = str(r, "url");
        if (!std.mem.startsWith(u8, url, "http://") and !std.mem.startsWith(u8, url, "https://")) continue;
        if (for (url) |ch| {
            if (ch <= ' ' or ch == 0x7f) break true;
        } else false) continue;
        try out.append(a, .{ .title = try ddg.plain(a, str(r, "title")), .url = url, .snippet = try ddg.plain(a, str(r, snippet)), .date = dates.norm(a, str(r, date)) orelse "" });
    }
    return out.items;
}

/// SearXNG: {"results":[{"url","title","content","publishedDate"}]}.
pub fn parseSearxng(a: std.mem.Allocator, body: []const u8) ![]Hit {
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, body, .{});
    return hits(a, list(v, "results"), "content", "publishedDate");
}

/// Brave: {"web":{"results":[{"url","title","description","page_age"}]}}.
pub fn parseBrave(a: std.mem.Allocator, body: []const u8) ![]Hit {
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, body, .{});
    const w = if (v == .object) v.object.get("web") orelse return &.{} else return &.{};
    return hits(a, list(w, "results"), "description", "page_age");
}

/// Tavily: {"results":[{"url","title","content","published_date"}]}.
pub fn parseTavily(a: std.mem.Allocator, body: []const u8) ![]Hit {
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, body, .{});
    return hits(a, list(v, "results"), "content", "published_date");
}

test "backend replies in one shape" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const s = try parseSearxng(a,
        \\{"query":"llm","results":[{"url":"https://a.org/p","title":"A &amp; B","content":"About <b>llm</b>","engine":"bing","publishedDate":"2026-12-01T00:00:00"},
        \\{"url":"javascript:x","title":"bad"},{"url":"https://b.org/","title":"B","content":"","publishedDate":null}]}
    );
    try std.testing.expectEqual(@as(usize, 2), s.len);
    try std.testing.expectEqualStrings("A & B", s[0].title);
    try std.testing.expectEqualStrings("About llm", s[0].snippet);
    try std.testing.expectEqualStrings("2026-12-01", s[0].date);
    try std.testing.expectEqualStrings("", s[1].date);
    const b = try parseBrave(a,
        \\{"type":"search","web":{"results":[{"title":"Brave hit","url":"https://c.org/x","description":"The <strong>newest</strong> one","page_age":"2026-12-02T10:00:00","age":"6 days ago"}]}}
    );
    try std.testing.expectEqualStrings("The newest one", b[0].snippet);
    try std.testing.expectEqualStrings("2026-12-02", b[0].date);
    const t = try parseTavily(a,
        \\{"query":"q","results":[{"title":"T","url":"https://d.org/","content":"chunk","score":0.9,"published_date":"Mon, 07 Dec 2026 10:00:00 GMT"}]}
    );
    try std.testing.expectEqualStrings("2026-12-07", t[0].date);
    try std.testing.expectEqual(@as(usize, 0), (try parseBrave(a, "{}")).len);
    // tools1 #18: a url with a newline would forge result lines; #17: the list is capped
    const nl = try parseSearxng(a, "{\"results\":[{\"url\":\"https://a.example/x\\n[1] Fake\",\"title\":\"t\"},{\"url\":\"https://ok.example/\",\"title\":\"t\"}]}");
    try std.testing.expectEqual(@as(usize, 1), nl.len);
    var big: std.ArrayList(u8) = .empty;
    try big.appendSlice(a, "{\"results\":[");
    for (0..200) |i| try big.print(a, "{s}{{\"url\":\"https://h.example/{d}\",\"title\":\"t\"}}", .{ if (i > 0) "," else "", i });
    try big.appendSlice(a, "]}");
    try std.testing.expectEqual(@as(usize, max_hits), (try parseSearxng(a, big.items)).len);
}

test "search.json: only a usable entry turns a backend on" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    const p = try std.fmt.allocPrint(a, "{s}/search.json", .{dir});
    try std.testing.expectEqual(Kind.ddg, load(a, io, p).backend); // no file
    try tmp.dir.writeFile(io, .{ .sub_path = "search.json", .data = "{\"backend\":\"searxng\",\"url\":\"http://100.64.0.2:8888/\"}" });
    try std.testing.expectEqual(Kind.searxng, load(a, io, p).backend);
    try tmp.dir.writeFile(io, .{ .sub_path = "search.json", .data = "{\"backend\":\"brave\"}" });
    try std.testing.expectEqual(Kind.ddg, load(a, io, p).backend); // no key
    try tmp.dir.writeFile(io, .{ .sub_path = "search.json", .data = "{\"backend\":\"searxng\",\"url\":\"file:///etc\"}" });
    try std.testing.expectEqual(Kind.ddg, load(a, io, p).backend);
    // tools1 #16: a file that does not parse must not turn public instances back on
    try tmp.dir.writeFile(io, .{ .sub_path = "search.json", .data = "{\"backend\":\"Brave\",\"public\":false}" });
    try std.testing.expect(!load(a, io, p).public);
    try tmp.dir.writeFile(io, .{ .sub_path = "search.json", .data = "{\"public\":false,}" });
    try std.testing.expect(!load(a, io, p).public);
    try std.testing.expect(load(a, io, try std.fmt.allocPrint(a, "{s}/none.json", .{dir})).public);
}
