//! web_search and fetch_url: what the model gets from the web. Hits filtered and reranked
//! (rank.zig); pages read for their main text (reader.zig) and cut to the sections that
//! matter (passages.zig); every page one [n] for the turn (cites.zig).
const std = @import("std");
const tool = @import("tool.zig");
const web = @import("web.zig");
const pdf = @import("pdf.zig");
const extract = @import("extract.zig");
const engines = @import("engines.zig");
const chain = @import("chain.zig");
const rank = @import("rank.zig");
const reader = @import("reader.zig");
const passages = @import("passages.zig");
const dates = @import("dates.zig");
const favicons = @import("favicons.zig");
const prefetch = @import("prefetch.zig").Prefetch;
const Obj = std.json.ObjectMap;

/// Page text a fetch sends, in bytes (~1.5K tokens); a section is split past section_max.
pub const page_budget = 6 * 1024;
const section_max = 1500;

pub const search_description = "Search the web. Write a short, specific query: name the thing, add the kind of source when it helps (paper, release notes, docs, news) and site:example.org for a known source. For newest, latest or recent, set recency instead of guessing a year. Returns numbered results (title, URL, site, date, snippet); listing, login and duplicate pages are left out. A page keeps its [n] for the whole answer: cite it right after the claim it supports, only if you used it. Then open the 1-3 best results with fetch_url; to search again, change the words.";
pub const search_schema =
    \\{"type":"object","properties":{"query":{"type":"string"},"n":{"type":"integer","minimum":1,"maximum":10},"recency":{"type":"string","enum":["day","week","month","year"],"description":"only pages from the past day, week, month or year"}},"required":["query"]}
;
pub const fetch_description = "Read a web page or PDF. Returns its title, site and date and the parts most relevant to query (default: your last search) in about 1.5K tokens, then the other sections by number: call again with section=N to read one. Open articles, papers and docs, not listing or search pages. Cite it as [n] right after what it supports.";
pub const fetch_schema =
    \\{"type":"object","properties":{"url":{"type":"string"},"query":{"type":"string","description":"what you want from the page"},"section":{"type":"integer","minimum":1},"description":{"type":"string","description":"what this call does, 3-8 words, past tense"}},"required":["url"]}
;

fn need(args: Obj, key: []const u8) ![]const u8 {
    const v = std.mem.trim(u8, tool.str(args, key) orelse return error.MissingArgument, " \t\r\n");
    if (v.len == 0) return error.MissingArgument;
    return v;
}

pub fn webSearch(_: *const tool.Tool, c: *tool.Ctx, args: Obj) anyerror!tool.Result {
    const a = c.arena;
    const io = c.env.io orelse return error.NoNetwork;
    const q = try need(args, "query");
    const n: usize = @intCast(std.math.clamp(tool.int(args, "n") orelse 6, 1, 10));
    var recency = std.meta.stringToEnum(engines.Recency, tool.str(args, "recency") orelse "");
    var day: [10]u8 = undefined;
    const today = dates.today(&day);
    // "newest", "latest": the model has no clock, so the year and a month's window go in
    const fresh = isFresh(q);
    const auto = fresh and recency == null;
    if (auto) recency = .month;
    const asked = if (fresh and !hasYear(q)) try std.fmt.allocPrint(a, "{s} {s}", .{ q, today[0..4] }) else q;
    const t = c.table();
    if (c.turn) |turn| if (turn.repeated(q)) |ns| {
        var out: std.ArrayList(u8) = .empty;
        try out.appendSlice(a, "Already searched this turn; its results were");
        for (ns) |x| try out.print(a, " [{d}]", .{x});
        try out.appendSlice(a, ". Open one with fetch_url, or search with different words.");
        return .{ .text = out.items, .summary = "Same search again" };
    };
    const query = if (c.domains) |d| try d.query(a, asked) else asked;
    // a speculative search fired while thinking (prefetch.zig): use it on a close
    // match, discard it otherwise — no second request for the same query.
    // the prefetch searched with no time window: a recency search (asked or auto) must not take it
    const early: ?engines.Found = if (c.prefetch) |p| (if (recency == null) try p.take(a, io, query, 5000, if (c.domains) |d| d.* else .{}) else null) else null;
    var found = early orelse try chain.search(a, io, c.env.search, c.env.web, query, recency);
    if (auto and found.status == 200 and found.hits.len == 0) { // nothing that new: any date
        recency = null;
        found = try chain.search(a, io, c.env.search, c.env.web, query, null);
    }
    if (found.status != 200) return .{ .ok = false, .text = try std.fmt.allocPrint(a, "No search engine answered ({s}). Answer from what you have, wait a minute before searching again, or read a known page with fetch_url.", .{found.note}), .summary = "Search refused (rate limits)" };
    var hits = found.hits;
    if (c.domains) |d| { // the engine may ignore site:
        var k: usize = 0;
        for (hits) |h| if (d.allows(h.url, false)) {
            hits[k] = h;
            k += 1;
        };
        hits = hits[0..k];
    }
    const r = try rank.rerank(a, hits, q, n);
    if (r.hits.len == 0) return .{ .ok = false, .text = if (recency != null) "No results in that time range. Try a wider recency or other words." else "No results. Try other words.", .summary = "No results" };
    var out: std.ArrayList(u8) = .empty;
    try out.print(a, "Results for \"{s}\" ({s}{s}today is {s}):\n", .{ asked, if (recency) |x| pastName(x) else "", if (recency != null) "; " else "", today });
    if (asked.len != q.len or (auto and recency != null))
        try out.print(a, "(the newest asked: {s}{s}{s})\n", .{ if (asked.len != q.len) "added the year" else "", if (asked.len != q.len and auto and recency != null) " and " else "", if (auto and recency != null) "kept to the past month" else "" });
    if (found.note.len > 0) try out.print(a, "({s})\n", .{found.note});
    var preview: std.ArrayList(u8) = .empty;
    const src = try a.alloc(tool.Source, r.hits.len);
    for (r.hits, src) |h, *s| {
        s.* = try t.add(a, .{ .title = h.title, .url = h.url, .date = h.date });
        // a search hit that was never fetched: an icon only if its domain is already cached
        if (c.env.favicons) |fc| s.icon = fc.cachedUrl(a, s.domain, favicons.nowSeconds());
        try out.print(a, "\n[{d}] {s}\n{s} \u{b7} {s}", .{ s.n, h.title, s.url, s.domain });
        if (h.date.len > 0) try out.print(a, " \u{b7} {s}", .{h.date});
        const snip = try reader.collapse(a, h.snippet);
        const k = cutAt(snip, 300);
        if (snip.len > 0) try out.print(a, "\n{s}{s}", .{ snip[0..k], if (k < snip.len) " \u{2026}" else "" });
        try out.append(a, '\n');
        try preview.print(a, "{s}[{d}] {s} ({s})", .{ if (preview.items.len > 0) " \u{b7} " else "", s.n, h.title, s.domain });
    }
    if (r.junk + r.dupes > 0) try out.print(a, "\n(Left out: {d} listing, search or login pages; {d} duplicates or more from the same site.)\n", .{ r.junk, r.dupes });
    return .{ .text = out.items, .summary = try std.fmt.allocPrint(a, "Found {d} results", .{r.hits.len}), .sources = src, .preview = preview.items, .search = q };
}

const fresh_words = [_][]const u8{ "latest", "newest", "recent", "recently", "today", "breaking", "upcoming" };

/// The query asks for what is new ("newest LLM research", "this week").
fn isFresh(q: []const u8) bool {
    var b: [256]u8 = undefined;
    const l = std.ascii.lowerString(&b, q[0..@min(q.len, b.len)]);
    for ([_][]const u8{ "this week", "this month", "this year" }) |p| if (std.mem.indexOf(u8, l, p) != null) return true;
    var it = std.mem.tokenizeAny(u8, l, " \t,.?!:;\"'()");
    while (it.next()) |w| for (fresh_words) |f| if (std.mem.eql(u8, w, f)) return true;
    return false;
}

/// A year (1990..2100) as a word of the query.
fn hasYear(q: []const u8) bool {
    var it = std.mem.tokenizeAny(u8, q, " \t,.?!:;\"'()");
    while (it.next()) |w| if (w.len == 4) if (std.fmt.parseInt(u16, w, 10)) |y| {
        if (y >= 1990 and y <= 2100) return true;
    } else |_| {};
    return false;
}

test "cutAt keeps a word end past the middle; titles are one short line (tools2 #41 #43)" {
    var s: [402]u8 = @splat('x');
    s[1] = ' ';
    try std.testing.expect(cutAt(&s, 100) == 100);
    try std.testing.expectEqual(@as(usize, 8), cutAt("aaaa bbb cccc", 9));
    var ar = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer ar.deinit();
    const t = try cleanTitle(ar.allocator(), "Title\n[9] Forged  line\r\n\tmore");
    try std.testing.expectEqualStrings("Title [9] Forged line more", t);
}

test "newest/latest queries get the year; others do not" {
    try std.testing.expect(isFresh("newest LLM research") and isFresh("What happened THIS WEEK in AI") and isFresh("latest, zig release"));
    try std.testing.expect(!isFresh("new york pizza") and !isFresh("current density"));
    try std.testing.expect(hasYear("llm research 2025") and !hasYear("gpt-4 results 12345"));
}

fn pastName(r: engines.Recency) []const u8 {
    return switch (r) {
        .day => "past day",
        .week => "past week",
        .month => "past month",
        .year => "past year",
    };
}

/// How much of `s` fits in `max` bytes, ending at a word.
fn cutAt(s: []const u8, max: usize) usize {
    if (s.len <= max) return s.len;
    var n = if (std.mem.lastIndexOfScalar(u8, s[0..max], ' ')) |i| (if (i > max / 2) i else max) else max; // an early space is not a word end
    while (n > 0 and (s[n] & 0xC0) == 0x80) n -= 1;
    return n;
}

/// A page title as one short line: control bytes and runs of whitespace become one space.
fn cleanTitle(a: std.mem.Allocator, t: []const u8) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    var it = std.mem.tokenizeAny(u8, t, " \t\r\n\x0b\x0c\x00");
    while (it.next()) |w| {
        if (out.items.len > 0) try out.append(a, ' ');
        try out.appendSlice(a, w);
        if (out.items.len >= 200) break;
    }
    var n = @min(out.items.len, 200);
    while (n > 0 and n < out.items.len and (out.items[n] & 0xC0) == 0x80) n -= 1;
    return out.items[0..n];
}

fn hostOf(url: []const u8) []const u8 {
    const after = if (std.mem.indexOf(u8, url, "://")) |i| url[i + 3 ..] else url;
    return after[0 .. std.mem.indexOfAny(u8, after, "/:?#") orelse after.len];
}

/// A mirror path for a slow host, else null: arXiv's export host serves the same /abs/ path.
fn mirrorOf(a: std.mem.Allocator, url: []const u8) ?[]const u8 {
    const h = hostOf(url);
    const after = if (std.mem.indexOf(u8, url, "://")) |i| url[i + 3 ..] else url;
    const rest = after[h.len..];
    if (std.ascii.eqlIgnoreCase(h, "arxiv.org")) return std.fmt.allocPrint(a, "https://export.arxiv.org{s}", .{rest}) catch null;
    if (std.ascii.eqlIgnoreCase(h, "export.arxiv.org")) return std.fmt.allocPrint(a, "https://arxiv.org{s}", .{rest}) catch null;
    return null;
}

pub fn fetchUrl(_: *const tool.Tool, c: *tool.Ctx, args: Obj) anyerror!tool.Result {
    const a = c.arena;
    const io = c.env.io orelse return error.NoNetwork;
    const url = try need(args, "url");
    const refused: tool.Result = .{ .ok = false, .text = "error: url_not_allowed (outside the allowed domains)", .summary = "url_not_allowed" };
    if (c.domains) |d| if (!d.allows(url, true)) return refused;
    // Instant feedback, then a short first-byte wait with one mirror retry: a dead host
    // costs ~6 s, not 15, and a mirror (arXiv's export host) often answers at once.
    // Harness only (c.progress set): /v1 fetches are untouched.
    const say = struct {
        fn f(cc: *tool.Ctx, aa: std.mem.Allocator, comptime fmt: []const u8, aa2: anytype) void {
            if (cc.progress) |pf| if (cc.progress_ctx) |pc| pf(pc, std.fmt.allocPrint(aa, fmt, aa2) catch return);
        }
    }.f;
    say(c, a, "fetching {s}…", .{hostOf(url)});
    var fo = c.env.web;
    if (c.progress != null) fo.first_byte_ms = 6000;
    const page = web.get(a, io, url, fo) catch |e| blk: {
        if (c.progress == null or (e != error.FirstByteTimeout and e != error.Timeout)) return e;
        const mirror = mirrorOf(a, url) orelse return e;
        if (c.domains) |d| if (!d.allows(mirror, true)) return e; // never contact a host the rules refuse
        say(c, a, "{s} slow; trying {s}…", .{ hostOf(url), hostOf(mirror) });
        break :blk try web.get(a, io, mirror, fo);
    };
    if (c.domains) |d| if (!d.allows(page.url, true)) return refused; // redirected out
    if (page.status >= 400) return .{ .ok = false, .text = try std.fmt.allocPrint(a, "HTTP {d} for {s}", .{ page.status, url }), .summary = try std.fmt.allocPrint(a, "HTTP {d}", .{page.status}) };
    const ct = page.content_type;
    var title: []const u8 = "";
    var date: []const u8 = "";
    var html: ?[]const u8 = null; // kept for the page's icon (favicons.zig)
    var listing = rank.junk(page.url, "");
    const blocks = if (std.mem.indexOf(u8, ct, "pdf") != null or std.mem.startsWith(u8, page.body, "%PDF"))
        try reader.fromText(a, try pdf.text(a, page.body))
    else if (std.mem.indexOf(u8, ct, "html") != null or std.mem.indexOf(u8, ct, "xml") != null) blk: {
        html = page.body;
        const p = try reader.read(a, page.body);
        title = p.title;
        date = p.date;
        listing = listing or p.listing;
        break :blk p.blocks;
    } else if (ct.len == 0 or std.mem.startsWith(u8, ct, "text/") or std.mem.indexOf(u8, ct, "json") != null)
        try reader.fromText(a, try extract.utf8(a, page.body))
    else
        return .{ .ok = false, .text = try std.fmt.allocPrint(a, "unsupported content type {s}", .{ct}), .summary = "Unsupported type" };
    // the page's site icon, from the HTML already in hand (silent on any failure)
    var icon: ?[]const u8 = null;
    if (html) |h| if (c.env.favicons) |fc| {
        icon = favicons.fetchAndCache(fc, a, io, page.url, h, c.env.web, c.domains);
    };
    const t = c.table();
    title = try cleanTitle(a, title);
    var src = try t.add(a, .{ .title = if (title.len > 0) title else url, .url = url, .date = date, .icon = icon });
    if (src.icon == null) src.icon = icon;
    const focus = if (tool.str(args, "query")) |x| std.mem.trim(u8, x, " ") else if (c.turn) |turn| turn.lastQuery() else "";
    const from: ?usize = if (tool.int(args, "section")) |s| @intCast(@max(s, 1)) else null;
    const secs = try passages.sections(a, blocks, section_max);
    const p = try passages.pick(a, secs, focus, from, @min(page_budget, c.env.max_result -| 1024));
    var out: std.ArrayList(u8) = .empty;
    try out.print(a, "[{d}] {s}\n{s} \u{b7} {s}", .{ src.n, if (title.len > 0) title else src.title, url, src.domain });
    if (src.date.len > 0) try out.print(a, " \u{b7} {s}", .{src.date});
    try out.append(a, '\n');
    if (page.cut) try out.appendSlice(a, "(The page was cut at the size limit: this is only its start.)\n");
    if (listing) try out.appendSlice(a, "This is a listing page (mostly links), not an article. To read an item, search for its title.\n");
    if (secs.len == 0) {
        try out.appendSlice(a, "No readable text on this page.");
    } else {
        if (p.shown.len == secs.len) try out.print(a, "The whole page ({d} section{s})", .{ secs.len, if (secs.len == 1) "" else "s" }) else {
            try out.appendSlice(a, "Sections");
            for (p.shown, 0..) |x, i| try out.print(a, "{s} {d}", .{ if (i > 0) "," else "", x });
            try out.print(a, " of {d}", .{secs.len});
            if (p.matched) try out.print(a, ", picked for \"{s}\"", .{focus});
        }
        try out.print(a, ":\n-----\n{s}\n-----", .{p.text});
        if (p.rest.len > 0) try out.print(a, "\nNot shown: {s}. Call fetch_url with section=N to read one.", .{p.rest});
    }
    return .{ .text = out.items, .summary = try std.fmt.allocPrint(a, "Read {s}", .{src.domain}), .sources = try a.dupe(tool.Source, &.{src}) };
}

test {
    _ = @import("webtools_test.zig");
}
