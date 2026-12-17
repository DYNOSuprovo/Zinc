//! Search while thinking: one speculative web_search in the background, started when
//! thinking (or the user's typed words) names a likely query with a quote. The hits
//! live here; webtools.webSearch takes them only if its query matches, else they are
//! dropped and it searches for itself. Nothing reaches the model beyond the real
//! call's own result. Inert unless wired: Env.prefetch must be set (loop arms it
//! then; owner setting off by default). No thread, no join when unset.
const std = @import("std");
const chain = @import("chain.zig");
const engines = @import("engines.zig");
const ddg = @import("ddg.zig");
const web = @import("web.zig");

pub const max_query = 512;

const cues = [_][]const u8{
    "search for",     "searching for", "search the web for", "search online for",
    "look up",        "looking up",    "google",             "i need to search",
    "let me search",  "i'll search",   "i will search",      "i should search",
    "need to search", "web search",    "search:",
};

/// A likely query: a quoted phrase just after a search cue ("search for \"...\"").
/// Quotes only — unquoted prose often is not the query, and anything fired is a
/// real request. Into `buf`; null when none.
pub fn detect(buf: []u8, s: []const u8) ?[]const u8 {
    var i: usize = 0;
    while (i < s.len) {
        const q = std.mem.indexOfAnyPos(u8, s, i, "\"'`") orelse {
            const open = std.mem.indexOfPos(u8, s, i, "\u{201c}") orelse return null;
            if (std.mem.indexOfPos(u8, s, open + 3, "\u{201d}")) |end| {
                const phrase = std.mem.trim(u8, s[open + 3 .. end], " \t\r\n");
                if (phrase.len >= 2 and phrase.len <= buf.len and afterCue(s[0..open])) {
                    @memcpy(buf[0..phrase.len], phrase);
                    return buf[0..phrase.len];
                }
                i = end + 3;
                continue;
            }
            return null;
        };
        if (s[q] == '\'' and q > 0 and std.ascii.isAlphanumeric(s[q - 1])) { // inside a word
            i = q + 1;
            continue;
        }
        const end = std.mem.indexOfScalarPos(u8, s, q + 1, s[q]) orelse {
            i = q + 1;
            continue;
        };
        const phrase = std.mem.trim(u8, s[q + 1 .. end], " \t\r\n");
        if (phrase.len >= 2 and phrase.len <= buf.len and afterCue(s[0..q])) {
            @memcpy(buf[0..phrase.len], phrase);
            return buf[0..phrase.len];
        }
        i = end + 1;
    }
    return null;
}

fn afterCue(before0: []const u8) bool {
    const before = before0[@max(0, before0.len -| 48)..];
    var lo: [96]u8 = undefined;
    const lw = std.ascii.lowerString(&lo, before[0..@min(before.len, lo.len)]);
    const w = lw[0..@min(lw.len, before.len)];
    for (cues) |c| {
        var pos: usize = 0;
        while (std.mem.indexOfPos(u8, w, pos, c)) |at| {
            if (at == 0 or !std.ascii.isAlphanumeric(w[at - 1])) return true;
            pos = at + 1;
        }
    }
    return false;
}

/// The user's typed words as a look-up: a quoted phrase after a cue, or a short
/// "search for X". No whole-message path (it could carry file text).
pub fn fromUser(buf: []u8, msg: []const u8) ?[]const u8 {
    if (detect(buf, msg)) |q| return q;
    const t = std.mem.trim(u8, msg, " \t\r\n");
    if (t.len == 0 or t.len > buf.len) return null;
    var lo: [96]u8 = undefined;
    const lw = std.ascii.lowerString(&lo, t[0..@min(t.len, lo.len)]);
    for ([_][]const u8{ "search for ", "search ", "look up ", "google ", "find out " }) |p|
        if (std.ascii.startsWithIgnoreCase(lw, p)) {
            const rest = std.mem.trim(u8, t[p.len..], " \t\r\n\"'`");
            if (rest.len >= 3) {
                @memcpy(buf[0..rest.len], rest);
                return buf[0..rest.len];
            }
            return null;
        };
    return null;
}

/// Close enough to use: lower-cased token sets — one inside the other (with at
/// least two tokens in the smaller), or Jaccard at least a half.
pub fn matches(a: []const u8, b: []const u8) bool {
    var ta: [32][]const u8 = undefined;
    var tb: [32][]const u8 = undefined;
    const na = tokens(&ta, a);
    const nb = tokens(&tb, b);
    if (na == 0 or nb == 0) return false;
    var both: usize = 0;
    for (ta[0..na]) |x| for (tb[0..nb]) |y| if (std.ascii.eqlIgnoreCase(x, y)) {
        both += 1;
        break;
    };
    if ((both == na or both == nb) and @min(na, nb) >= 2) return true;
    return both * 2 >= na + nb - both;
}

fn tokens(out: *[32][]const u8, s: []const u8) usize {
    var n: usize = 0;
    var it = std.mem.tokenizeAny(u8, s, " \t\r\n\"'`,.:;!?()[]{}<>|/\\_-");
    while (it.next()) |w| {
        if (n >= out.len) break;
        out[n] = w;
        n += 1;
    }
    return n;
}

pub const Prefetch = struct {
    /// One speculative search per turn, fired at most once.
    mu: std.Io.Mutex = .init,
    started: bool = false,
    fired: usize = 0,
    done: std.atomic.Value(bool) = .init(false),
    query: [max_query]u8 = undefined,
    query_len: usize = 0,
    hits: []ddg.Hit = &.{},
    engine: []const u8 = "",
    note: []const u8 = "",
    status: u16 = 0,
    arena: ?std.heap.ArenaAllocator = null,
    thread: ?std.Thread = null,
    /// Joinable worker, once its thread handle was handed to join/detach.
    thread_live: bool = false,
    io: ?std.Io = null,
    gpa: ?std.mem.Allocator = null,
    enabled: bool = true,
    /// Domain rules for the fired query (site: filters), empty: none.
    domains: @import("domains.zig").Domains = .{},
    /// Waste guard: once fired this turn (reset only at the turn's start), never again,
    /// even after a take() spent it.
    spent: bool = false,
    /// Tests: replaces chain.search (fake engine); null: the real chain.
    search_fn: ?*const fn (a: std.mem.Allocator, io: std.Io, cfg: engines.Config, o: web.Options, q: []const u8, recency: ?engines.Recency) anyerror!engines.Found = null,

    pub fn reset(p: *Prefetch) void {
        p.join();
        const keep = .{ .gpa = p.gpa, .enabled = p.enabled, .search_fn = p.search_fn, .domains = p.domains };
        p.* = .{ .gpa = keep.gpa, .enabled = keep.enabled, .search_fn = keep.search_fn, .domains = keep.domains };
    }

    /// Fire the one speculative search for `q` in the background; true when fired.
    pub fn fire(p: *Prefetch, io: std.Io, cfg: engines.Config, o: web.Options, q: []const u8) bool {
        if (!p.enabled) return false;
        const qq = std.mem.trim(u8, q, " \t\r\n\"'`");
        if (qq.len == 0 or qq.len > p.query.len) return false;
        p.mu.lockUncancelable(io);
        defer p.mu.unlock(io);
        if (p.started or p.spent) return false;
        p.started = true;
        p.spent = true;
        p.fired += 1;
        p.io = io;
        @memcpy(p.query[0..qq.len], qq);
        p.query_len = qq.len;
        p.done.store(false, .release);
        p.thread = std.Thread.spawn(.{}, worker, .{ p, cfg, o }) catch {
            p.started = false;
            p.spent = false;
            p.fired -= 1;
            p.query_len = 0;
            return false;
        };
        p.thread_live = true;
        return true;
    }

    fn worker(p: *Prefetch, cfg: engines.Config, o: web.Options) void {
        const io = p.io orelse return;
        const gpa = p.gpa orelse return;
        var ar = std.heap.ArenaAllocator.init(gpa);
        const a = ar.allocator();
        const q0 = a.dupe(u8, p.query[0..p.query_len]) catch {
            ar.deinit();
            return;
        };
        const q = if (p.domains.empty()) q0 else (p.domains.query(a, q0) catch q0);
        const f = if (p.search_fn) |s| s(a, io, cfg, o, q, null) catch engines.Found{ .hits = &.{}, .engine = "", .status = 503 } else chain.search(a, io, cfg, o, q, null) catch engines.Found{ .hits = &.{}, .engine = "", .status = 503 };
        p.mu.lockUncancelable(io);
        defer p.mu.unlock(io);
        if (!p.started or p.query_len == 0) {
            ar.deinit();
            return;
        } // discarded in flight
        if (p.arena) |*old| old.deinit();
        p.arena = ar;
        p.hits = f.hits;
        p.engine = f.engine;
        p.note = f.note;
        p.status = f.status;
        p.done.store(true, .release);
    }

    /// Wait up to `timeout_ms` for it, then (copied into `a`) hand over the hits when
    /// `q` matches the fired query. Either way the prefetch is spent: a later call
    /// searches itself, and the hit arena is freed.
    pub fn take(p: *Prefetch, a: std.mem.Allocator, io: std.Io, q: []const u8, timeout_ms: u64, domains: @import("domains.zig").Domains) !?engines.Found {
        p.mu.lockUncancelable(io);
        const any = p.started;
        p.mu.unlock(io);
        if (!any) return null;
        var waited: u64 = 0;
        while (!p.done.load(.acquire) and waited < timeout_ms) : (waited += 5)
            std.Io.sleep(io, .fromMilliseconds(5), .awake) catch {};
        if (!p.done.load(.acquire)) return null;
        p.mu.lockUncancelable(io);
        defer p.mu.unlock(io);
        const hit = p.started and p.query_len > 0 and p.done.load(.acquire) and p.status == 200 and matches(p.query[0..p.query_len], q);
        var out: ?engines.Found = null;
        if (hit) {
            var hs = try a.alloc(ddg.Hit, p.hits.len);
            var k: usize = 0;
            for (p.hits) |h| {
                if (!domains.empty() and !domains.allows(h.url, false)) continue;
                hs[k] = .{ .title = try a.dupe(u8, h.title), .url = try a.dupe(u8, h.url), .snippet = try a.dupe(u8, h.snippet), .date = try a.dupe(u8, h.date) };
                k += 1;
            }
            hs = hs[0..k];
            // every hit refused by the domain rules: a miss, so the caller really searches
            if (k > 0 or p.hits.len == 0) out = .{ .hits = hs, .engine = try a.dupe(u8, p.engine), .status = p.status, .note = try a.dupe(u8, p.note) };
        }
        p.started = false;
        p.query_len = 0;
        p.hits = &.{};
        p.engine = "";
        p.note = "";
        p.status = 0;
        p.done.store(false, .release);
        if (p.arena) |*ar| {
            ar.deinit();
            p.arena = null;
        }
        return out;
    }

    /// Join the worker and drop everything. Call before the allocator goes away.
    pub fn join(p: *Prefetch) void {
        if (p.thread_live) {
            if (p.thread) |t| {
                t.join();
                p.thread = null;
            }
            p.thread_live = false;
        }
        if (p.arena) |*ar| {
            ar.deinit();
            p.arena = null;
        }
        p.started = false;
        p.query_len = 0;
        p.hits = &.{};
        p.done.store(false, .release);
    }
};

test "detector: only a quoted query after a search cue fires" {
    var buf: [max_query]u8 = undefined;
    try std.testing.expectEqualStrings("zig 0.14 release notes", detect(&buf, "Let me search for \"zig 0.14 release notes\" now.") orelse return error.NoQuery);
    try std.testing.expectEqualStrings("llm research", detect(&buf, "I should look up 'llm research' first.") orelse return error.NoQuery);
    try std.testing.expect(detect(&buf, "the word \"hello\" is nice") == null);
    try std.testing.expect(detect(&buf, "search for the fox in the forest") == null);
    try std.testing.expectEqualStrings("latest zig", detect(&buf, "Searching for \u{201c}latest zig\u{201d}.") orelse return error.NoQuery);
    try std.testing.expectEqualStrings("Rust borrow checker", fromUser(&buf, "search for Rust borrow checker") orelse return error.NoQuery);
    try std.testing.expect(fromUser(&buf, "tell me a story about a fox") == null);
    // no whole-message path: news words alone never fire the whole text
    try std.testing.expect(fromUser(&buf, "what is the latest news today about SECRET") == null);
    try std.testing.expect(fromUser(&buf, "[Attached file notes.txt]\nlatest SECRETFILETEXT") == null);
    try std.testing.expect(matches("zig 0.14 release notes", "zig 0.14 release notes"));
    try std.testing.expect(matches("zig release notes", "zig 0.14 release notes"));
    try std.testing.expect(!matches("zig release notes", "python packed arrays"));
    try std.testing.expect(!matches("llm", "llm research breakthroughs"));
    try std.testing.expect(matches("llm research", "llm research breakthroughs"));
}

test "prefetch stress: repeated fire/take/join frees the arena once" {
    const Fake = struct {
        fn search(a: std.mem.Allocator, _: std.Io, _: engines.Config, _: web.Options, _: []const u8, _: ?engines.Recency) anyerror!engines.Found {
            const hs = try a.alloc(ddg.Hit, 1);
            hs[0] = .{ .title = "T", .url = "https://example.org/a", .snippet = "s" };
            return .{ .hits = hs, .engine = "fake", .status = 200 };
        }
    };
    for (0..2000) |i| {
        var p: Prefetch = .{ .gpa = std.testing.allocator, .search_fn = Fake.search };
        defer p.join();
        try std.testing.expect(p.fire(std.testing.io, .{}, .{}, "zig release notes"));
        var ar = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer ar.deinit();
        _ = try p.take(ar.allocator(), std.testing.io, "zig release notes", if (i % 3 == 0) 0 else 3000, .{});
        p.join();
    }
}

test "take: hits the domain rules all refuse are a miss, not an empty success (tools2 #27)" {
    const Fake = struct {
        fn search(a: std.mem.Allocator, _: std.Io, _: engines.Config, _: web.Options, _: []const u8, _: ?engines.Recency) anyerror!engines.Found {
            const hs = try a.alloc(ddg.Hit, 1);
            hs[0] = .{ .title = "T", .url = "https://example.org/a", .snippet = "s" };
            return .{ .hits = hs, .engine = "fake", .status = 200 };
        }
    };
    var p: Prefetch = .{ .gpa = std.testing.allocator, .search_fn = Fake.search };
    defer p.join();
    try std.testing.expect(p.fire(std.testing.io, .{}, .{}, "zig release notes"));
    var ar = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer ar.deinit();
    const allowed: []const []const u8 = &.{"other.com"};
    try std.testing.expect((try p.take(ar.allocator(), std.testing.io, "zig release notes", 3000, .{ .allowed = allowed })) == null);
}
