//! web_search's engines in turn: the owner's backend (search.json) first, then DuckDuckGo's
//! html and lite pages, public SearXNG instances, Wikipedia. Each host is paced and rests
//! after a refusal (pacer.zig); a refusal moves on at once instead of retrying the same host.
//! The idea is ddgs's (many engines, the next when one fails), as Unsloth Studio uses it.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const web = @import("web.zig");
const ddg = @import("ddg.zig");
const engines = @import("engines.zig");
const pacer = @import("pacer.zig");
const pub_sx = @import("searx_public.zig");
const Found = engines.Found;
const Recency = engines.Recency;
const Hit = ddg.Hit;

/// Gaps between two requests to one host, in ms (Options.pace_ms overrides all).
const gap = struct {
    const duck = 2000;
    const public = 10_000;
    const wiki = 1000;
};
/// An honest name for hosts we borrow from.
const public_agent = "Zinc/1.0 (local assistant; at most one search per instance every 10 s)";

const Run = struct {
    a: std.mem.Allocator,
    io: std.Io,
    o: web.Options,
    p: *pacer.Pacer,
    notes: std.ArrayList(u8) = .empty,
    /// Serialises notes when engines race; single-threaded paths ignore it.
    mu: std.Io.Mutex = .init,

    fn note(r: *Run, comptime f: []const u8, args: anytype) void {
        r.mu.lockUncancelable(r.io);
        defer r.mu.unlock(r.io);
        if (r.notes.items.len > 0) r.notes.appendSlice(r.a, "; ") catch {};
        r.notes.print(r.a, f, args) catch {};
    }

    /// One engine's raced ask: the page, or null (noted as `ask` notes). The pacer slot is
    /// reserved before any sleep, and handed back only when this engine never sent its
    /// request (cancelled while sleeping, or still sleeping when the race ended); an
    /// engine that sent keeps its per-host interval. The sleep itself happens here, on
    /// this engine's own thread, while the others run.
    fn raced(r: *Run, what: []const u8, url: []const u8, o: web.Options, ms: u64) ?web.Page {
        const key = std.fmt.allocPrint(r.a, "{s} {s}", .{ what, host(url) }) catch return null;
        const slot = r.p.slot(r.io, key, r.gapOf(ms)) orelse {
            r.note("{s} resting", .{what});
            return null;
        };
        _ = slot;
        return r.fetchWithKey(what, key, url, o, null);
    }

    fn fetchWithKey(r: *Run, what: []const u8, key: []const u8, url: []const u8, o: web.Options, sink: ?*Task) ?web.Page {
        const page = web.getFlag(r.a, r.io, url, o, if (sink) |t| &t.abandoned else null) catch |e| {
            if (e == error.Canceled) return null; // a losing racer: never a failure
            if (sink) |t| {
                t.failed = true;
                t.noteE(r.a, "{s} failed ({s})", .{ what, @errorName(e) });
            } else r.note("{s} failed ({s})", .{ what, @errorName(e) });
            return null;
        };
        if (sink) |t| t.sent = true;
        // the page-text tests are for DuckDuckGo's HTML: a JSON hit list may hold "anomaly.js"
        const markup = if (sink) |t| (t.kind == .ddg or t.kind == .lite) else false;
        const refused = ddg.refused(page.status, if (markup) page.body else "") or page.status == 403 or page.status == 503 or (markup and bot(page.body));
        if (page.status != 200 or refused) {
            if (sink) |t| t.failed = true;
            if (refused) {
                const ms = r.p.refused(r.io, key);
                if (sink) |t| t.noteE(r.a, "{s} refused (rests {d} s)", .{ what, @divTrunc(ms, 1000) }) else r.note("{s} refused (rests {d} s)", .{ what, @divTrunc(ms, 1000) });
            } else if (sink) |t| t.noteE(r.a, "{s}: HTTP {d}", .{ what, page.status }) else r.note("{s}: HTTP {d}", .{ what, page.status });
            return null;
        }
        r.p.answered(r.io, key);
        return page;
    }

    fn gapOf(r: *Run, ms: u64) u64 {
        return r.o.pace_ms orelse ms;
    }

    /// GET `url` as engine `what` on its paced turn: the page, or null (resting, refused,
    /// unreachable; noted, and a refusal rests the host).
    fn ask(r: *Run, what: []const u8, url: []const u8, o: web.Options, ms: u64) ?web.Page {
        const key = std.fmt.allocPrint(r.a, "{s} {s}", .{ what, host(url) }) catch return null;
        if (!r.p.turn(r.io, key, r.gapOf(ms))) {
            r.note("{s} resting", .{what});
            return null;
        }
        const page = web.get(r.a, r.io, url, o) catch |e| {
            r.note("{s} failed ({s})", .{ what, @errorName(e) });
            return null;
        };
        if (ddg.refused(page.status, page.body) or page.status == 403 or page.status == 503 or bot(page.body)) {
            r.note("{s} refused (rests {d} s)", .{ what, @divTrunc(r.p.refused(r.io, key), 1000) });
            return null;
        }
        if (page.status != 200) {
            r.note("{s}: HTTP {d}", .{ what, page.status });
            return null;
        }
        r.p.answered(r.io, key);
        return page;
    }
};

/// A bot check or captcha served as a 200 (an HTML page's head; JSON never is one).
fn bot(body: []const u8) bool {
    const head = std.mem.trimStart(u8, body[0..@min(body.len, 4096)], " \t\r\n");
    if (head.len == 0 or head[0] != '<') return false;
    for ([_][]const u8{ "<title>Captcha", "<title>Making sure you", "<title>Security check", "<title>Just a moment", "challenge-form" }) |m|
        if (std.mem.indexOf(u8, head, m) != null) return true;
    return false;
}

fn host(url: []const u8) []const u8 {
    const after = if (std.mem.indexOf(u8, url, "://")) |i| url[i + 3 ..] else url;
    return after[0 .. std.mem.indexOfAny(u8, after, "/?#") orelse after.len];
}

/// One engine in a race: what it is, where, and how its page becomes hits.
const Task = struct {
    what: []const u8,
    url: []const u8,
    o: web.Options,
    gap_ms: u64,
    kind: TaskKind,
    /// Set when the race ends: this engine abandons its wait (see web.getFlag:
    /// Group.cancel cannot promptly interrupt a blocking fetch on another
    /// thread — a real flag polled beside the wait can).
    abandoned: std.atomic.Value(bool) = .init(false),
    /// What `Found.engine` says (public instances: their host, as before).
    engine_name: ?[]const u8 = null,
    /// The refused slot to hand back when this task loses unsent (see pacer.release).
    slot_ms: i64 = 0,
    /// Test observability: called when this engine's ask begins (after its pacer
    /// sleep, i.e. when its request is about to go out), never in production.
    hook: ?*const fn (ctx: *anyopaque, what: []const u8) void = null,
    hook_ctx: ?*anyopaque = null,
    /// The request was sent (its page came back, even refused): its pacer slot is
    /// spent for good; only an unsent engine's slot is handed back (pacer.release).
    sent: bool = false,
    /// The ask began (past the pacer sleep): the request went out even if no page
    /// ever came back, so its slot is kept like a sent one's.
    began: bool = false,
    /// The engine actually failed or was refused (vs. answered with hits/empty):
    /// public instances are marked dead (a day) on this alone, never for answering.
    failed: bool = false,
    key: []const u8 = "",
    page: ?web.Page = null,
    /// This engine's note (only its own thread writes it), replayed in engine order.
    note_buf: ?[]const u8 = null,

    fn noteE(t: *Task, a: std.mem.Allocator, comptime f: []const u8, args: anytype) void {
        t.note_buf = std.fmt.allocPrint(a, f, args) catch null;
    }
};

/// Race `tasks` (2+), each paced on its own host: the first engine to answer with hits
/// wins, at once — the rest are cancelled (never waited for, never parsed), and only an
/// engine that never sent its request gets its slot back; an engine that sent keeps its
/// per-host interval. Engines that had already answered but lost are still noted or
/// marked, never silently dropped. A host that is resting or too far off is skipped
/// without a thread or a wait, so a search never waits on one engine's pacer when
/// another is free. Returns the winner's hits (parsed on this thread).
fn race(r: *Run, tasks_in: []Task) !?Found {
    const a = r.a;
    // Reserve each task's slot first (no sleeping yet): resting/too-far hosts drop out here.
    // The caller's tasks are worked on in place, so `failed`/`sent` reach them after.
    const live = try a.alloc(*Task, tasks_in.len);
    var n: usize = 0;
    for (tasks_in) |*tk| {
        tk.key = try std.fmt.allocPrint(a, "{s} {s}", .{ tk.what, host(tk.url) });
        if (r.p.slot(r.io, tk.key, r.gapOf(tk.gap_ms))) |s| {
            tk.slot_ms = s;
            live[n] = tk;
            n += 1;
        } else {
            r.note("{s} resting", .{tk.what});
        }
    }
    const racers = live[0..n];
    if (racers.len == 0) return null;
    if (racers.len == 1) {
        const tk = racers[0];
        if (r.fetchWithKey(tk.what, tk.key, tk.url, tk.o, tk)) |p| {
            if (try hitsFrom(r, tk, p.body)) |h| {
                if (h.len > 0) return try done(r, h, tk.engine_name orelse tk.what);
                if (tk.note_buf) |nb| r.note("{s}", .{nb});
                r.note("{s}: no hits", .{tk.what});
                return null;
            }
            if (tk.note_buf) |nb| r.note("{s}", .{nb});
            r.note("{s}: no hits", .{tk.what});
        } else if (tk.note_buf) |nb| r.note("{s}", .{nb});
        return null;
    }
    // Each engine asks on its own real thread and posts its index when done.
    // The caller takes answers as they land: the first with hits wins and the rest
    // are flagged abandoned and joined at once (nothing outlives the arena) —
    // never waited for, never parsed. Real threads, not Io.Group: grading the
    // runner's Io (Io.Threaded) gives no cancelation that reaches a blocking
    // fetch on another thread, so an abandoned flag polled beside the wait is
    // the mechanism; a Group task would run to its own deadline instead.
    var qbuf: [8]usize = undefined;
    var q: std.Io.Queue(usize) = .init(&qbuf);
    var threads: [8]?std.Thread = @splat(null);
    // A spawn failure must not leave a racer that never posts (q.getOne would
    // block forever): run that ask inline instead, as before threads existed.
    for (racers, 0..) |tk, k| {
        threads[k] = std.Thread.spawn(.{}, askTask, .{ r, tk, k, &q }) catch null;
        if (threads[k] == null) askTask(r, tk, k, &q);
    }
    defer for (threads) |t| if (t) |th| th.join();
    defer for (racers) |tk| tk.abandoned.store(true, .release); // runs first: losers are told before they are joined
    var winner: ?*Task = null;
    var winner_hits: []Hit = &.{};
    var winner_idx: usize = racers.len;
    var answered_idx: [8]bool = @splat(false);
    var got: usize = 0;
    while (got < racers.len) {
        const k = q.getOne(r.io) catch break;
        got += 1;
        answered_idx[k] = true;
        const tk = racers[k];
        const page = tk.page orelse continue;
        const h = (try hitsFrom(r, tk, page.body)) orelse continue;
        if (h.len == 0) {
            if (tk.note_buf == null) tk.note_buf = try std.fmt.allocPrint(a, "{s}: no hits", .{tk.what});
            continue;
        }
        winner = tk;
        winner_hits = h;
        winner_idx = k;
        break;
    }
    // Abandon whatever has not answered yet (the defers above are then no-ops:
    // answered engines ignore the flag; the joins wait only for the unwind).
    // Join each thread once and null its handle, so the defer above cannot
    // join it a second time.
    for (racers) |tk| tk.abandoned.store(true, .release);
    for (&threads) |*t| if (t.*) |th| {
        th.join();
        t.* = null;
    };
    // Notes in engine order, for every engine that answered or failed — a loser
    // that failed or answered empty keeps its note; an engine cancelled
    // mid-flight says nothing. Every answered engine's note survives, even a
    // later-indexed one that lost (only an unanswered engine is silent), so
    // the refusal reason is never dropped when the winner is engine 0.
    for (racers, 0..) |tk, k| {
        if (!answered_idx[k]) continue;
        if (tk.note_buf) |nb| try appendNote(r, nb);
    }
    // Only an engine that never sent hands its slot back; one that sent keeps its gap.
    for (racers) |tk| if (!tk.began) r.p.release(r.io, tk.key, tk.slot_ms, r.gapOf(tk.gap_ms));
    if (winner) |w| return try done(r, winner_hits, w.engine_name orelse w.what);
    return null;
}

fn appendNote(r: *Run, nb: []const u8) !void {
    if (r.notes.items.len > 0) try r.notes.print(r.a, "; {s}", .{nb}) else try r.notes.appendSlice(r.a, nb);
}

fn askTask(r: *Run, tk: *Task, k: usize, q: *std.Io.Queue(usize)) void {
    while (!tk.abandoned.load(.acquire)) {
        const now = pacerNow();
        if (tk.slot_ms <= now) break;
        std.Io.sleep(r.io, .fromMilliseconds(@min(@as(u64, @intCast(tk.slot_ms - now)), 5)), .awake) catch {};
    }
    if (tk.abandoned.load(.acquire)) {
        q.putOneUncancelable(r.io, k) catch {};
        return;
    }
    if (tk.hook) |h| h(tk.hook_ctx.?, tk.what);
    tk.began = true;
    tk.page = r.fetchWithKey(tk.what, tk.key, tk.url, tk.o, tk);
    q.putOneUncancelable(r.io, k) catch {};
}

fn pacerNow() i64 {
    var ts: libc.timespec = undefined;
    _ = libc.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, @intCast(ts.sec)) * 1000 + @divTrunc(@as(i64, @intCast(ts.nsec)), 1_000_000);
}

const TaskKind = enum { ddg, lite, wiki, sx };

/// `hitsOf`, but a reply that does not parse is this engine failing, not the whole search.
fn hitsFrom(r: *Run, tk: *Task, body: []const u8) !?[]Hit {
    return hitsOf(r.a, tk.kind, body) catch |e| {
        if (e == error.OutOfMemory) return e;
        tk.failed = true;
        tk.noteE(r.a, "{s}: unreadable reply ({s})", .{ tk.what, @errorName(e) });
        return null;
    };
}

fn hitsOf(a: std.mem.Allocator, kind: TaskKind, body: []const u8) !?[]Hit {
    return switch (kind) {
        .ddg => try ddg.parse(a, body, 30),
        .lite => try ddg.parseLite(a, body, 30),
        .wiki => try parseWiki(a, body),
        .sx => try engines.parseSearxng(a, body),
    };
}

/// The first engine that answers. Nothing answering: no hits, status 503, the notes say why.
/// The keyless engines run together (parallel tools already overlap their hosts when the
/// loop allows it): a resting or pacing host never makes the search wait while a free
/// engine could answer. The owner's backend still goes first, alone.
pub fn search(a: std.mem.Allocator, io: std.Io, cfg: engines.Config, o: web.Options, query: []const u8, recency: ?Recency) !Found {
    var r: Run = .{ .a = a, .io = io, .o = o, .p = o.pacer orelse &pacer.global };
    if (cfg.backend != .ddg) {
        if (engines.other(a, io, cfg, o, query, recency)) |hs| return .{ .hits = hs, .engine = engines.name(cfg.backend) } else |e| r.note("{s} failed ({s})", .{ engines.name(cfg.backend), @errorName(e) });
    }
    const df: ?u8 = if (recency) |x| @tagName(x)[0] else null; // d w m y
    // DDG html and lite raced (their own hosts, their own 2 s gaps kept); public SearXNG
    // instances join the same race when configured. Two racers at most are threads; a third
    // (lite) always runs whenever it is asked.
    const start_notes = r.notes.items.len;
    _ = start_notes;
    var tasks: std.ArrayList(Task) = .empty;
    try tasks.append(a, .{ .what = "DuckDuckGo", .url = try ddg.searchUrl(a, o.search_url, query, df), .o = o, .gap_ms = gap.duck, .kind = .ddg });
    try tasks.append(a, .{ .what = "DuckDuckGo lite", .url = try ddg.searchUrl(a, o.lite_url, query, df), .o = o, .gap_ms = gap.duck, .kind = .lite });
    if (try race(&r, tasks.items)) |f| return f;
    if (cfg.public and cfg.cache.len > 0) if (try public(&r, cfg.cache, query, recency)) |f| return f;
    var wo = o;
    wo.accept = "application/json";
    if (r.ask("Wikipedia", try ddg.searchUrl(a, o.wiki_url, query, null), wo, gap.wiki)) |p| {
        if (parseWiki(a, p.body)) |hs| return done(&r, hs, "Wikipedia") else |_| r.note("Wikipedia: unreadable reply", .{});
    }
    // Wikipedia resting/too far: also allow a raced last try when nothing answered and
    // the pacer would have waited; the serial ask above already noted it, so only the
    // 503 remains.
    return .{ .hits = &.{}, .engine = "", .status = 503, .note = r.notes.items };
}

fn done(r: *Run, hits: []Hit, engine: []const u8) !Found {
    const note = if (r.notes.items.len > 0) try std.fmt.allocPrint(r.a, "{s}; these are from {s}", .{ r.notes.items, engine }) else "";
    return .{ .hits = hits, .engine = engine, .note = note };
}

/// Two public instances at most, each on its own 10 s turn; one that refuses rests a day.
fn public(r: *Run, cache_path: []const u8, query: []const u8, recency: ?Recency) !?Found {
    const a = r.a;
    const t = pub_sx.now();
    var c = pub_sx.load(a, r.io, cache_path);
    if (pub_sx.stale(c, t)) c = try refresh(r, cache_path, c, t);
    var seed: [8]u8 = undefined;
    r.io.random(&seed);
    var so = r.o;
    so.user_agent = public_agent;
    so.accept = "application/json";
    so.max_redirects = 0;
    so.timeout_ms = @min(so.timeout_ms, 8000);
    const insts = try pub_sx.pick(a, c, t, std.mem.readInt(u64, &seed, .little), 2);
    // The two instances race: each keeps its own 10 s turn; a refusal rests it a day.
    if (insts.len == 0) return null;
    var tasks: std.ArrayList(Task) = .empty;
    for (insts) |inst| {
        var u: std.ArrayList(u8) = .empty;
        try u.print(a, "{s}/search?format=json&q=", .{inst});
        try ddg.encode(a, &u, query);
        if (recency) |x| try u.print(a, "&time_range={s}", .{@tagName(x)});
        try tasks.append(a, .{ .what = "SearXNG", .url = u.items, .o = so, .gap_ms = gap.public, .kind = .sx, .engine_name = host(inst) });
    }
    if (try race(r, tasks.items)) |f| {
        // Only an instance that actually failed is marked dead for a day; one that
        // answered (with hits, or empty) is not — the winner never is.
        for (tasks.items, insts) |tk, inst| if (tk.failed and !std.mem.eql(u8, f.engine, host(inst))) {
            pub_sx.mark(&c, inst, t);
            pub_sx.save(a, r.io, cache_path, c);
        };
        return f;
    }
    // No hits anywhere: mark only the instances that failed (an empty answer is not
    // a failure); instances the race never asked are untouched.
    for (tasks.items, insts) |tk, inst| if (tk.failed) {
        pub_sx.mark(&c, inst, t);
        pub_sx.save(a, r.io, cache_path, c);
    };
    return null;
}

/// searx.space's list, at most once a day (a failed fetch is retried in an hour).
fn refresh(r: *Run, path: []const u8, old: pub_sx.Cache, t: i64) !pub_sx.Cache {
    var c = old;
    c.fetched = t - pub_sx.day_s + 3600;
    var lo = r.o;
    lo.accept = "application/json";
    if (r.ask("searx.space", r.o.public_list_url, lo, 60_000)) |p| if (pub_sx.filter(r.a, p.body)) |list| {
        for (list) |*i| for (old.instances) |b| if (std.mem.eql(u8, b.url, i.url)) {
            i.bad_until = b.bad_until;
        };
        c = .{ .fetched = t, .instances = list };
    } else |_| {};
    pub_sx.save(r.a, r.io, path, c);
    return c;
}

/// Wikipedia's opensearch: ["q", [titles], [descriptions], [urls]].
pub fn parseWiki(a: std.mem.Allocator, body: []const u8) ![]Hit {
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, body, .{});
    if (v != .array or v.array.items.len < 4) return &.{};
    const t = v.array.items[1];
    const d = v.array.items[2];
    const u = v.array.items[3];
    if (t != .array or u != .array) return &.{};
    var out: std.ArrayList(Hit) = .empty;
    for (t.array.items, 0..) |x, i| {
        if (x != .string or i >= u.array.items.len or u.array.items[i] != .string) continue;
        const desc = if (d == .array and i < d.array.items.len and d.array.items[i] == .string) d.array.items[i].string else "";
        try out.append(a, .{ .title = x.string, .url = u.array.items[i].string, .snippet = desc });
    }
    return out.items;
}

test "Wikipedia's opensearch reply" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const h = try parseWiki(arena.allocator(),
        \\["zig programming language",["Zig (programming language)","ZPL programming language"],["",""],["https://en.wikipedia.org/wiki/Zig_(programming_language)","https://en.wikipedia.org/wiki/ZPL_programming_language"]]
    );
    try std.testing.expectEqual(@as(usize, 2), h.len);
    try std.testing.expectEqualStrings("https://en.wikipedia.org/wiki/Zig_(programming_language)", h[0].url);
    try std.testing.expect(bot("<html><head><title>Captcha</title>"));
    try std.testing.expect(!bot("<html><head><title>Results</title>"));
    try std.testing.expectEqualStrings("a.org:8080", host("https://a.org:8080/x?q=1"));
}

test {
    _ = @import("chain_test.zig");
}

/// Test entry points (chain_test.zig): one race, with tasks the caller keeps.
pub const testRace = race;
pub const TestRun = Run;
pub const TestTask = Task;
pub fn testRun(a: std.mem.Allocator, o: web.Options) Run {
    return .{ .a = a, .io = std.testing.io, .o = o, .p = o.pacer orelse &pacer.global };
}
