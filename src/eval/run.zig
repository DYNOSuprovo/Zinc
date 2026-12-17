//! The categories, run against a server: each item greedy, scored, timed.
const std = @import("std");
const client = @import("client.zig");
const data = @import("data.zig");
const coding = @import("coding.zig");
const tasks = @import("tasks.zig");
const math = @import("math.zig");
const tools = @import("tools.zig");
const recall = @import("recall.zig");
const compaction = @import("compaction.zig");
const hc = @import("../cli/hclient.zig");
const sandbox = @import("sandbox.zig");
const stats = @import("stats.zig");
const Cat = @import("record.zig").Cat;

pub const Opts = struct {
    data: []const u8 = "evals",
    coding: usize = 0, // items per category; 0: all
    tasks: usize = 0,
    tools: usize = 0,
    math: usize = 0,
    recall: []const usize = &.{ 8192, 32768 }, // haystack sizes in tokens
    singles: usize = 12, // code questions per haystack (at most 12)
    hops: usize = 8, // two-hop questions per haystack (at most 12)
    code_tokens: usize = 1024,
    tool_tokens: usize = 512,
    math_tokens: usize = 8192,
    think_math: bool = true, // the rest runs without thinking
    compaction: usize = 0, // scripted sessions for the compaction probes (opt-in; see compaction.zig)
    only: []const u8 = "", // comma list of categories; "" all

    pub fn wants(o: Opts, name: []const u8) bool {
        if (o.only.len == 0) return true;
        var it = std.mem.tokenizeScalar(u8, o.only, ',');
        while (it.next()) |x| if (std.mem.startsWith(u8, name, x)) return true;
        return false;
    }
};

pub const Ctx = struct {
    io: std.Io,
    a: std.mem.Allocator,
    c: *client.Client,
    o: Opts,
    out: *std.Io.Writer,
    n_ctx: usize,
    trace: std.ArrayList(u8) = .empty, // one JSON line an item: the reply, to check the scorers
};

/// Counts for one category while it runs.
pub const Tally = struct {
    cat: Cat,
    fail: std.ArrayList([]const u8) = .empty,
    err: std.ArrayList([]const u8) = .empty,
    t0: std.Io.Timestamp,

    pub fn init(x: anytype, name: []const u8) Tally {
        return .{ .cat = .{ .name = name }, .t0 = std.Io.Timestamp.now(x.io, .awake) };
    }

    /// `what`: the reply (or the tool calls) as scored.
    pub fn item(t: *Tally, x: anytype, id: []const u8, ok: bool, r: client.Reply, what: []const u8) !void {
        try x.trace.appendSlice(x.a, try std.json.Stringify.valueAlloc(x.a, .{ .cat = t.cat.name, .id = id, .ok = ok, .finish = r.finish, .tokens = r.tokens, .prompt = r.prompt_tokens, .cached = r.cached, .reply = what[0..@min(what.len, 4000)] }, .{}));
        try x.trace.append(x.a, '\n');
        t.cat.n += 1;
        t.cat.tokens += r.tokens;
        if (ok) t.cat.pass += 1 else try t.fail.append(x.a, id);
        const cut = std.mem.eql(u8, r.finish, "length");
        if (!ok and cut) t.cat.truncated += 1;
        try x.out.print("  {s:<12} {s:<14} {s}{s}  {d} tok", .{ t.cat.name, id, if (ok) "pass" else "FAIL", if (!ok and cut) " (cut)" else "", r.tokens });
        if (r.prompt_tokens > 0) try x.out.print(", prompt {d} ({d} reused)", .{ r.prompt_tokens, r.cached });
        try x.out.writeAll("\n");
        try x.out.flush();
    }

    pub fn failed(t: *Tally, x: anytype, id: []const u8, e: anyerror) !void {
        t.cat.errors += 1;
        try t.err.append(x.a, id);
        try x.out.print("  {s:<12} {s:<14} ERROR {s} {s}\n", .{ t.cat.name, id, @errorName(e), x.c.last_error });
        try x.out.flush();
        x.c.last_error = "";
    }

    pub fn done(t: *Tally, x: anytype) Cat {
        var c = t.cat;
        c.fail = t.fail.items;
        c.err = t.err.items;
        const w = stats.wilson(c.pass, c.n);
        c.lo = w[0];
        c.hi = w[1];
        c.secs = @as(f64, @floatFromInt(t.t0.durationTo(std.Io.Timestamp.now(x.io, .awake)).nanoseconds)) / 1e9;
        return c;
    }
};

fn ask(x: *Ctx, text: []const u8, o: client.Opts) !client.Reply {
    return x.c.chat(x.a, &.{.{ .role = "user", .content = text }}, o);
}

pub fn runCoding(x: *Ctx) !Cat {
    var t = Tally.init(x, "coding");
    if (!sandbox.available(x.io, x.a)) {
        t.cat.skipped = "bwrap or python3 unavailable";
        return t.done(x);
    }
    const all = try data.load(coding.Item, x.io, x.a, x.o.data, "coding");
    for (try data.pick(coding.Item, x.a, all, x.o.coding)) |it| {
        const r = ask(x, try coding.prompt(x.a, it), .{ .max_tokens = x.o.code_tokens }) catch |e| {
            try t.failed(x, it.id, e);
            continue;
        };
        const s = coding.score(x.io, x.a, it, r.content) catch |e| {
            try t.failed(x, it.id, e);
            continue;
        };
        try t.item(x, it.id, s.ok, r, r.content);
    }
    return t.done(x);
}

pub fn runTasks(x: *Ctx) !Cat {
    var t = Tally.init(x, "tasks");
    if (!sandbox.available(x.io, x.a)) {
        t.cat.skipped = "bwrap or python3 unavailable";
        return t.done(x);
    }
    const all = try data.load(tasks.Item, x.io, x.a, x.o.data, "tasks");
    for (try data.pick(tasks.Item, x.a, all, x.o.tasks)) |it| {
        const prompt = tasks.prompt(x.a, it) catch |e| {
            try t.failed(x, it.id, e);
            continue;
        };
        const r = ask(x, prompt, .{ .max_tokens = x.o.math_tokens }) catch |e| {
            try t.failed(x, it.id, e);
            continue;
        };
        const ok = tasks.score(x.io, x.a, it, r.content) catch |e| {
            try t.failed(x, it.id, e);
            continue;
        };
        try t.item(x, it.id, ok, r, r.content);
    }
    return t.done(x);
}

pub fn runMath(x: *Ctx) !Cat {
    var t = Tally.init(x, "math");
    const all = try data.load(math.Item, x.io, x.a, x.o.data, "math");
    for (try data.pick(math.Item, x.a, all, x.o.math)) |it| {
        const r = ask(x, try math.prompt(x.a, it), .{ .think = x.o.think_math, .max_tokens = x.o.math_tokens }) catch |e| {
            try t.failed(x, it.id, e);
            continue;
        };
        try t.item(x, it.id, math.score(r.content, it.a), r, r.content);
    }
    return t.done(x);
}

pub fn runTools(x: *Ctx) !Cat {
    var t = Tally.init(x, "tools");
    const path = try std.fs.path.join(x.a, &.{ x.o.data, "tools", "tools.json" });
    const body = try std.Io.Dir.cwd().readFileAlloc(x.io, path, x.a, .limited(4 << 20));
    data.hash.update(body);
    const schemas = try std.json.parseFromSliceLeaky(std.json.Value, x.a, body, .{});
    const all = try data.load(tools.Item, x.io, x.a, x.o.data, "tools");
    var sub = [3]usize{ 0, 0, 0 };
    for (try data.pick(tools.Item, x.a, all, x.o.tools)) |it| {
        var log: std.ArrayList(u8) = .empty;
        const s = tools.run(x.a, x.c, schemas, it, false, x.o.tool_tokens, &log) catch |e| {
            try t.failed(x, it.id, e);
            continue;
        };
        for ([3]bool{ s.choice, s.args, s.answer }, &sub) |ok, *n| n.* += @intFromBool(ok);
        try t.item(x, it.id, s.choice and s.args and s.answer, .{ .tokens = s.tokens }, log.items);
    }
    var c = t.done(x);
    c.sub = try x.a.dupe(@import("record.zig").Sub, &.{ .{ .name = "choice", .pass = sub[0] }, .{ .name = "args", .pass = sub[1] }, .{ .name = "answer", .pass = sub[2] } });
    return c;
}

/// One haystack of `size` tokens (by the server's tokenizer), all its questions.
pub fn runRecall(x: *Ctx, size: usize) !Cat {
    const name = try std.fmt.allocPrint(x.a, "recall_{d}k", .{size / 1024});
    var t = Tally.init(x, name);
    if (size + 1024 > x.n_ctx) {
        t.cat.skipped = try std.fmt.allocPrint(x.a, "needs {d} tokens of context, the server has {d}", .{ size + 1024, x.n_ctx });
        return t.done(x);
    }
    // characters per token, from a sample of the same prose
    const sample = (try recall.generate(x.a, 1, 4000, 0, 0)).doc;
    const per = @as(f64, @floatFromInt(sample.len)) / @as(f64, @floatFromInt(@max(1, try x.c.count(x.a, sample))));
    const chars: usize = @intFromFloat(@as(f64, @floatFromInt(size -| 200)) * per);
    const h = try recall.generate(x.a, size, chars, x.o.singles, x.o.hops);
    try x.out.print("  {s}: {d} chars, {d} tokens\n", .{ name, h.doc.len, try x.c.count(x.a, h.doc) });
    const msgs = [_]client.Msg{ .{ .role = "system", .content = try recall.system(x.a, h.doc) }, .{ .role = "user", .content = try recall.ask(x.a, h.questions) } };
    const r = x.c.chat(x.a, &msgs, .{ .max_tokens = 64 + 24 * h.questions.len }) catch |e| {
        for (h.questions) |q| try t.failed(x, q.id, e);
        return t.done(x);
    };
    for (h.questions, 1..) |q, i| {
        const l = recall.line(r.content, i);
        var ri = r;
        if (i > 1) ri.tokens = 0; // one reply for all
        try t.item(x, q.id, recall.score(l, q.a), ri, l);
    }
    return t.done(x);
}

const Wire = struct {
    x: *Ctx,
    fn post(ctx: *anyopaque, a: std.mem.Allocator, path: []const u8, body: []const u8) anyerror![]const u8 {
        const w: *Wire = @ptrCast(@alignCast(ctx));
        const r = try hc.fetch(a, "POST", w.x.c.port, path, w.x.c.key, body, w.x.c.timeout_s);
        if (r.status != 200) return error.Http;
        return r.body;
    }
    fn get(ctx: *anyopaque, a: std.mem.Allocator, path: []const u8) anyerror![]const u8 {
        const w: *Wire = @ptrCast(@alignCast(ctx));
        const r = try hc.fetch(a, "GET", w.x.c.port, path, w.x.c.key, "", 60);
        if (r.status != 200) return error.Http;
        return r.body;
    }
    fn ask(ctx: *anyopaque, a: std.mem.Allocator, msgs: []const compaction.Msg) anyerror![]const u8 {
        const w: *Wire = @ptrCast(@alignCast(ctx));
        const m = try a.alloc(client.Msg, msgs.len);
        for (msgs, m) |s, *d| d.* = .{ .role = s.role, .content = s.content };
        return (try w.x.c.chat(a, m, .{ .max_tokens = 48 })).content;
    }
};

/// Compaction probes: summary + tail (B) against the whole history (A). One category a probe, B's score;
/// A's pass count is its `sub`.
pub fn runCompaction(x: *Ctx) ![]const Cat {
    var w: Wire = .{ .x = x };
    const link: compaction.Link = .{ .ctx = &w, .post = Wire.post, .get = Wire.get, .ask = Wire.ask };
    const r = try compaction.run(x.a, link, x.o.compaction, 300);
    try compaction.report(x.out, r);
    try x.out.flush();
    var l: std.ArrayList(Cat) = .empty;
    inline for (.{ "user_fact", "tool_fact", "error_fact", "decision", "files" }) |k| {
        const rate = @field(r, k);
        const subs = try x.a.dupe(@import("record.zig").Sub, &.{.{ .name = "whole_history", .pass = rate[1].pass }});
        const stat = stats.wilson(rate[0].pass, rate[0].n);
        try l.append(x.a, .{ .name = "compact_" ++ k, .n = rate[0].n, .pass = rate[0].pass, .errors = rate[0].errors + rate[1].errors, .lo = stat[0], .hi = stat[1], .sub = subs });
    }
    return l.items;
}

/// A category that died on its own error: one error, so the record is invalid but the rest survives.
fn died(x: *Ctx, name: []const u8, e: anyerror) !Cat {
    try x.out.print("  {s}: {s} (data in '{s}'?)\n", .{ name, @errorName(e), x.o.data });
    try x.out.flush();
    return .{ .name = name, .errors = 1, .err = try x.a.dupe([]const u8, &.{@errorName(e)}) };
}

pub fn every(x: *Ctx) ![]const Cat {
    var l: std.ArrayList(Cat) = .empty;
    if (x.o.wants("coding")) try l.append(x.a, runCoding(x) catch |e| try died(x, "coding", e));
    if (x.o.wants("tasks")) try l.append(x.a, runTasks(x) catch |e| try died(x, "tasks", e));
    if (x.o.wants("tools")) try l.append(x.a, runTools(x) catch |e| try died(x, "tools", e));
    if (x.o.wants("recall")) for (x.o.recall) |s| try l.append(x.a, runRecall(x, s) catch |e| try died(x, "recall", e));
    if (x.o.wants("math")) try l.append(x.a, runMath(x) catch |e| try died(x, "math", e));
    if (x.o.compaction > 0 and x.o.wants("compaction")) {
        if (runCompaction(x)) |cs| try l.appendSlice(x.a, cs) else |e| try l.append(x.a, try died(x, "compaction", e));
    }
    return l.items;
}

test "a category that errors does not discard the others (the record turns invalid instead)" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var c: client.Client = .{ .port = 1, .key = null, .seed = 0, .temperature = 0 };
    var x: Ctx = .{ .io = std.testing.io, .a = arena_state.allocator(), .c = &c, .o = .{ .data = "/nonexistent-zinc-eval-data", .only = "tools" }, .out = &w, .n_ctx = 0 };
    const cats = try every(&x);
    try std.testing.expectEqual(@as(usize, 1), cats.len);
    try std.testing.expectEqualStrings("tools", cats[0].name);
    try std.testing.expectEqual(@as(usize, 1), cats[0].errors);
}
