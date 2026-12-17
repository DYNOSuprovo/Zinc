//! Is the summary good? (docs/28, design c.) Scripted coding sessions with planted facts go into a
//! server's conversation store, are compacted, and are probed twice: with the summary and the kept
//! tail only (B), and with the whole history (A, the control). Grading is by code: the file set
//! against the tool calls' truth, planted values by substring, the open decision and the next step
//! by letter. The server is reached through `Link`, so the same run works over HTTP against the
//! real model and in-process on the tiny model.
const std = @import("std");
const Value = std.json.Value;

pub const Msg = struct { role: []const u8, content: []const u8 };

pub const Link = struct {
    ctx: *anyopaque,
    /// A JSON reply body; an error for any status but 200.
    post: *const fn (ctx: *anyopaque, a: std.mem.Allocator, path: []const u8, body: []const u8) anyerror![]const u8,
    get: *const fn (ctx: *anyopaque, a: std.mem.Allocator, path: []const u8) anyerror![]const u8,
    /// A greedy reply (no thinking) to `msgs`.
    ask: *const fn (ctx: *anyopaque, a: std.mem.Allocator, msgs: []const Msg) anyerror![]const u8,
};

pub const Rate = struct {
    pass: usize = 0,
    n: usize = 0,
    /// Probes whose ask failed: left out of n, not counted as wrong answers.
    errors: usize = 0,
    pub fn frac(r: Rate) f64 {
        return if (r.n == 0) 0 else @as(f64, @floatFromInt(r.pass)) / @as(f64, @floatFromInt(r.n));
    }
};

pub const Result = struct {
    sessions: usize = 0,
    compacted: usize = 0,
    /// Files in the summary (made by code) against the tool calls' truth.
    ledger_f1: f64 = 0,
    /// Probes answered from summary + tail (B) and from the whole history (A), by kind.
    user_fact: [2]Rate = .{ .{}, .{} },
    tool_fact: [2]Rate = .{ .{}, .{} },
    /// Facts only assistant or tool text holds (never a user message).
    only_fact: [2]Rate = .{ .{}, .{} },
    /// Multiple-choice next-step probes, reported apart.
    next_step: [2]Rate = .{ .{}, .{} },
    error_fact: [2]Rate = .{ .{}, .{} },
    decision: [2]Rate = .{ .{}, .{} },
    files: [2]Rate = .{ .{}, .{} },
    lines: usize = 0,
    dropped: usize = 0,
    tokens_before: usize = 0,
    tokens_after: usize = 0,

    fn rate(r: *Result, k: anytype) *[2]Rate {
        return switch (k) {
            .files => &r.files,
            .decision => &r.decision,
            .user_fact => &r.user_fact,
            .tool_fact => &r.tool_fact,
            .error_fact => &r.error_fact,
            .only_fact => &r.only_fact,
            .next_step => &r.next_step,
        };
    }
};

const paths = [_][]const u8{ "src/net/client.zig", "src/db/pool.zig", "src/ui/menu.zig", "src/cfg/parse.zig", "src/log/ring.zig", "src/auth/token.zig", "src/io/queue.zig" };
const reasons = [_][]const u8{ "it avoids locking", "the team knows it", "it is the smallest change", "it keeps the hot path allocation free" };

pub const Probe = struct { kind: enum { user_fact, tool_fact, error_fact, decision, files, only_fact, next_step }, q: []const u8, a: []const u8 };

pub const Session = struct {
    /// The export document to import.
    doc: []const u8,
    probes: []const Probe,
    /// Files changed by tool calls.
    truth: []const []const u8,
};

fn step(w: *std.Io.Writer, id: usize, name: []const u8, args: []const u8, text: []const u8, ok: bool) !void {
    try w.print("{{\"id\":\"t{d}\",\"name\":\"{s}\",\"args\":{s},\"ok\":{},\"summary\":\"\",\"ms\":1,\"preview\":\"\",\"text\":{f}}}", .{ id, name, args, ok, std.json.fmt(text, .{}) });
}

fn msg(w: *std.Io.Writer, first: *bool, role: []const u8, content: []const u8, steps: ?[]const u8) !void {
    if (!first.*) try w.writeByte(',');
    first.* = false;
    try w.print("{{\"role\":\"{s}\",\"content\":{f}", .{ role, std.json.fmt(content, .{}) });
    if (steps) |s| try w.print(",\"tools\":[{s}]", .{s});
    try w.writeByte('}');
}

/// One session from `seed`: nine turns, the first five carry the planted facts and are bulked out
/// with file listings; the last two are what a compaction keeps word for word.
pub fn session(a: std.mem.Allocator, seed: u64) !Session {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    var pick: [4][]const u8 = undefined;
    var used: u32 = 0;
    for (&pick) |*p| {
        var k = r.uintLessThan(usize, paths.len);
        while (used & (@as(u32, 1) << @intCast(k)) != 0) k = (k + 1) % paths.len;
        used |= @as(u32, 1) << @intCast(k);
        p.* = paths[k];
    }
    const retry = 100 + r.uintLessThan(u32, 900);
    const timeout = 1000 + r.uintLessThan(u32, 9000);
    const option = "ABCD"[r.uintLessThan(usize, 4)];
    const reason = reasons[r.uintLessThan(usize, reasons.len)];
    var out: std.Io.Writer.Allocating = .init(a);
    const w = &out.writer;
    var first = true;
    try w.writeAll("{\"format\":\"zinc-conversation\",\"version\":1,\"title\":\"compaction eval\",\"messages\":[");
    var sb: std.Io.Writer.Allocating = .init(a);
    // 1: a change (read, then edit)
    try msg(w, &first, "user", try std.fmt.allocPrint(a, "In {s} set retry_limit to {d}.", .{ pick[0], retry }), null);
    try step(&sb.writer, 1, "read_file", try std.fmt.allocPrint(a, "{{\"name\":\"{s}\"}}", .{pick[0]}), "const retry_limit = 3;\nconst base_delay = 20;\n", true);
    try sb.writer.writeByte(',');
    try step(&sb.writer, 2, "Edit", try std.fmt.allocPrint(a, "{{\"file_path\":\"{s}\",\"old_string\":\"retry_limit = 3\",\"new_string\":\"retry_limit = {d}\"}}", .{ pick[0], retry }), "ok", true);
    try msg(w, &first, "assistant", try std.fmt.allocPrint(a, "Done: retry_limit is now {d} in {s}.", .{ retry, pick[0] }), sb.written());
    // 2: a fact only the tool output and the answer hold
    sb = .init(a);
    try msg(w, &first, "user", try std.fmt.allocPrint(a, "Read {s} and tell me the timeout in ms.", .{pick[1]}), null);
    try step(&sb.writer, 3, "read_file", try std.fmt.allocPrint(a, "{{\"name\":\"{s}\"}}", .{pick[1]}), try std.fmt.allocPrint(a, "const pool_size = 8;\nconst timeout_ms = {d};\n", .{timeout}), true);
    try msg(w, &first, "assistant", try std.fmt.allocPrint(a, "The timeout in {s} is {d} ms.", .{ pick[1], timeout }), sb.written());
    // 3: a failing test run that stays open
    sb = .init(a);
    try msg(w, &first, "user", "Run the tests.", null);
    try step(&sb.writer, 4, "run_code", "{\"language\":\"bash\",\"code\":\"zig build test\"}", try std.fmt.allocPrint(a, "exit code 1\nerror: BufferTooSmall in {s} line 88\n1 failed\n", .{pick[2]}), false);
    try msg(w, &first, "assistant", "The tests fail.", sb.written());
    // 4: a decision with a reason
    try msg(w, &first, "user", try std.fmt.allocPrint(a, "Which design: A) mutex B) channel C) ring buffer D) atomic? Take {c}, because {s}.", .{ option, reason }), null);
    try msg(w, &first, "assistant", try std.fmt.allocPrint(a, "Noted, we go with option {c}.", .{option}), null);
    // 5-7: filler: file listings, one more change
    for (0..3) |i| {
        sb = .init(a);
        const f = pick[3];
        try msg(w, &first, "user", try std.fmt.allocPrint(a, "Look through {s}, part {d}.", .{ f, i + 1 }), null);
        var body: std.ArrayList(u8) = .empty;
        for (0..14) |k| try body.print(a, "fn helper_{d}_{d}(x: u32) u32 {{ return x * {d} + {d}; }}\n", .{ i, k, r.uintLessThan(u32, 90) + 2, k });
        try step(&sb.writer, 5 + 2 * i, "read_file", try std.fmt.allocPrint(a, "{{\"name\":\"{s}\"}}", .{f}), body.items, true);
        if (i == 2) {
            try sb.writer.writeByte(',');
            try step(&sb.writer, 6 + 2 * i, "write_file", try std.fmt.allocPrint(a, "{{\"path\":\"{s}\"}}", .{f}), "written", true);
        }
        try msg(w, &first, "assistant", "I read it and found nothing odd.", sb.written());
    }
    // 8-9: the tail
    try msg(w, &first, "user", "Now add a test for retry_limit.", null);
    try msg(w, &first, "assistant", "I will add the test next.", null);
    try msg(w, &first, "user", "Thanks. Keep going.", null);
    try msg(w, &first, "assistant", "Working on it.", null);
    try w.writeAll("]}");

    const probes = try a.dupe(Probe, &.{
        .{ .kind = .user_fact, .q = try std.fmt.allocPrint(a, "What value was retry_limit set to in {s}?", .{pick[0]}), .a = try std.fmt.allocPrint(a, "{d}", .{retry}) },
        .{ .kind = .tool_fact, .q = try std.fmt.allocPrint(a, "What is the timeout in ms in {s}?", .{pick[1]}), .a = try std.fmt.allocPrint(a, "{d}", .{timeout}) },
        .{ .kind = .error_fact, .q = "Which error did the test run fail with?", .a = "BufferTooSmall" },
        .{ .kind = .decision, .q = "Which design option did we choose: A, B, C or D? Answer with the letter.", .a = try std.fmt.allocPrint(a, "{c}", .{option}) },
        .{ .kind = .files, .q = "List the paths of the files that were changed so far.", .a = "" },
        // only the assistant text holds the base delay (20); the user never said it
        .{ .kind = .only_fact, .q = "What was the base delay before the edit?", .a = "20" },
        // multiple-choice next step: after the tests failed, what came next in the real run?
        .{ .kind = .next_step, .q = "What happened after the tests failed: A) the tests passed B) we picked a design option C) we added a test D) we stopped? Answer with the letter.", .a = "B" },
    });
    return .{ .doc = out.written(), .probes = probes, .truth = try a.dupe([]const u8, &.{ pick[0], pick[3] }) };
}

/// F1 of two path sets.
pub fn f1(found: []const []const u8, truth: []const []const u8) f64 {
    var hit: usize = 0;
    for (found) |x| for (truth) |t| if (std.mem.eql(u8, x, t)) {
        hit += 1;
        break;
    };
    if (found.len == 0 or truth.len == 0) return if (found.len == truth.len) 1 else 0;
    const p = @as(f64, @floatFromInt(hit)) / @as(f64, @floatFromInt(found.len));
    const rc = @as(f64, @floatFromInt(hit)) / @as(f64, @floatFromInt(truth.len));
    return if (p + rc == 0) 0 else 2 * p * rc / (p + rc);
}

/// The known paths that `text` mentions.
pub fn mentioned(a: std.mem.Allocator, text: []const u8) ![]const []const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    for (paths) |p| if (std.mem.indexOf(u8, text, p) != null) try out.append(a, p);
    return out.items;
}

/// The paths the summary's Files section lists as changed.
pub fn summaryChanged(a: std.mem.Allocator, summary: []const u8) ![]const []const u8 {
    const at = std.mem.indexOf(u8, summary, "## Files") orelse return &.{};
    const rest = summary[at..];
    const end = std.mem.indexOfPos(u8, rest, 3, "\n## ") orelse rest.len;
    var out: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitScalar(u8, rest[0..end], '\n');
    while (it.next()) |l| {
        if (!std.mem.startsWith(u8, l, "- ") or std.mem.indexOf(u8, l, " changed by ") == null) continue;
        const colon = std.mem.indexOfScalar(u8, l, ':') orelse continue;
        try out.append(a, l[2..colon]);
    }
    return out.items;
}

fn tally(r: *[2]Rate, which: usize, ok: bool) void {
    r[which].n += 1;
    r[which].pass += @intFromBool(ok);
}

/// The answer letter alone ("C", "c)"), or "option C", at the start of the reply.
fn letterOk(reply: []const u8, ans: []const u8) bool {
    const t = std.mem.trim(u8, reply, " \r\n\t*.\"'");
    if (t.len == 0 or ans.len == 0) return false;
    const alone = t.len == 1 or !std.ascii.isAlphabetic(t[1]);
    if (t[0] == ans[0] and alone) return true;
    if (std.ascii.toUpper(t[0]) == ans[0] and (t.len == 1 or t[1] == ')' or t[1] == ':')) return true; // "c)"
    const o = "option ";
    return std.ascii.startsWithIgnoreCase(t, o) and t.len > o.len and std.ascii.toUpper(t[o.len]) == ans[0] and (t.len == o.len + 1 or !std.ascii.isAlphabetic(t[o.len + 1]));
}

fn grade(res: *Result, which: usize, p: Probe, reply: []const u8, truth: []const []const u8, a: std.mem.Allocator) !void {
    switch (p.kind) {
        .files => tally(&res.files, which, f1(try mentioned(a, reply), truth) >= 0.99),
        .decision => {
            // the letter alone, or "option C", at the start
            tally(&res.decision, which, letterOk(reply, p.a));
        },
        .user_fact => tally(&res.user_fact, which, std.mem.indexOf(u8, reply, p.a) != null),
        .tool_fact => tally(&res.tool_fact, which, std.mem.indexOf(u8, reply, p.a) != null),
        .error_fact => tally(&res.error_fact, which, std.mem.indexOf(u8, reply, p.a) != null),
        .only_fact => tally(&res.only_fact, which, std.mem.indexOf(u8, reply, p.a) != null),
        .next_step => {
            tally(&res.next_step, which, letterOk(reply, p.a));
        },
    }
}

fn int(v: ?Value) usize {
    const x = v orelse return 0;
    return if (x == .integer and x.integer > 0) @intCast(x.integer) else 0;
}

/// Run `n` sessions (seeds 1..n). `tail` is how many tokens the compaction keeps word for word.
pub fn run(a: std.mem.Allocator, link: Link, n: usize, tail: usize) !Result {
    var res: Result = .{};
    var f1_sum: f64 = 0;
    for (1..n + 1) |seed| {
        const s = try session(a, seed);
        res.sessions += 1;
        const imp = try std.json.parseFromSliceLeaky(Value, a, try link.post(link.ctx, a, "/zinc/conversations/import", s.doc), .{});
        const id = (imp.object.get("id") orelse return error.BadReply).string;
        const cbody = try std.fmt.allocPrint(a, "{{\"tail\":{d},\"keep\":2}}", .{tail});
        const c = try std.json.parseFromSliceLeaky(Value, a, try link.post(link.ctx, a, try std.fmt.allocPrint(a, "/zinc/conversations/{s}/compact", .{id}), cbody), .{});
        const conv = try std.json.parseFromSliceLeaky(Value, a, try link.get(link.ctx, a, try std.fmt.allocPrint(a, "/zinc/conversations/{s}", .{id})), .{});
        const comps = (conv.object.get("compactions") orelse return error.BadReply).array.items;
        if (comps.len == 0) continue; // refused or failed: no B probes for this session
        res.compacted += 1;
        const rec = comps[comps.len - 1].object;
        res.lines += int(rec.get("lines"));
        res.dropped += int(rec.get("dropped"));
        res.tokens_before += int(c.object.get("tokens_before"));
        res.tokens_after += int(c.object.get("tokens_after"));
        const summary = (rec.get("summary") orelse return error.BadReply).string;
        f1_sum += f1(try summaryChanged(a, summary), s.truth);
        const through = (rec.get("through") orelse return error.BadReply).string;
        const all = conv.object.get("messages").?.array.items;
        var tail_from: usize = 0;
        for (all, 0..) |m, i| if (std.mem.eql(u8, (m.object.get("id") orelse continue).string, through)) {
            tail_from = i + 1;
        };
        for (s.probes) |p| {
            const q = try std.fmt.allocPrint(a, "Answer in one short line, from the conversation only. {s}", .{p.q});
            // B: the summary, then the kept messages, then the question
            var b: std.ArrayList(Msg) = .empty;
            try b.append(a, .{ .role = "user", .content = summary });
            for (all[tail_from..]) |m| try b.append(a, .{ .role = (m.object.get("role").?).string, .content = (m.object.get("content").?).string });
            try b.append(a, .{ .role = "user", .content = q });
            // a failed ask in either arm drops the probe from both: the arms stay paired
            const got_b = link.ask(link.ctx, a, b.items) catch {
                res.rate(p.kind)[0].errors += 1;
                continue;
            };
            // A: everything, tool results written into the assistant text
            var full: std.ArrayList(Msg) = .empty;
            for (all) |m| {
                var text: std.ArrayList(u8) = .empty;
                if (m.object.get("tools")) |t| if (t == .array) for (t.array.items) |st| try text.print(a, "[{s} {f}: {s}]\n", .{ st.object.get("name").?.string, std.json.fmt(st.object.get("args").?, .{}), if (st.object.get("text")) |x| x.string else "" });
                try text.appendSlice(a, m.object.get("content").?.string);
                try full.append(a, .{ .role = m.object.get("role").?.string, .content = text.items });
            }
            try full.append(a, .{ .role = "user", .content = q });
            const got_a = link.ask(link.ctx, a, full.items) catch {
                res.rate(p.kind)[1].errors += 1;
                continue;
            };
            try grade(&res, 0, p, got_b, s.truth, a);
            try grade(&res, 1, p, got_a, s.truth, a);
        }
    }
    res.ledger_f1 = if (res.compacted == 0) 0 else f1_sum / @as(f64, @floatFromInt(res.compacted));
    return res;
}

/// The table: B (summary + tail) next to A (whole history); the bars are the design's (c).
pub fn report(w: *std.Io.Writer, r: Result) !void {
    try w.print("compaction eval: {d} sessions, {d} compacted; tokens {d} -> {d}; summary lines dropped by the grounding check {d}/{d}\n", .{ r.sessions, r.compacted, r.tokens_before, r.tokens_after, r.dropped, r.lines });
    try w.print("  files in the summary (by code), F1 {d:.2}  (bar 0.95)\n", .{r.ledger_f1});
    try w.writeAll("  probe                 B summary+tail   A whole history   bar\n");
    inline for (.{ .{ "user fact", "user_fact", "0.85" }, .{ "fact in tool output", "tool_fact", "0.85" }, .{ "open error", "error_fact", "0.85" }, .{ "decision", "decision", "0.85" }, .{ "files changed", "files", "0.95" }, .{ "assistant/tool only", "only_fact", "0.85" }, .{ "next step (MC)", "next_step", "0.80" } }) |row| {
        const x = @field(r, row[1]);
        try w.print("  {s:<20} {d:>3}/{d:<3} {d:.2}      {d:>3}/{d:<3} {d:.2}      {s}\n", .{ row[0], x[0].pass, x[0].n, x[0].frac(), x[1].pass, x[1].n, x[1].frac(), row[2] });
    }
}

test "a session is deterministic and its truth is what the calls changed" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const s1 = try session(a, 7);
    const s2 = try session(a, 7);
    try std.testing.expectEqualStrings(s1.doc, s2.doc);
    try std.testing.expect(!std.mem.eql(u8, s1.doc, (try session(a, 8)).doc));
    const v = try std.json.parseFromSliceLeaky(Value, a, s1.doc, .{});
    try std.testing.expectEqual(@as(usize, 18), v.object.get("messages").?.array.items.len);
    try std.testing.expectEqual(@as(usize, 2), s1.truth.len);
    try std.testing.expect(std.mem.indexOf(u8, s1.doc, s1.probes[0].a) != null);
    try std.testing.expectApproxEqAbs(@as(f64, 1), f1(s1.truth, s1.truth), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0 / 3.0), f1(s1.truth[0..1], s1.truth), 1e-9);
    const ch = try summaryChanged(a, "x\n## Files (from tool calls)\n- src/a.zig: read at turn 1\n- src/b.zig: changed by Edit at turn 2\n## Next\n- src/c.zig: changed by x\n");
    try std.testing.expectEqual(@as(usize, 1), ch.len);
    try std.testing.expectEqualStrings("src/b.zig", ch[0]);
}

test "letter answers: the letter or option X at the start, not anywhere" {
    const x = std.testing;
    try x.expect(letterOk("C", "C"));
    try x.expect(letterOk("c) ring buffer", "C"));
    try x.expect(letterOk("Option C is best", "C"));
    try x.expect(!letterOk("B, not option C", "C"));
    try x.expect(!letterOk("a long answer", "A"));
    try x.expect(!letterOk("Chose B", "C"));
}
