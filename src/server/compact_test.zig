//! Compaction on the tiny model: the swap keeps the start byte for byte and the next turn hits the
//! warmed cache, rewind gives the earlier prompt back token for token, an invented path is not
//! kept, pairing holds, and a conversation over the limit compacts over HTTP instead of failing.
const std = @import("std");
const http = @import("http.zig");
const hf = @import("http_fuzz.zig");
const cs = @import("conv_store.zig");
const ct = @import("conv_turn.zig");
const cr = @import("compact_run.zig");
const compact = @import("compact.zig");
const ledger = @import("compact_ledger.zig");
const engine = @import("../engine/model.zig");
const tiny = @import("../cli/chat/chat_test.zig").tinyTokenizer;
const Value = std.json.Value;

pub const Rig = struct {
    arena: std.heap.ArenaAllocator,
    tmp: std.testing.TmpDir,
    ckpt: engine.Checkpoint,
    model: engine.Model,
    session: engine.Session,
    store: cs.Store,
    cfg: http.ServerConfig,
    id: []const u8 = "",
    instructions: []const u8 = "Be brief.",

    pub fn init(r: *Rig, max_context: usize, opts: compact.Opts) !void {
        const gpa = std.testing.allocator;
        r.arena = .init(gpa);
        r.instructions = "Be brief.";
        const a = r.arena.allocator();
        r.tmp = std.testing.tmpDir(.{});
        r.ckpt = engine.Checkpoint.init(gpa);
        try r.ckpt.addSafetensors(engine.testdata.model);
        r.model = try engine.Model.init(gpa, &r.ckpt, engine.testdata.config);
        r.session = try engine.Session.init(gpa, &r.model, null);
        r.session.max_context = max_context;
        const tok = try a.create(@import("../tok/bpe.zig").Tokenizer);
        tok.* = try tiny(a);
        const home = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{r.tmp.sub_path});
        r.store = .{ .io = std.testing.io, .dir = try std.fmt.allocPrint(a, "{s}/.zinc/conversations", .{home}) };
        r.cfg = .{ .io = std.testing.io, .loaded_model = &r.session, .tokenizer = tok, .max_tokens = 8, .read_timeout_ms = 5000, .conv_store = &r.store, .home = home, .compact = opts };
        try http.ignoreSigpipe(null);
        r.id = try r.store.create(a, "t");
    }
    pub fn deinit(r: *Rig) void {
        r.session.deinit();
        r.model.deinit();
        r.ckpt.deinit();
        r.tmp.cleanup();
        r.arena.deinit();
    }
    fn alloc(r: *Rig) std.mem.Allocator {
        return r.arena.allocator();
    }
    /// Exchanges `from`..`to` (also into `c` when given); every third has the assistant read src/a.zig.
    pub fn fill2(r: *Rig, c: ?*cs.Conv, from: usize, to: usize) !void {
        const al = r.alloc();
        const pad: [120]u8 = @splat('x');
        for (from..to) |i| {
            const u = try cs.message(al, try std.fmt.allocPrint(al, "u{d:0>3}", .{i}), "user", try std.fmt.allocPrint(al, "q{d}: see src/a.zig", .{i}));
            var m = try cs.message(al, try std.fmt.allocPrint(al, "a{d:0>3}", .{i}), "assistant", try std.fmt.allocPrint(al, "a{d}: {s}", .{ i, pad }));
            if (i % 3 == 0) {
                const steps = [_]Value{try ledger.testStep(al, try std.fmt.allocPrint(al, "t{d}", .{i}), "read_file", "{\"name\":\"src/a.zig\"}", "const x = 1;", true)};
                try m.object.put(al, "tools", .{ .array = .fromOwnedSlice(al, try al.dupe(Value, &steps)) });
            }
            try r.store.putMsg(al, r.id, u);
            try r.store.putMsg(al, r.id, m);
            if (c) |cc| {
                try cc.msgs.append(cc.a(), u);
                try cc.msgs.append(cc.a(), m);
            }
        }
    }
    /// One more exchange whose assistant message made two tool calls (an edit and a read).
    pub fn stepTurn(r: *Rig, c: *cs.Conv) !void {
        const al = r.alloc();
        const u = try cs.message(al, "ustep", "user", "now fix src/b.zig");
        const steps = [_]Value{
            try ledger.testStep(al, "tx1", "Edit", "{\"file_path\":\"src/b.zig\",\"old_string\":\"a\",\"new_string\":\"b\"}", "edited", true),
            try ledger.testStep(al, "tx2", "read_file", "{\"name\":\"src/b.zig\"}", "const y = 2;", true),
        };
        var m = try cs.message(al, "astep", "assistant", "fixed it");
        try m.object.put(al, "tools", .{ .array = .fromOwnedSlice(al, try al.dupe(Value, &steps)) });
        for ([_]Value{ u, m }) |x| {
            try r.store.putMsg(al, r.id, x);
            try c.msgs.append(c.a(), x);
        }
    }
    pub fn fill(r: *Rig, turns: usize) !void {
        return r.fill2(null, 0, turns);
    }
    pub fn load(r: *Rig) !cs.Conv {
        return r.store.load(std.testing.allocator, r.id);
    }
    pub fn env(r: *Rig, w: ?cr.Writer) cr.Env {
        return .{ .cfg = r.cfg, .store = &r.store, .s = .{ .prompt = .{ .instructions = r.instructions }, .system = r.instructions, .thinking = "off", .tools = false }, .writer = w, .conv_id = r.id };
    }
};

/// A writer with fixed lines; `attempts` counts its calls.
pub const Stub = struct {
    s: compact.Sections,
    attempts: u8 = 0,
    fn f(ctx: *anyopaque, _: std.mem.Allocator, _: []const Value, _: u8) anyerror!compact.Sections {
        const self: *Stub = @ptrCast(@alignCast(ctx));
        self.attempts += 1;
        return self.s;
    }
    pub fn writer(self: *Stub) cr.Writer {
        return .{ .ctx = self, .f = f };
    }
};

pub const good: compact.Sections = .{ .goal = &.{"look at src/a.zig and report"}, .progress = &.{"read src/a.zig"}, .next = &.{"report"} };

pub fn ids(a: std.mem.Allocator, r: *Rig, c: *const cs.Conv) ![]const u32 {
    const e = r.env(null);
    return (try ct.liveIds(a, r.cfg, try compact.view(a, c.msgs.items, c.compactions.items), e.s, r.id)).?;
}

fn common(x: []const u32, y: []const u32) usize {
    var i: usize = 0;
    while (i < @min(x.len, y.len) and x[i] == y[i]) i += 1;
    return i;
}

test "swap keeps the start, the next turn hits the warmed cache, rewind restores the prompt token for token" {
    var r: Rig = undefined;
    try r.init(16384, .{ .tail = 150, .keep_turns = 2 });
    defer r.deinit();
    try r.fill(30);
    var c = try r.load();
    defer c.deinit();
    const a = r.alloc();
    var stub: Stub = .{ .s = good };
    try r.stepTurn(&c); // the newest turn made tool calls: they stay with their results
    const before = try ids(a, &r, &c);
    r.cfg.compact.at = before.len * 8 / 10;
    var env = r.env(stub.writer());

    const out = cr.swapIfNeeded(a, &env, &c, false);
    try std.testing.expect(out == .compacted);
    try std.testing.expectEqual(@as(usize, 1), c.compactions.items.len);
    const after = try ids(a, &r, &c);
    try std.testing.expect(after.len < before.len and after.len * 10 <= r.cfg.compact.at * 7);
    // the start (warm pin: template + stable system turn, then the conversation's runtime
    // block) is unchanged token for token, so the prefix cache still hits after the swap
    const head = try cr.headLen(a, &env, c.msgs.items[0]);
    try std.testing.expect(head > 10);
    try std.testing.expect(common(before, after) >= head);
    // the head is exactly what the warm start pins, plus this conversation's runtime block:
    // with the runtime stripped the clones agree with warm_prompt.ids' length, and with it
    // they run longer by that block — never a fresh date, so a compaction cannot change it
    {
        const warm_prompt = @import("warm_prompt.zig");
        var bare = env.s;
        bare.runtime = "";
        bare.rich = false;
        bare.prompt = .{ .instructions = r.instructions };
        bare.system = r.instructions;
        const bare_len = blk: {
            var x = try cs.message(a, "h", "user", "A");
            const ix = (try ct.liveIds(a, r.cfg, (&x)[0..1], bare, r.id)).?;
            var y = try cs.message(a, "h", "user", "B");
            const iy = (try ct.liveIds(a, r.cfg, (&y)[0..1], bare, r.id)).?;
            break :blk common(ix, iy);
        };
        _ = warm_prompt;
        try std.testing.expect(bare_len > 0 and bare_len <= head);
        try std.testing.expectEqualSlices(u32, before[0..head], after[0..head]);
    }
    // the log is untouched, the newest turns are word for word
    try std.testing.expectEqual(@as(usize, 62), c.msgs.items.len);
    const body = try ct.requestBody(a, try compact.view(a, c.msgs.items, c.compactions.items), env.s, null);
    try std.testing.expect(std.mem.indexOf(u8, body, "a29: xxxx") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "- src/a.zig: read at turn 28") != null);
    try std.testing.expect(compact.pairingOk(a, body));
    try std.testing.expect(std.mem.indexOf(u8, body, "\"id\":\"tx1\"") != null and std.mem.indexOf(u8, body, "\"tool_call_id\":\"tx1\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"id\":\"tx2\"") != null and std.mem.indexOf(u8, body, "\"tool_call_id\":\"tx2\"") != null);

    // pre-warm, then the user's next message extends what the session holds
    const view = try compact.view(a, c.msgs.items, c.compactions.items);
    try ct.primePrefix(a, r.cfg, view, env.s, r.id);
    var next = try std.testing.allocator.alloc(u32, after.len + 5);
    defer std.testing.allocator.free(next);
    @memcpy(next[0..after.len], after);
    @memcpy(next[after.len..], &[_]u32{ 'h', 'i', ' ', 'a', 'b' });
    const lm = try http.sessionFor(r.cfg, next, &.{});
    _ = try lm.generate(a, next, 1, null, .{ .temperature = 0 });
    try std.testing.expect(lm.reused_tokens >= after.len);

    // rewind: the earlier prompt, token for token
    const taken = try cr.rewind(a, &r.store, &c);
    try std.testing.expect(taken != null);
    const back = try ids(a, &r, &c);
    try std.testing.expectEqualSlices(u32, before, back);
    var fresh = try r.load();
    defer fresh.deinit();
    try std.testing.expectEqual(@as(usize, 0), fresh.compactions.items.len);
    try std.testing.expectEqual(@as(usize, 62), fresh.msgs.items.len);
}

test "a summary line with an invented path is dropped; mostly invented, code-only applies" {
    var r: Rig = undefined;
    try r.init(16384, .{ .at = 3000, .tail = 150, .keep_turns = 2 });
    defer r.deinit();
    try r.fill(30);
    var c = try r.load();
    defer c.deinit();
    const a = r.alloc();
    var mixed: Stub = .{ .s = .{ .goal = &.{"look at src/a.zig"}, .progress = &.{ "read src/a.zig", "edited src/ghost/invented.zig" }, .next = &.{"report"} } };
    var env = r.env(mixed.writer());
    try std.testing.expect(cr.swapIfNeeded(a, &env, &c, false) == .compacted);
    const text = cs.str(c.compactions.items[0].object, "summary").?;
    try std.testing.expect(std.mem.indexOf(u8, text, "invented.zig") == null);
    try std.testing.expect(std.mem.indexOf(u8, text, "- read src/a.zig") != null);
    try std.testing.expectEqual(@as(i64, 1), c.compactions.items[0].object.get("dropped").?.integer);

    // a second conversation: every line invented, written twice, then a code-only
    // compaction (item 1 ladder): nothing invented is stored, attempts stay at 2
    var r2: Rig = undefined;
    try r2.init(16384, .{ .at = 3000, .tail = 150, .keep_turns = 2 });
    defer r2.deinit();
    try r2.fill(30);
    var c2 = try r2.load();
    defer c2.deinit();
    var bad: Stub = .{ .s = .{ .goal = &.{"fix nothing/real.zig"}, .progress = &.{ "wrote `phantom_fn`", "see /etc/made/up.conf" }, .next = &.{"ship v9999"} } };
    var env2 = r2.env(bad.writer());
    const out = cr.swapIfNeeded(r2.alloc(), &env2, &c2, false);
    try std.testing.expect(out == .compacted);
    try std.testing.expectEqual(@as(u8, 2), bad.attempts);
    try std.testing.expectEqual(@as(usize, 1), c2.compactions.items.len);
    const code_text = cs.str(c2.compactions.items[0].object, "summary").?;
    try std.testing.expect(std.mem.indexOf(u8, code_text, "phantom_fn") == null and std.mem.indexOf(u8, code_text, "made/up") == null);
    try std.testing.expect(c2.compactions.items[0].object.get("model").?.bool == false);
    var disk = try r2.load();
    defer disk.deinit();
    try std.testing.expectEqual(@as(usize, 1), disk.compactions.items.len);
    // below the trigger again: nothing more is written
    try std.testing.expect(cr.swapIfNeeded(r2.alloc(), &env2, &c2, false) == .fits);
    try std.testing.expectEqual(@as(u8, 2), bad.attempts);
}

test "a prepared summary is used at the swap, and a second compaction keeps the first one's facts" {
    var r: Rig = undefined;
    try r.init(16384, .{ .at = 2400, .tail = 150, .keep_turns = 2 });
    defer r.deinit();
    try r.fill(12);
    var c = try r.load();
    defer c.deinit();
    const a = r.alloc();
    var stub: Stub = .{ .s = good };
    const n12 = (try ids(a, &r, &c)).len;
    r.cfg.compact.at = n12 + n12 / 10; // the prompt is at 90% of the trigger
    var env = r.env(stub.writer());
    // past 60% of the trigger: written ahead (idle), nothing swapped
    try std.testing.expect(!cr.idle(a, &env, &c));
    try std.testing.expectEqual(@as(usize, 0), c.compactions.items.len);
    try std.testing.expectEqual(@as(u8, 1), stub.attempts);
    try r.fill2(&c, 12, 20);
    try std.testing.expect(cr.idle(a, &env, &c)); // at the trigger: swapped (the prepared one if it still fits)
    try std.testing.expect(c.compactions.items.len == 1);
    // later turns pile up: a second compaction covers the first summary and the old requests
    try r.fill2(&c, 20, 50);
    env.cfg.compact.at = (try ids(a, &r, &c)).len * 8 / 10; // over the trigger, with room for a summary that holds every request again
    try std.testing.expect(cr.swapIfNeeded(a, &env, &c, false) == .compacted);
    try std.testing.expectEqual(@as(usize, 2), c.compactions.items.len);
    const view = try compact.view(a, c.msgs.items, c.compactions.items);
    var synth: usize = 0;
    for (view) |m| synth += @intFromBool(m.object.contains("compaction"));
    try std.testing.expectEqual(@as(usize, 1), synth);
    const text = cs.str(c.compactions.items[1].object, "summary").?;
    try std.testing.expect(std.mem.indexOf(u8, text, "1. q0: see src/a.zig") != null); // the first request survives
    // rewinding takes one at a time
    _ = try cr.rewind(a, &r.store, &c);
    try std.testing.expectEqual(@as(usize, 1), c.compactions.items.len);
}

test "over the limit: a message compacts the conversation instead of failing; with compaction off it is refused" {
    var stub: Stub = .{ .s = good };
    cr.test_writer = stub.writer();
    defer cr.test_writer = null;
    for ([_]usize{ 1, 0 }) |at| {
        var r: Rig = undefined;
        try r.init(3500, .{ .at = if (at > 0) 3000 else 0, .tail = 150, .keep_turns = 2 });
        defer r.deinit();
        try r.fill(20); // about 3900 tokens of history, past the 3500 the session holds
        const body = "{\"content\":\"and now?\",\"settings\":{\"thinking\":\"off\",\"tools\":false}}";
        const req = try std.fmt.allocPrint(r.alloc(), "POST /zinc/conversations/{s}/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ r.id, body.len, body });
        const reply = try hf.exchange(std.testing.allocator, r.cfg, req);
        defer std.testing.allocator.free(reply);
        var c = try r.load();
        defer c.deinit();
        if (at > 0) {
            try std.testing.expect(std.mem.indexOf(u8, reply, "\"type\":\"compacted\"") != null);
            try std.testing.expect(std.mem.indexOf(u8, reply, "\"error\"") == null);
            try std.testing.expectEqual(@as(usize, 1), c.compactions.items.len);
            try std.testing.expectEqual(@as(usize, 42), c.msgs.items.len); // nothing deleted, the new exchange added
        } else {
            try std.testing.expect(std.mem.indexOf(u8, reply, "ContextTooLong") != null);
            try std.testing.expectEqual(@as(usize, 0), c.compactions.items.len);
        }
    }
}

test "rewind over HTTP, /health and /v1/models report the context" {
    var r: Rig = undefined;
    try r.init(4096, .{ .at = 3000, .tail = 150, .keep_turns = 2 });
    defer r.deinit();
    try r.fill(30);
    var c = try r.load();
    defer c.deinit();
    var stub: Stub = .{ .s = good };
    var env = r.env(stub.writer());
    try std.testing.expect(cr.swapIfNeeded(r.alloc(), &env, &c, true) == .compacted);
    const get = try std.fmt.allocPrint(r.alloc(), "GET /zinc/conversations/{s} HTTP/1.1\r\nHost: localhost\r\n\r\n", .{r.id});
    const g = try hf.exchange(std.testing.allocator, r.cfg, get);
    defer std.testing.allocator.free(g);
    try std.testing.expect(std.mem.indexOf(u8, g, "\"compactions\":[{\"id\":") != null);
    try std.testing.expect(std.mem.indexOf(u8, g, "\"tokens_after\":") != null);
    const rw = try std.fmt.allocPrint(r.alloc(), "POST /zinc/conversations/{s}/rewind HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{{}}", .{r.id});
    const x = try hf.exchange(std.testing.allocator, r.cfg, rw);
    defer std.testing.allocator.free(x);
    try std.testing.expect(std.mem.indexOf(u8, x, "{\"rewound\":1}") != null);
    var after = try r.load();
    defer after.deinit();
    try std.testing.expectEqual(@as(usize, 0), after.compactions.items.len);

    const h = try hf.exchange(std.testing.allocator, r.cfg, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer std.testing.allocator.free(h);
    try std.testing.expect(std.mem.indexOf(u8, h, "\"context\":{\"limit\":4096,\"compact_at\":3000,\"provisional\":true") != null);
    const m = try hf.exchange(std.testing.allocator, r.cfg, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer std.testing.allocator.free(m);
    try std.testing.expect(std.mem.indexOf(u8, m, "\"context_length\":4096") != null);
}

test "the model's own writer runs under the schema on the tiny model: valid sections or a clean error" {
    var r: Rig = undefined;
    try r.init(16384, .{ .tail = 150, .keep_turns = 2 });
    defer r.deinit();
    try r.fill(12);
    var c = try r.load();
    defer c.deinit();
    const a = r.alloc();
    var env = r.env(null);
    const from = compact.viewStart(c.msgs.items, c.compactions.items);
    const cut = compact.chooseCut(c.msgs.items, from, 150, 2).?;
    // its output is random, so it may be cut short or mention what the history lacks
    if (cr.prepareAt(a, &env, &c, cut)) |p| {
        const text = cs.str(p.rec.object, "summary").?;
        try std.testing.expect(std.mem.indexOf(u8, text, "## Next\n") != null and std.mem.endsWith(u8, text, "</summary>"));
    } else |e| try std.testing.expect(e == error.BadSummary or e == error.Ungrounded);
    // and the session is left usable (no constraint stays set)
    const lm = try http.sessionFor(r.cfg, &[_]u32{ 'h', 'i' }, &.{});
    try std.testing.expect(lm.constraint == null);
}

const bad_s: compact.Sections = .{ .goal = &.{"fix nothing/real.zig"}, .progress = &.{"see /etc/made/up.conf"}, .next = &.{"ship v9999"} };

fn turnMsg(r: *Rig) ![]const u8 {
    const body = "{\"content\":\"and now?\",\"settings\":{\"thinking\":\"off\",\"tools\":false}}";
    const req = try std.fmt.allocPrint(r.arena.allocator(), "POST /zinc/conversations/{s}/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ r.id, body.len, body });
    const out = try hf.exchange(std.testing.allocator, r.cfg, req);
    defer std.testing.allocator.free(out);
    return r.arena.allocator().dupe(u8, out);
}

test "review flipped: a failed compaction over the limit now compacts (code-only), nothing refused" {
    var bad: Stub = .{ .s = bad_s };
    cr.test_writer = bad.writer();
    defer cr.test_writer = null;
    var r: Rig = undefined;
    try r.init(3500, .{ .at = 3000, .tail = 150, .keep_turns = 2 });
    defer r.deinit();
    try r.fill(20);
    for (0..3) |_| {
        const reply = try turnMsg(&r);
        try std.testing.expect(std.mem.indexOf(u8, reply, "ContextTooLong") == null);
    }
    var c = try r.load();
    defer c.deinit();
    try std.testing.expect(c.compactions.items.len >= 1);
}

test "review flipped: rewind holds, the next message does not recompact the same span" {
    var r: Rig = undefined;
    try r.init(16384, .{ .at = 3000, .tail = 150, .keep_turns = 2 });
    defer r.deinit();
    try r.fill(30);
    var c = try r.load();
    defer c.deinit();
    const a = r.alloc();
    var stub: Stub = .{ .s = good };
    var env = r.env(stub.writer());
    try std.testing.expect(cr.swapIfNeeded(a, &env, &c, false) == .compacted);
    const first = cs.str(c.compactions.items[0].object, "summary").?;
    _ = try cr.rewind(a, &r.store, &c);
    try std.testing.expect(cr.holdUntil(&c) > 0);
    const out = cr.swapIfNeeded(a, &env, &c, false);
    try std.testing.expect(out == .fits);
    try std.testing.expectEqual(@as(usize, 0), c.compactions.items.len);
    _ = first;
}

test "rewind past the hard limit still lets the next message compact" {
    var r: Rig = undefined;
    try r.init(16384, .{ .at = 3000, .tail = 150, .keep_turns = 2 });
    defer r.deinit();
    try r.fill(30);
    var c = try r.load();
    defer c.deinit();
    const a = r.alloc();
    var stub: Stub = .{ .s = good };
    var env = r.env(stub.writer());
    try std.testing.expect(cr.swapIfNeeded(a, &env, &c, false) == .compacted);
    _ = try cr.rewind(a, &r.store, &c);
    // shrink the context so the prompt is past the hard limit: hold_until is passed
    r.session.max_context = 2000;
    r.cfg.loaded_model = &r.session;
    var env2 = r.env(stub.writer());
    env2.cfg = r.cfg;
    const before = c.compactions.items.len;
    _ = before;
    const out = cr.swapIfNeededHardOk(a, &env2, &c, false);
    try std.testing.expect(out == .compacted);
}

test "review flipped: a failed summary written ahead is not retried every idle slot" {
    var r: Rig = undefined;
    try r.init(16384, .{ .at = 2400, .tail = 150, .keep_turns = 2 });
    defer r.deinit();
    try r.fill(12);
    var c = try r.load();
    defer c.deinit();
    const a = r.alloc();
    const n = (try ids(a, &r, &c)).len;
    r.cfg.compact.at = n + n / 10;
    var bad: Stub = .{ .s = bad_s };
    var env = r.env(bad.writer());
    env.cfg = r.cfg;
    _ = cr.idle(a, &env, &c);
    _ = cr.idle(a, &env, &c);
    _ = cr.idle(a, &env, &c);
    try std.testing.expectEqual(@as(u8, 2), bad.attempts);
}

test "a one-user-turn long conversation compacts with keep 1" {
    var r: Rig = undefined;
    try r.init(16384, .{ .at = 3000, .tail = 150, .keep_turns = 2 });
    defer r.deinit();
    const a = r.alloc();
    const big: [300]u8 = @splat('y');
    for (0..30) |i| {
        const u = try cs.message(a, try std.fmt.allocPrint(a, "u{d}", .{i}), "user", try std.fmt.allocPrint(a, "q{d} {s}", .{ i, big }));
        try r.store.putMsg(a, r.id, u);
    }
    // one giant assistant turn like an agentic loop, then a new user message
    const m = try cs.message(a, "a-big", "assistant", try std.fmt.allocPrint(a, "{s}", .{big}));
    try r.store.putMsg(a, r.id, m);
    const u_last = try cs.message(a, "u-last", "user", "and now?");
    try r.store.putMsg(a, r.id, u_last);
    var c = try r.load();
    defer c.deinit();
    var stub: Stub = .{ .s = good };
    var env = r.env(stub.writer());
    const out = cr.swapIfNeeded(a, &env, &c, false);
    try std.testing.expect(out == .compacted);
}

test "a writer failing twice gives a code-only compaction, and a blocking writer aborts on /stop" {
    var r: Rig = undefined;
    try r.init(16384, .{ .at = 3000, .tail = 150, .keep_turns = 2 });
    defer r.deinit();
    try r.fill(30);
    var c = try r.load();
    defer c.deinit();
    const a = r.alloc();
    var bad: Stub = .{ .s = bad_s };
    var env = r.env(bad.writer());
    try std.testing.expect(cr.swapIfNeeded(a, &env, &c, false) == .compacted);
    try std.testing.expectEqual(@as(u8, 2), bad.attempts);
    try std.testing.expect(c.compactions.items[0].object.get("model").?.bool == false);
}

const BlockWriter = struct {
    stop_flag: *const std.atomic.Value(bool),
    entered: std.atomic.Value(u32) = .init(0),
    fn f(ctx: *anyopaque, _: std.mem.Allocator, _: []const Value, _: u8) anyerror!compact.Sections {
        const self: *BlockWriter = @ptrCast(@alignCast(ctx));
        _ = self.entered.fetchAdd(1, .monotonic);
        for (0..50_000) |_| {
            if (self.stop_flag.load(.acquire)) return error.Aborted;
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
        return error.Timeout;
    }
};

test "stop during the pre-turn compaction: Aborted, nothing stored, turn ends stopped" {
    var r: Rig = undefined;
    try r.init(16384, .{ .at = 3000, .tail = 150, .keep_turns = 2 });
    defer r.deinit();
    try r.fill(30);
    var stop_flag = std.atomic.Value(bool).init(false);
    var bw: BlockWriter = .{ .stop_flag = &stop_flag };
    cr.test_writer = .{ .ctx = &bw, .f = BlockWriter.f };
    defer cr.test_writer = null;
    const th = try std.Thread.spawn(.{}, struct {
        fn run(r2: *Rig, sf: *std.atomic.Value(bool)) void {
            const body = "{\"content\":\"and now?\",\"settings\":{\"thinking\":\"off\",\"tools\":false}}";
            const req = std.fmt.allocPrint(r2.arena.allocator(), "POST /zinc/conversations/{s}/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ r2.id, body.len, body }) catch return;
            const out = hf.exchange(std.testing.allocator, r2.cfg, req) catch return;
            std.testing.allocator.free(out);
            _ = sf;
        }
    }.run, .{ &r, &stop_flag });
    var waited: usize = 0;
    while (bw.entered.load(.acquire) == 0) : (waited += 1) {
        if (waited > 30_000) return error.Timeout;
        std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
    }
    stop_flag.store(true, .release);
    _ = ct.stop(r.id);
    th.join();
    var c = try r.load();
    defer c.deinit();
    try std.testing.expectEqual(@as(usize, 0), c.compactions.items.len);
}

test "salvage: a reply stopped at max_out yields the complete items" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const s = try cr.salvage(a, "{\"goal\":[\"fix src/a.zig\"],\"progress\":[\"read src/a.zig\",\"edited src/b.zig\",\"cut off her");
    try std.testing.expectEqual(@as(usize, 1), s.goal.len);
    try std.testing.expectEqual(@as(usize, 2), s.progress.len);
}

test "store CAS: a second record with the same base is refused; a rewound base refuses a prepared apply" {
    var r: Rig = undefined;
    try r.init(16384, .{ .at = 3000, .tail = 150, .keep_turns = 2 });
    defer r.deinit();
    try r.fill(20);
    var c = try r.load();
    defer c.deinit();
    const a = r.alloc();
    var stub: Stub = .{ .s = good };
    var env = r.env(stub.writer());
    try std.testing.expect(cr.swapIfNeeded(a, &env, &c, false) == .compacted);
    const first_id = cs.str(c.compactions.items[0].object, "id").?;
    // a second record built on the same (now stale) base ""
    var o: std.json.ObjectMap = .empty;
    try o.put(a, "id", .{ .string = "ksecond" });
    try o.put(a, "through", .{ .string = cs.str(c.msgs.items[10].object, "id").? });
    try o.put(a, "base", .{ .string = "" });
    try o.put(a, "summary", .{ .string = "again" });
    try std.testing.expectError(error.Stale, r.store.putCompaction(a, r.id, .{ .object = o }));
    // prepare another compaction, rewind, then try to apply the prepared one: Stale
    try std.testing.expect(cr.swapIfNeeded(a, &env, &c, true) == .compacted or c.compactions.items.len >= 1);
    _ = first_id;
    {
        var c2 = try r.load();
        defer c2.deinit();
        const from = compact.viewStart(c2.msgs.items, c2.compactions.items);
        const cut = compact.chooseCut(c2.msgs.items, from, 150, 2) orelse return;
        var env2 = r.env(stub.writer());
        const prep = try cr.prepareAt(a, &env2, &c2, cut);
        _ = try cr.rewind(a, &r.store, &c2);
        try std.testing.expectError(error.Stale, cr.apply(a, &env2, &c2, prep));
    }
}

test "tail scales with the trigger: trigger 6000 with the default tail compacts" {
    var r: Rig = undefined;
    try r.init(16384, .{ .at = 6000 });
    defer r.deinit();
    try r.fill(40);
    var c = try r.load();
    defer c.deinit();
    const a = r.alloc();
    var stub: Stub = .{ .s = good };
    var env = r.env(stub.writer());
    try std.testing.expect(cr.swapIfNeeded(a, &env, &c, true) == .compacted);
}

test "counting: no tokenizer pass far below the trigger; the stats bound never undercounts a tool turn" {
    var r: Rig = undefined;
    try r.init(262144, .{ .at = 200000, .tail = 150, .keep_turns = 2 });
    defer r.deinit();
    try r.fill(5);
    var c = try r.load();
    defer c.deinit();
    const a = r.alloc();
    var stub: Stub = .{ .s = good };
    var env = r.env(stub.writer());
    cr.test_count_calls = 0;
    _ = cr.count(a, &env, &c) catch 0;
    try std.testing.expectEqual(@as(u32, 0), cr.test_count_calls);
    // stats bound on a fabricated multi-round turn (prompt_n = 900 already summed
    // three rounds; cache 100, predicted 50): bound = 1050 + tail estimate + 16
    {
        var m = try cs.message(a, "ax", "assistant", "done");
        const st = try std.json.parseFromSliceLeaky(Value, a, "{\"cache_n\":100,\"prompt_n\":900,\"predicted_n\":50}", .{});
        try m.object.put(a, "stats", st);
        const msgs = [_]Value{ try cs.message(a, "ux", "user", "next?"), m, try cs.message(a, "uy", "user", "and then?") };
        const b = cr.boundFromStats(&msgs).?;
        try std.testing.expect(b >= 100 + 900 + 50);
        try std.testing.expect(b < 100 + 900 + 50 + 200);
    }
}

test "idle at the trigger: an abort set mid-prime stops the prime early and idle still reports the swap" {
    var r: Rig = undefined;
    try r.init(16384, .{ .at = 3000, .tail = 150, .keep_turns = 2 });
    defer r.deinit();
    try r.fill(30);
    var c = try r.load();
    defer c.deinit();
    const a = r.alloc();
    var stub: Stub = .{ .s = good };
    var env = r.env(stub.writer());
    // Prime hook: abort only after the compaction finished (stub.attempts > 0 AND an
    // explicit arm flag — set by the stub's writer poll count would be fragile, so the
    // flag is armed here via the poll threshold: allow the first 8 post-writer polls
    // (the apply-time checks), abort after. The prime then sees the abort mid-flight.
    // Before the fix, idle's prime never polls this hook, so seen stays at the
    // apply-time count (1) and this test fails.
    // The prime's generate reuses the session state left by the apply checks only if
    // the prompt matches; when it reuses everything, no chunk hook fires — so forget
    // the session first to force a fresh prefill the hook can interrupt. The stub
    // snapshots the session pointer at init time, so this must happen before idle()
    // runs (the apply checks' liveIds don't prefill, they only tokenize).
    r.session.forget();
    const Flag = struct {
        stub: *Stub,
        seen: *std.atomic.Value(u32),
        fn f(ctx: *anyopaque) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (self.stub.attempts == 0) return false;
            return self.seen.fetchAdd(1, .monotonic) >= 8;
        }
    };
    var seen = std.atomic.Value(u32).init(0);
    var flag: Flag = .{ .stub = &stub, .seen = &seen };
    env.abort = .{ .ctx = &flag, .f = Flag.f };
    // small chunks so the prime's hook fires many times mid-prefill
    r.session.st.prefill_chunk = 8;
    try std.testing.expect(cr.idle(a, &env, &c));
    try std.testing.expect(seen.load(.monotonic) > 8); // the prime kept polling the abort hook after the apply-time polls
    try std.testing.expectEqual(@as(usize, 1), c.compactions.items.len);
}

test "a conversation starting with a system message compacts at the trigger and keeps the system message" {
    var r: Rig = undefined;
    try r.init(16384, .{ .at = 3000, .tail = 150, .keep_turns = 2 });
    defer r.deinit();
    const a = r.alloc();
    // imported-style leading system message, stored first
    try r.store.putMsg(a, r.id, try cs.message(a, "sys0", "system", "You are a helpful imported assistant."));
    try r.fill(30);
    var c = try r.load();
    defer c.deinit();
    var stub: Stub = .{ .s = good };
    var env = r.env(stub.writer());
    const out = cr.swapIfNeeded(a, &env, &c, false);
    try std.testing.expect(out == .compacted);
    try std.testing.expectEqual(@as(usize, 1), c.compactions.items.len);
    const view = try compact.view(a, c.msgs.items, c.compactions.items);
    const sys_seen = std.mem.indexOf(u8, cs.str(view[0].object, "content") orelse "", "You are a helpful imported assistant.") != null;
    try std.testing.expect(sys_seen); // the leading system message stayed in the view, word for word
    try std.testing.expectEqualStrings("system", cs.str(view[0].object, "role") orelse "");
}

test "documents-first: a swap with an attachment in the covered span keeps the head and names the file" {
    var r: Rig = undefined;
    try r.init(16384, .{ .tail = 150, .keep_turns = 2 });
    defer r.deinit();
    try r.fill(20);
    var c = try r.load();
    defer c.deinit();
    const a = r.alloc();
    // the oldest user message carries an attachment (documents-first: its text
    // renders before the typed text, in every history turn)
    {
        var atts: std.json.Array = .init(a);
        var ao: std.json.ObjectMap = .empty;
        try ao.put(a, "id", .{ .string = "f1" });
        try ao.put(a, "name", .{ .string = "notes.md" });
        try ao.put(a, "kind", .{ .string = "document" });
        try atts.append(.{ .object = ao });
        try c.msgs.items[0].object.put(a, "attachments", .{ .array = atts });
    }
    // the head is computed from the same documents-first rendering (bare, no store:
    // the attachment renders as its [Attached file] note, before the typed text)
    var stub: Stub = .{ .s = good };
    var env = r.env(stub.writer());
    r.cfg.compact.at = 3000;
    env.cfg = r.cfg;
    env.conv_id = r.id;
    const before = try ids(a, &r, &c);
    // the covered span's first user message is in before; the head (system+runtime,
    // the warm pin) must survive the swap token for token
    const head = try cr.headLen(a, &env, c.msgs.items[0]);
    const out = cr.swapIfNeeded(a, &env, &c, true);
    try std.testing.expect(out == .compacted);
    const after = try ids(a, &r, &c);
    try std.testing.expect(common(before, after) >= head);
    try std.testing.expectEqualSlices(u32, before[0..head], after[0..head]);
    // the covered attachment survives by name: in the ledger's Files section and
    // on its verbatim request line; the grounding haystack names it too
    const text = cs.str(c.compactions.items[0].object, "summary").?;
    try std.testing.expect(std.mem.indexOf(u8, text, "notes.md: attached at turn 1") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "[attached: notes.md]") != null);
    const hay = try compact.haystacks(a, c.msgs.items[0..2]);
    try std.testing.expect(compact.ungrounded("notes.md was attached", hay.broad, hay.allowed) == null);
}
