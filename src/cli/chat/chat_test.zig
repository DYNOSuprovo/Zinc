//! End to end on the tiny model, no terminal: turns reuse the prefix, /retry and /undo come
//! back to a saved state, Ctrl+C keeps the partial reply, /save and /load round trip.
const std = @import("std");
const engine = @import("../../engine/model.zig");
const testdata = @import("../../engine/testdata.zig");
const bpe = @import("../../tok/bpe.zig");
const turn = @import("turn.zig");
const Chat = @import("repl.zig").Chat;
const Store = @import("../../server/conv_store.zig").Store;

/// One token per printable ASCII byte, plus the chat template's control tokens.
pub fn tinyTokenizer(a: std.mem.Allocator) !bpe.Tokenizer {
    var j: std.Io.Writer.Allocating = .init(a);
    defer j.deinit();
    const w = &j.writer;
    try w.writeAll("{\"model\":{\"vocab\":{\"\\n\":10");
    for (0x20..0x7f) |b| {
        try w.writeAll(",\"");
        if (b == '"' or b == '\\') try w.writeByte('\\');
        try w.print("{c}\":{d}", .{ @as(u8, @intCast(b)), b });
    }
    try w.writeAll("},\"merges\":[]},\"added_tokens\":[");
    const specials = [_][]const u8{ "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>" };
    for (specials, 0..) |s, i| try w.print("{s}{{\"id\":{d},\"content\":\"{s}\"}}", .{ if (i > 0) "," else "", 200 + i, s });
    try w.writeAll("]}");
    return bpe.Tokenizer.loadHuggingFaceJson(a, j.written());
}

const Stopper = struct {
    calls: usize = 0,
    at: usize,
    fn f(ctx: *anyopaque) bool {
        const s: *Stopper = @ptrCast(@alignCast(ctx));
        s.calls += 1;
        return s.calls >= s.at;
    }
};

test "chat turns on the tiny model reuse the prefix; retry, undo, stop, save and load" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try engine.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(gpa, &model, null);
    defer session.deinit();
    session.max_context = 4096;
    var tok = try tinyTokenizer(arena);
    var eng: turn.Engine = .{ .gpa = gpa, .session = &session, .tok = &tok, .max_tokens = 12 };
    defer eng.deinit();
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    var c = Chat.init(gpa, io, .{ .local = &eng }, &out.writer, false);
    defer c.deinit();

    try std.testing.expect(try c.line("/think off"));
    try std.testing.expect(try c.line("hello there"));
    const first = eng.last;
    try std.testing.expectEqual(@as(usize, 0), first.reused);
    try std.testing.expect(first.prompt > 10);

    try std.testing.expect(try c.line("and again"));
    const second = eng.last;
    try std.testing.expect(second.reused >= first.prompt);
    try std.testing.expect(second.reused < second.prompt);
    try std.testing.expectEqual(@as(usize, 4), c.convo.msgs.items.len);

    // /retry samples the last reply again from the state after the first prompt
    try std.testing.expect(try c.line("/retry"));
    try std.testing.expectEqual(second.prompt, eng.last.prompt);
    try std.testing.expect(eng.last.reused >= first.prompt);
    try std.testing.expectEqual(@as(usize, 4), c.convo.msgs.items.len);

    // /undo drops the exchange; the next message still starts from a saved state
    try std.testing.expect(try c.line("/undo"));
    try std.testing.expectEqual(@as(usize, 2), c.convo.msgs.items.len);
    try std.testing.expect(try c.line("something else"));
    try std.testing.expect(eng.last.reused >= first.prompt);

    // Ctrl+C: the reply stops at the next token and what came stays in the conversation
    var stop: Stopper = .{ .at = 3 };
    c.disp.poll = .{ .ctx = &stop, .f = Stopper.f };
    try std.testing.expect(try c.line("/max 64"));
    try std.testing.expect(try c.line("go on"));
    c.disp.poll = null;
    const goon = eng.last;
    try std.testing.expect(eng.last.tokens <= 2);
    try std.testing.expectEqual(eng.last.tokens == 2, eng.last.interrupted);
    try std.testing.expectEqual(@as(usize, 6), c.convo.msgs.items.len);

    // /save and /load
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
    const path = try std.fmt.allocPrint(arena, "{s}/c.json", .{dir});
    const saved = try c.convo.toJson(gpa);
    defer gpa.free(saved);
    try std.testing.expect(try c.line(try std.fmt.allocPrint(arena, "/save {s}", .{path})));
    try std.testing.expect(try c.line("/clear"));
    try std.testing.expectEqual(@as(usize, 0), c.convo.msgs.items.len);
    try std.testing.expect(try c.line(try std.fmt.allocPrint(arena, "/load {s}", .{path})));
    const loaded = try c.convo.toJson(gpa);
    defer gpa.free(loaded);
    try std.testing.expectEqualStrings(saved, loaded);

    // a turn on another conversation resets the session; the saved states survive it
    try std.testing.expect(try c.line("/clear"));
    try std.testing.expect(try c.line("zzz"));
    try std.testing.expect(try c.line(try std.fmt.allocPrint(arena, "/load {s}", .{path})));
    try std.testing.expect(try c.line("more"));
    try std.testing.expect(eng.last.reused >= goon.prompt);

    // without saved states a retry prefills everything again
    eng.dropMarks();
    eng.keep = 0;
    try std.testing.expect(try c.line("one more"));
    try std.testing.expect(try c.line("/retry"));
    try std.testing.expectEqual(@as(usize, 0), eng.last.reused);

    try std.testing.expect(try c.line("/image x.png")); // no vision encoder: refused, no crash
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "no vision encoder") != null);
    try std.testing.expect(!try c.line("/exit"));
}

test "the thinking budget ends the thinking; a cut reply continues from its own tokens" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try engine.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(gpa, &model, null);
    defer session.deinit();
    var tok = try tinyTokenizer(arena_state.allocator());
    var eng: turn.Engine = .{ .gpa = gpa, .session = &session, .tok = &tok, .max_tokens = 5 };
    defer eng.deinit();
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    var c = Chat.init(gpa, std.testing.io, .{ .local = &eng }, &out.writer, false);
    defer c.deinit();
    errdefer std.debug.print("output: {s}\n", .{out.written()});
    try std.testing.expect(try c.line("/think 4"));
    try std.testing.expect(try c.line("tell me a story"));
    const r = eng.last;
    try std.testing.expect(r.think_cut); // the tiny model never closes its thinking itself
    try std.testing.expectEqual(@as(usize, 4), r.thought);
    const m = c.convo.last().?;
    // the bridge as this tokenizer gives it back, at the end of the thinking
    const tb = @import("../../engine/think_budget.zig");
    const bridge = try tok.decode(arena_state.allocator(), try tok.encode(arena_state.allocator(), tb.bridge_text));
    const want = std.mem.trim(u8, bridge, " \n");
    if (!std.mem.endsWith(u8, std.mem.trimEnd(u8, m.reasoning, " \n"), want)) {
        std.debug.print("reasoning: {s}\nwant end: {s}\n", .{ m.reasoning, want });
        return error.TestUnexpectedResult;
    }
    try std.testing.expect(r.truncated and c.cut);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "reply cut at 5 tokens") != null);

    // 'continue' carries on from the reply's tokens: nothing is prefilled again
    const before = m.content.len;
    try std.testing.expect(try c.line("continue"));
    try std.testing.expect(eng.last.reused + 1 >= r.prompt + r.tokens);
    try std.testing.expectEqual(@as(usize, 2), c.convo.msgs.items.len);
    // (the tiny model may end the reply at once: its text depends on other tests' globals)
    try std.testing.expect(c.convo.last().?.content.len >= before);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "error:") == null);

    // levels change only the budget: the prompt keeps its prefix
    try std.testing.expect(try c.line("/think high"));
    try std.testing.expect(try c.line("/max 2"));
    try std.testing.expect(try c.line("and then"));
    try std.testing.expect(eng.last.reused >= r.prompt);
}

test "answer now during thinking closes it and the reply answers (tiny model)" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try engine.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(gpa, &model, null);
    defer session.deinit();
    var tok = try tinyTokenizer(arena);
    var eng: turn.Engine = .{ .gpa = gpa, .session = &session, .tok = &tok, .max_tokens = 20 };
    defer eng.deinit();
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    var c = Chat.init(gpa, std.testing.io, .{ .local = &eng }, &out.writer, false);
    defer c.deinit();
    try std.testing.expect(try c.line("/think 400"));
    // press "answer now" after a couple of tokens, as Ctrl+A would
    var now_calls: usize = 0;
    const Now = struct {
        calls: *usize,
        fn f(ctx: *anyopaque) bool {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            s.calls.* += 1;
            return s.calls.* >= 3;
        }
    };
    var now: Now = .{ .calls = &now_calls };
    c.disp.poll_now = .{ .ctx = &now, .f = Now.f };
    try std.testing.expect(try c.line("tell me a story"));
    c.disp.poll_now = null;
    const r = eng.last;
    try std.testing.expect(r.answered_now);
    try std.testing.expect(r.think_cut or r.answered_now);
    try std.testing.expect(r.tokens > 0);
    try std.testing.expect(c.convo.last() != null and std.mem.eql(u8, @tagName(c.convo.last().?.role), "assistant"));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "error:") == null);
}

test "Ctrl+C during a speculative reply ends it normally" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try engine.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(gpa, &model, null);
    defer session.deinit();
    session.lookup = try engine.spec.Lookup.init(gpa, 4, .{});
    var tok = try tinyTokenizer(arena_state.allocator());
    var eng: turn.Engine = .{ .gpa = gpa, .session = &session, .tok = &tok, .max_tokens = 32, .keep = 0 };
    defer eng.deinit();
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    var c = Chat.init(gpa, std.testing.io, .{ .local = &eng }, &out.writer, false);
    defer c.deinit();
    try std.testing.expect(try c.line("/temp 0"));
    for ([_]usize{ 1, 4 }) |at| {
        var stop: Stopper = .{ .at = at };
        c.disp.poll = .{ .ctx = &stop, .f = Stopper.f };
        try std.testing.expect(try c.line("tell me more"));
        try std.testing.expect(eng.last.tokens < at);
        try std.testing.expectEqual(@as(?@import("convo.zig").Role, .assistant), if (c.convo.last()) |m| m.role else null);
    }
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "error") == null);
}

test "Ctrl+C in a long prefill stops the turn; the next one goes on from the chunks read" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try engine.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(gpa, &model, null);
    defer session.deinit();
    session.st.prefill_chunk = 4;
    var tok = try tinyTokenizer(arena_state.allocator());
    var eng: turn.Engine = .{ .gpa = gpa, .session = &session, .tok = &tok, .max_tokens = 8 };
    defer eng.deinit();
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    var c = Chat.init(gpa, std.testing.io, .{ .local = &eng }, &out.writer, false);
    defer c.deinit();
    try std.testing.expect(try c.line("/think off"));
    var stop: Stopper = .{ .at = 1 };
    c.disp.poll = .{ .ctx = &stop, .f = Stopper.f };
    try std.testing.expect(try c.line("a prompt that takes several chunks"));
    c.disp.poll = null;
    try std.testing.expect(eng.last.interrupted);
    try std.testing.expectEqual(@as(usize, 0), eng.last.tokens);
    try std.testing.expect(session.history.items.len >= 4);
    try std.testing.expect(try c.line("go on"));
    try std.testing.expect(!eng.last.interrupted);
    try std.testing.expect(eng.last.reused >= 4);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "error") == null);
}

test "zn chat saves to the conversation store; /history and resume continue one" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try engine.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(gpa, &model, null);
    defer session.deinit();
    var tok = try tinyTokenizer(arena);
    var eng: turn.Engine = .{ .gpa = gpa, .session = &session, .tok = &tok, .max_tokens = 6 };
    defer eng.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var store: Store = .{ .io = io, .dir = try std.fmt.allocPrint(arena, ".zig-cache/tmp/{s}/conv", .{tmp.sub_path}) };
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();

    var c = Chat.init(gpa, io, .{ .local = &eng }, &out.writer, false);
    c.store = &store;
    try std.testing.expect(try c.line("/system be brief"));
    try std.testing.expect(try c.line("/think off"));
    try std.testing.expect(try c.line("hello giraffe"));
    try std.testing.expect(try c.line("tell me more"));
    const id = try arena.dupe(u8, c.conv_id.?);
    const before = try c.convo.toJson(gpa);
    defer gpa.free(before);
    try std.testing.expect(try c.line("/clear"));
    try std.testing.expect(try c.line("another topic"));
    c.deinit();

    try std.testing.expectEqual(@as(usize, 2), (try store.list(arena, "")).len);
    try std.testing.expectEqualStrings("hello giraffe", (try store.list(arena, "giraffe"))[0].title);

    // what the server stored on a message (tool steps, stats) survives zn chat going on
    {
        var c0 = try store.load(gpa, id);
        defer c0.deinit();
        var last = c0.msgs.items[c0.msgs.items.len - 1];
        try last.object.put(c0.a(), "tools", try std.json.parseFromSliceLeaky(std.json.Value, c0.a(), "[{\"id\":\"t1\",\"name\":\"web_search\"}]", .{}));
        try store.putMsg(arena, id, last);
    }

    // a new session resumes it by id (as --resume ID); the conversation comes back whole
    var d = Chat.init(gpa, io, .{ .local = &eng }, &out.writer, false);
    defer d.deinit();
    d.store = &store;
    try @import("saved.zig").resumeFrom(&d, id);
    const after = try d.convo.toJson(gpa);
    defer gpa.free(after);
    try std.testing.expectEqualStrings(before, after);
    try std.testing.expect(try d.line("one more"));
    {
        var c1 = try store.load(gpa, id);
        defer c1.deinit();
        try std.testing.expectEqual(@as(usize, 7), c1.msgs.items.len);
        try std.testing.expect(c1.msgs.items[4].object.get("tools") != null);
    }
    try std.testing.expect(try d.line("/history"));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "2. another topic") != null);
    try std.testing.expect(try d.line("/history 2"));
    try std.testing.expectEqualStrings("another topic", d.convo.msgs.items[0].content);
    try std.testing.expect(try d.line("and more"));
    try std.testing.expect(try d.line("/undo"));
    var e = try store.load(gpa, d.conv_id.?);
    defer e.deinit();
    try std.testing.expectEqual(@as(usize, 3), e.msgs.items.len); // the system prompt too
    try std.testing.expectEqual(@as(usize, 2), (try store.list(arena, "")).len);
}

test "continue after a cut inside the thinking has the cap's remainder, not a fresh one" {
    const T = turn.Engine;
    try std.testing.expectEqual(@as(?usize, null), T.contCap(false, 4096, 100));
    try std.testing.expectEqual(@as(?usize, null), T.contCap(true, 0, 0));
    try std.testing.expectEqual(@as(?usize, 3996), T.contCap(true, 4096, 100));
    try std.testing.expectEqual(@as(?usize, 256), T.contCap(true, 4096, 4090)); // never none
}
