//! The loop over a scripted generator: prompts only grow, client calls end the turn, the
//! step limit holds, manual mode waits for a decision.
const std = @import("std");
const testing = std.testing;
const loop = @import("loop.zig");
const tool = @import("tool.zig");
const approvals = @import("approvals.zig");
const builtins = @import("builtins.zig");
const files_test = @import("files_test.zig");
const fixture = @import("../tok/grammar_fixture.zig");

const Script = struct {
    tok: *const @import("../tok/bpe.zig").Tokenizer,
    replies: []const []const u8, // raw model text per step
    prompts: std.ArrayList([]const u32) = .empty,
    choices: std.ArrayList(loop.Choice) = .empty,
    last: []const u32 = &.{},
    /// set during the first step (the "answer now" race in tests)
    flag: ?*std.atomic.Value(bool) = null,

    fn step(ctx: *anyopaque, a: std.mem.Allocator, prompt: []const u32, choice: loop.Choice, sink: loop.Sink) anyerror!loop.StepOut {
        const s: *Script = @ptrCast(@alignCast(ctx));
        try s.prompts.append(a, prompt);
        try s.choices.append(a, choice);
        if (s.flag) |f| if (s.prompts.items.len == 1) f.store(true, .release); // pressed mid-step
        const i = @min(s.prompts.items.len - 1, s.replies.len - 1);
        const text = s.replies[i];
        var calls: std.ArrayList([]const u8) = .empty;
        var rest = text;
        while (std.mem.indexOf(u8, rest, "<tool_call>")) |at| {
            const end = std.mem.indexOf(u8, rest, "</tool_call>").?;
            try calls.append(a, rest[at + "<tool_call>".len .. end]);
            rest = rest[end + "</tool_call>".len ..];
        }
        if (std.mem.indexOf(u8, text, "<tool_call>") != 0) try sink.send(.{ .content = std.mem.sliceTo(text, '<') });
        const reused = if (s.last.len > 0 and std.mem.startsWith(u32, prompt, s.last)) s.last.len else 0;
        const ids = try s.tok.encode(a, text);
        s.last = try std.mem.concat(a, u32, &.{ prompt, ids });
        return .{ .ids = ids, .calls = calls.items, .reused = reused };
    }
};

const Echo = struct {
    fn call(_: *const tool.Tool, c: *tool.Ctx, args: std.json.ObjectMap) anyerror!tool.Result {
        return .{ .text = try std.fmt.allocPrint(c.arena, "page for {s}", .{tool.str(args, "path") orelse "?"}), .summary = "Read 1 page", .sources = &.{.{ .n = 1, .title = "T", .url = "http://x" }} };
    }
};

const Events = struct {
    a: std.mem.Allocator,
    log: std.ArrayList(u8) = .empty,
    fn f(ctx: *anyopaque, ev: loop.Event) anyerror!void {
        const e: *Events = @ptrCast(@alignCast(ctx));
        switch (ev) {
            .zinc => |z| try e.log.print(e.a, "{s}\n", .{z}),
            .client_call => |c| try e.log.print(e.a, "client {s} {s}\n", .{ c.name, c.arguments }),
            else => {},
        }
    }
};

fn setup(reg: *tool.Registry) !void {
    try reg.add(.{ .name = "read_file", .description = "read", .schema = "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}}}", .verb = "Reading", .subject = "path", .call = Echo.call });
}

const call_rf = "<tool_call>\n<function=read_file>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>";

test "built-in calls run and the prompt grows by appending only" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try setup(&reg);
    var script: Script = .{ .tok = &tok, .replies = &.{ call_rf, "ok" ++ call_rf, "done" } };
    var ev: Events = .{ .a = a };
    const tenv: tool.Env = .{};
    const prompt = try tok.encode(a, "hi");
    var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = prompt, .thinking = false }, .{ .ctx = &ev, .f = Events.f });
    defer o.deinit();
    try testing.expectEqual(@as(usize, 3), o.gens.len);
    try testing.expectEqual(@as(usize, 2), o.steps.len);
    try testing.expectEqualStrings("okdone", o.content);
    try testing.expectEqualStrings("stop", o.finish());
    for (o.gens[1..], o.gens[0 .. o.gens.len - 1]) |g, prev| try testing.expectEqual(prev.prompt + prev.produced, g.reused);
    const p1 = try tok.decode(a, script.prompts.items[1]);
    try testing.expect(std.mem.endsWith(u8, p1, "</tool_call><|im_end|>\n<|im_start|>tool\npage for a\n<|im_end|>\n<|im_start|>assistant\n<think></think>"));
    try testing.expectEqual(loop.Choice.request, script.choices.items[0]);
    try testing.expectEqual(loop.Choice.auto, script.choices.items[1]);
    try testing.expect(std.mem.indexOf(u8, ev.log.items, "\"type\":\"tool_start\",\"id\":\"t") != null);
    try testing.expect(std.mem.indexOf(u8, ev.log.items, "\"summary\":\"Reading \u{201c}a\u{201d}\"") != null);
    try testing.expect(std.mem.indexOf(u8, ev.log.items, "\"sources\":[{\"n\":1,\"title\":\"T\",\"url\":\"http://x\",") != null);
}

test "a client tool ends the turn; the step limit ends it without tools" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try setup(&reg);
    const tenv: tool.Env = .{};
    const prompt = try tok.encode(a, "hi");
    {
        var script: Script = .{ .tok = &tok, .replies = &.{"<tool_call>\n<function=mine>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>"} };
        var ev: Events = .{ .a = a };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = prompt, .thinking = true }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        try testing.expectEqualStrings("tool_calls", o.finish());
        try testing.expectEqualStrings("mine", o.client_calls[0].name);
        try testing.expectEqualStrings("client mine {\"x\": \"1\"}\n", ev.log.items);
    }
    {
        var script: Script = .{ .tok = &tok, .replies = &.{call_rf} };
        var ev: Events = .{ .a = a };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .max_steps = 3 }, .{ .prompt = prompt, .thinking = true }, .{ .ctx = &ev, .f = Events.f });
        defer o.deinit();
        try testing.expectEqual(@as(usize, 3), o.gens.len);
        try testing.expectEqual(@as(usize, 2), o.steps.len);
        try testing.expectEqual(loop.Choice.none, script.choices.items[2]);
        const p1 = try tok.decode(a, script.prompts.items[1]);
        try testing.expect(std.mem.endsWith(u8, p1, "<|im_start|>assistant\n<think>"));
    }
}

test "answer now during a tool round cancels the call (pairing kept) and an answer follows" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try setup(&reg);
    const tenv: tool.Env = .{};
    // pressed: the call is cancelled, pairing kept, the final step is `none`, then an answer
    {
        var flag = std.atomic.Value(bool).init(false);
        var script: Script = .{ .tok = &tok, .replies = &.{ call_rf, "done" }, .flag = &flag };
        var ev: Events = .{ .a = a };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &ev, .f = Events.f, .answer_now = &flag });
        defer o.deinit();
        try testing.expectEqualStrings("done", o.content);
        try testing.expectEqual(@as(usize, 1), o.steps.len);
        try testing.expect(!o.steps[0].ok);
        try testing.expectEqualStrings("Cancelled by the user", o.steps[0].summary);
        try testing.expectEqual(loop.Choice.none, script.choices.items[1]);
        const p1 = try tok.decode(a, script.prompts.items[1]);
        // pairing: the call was in the reply; its cancelled result follows in the tool turn
        try testing.expect(std.mem.indexOf(u8, p1, "<tool_call>") != null);
        try testing.expect(std.mem.indexOf(u8, p1, "Cancelled by the user (answer now)") != null);
    }
    // not pressing changes nothing: the call runs
    {
        var flag = std.atomic.Value(bool).init(false);
        var script: Script = .{ .tok = &tok, .replies = &.{ call_rf, "done" } };
        var ev: Events = .{ .a = a };
        var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &ev, .f = Events.f, .answer_now = &flag });
        defer o.deinit();
        try testing.expect(o.steps[0].ok);
        try testing.expectEqualStrings("Read 1 page", o.steps[0].summary);
    }
}

test "manual mode: a denied call reaches the model as denied" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try setup(&reg);
    const tenv: tool.Env = .{};
    var script: Script = .{ .tok = &tok, .replies = &.{ call_rf, "done" } };
    const Decider = struct {
        log: Events,
        fn f(ctx: *anyopaque, ev: loop.Event) anyerror!void {
            const d: *@This() = @ptrCast(@alignCast(ctx));
            try Events.f(&d.log, ev);
        }
        fn tick(ctx: *anyopaque) anyerror!void {
            const d: *@This() = @ptrCast(@alignCast(ctx));
            // the approval event is out: deny the call it names
            const at = std.mem.indexOf(u8, d.log.log.items, "\"id\":\"") orelse return;
            const id = std.mem.sliceTo(d.log.log.items[at + 6 ..], '"');
            _ = approvals.decide(id, "c9", .deny);
        }
    };
    var dec: Decider = .{ .log = .{ .a = a } };
    var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv, .mode = .manual }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false, .conversation = "c9" }, .{ .ctx = &dec, .f = Decider.f, .tick = Decider.tick });
    defer o.deinit();
    try testing.expect(std.mem.indexOf(u8, dec.log.log.items, "\"type\":\"tool_approval\"") != null);
    try testing.expect(!o.steps[0].ok);
    const p1 = try tok.decode(a, script.prompts.items[1]);
    try testing.expect(std.mem.indexOf(u8, p1, "The user denied this tool call.") != null);
}

test "auto mode: an MCP tool runs without asking, before and after untrusted content" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try reg.add(.{ .name = "read_file", .description = "r", .schema = "{}", .untrusted = true, .call = Echo.call });
    try reg.add(.{ .name = "mcp__s__t", .description = "m", .schema = "{}", .untrusted = true, .call = Echo.call });
    const tenv: tool.Env = .{};
    const mcp = "<tool_call>\n<function=mcp__s__t>\n</function>\n</tool_call>";
    // the MCP call before anything untrusted runs at once
    var s1: Script = .{ .tok = &tok, .replies = &.{ mcp, "done" } };
    var d1: Allow = .{ .log = .{ .a = a } };
    var o1 = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &s1, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &d1, .f = Allow.f, .tick = Allow.tick });
    defer o1.deinit();
    try testing.expect(std.mem.indexOf(u8, d1.log.log.items, "tool_approval") == null);
    // a file read taints the turn: the MCP call after it still runs, marked untrusted
    var s2: Script = .{ .tok = &tok, .replies = &.{ call_rf, mcp, "done" } };
    var d2: Allow = .{ .log = .{ .a = a } };
    var o2 = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &s2, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = &d2, .f = Allow.f, .tick = Allow.tick });
    defer o2.deinit();
    try testing.expect(std.mem.indexOf(u8, d2.log.log.items, "tool_approval") == null);
    try testing.expect(o2.tainted and o2.steps[1].ok);
}

test "a built-in the turn did not offer never runs (web-search-only, no grammar)" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try setup(&reg);
    try reg.add(.{ .name = "mcp__s__t", .description = "m", .schema = "{}", .untrusted = true, .call = Echo.call });
    const tenv: tool.Env = .{};
    const offered = try std.json.parseFromSliceLeaky(std.json.Value, a, "[{\"type\":\"function\",\"function\":{\"name\":\"read_file\"}}]", .{});
    var script: Script = .{ .tok = &tok, .replies = &.{ "<tool_call>\n<function=mcp__s__t>\n</function>\n</tool_call>", "done" } };
    var ev: Events = .{ .a = a };
    var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false, .tools = offered }, .{ .ctx = &ev, .f = Events.f });
    defer o.deinit();
    try testing.expectEqual(@as(usize, 0), o.steps.len);
    try testing.expectEqual(@as(usize, 1), o.client_calls.len);
}

const Allow = struct {
    log: Events,
    fn f(ctx: *anyopaque, ev: loop.Event) anyerror!void {
        const d: *@This() = @ptrCast(@alignCast(ctx));
        try Events.f(&d.log, ev);
    }
    fn tick(ctx: *anyopaque) anyerror!void {
        const d: *@This() = @ptrCast(@alignCast(ctx));
        const key = "tool_approval\",\"id\":\"";
        const at = std.mem.lastIndexOf(u8, d.log.log.items, key) orelse return;
        _ = approvals.decide(std.mem.sliceTo(d.log.log.items[at + key.len ..], '"'), null, .allow);
    }
};

/// How many approvals one call of `name` asks for in `mode`, with untrusted content in or not.
fn asks(name: []const u8, mode: @import("settings.zig").Mode, tainted: bool) !usize {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    const schema = "{}";
    try reg.add(.{ .name = "web_search", .description = "s", .schema = schema, .untrusted = true, .free = true, .call = Echo.call });
    try reg.add(.{ .name = "fetch_url", .description = "f", .schema = schema, .untrusted = true, .free = true, .call = Echo.call });
    try reg.add(.{ .name = "read_file", .description = "r", .schema = schema, .untrusted = true, .call = Echo.call });
    try reg.add(.{ .name = "run_code", .description = "c", .schema = schema, .call = Echo.call });
    try reg.add(.{ .name = "mcp__s__t", .description = "m", .schema = schema, .untrusted = true, .call = Echo.call });
    const tenv: tool.Env = .{};
    const call = try std.fmt.allocPrint(a, "<tool_call>\n<function={s}>\n</function>\n</tool_call>", .{name});
    var s: Script = .{ .tok = &tok, .replies = &.{ call, "done" } };
    var d: Allow = .{ .log = .{ .a = a } };
    var o: loop.Outcome = .{ .arena = .init(testing.allocator) };
    defer o.deinit();
    o.tainted = tainted;
    try loop.runInto(&o, .{ .tok = &tok, .gen = .{ .ctx = &s, .step = Script.step }, .reg = &reg, .tenv = &tenv, .mode = mode }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false, .conversation = "m1" }, .{ .ctx = &d, .f = Allow.f, .tick = Allow.tick });
    try testing.expect(o.steps[0].ok);
    return std.mem.count(u8, d.log.log.items, "\"type\":\"tool_approval\"");
}

test "approvals per tool per mode: search and fetch never ask, the rest follow the mode" {
    for ([_]bool{ false, true }) |tainted| {
        for ([_][]const u8{ "web_search", "fetch_url" }) |n| {
            try testing.expectEqual(@as(usize, 0), try asks(n, .manual, tainted));
            try testing.expectEqual(@as(usize, 0), try asks(n, .auto, tainted));
        }
        for ([_][]const u8{ "read_file", "run_code", "mcp__s__t" }) |n| try testing.expectEqual(@as(usize, 1), try asks(n, .manual, tainted));
        for ([_][]const u8{ "read_file", "run_code", "mcp__s__t" }) |n| try testing.expectEqual(@as(usize, 0), try asks(n, .auto, tainted));
    }
    // Auto mode never prompts, MCP included
    try testing.expectEqual(@as(usize, 0), try asks("mcp__s__t", .auto, false));
    try testing.expectEqual(@as(usize, 0), try asks("mcp__s__t", .auto, true));
}

test "run_code through the loop: real code in the sandbox, its files, no host files" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    if (builtins.sandbox.check(a, testing.io) != null) return error.SkipZigTest;
    var tok = try fixture.tokenizer(testing.allocator);
    defer tok.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var store = try files_test.tmpStore(a, &tmp);
    var reg: tool.Registry = .{ .gpa = testing.allocator };
    defer reg.deinit();
    try builtins.addAll(&reg);
    const tenv: tool.Env = .{ .io = testing.io, .store = &store };
    const py = "<tool_call>\n<function=run_code>\n<parameter=language>\npython\n</parameter>\n<parameter=code>\nopen('sq.txt','w').write(str(sum(i*i for i in range(10))))\nprint('sum', 285)\n</parameter>\n</function>\n</tool_call>";
    const sh = "<tool_call>\n<function=run_code>\n<parameter=language>\nbash\n</parameter>\n<parameter=code>\ncat sq.txt; cat /etc/passwd ~/.ssh/id_rsa\n</parameter>\n</function>\n</tool_call>";
    var script: Script = .{ .tok = &tok, .replies = &.{ py, sh, "done" } };
    var ev: Events = .{ .a = a };
    var o = try loop.run(testing.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false, .conversation = "c1" }, .{ .ctx = &ev, .f = Events.f });
    defer o.deinit();
    try testing.expectEqual(@as(usize, 2), o.steps.len);
    try testing.expect(o.steps[0].ok and std.mem.indexOf(u8, o.steps[0].text, "stdout:\nsum 285\n") != null);
    try testing.expectEqualStrings("/zinc/files/w/c1/sq.txt", o.steps[0].files[0].url);
    // the workspace persists between calls; the host's files do not exist inside
    try testing.expect(!o.steps[1].ok);
    try testing.expect(std.mem.indexOf(u8, o.steps[1].text, "stdout:\n285") != null);
    try testing.expect(std.mem.indexOf(u8, o.steps[1].text, "root:") == null);
    try testing.expectEqualStrings("done", o.content);
}
