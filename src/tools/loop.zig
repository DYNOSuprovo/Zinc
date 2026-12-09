//! The agent loop (docs/29): generate; run the built-in calls; append the results in the
//! chat template's tool format; generate again, up to a step limit. Each step's prompt is
//! the last prompt + its reply + the tool turns, token for token, so the session's history
//! is a prefix and nothing is prefilled twice. Calls to the client's own tools end the
//! turn and go back to it.
const std = @import("std");
const bpe = @import("../tok/bpe.zig");
const tool_call = @import("../server/tool_call.zig");
const tool = @import("tool.zig");
const approvals = @import("approvals.zig");
const settings = @import("settings.zig");
const Value = std.json.Value;

pub const Event = union(enum) {
    reasoning: []const u8,
    content: []const u8,
    zinc: []const u8, // one `event: zinc` payload (JSON)
    client_call: struct { name: []const u8, arguments: []const u8 },
    step: Step, // a built-in call ran (after its tool_end): for API-shaped results
    /// "Answer now": stop thinking/tool use at the next safe point and answer with what
    /// there is. The loop consumes it; sinks need not forward it.
    answer_now,
};

pub const Sink = struct {
    ctx: *anyopaque,
    f: *const fn (ctx: *anyopaque, ev: Event) anyerror!void,
    /// Runs while a call waits for approval: keep-alives, and an error when the client left.
    tick: ?*const fn (ctx: *anyopaque) anyerror!void = null,
    /// The server's "answer now" flag for this turn (null: no such button).
    answer_now: ?*const std.atomic.Value(bool) = null,
    /// The client sees tool_approval events (a stream): else calls that need one are denied.
    can_ask: bool = true,

    pub fn send(s: Sink, ev: Event) !void {
        return s.f(s.ctx, ev);
    }
};

/// tool_choice of one step: the request's (first step), auto, or none (the last).
pub const Choice = enum { request, auto, none };

pub const StepOut = struct {
    ids: []const u32, // the reply's tokens (no stop token)
    calls: []const []const u8, // raw <tool_call> bodies
    truncated: bool = false,
    /// "Answer now" closed the thinking (the bridge went in): this reply already answers,
    /// so its calls (none can follow </think> in that reply) are not run.
    answered_now: bool = false,
    stop: ?[]const u8 = null, // the request stop string that ended the reply
    reused: usize = 0, // prompt tokens the session already had
    prompt_ns: u64 = 0,
    work_ns: u64 = 0,
    ttft_ns: ?u64 = null,
};

/// One generation: stream reasoning/content to the sink, return the reply. Allocate from
/// `arena`.
pub const Generator = struct {
    ctx: *anyopaque,
    step: *const fn (ctx: *anyopaque, arena: std.mem.Allocator, prompt: []const u32, choice: Choice, sink: Sink) anyerror!StepOut,
};

pub const Env = struct {
    tok: *const bpe.Tokenizer,
    gen: Generator,
    reg: *const tool.Registry,
    tenv: *const tool.Env,
    mode: settings.Mode = .auto,
    max_steps: usize = 8,
    approval_timeout_ms: u64 = 10 * 60 * 1000,
};

pub const Turn = struct {
    prompt: []const u32,
    /// The prompt ends inside <think> (else "<think></think>" was written for the model).
    thinking: bool,
    /// Every tool the prompt shows (client's and built-ins), OpenAI shape: types arguments.
    tools: ?Value = null,
    conversation: []const u8 = "",
};

pub const Step = struct {
    id: []const u8,
    name: []const u8,
    args: Value,
    ok: bool,
    summary: []const u8,
    ms: u64,
    preview: []const u8,
    /// The whole result the model saw (for storing the turn; not in tool_end).
    text: []const u8 = "",
    sources: []const tool.Source = &.{},
    files: []const tool.FileOut = &.{},
};

/// A generation's figures: the reuse test checks `reused` covers all of the last history.
pub const Gen = struct { prompt: usize, reused: usize, produced: usize, prompt_ns: u64 = 0, work_ns: u64 = 0, ttft_ns: ?u64 = null };

pub const Call = struct { name: []const u8, arguments: []const u8 };

pub const Outcome = struct {
    arena: std.heap.ArenaAllocator,
    content: []const u8 = "",
    reasoning: []const u8 = "",
    steps: []const Step = &.{},
    gens: []const Gen = &.{},
    client_calls: []const Call = &.{},
    /// The last prompt + reply: the conversation's tokens so far.
    ids: []const u32 = &.{},
    /// The first prompt ended inside <think> (else after "<think></think>").
    thinking: bool = true,
    truncated: bool = false,
    /// The request stop string that ended the last reply.
    stop: ?[]const u8 = null,
    /// "Answer now" ended the thinking or the tool rounds: this reply is the answer.
    answered_now: bool = false,
    /// Untrusted content (web pages, files, MCP results) entered the context this turn.
    tainted: bool = false,
    /// The next source number ([n]), counted over the turn.
    next_source: usize = 1,
    /// The turn's sources: one number per page (n, title, url, domain, date).
    cites: tool.Cites = .{},
    /// URLs fetch_url may get after untrusted content without asking: the user's message's
    /// and this turn's web_search results' (exact match; never links from pages or MCP).
    allowed_urls: std.ArrayList([]const u8) = .empty,

    pub fn allowUrl(o: *Outcome, url: []const u8) !void {
        if (!o.urlAllowed(url)) try o.allowed_urls.append(o.arena.allocator(), try o.arena.allocator().dupe(u8, url));
    }

    pub fn urlAllowed(o: *const Outcome, url: []const u8) bool {
        for (o.allowed_urls.items) |u| if (std.mem.eql(u8, u, url)) return true;
        return false;
    }

    pub fn deinit(o: *Outcome) void {
        o.arena.deinit();
    }

    pub fn finish(o: *const Outcome) []const u8 {
        return if (o.client_calls.len > 0) "tool_calls" else if (o.truncated) "length" else "stop";
    }
};

/// Collects the text the generator streams, and passes it on.
const Tee = struct {
    a: std.mem.Allocator,
    out: Sink,
    content: std.ArrayList(u8) = .empty,
    reasoning: std.ArrayList(u8) = .empty,

    fn f(ctx: *anyopaque, ev: Event) anyerror!void {
        const t: *Tee = @ptrCast(@alignCast(ctx));
        switch (ev) {
            .content => |s| try t.content.appendSlice(t.a, s),
            .reasoning => |s| try t.reasoning.appendSlice(t.a, s),
            else => {},
        }
        try t.out.send(ev);
    }

    fn tick(ctx: *anyopaque) anyerror!void {
        const t: *Tee = @ptrCast(@alignCast(ctx));
        if (t.out.tick) |k| try k(t.out.ctx);
    }

    fn sink(t: *Tee) Sink {
        return .{ .ctx = t, .f = f, .tick = tick, .can_ask = t.out.can_ask, .answer_now = t.out.answer_now };
    }
};

pub fn run(gpa: std.mem.Allocator, env: Env, turn: Turn, out: Sink) !Outcome {
    var o: Outcome = .{ .arena = .init(gpa) };
    errdefer o.deinit();
    try runInto(&o, env, turn, out);
    return o;
}

/// run, into an outcome that may hold steps already (pasted URLs fetched before).
pub fn runInto(o: *Outcome, env: Env, turn: Turn, out: Sink) !void {
    const a = o.arena.allocator();
    o.thinking = turn.thinking;
    var tee: Tee = .{ .a = a, .out = out };
    const sink = tee.sink();
    var steps: std.ArrayList(Step) = .empty;
    try steps.appendSlice(a, o.steps);
    var gens: std.ArrayList(Gen) = .empty;
    var ids: []const u32 = turn.prompt;
    var n: usize = 0;
    var finishing = false; // answer now: one last `none` step, then the turn ends
    while (true) : (n += 1) {
        const last = finishing or n + 1 >= env.max_steps;
        const choice: Choice = if (last) .none else if (n == 0) .request else .auto;
        const r = env.gen.step(env.gen.ctx, a, ids, choice, sink) catch |e| {
            // a later step past the context ends the turn with what it has
            if (n > 0 and (e == error.ContextTooLong or e == error.ContextTooLargeForMemory)) break;
            return e;
        };
        try gens.append(a, .{ .prompt = ids.len, .reused = r.reused, .produced = r.ids.len, .prompt_ns = r.prompt_ns, .work_ns = r.work_ns, .ttft_ns = r.ttft_ns });
        const history = try std.mem.concat(a, u32, &.{ ids, r.ids });
        o.ids = history;
        o.truncated = r.truncated;
        o.stop = r.stop;
        if (r.answered_now) o.answered_now = true; // its thinking was closed: an answer, not a tool round
        if (r.truncated or r.calls.len == 0 or last) break;
        // "Answer now" while this step generated: its calls are cancelled (pairing kept
        // below), never run; the answer follows with no tools.
        const now_flag = out.answer_now != null and out.answer_now.?.load(.acquire);
        if (now_flag) finishing = true;

        var builtin: std.ArrayList(tool_call.Parsed) = .empty;
        var client: std.ArrayList(Call) = .empty;
        for (r.calls) |raw| {
            const p = try tool_call.parse(a, raw, turn.tools);
            // only built-ins this turn offered: without the grammar a page could name any
            if (env.reg.find(p.name) != null and offered(turn.tools, p.name)) try builtin.append(a, p) else try client.append(a, .{ .name = p.name, .arguments = p.arguments });
        }
        if (client.items.len > 0) { // the client's tools: back to it (built-ins beside them wait)
            for (client.items) |c| try out.send(.{ .client_call = .{ .name = c.name, .arguments = c.arguments } });
            o.client_calls = client.items;
            break;
        }
        var segs: std.ArrayList(Seg) = .empty;
        try segs.append(a, .{ .text = "<|im_end|>\n", .special = true });
        for (builtin.items) |p| {
            const s = try callOneFlag(o, env, turn.conversation, p.name, p.arguments, true, sink, finishing);
            try steps.append(a, s.step);
            try sink.send(.{ .step = s.step });
            try segs.append(a, .{ .text = "<|im_start|>tool\n", .special = true });
            try segs.append(a, .{ .text = s.text, .special = false });
            try segs.append(a, .{ .text = "\n<|im_end|>\n", .special = true });
        }
        try segs.append(a, .{ .text = if (turn.thinking) "<|im_start|>assistant\n<think>" else "<|im_start|>assistant\n<think></think>", .special = true });
        const tail = try env.tok.encodeSegments(a, segs.items);
        ids = try std.mem.concat(a, u32, &.{ history, tail });
    }
    o.content = tee.content.items;
    o.reasoning = tee.reasoning.items;
    o.steps = steps.items;
    o.gens = gens.items;
}

const Seg = struct { text: []const u8, special: bool };

/// `name` is among the turn's tools (OpenAI {function:{name}}, or Anthropic/Responses
/// with a top-level name); no list: every built-in.
fn offered(tools: ?Value, name: []const u8) bool {
    const t = tools orelse return true;
    if (t != .array) return true;
    for (t.array.items) |x| {
        if (x != .object) continue;
        const holder = if (x.object.get("function")) |f| f else x;
        const n = if (holder == .object) holder.object.get("name") orelse continue else continue;
        if (n == .string and std.mem.eql(u8, n.string, name)) return true;
    }
    return false;
}

fn nowMs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1000 + @as(u64, @intCast(ts.nsec)) / 1_000_000;
}

/// Approve when asked to, run, report one built-in call; its text for the model. Manual
/// mode asks for every call except the free ones (web_search, fetch_url) and "always" ones
/// in this conversation; auto mode never asks. Every call is logged.
/// `ask` false: the user's own request in auto mode (pasted URLs). `cancelled` (answer
/// now): the call is not run and gets a short cancelled result, so call/result pairing
/// stays intact for the final answer.
pub const Called = struct { step: Step, text: []const u8 };

fn cancelledStep(o: *Outcome, sink: Sink, name: []const u8, arguments: []const u8) !Called {
    const a = o.arena.allocator();
    var idb: [approvals.id_len]u8 = undefined;
    const id = try a.dupe(u8, approvals.nextId(&idb));
    const args: Value = std.json.parseFromSliceLeaky(Value, a, arguments, .{}) catch .{ .object = .empty };
    const step: Step = .{ .id = id, .name = name, .args = args, .ok = false, .summary = "Cancelled by the user", .ms = 0, .preview = "", .text = "Cancelled by the user (answer now): the call was not run. Answer with what you have." };
    try sendEnd(a, sink, step);
    return .{ .step = step, .text = step.text };
}

pub fn callOne(o: *Outcome, env: Env, conversation: []const u8, name: []const u8, arguments: []const u8, ask: bool, sink: Sink) !Called {
    return callOneFlag(o, env, conversation, name, arguments, ask, sink, false);
}

fn callOneFlag(o: *Outcome, env: Env, conversation: []const u8, name: []const u8, arguments: []const u8, ask: bool, sink: Sink, cancelled_flag: bool) !Called {
    if (cancelled_flag) return cancelledStep(o, sink, name, arguments);
    const a = o.arena.allocator();
    const t = env.reg.find(name) orelse return error.NoSuchTool;
    var idb: [approvals.id_len]u8 = undefined;
    const id = try a.dupe(u8, approvals.nextId(&idb));
    const args: Value = std.json.parseFromSliceLeaky(Value, a, arguments, .{}) catch .{ .object = .empty };
    const obj = if (args == .object) args.object else std.json.ObjectMap.empty;
    var step: Step = .{ .id = id, .name = t.name, .args = args, .ok = false, .summary = "", .ms = 0, .preview = "" };

    const manual = env.mode == .manual and !t.free and !approvals.alwaysAllowed(conversation, t.name);
    if (ask and manual) {
        if (!sink.can_ask) {
            step.summary = "Needs approval (stream the request to approve)";
            try sendEnd(a, sink, step);
            step.text = "This call needs the user's approval, which this client cannot give.";
            return .{ .step = step, .text = step.text };
        }
        const ev = try std.json.Stringify.valueAlloc(a, .{ .type = "tool_approval", .id = id, .name = t.name, .args = args, .conversation = conversation }, .{});
        try sink.send(.{ .zinc = ev });
        const d = try approvals.wait(id, conversation, t.name, env.approval_timeout_ms, sink.ctx, sink.tick, sink.answer_now);
        if (d == .deny) {
            const now_asked = sink.answer_now != null and sink.answer_now.?.load(.acquire);
            step.summary = if (now_asked) "Cancelled by the user" else "Denied";
            try sendEnd(a, sink, step);
            step.text = if (now_asked) "Cancelled by the user (answer now): the call was not run. Answer with what you have." else "The user denied this tool call.";
            return .{ .step = step, .text = step.text };
        }
    }
    const subject = tool.str(obj, t.subject) orelse "";
    const start = if (subject.len > 0) try std.fmt.allocPrint(a, "{s} \u{201c}{s}\u{201d}", .{ t.verb, subject }) else t.verb;
    try sink.send(.{ .zinc = try std.json.Stringify.valueAlloc(a, .{ .type = "tool_start", .id = id, .name = t.name, .args = args, .summary = start }, .{}) });
    std.debug.print("zn: tool {s} (conversation {s})\n", .{ t.name, conversation });
    const t0 = nowMs();
    var ctx: tool.Ctx = .{ .arena = a, .env = env.tenv, .conversation = conversation, .first_source = o.next_source, .turn = &o.cites };
    const raw: tool.Result = t.call(t, &ctx, obj) catch |e| .{ .ok = false, .text = try std.fmt.allocPrint(a, "error: {s}", .{@errorName(e)}), .summary = @errorName(e) };
    const res = try tool.intoTurn(&o.cites, a, raw); // one number per page across the turn
    const text = try tool.clip(a, res.text, env.tenv.max_result);
    step.ok = res.ok;
    step.summary = res.summary;
    step.ms = nowMs() - t0;
    step.preview = try tool.clip(a, if (res.preview.len > 0) res.preview else text, 300);
    step.text = text;
    step.sources = res.sources;
    step.files = res.files;
    o.next_source = o.cites.next();
    if (std.mem.eql(u8, t.name, "web_search")) for (res.sources) |src| try o.allowUrl(src.url);
    if (t.untrusted) o.tainted = true;
    try sendEnd(a, sink, step);
    return .{ .step = step, .text = text };
}

fn sendEnd(a: std.mem.Allocator, sink: Sink, s: Step) !void {
    try sink.send(.{ .zinc = try std.json.Stringify.valueAlloc(a, .{ .type = "tool_end", .id = s.id, .ok = s.ok, .summary = s.summary, .ms = s.ms, .preview = s.preview, .sources = s.sources, .files = s.files }, .{}) });
}

test {
    _ = @import("loop_test.zig");
}
