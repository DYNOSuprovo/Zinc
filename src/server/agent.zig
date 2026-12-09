//! zn's tool loop behind /v1/chat/completions and the conversations API (docs/29).
//! chatTurn is the one entry: request in, events out through a Sink, the turn back.
const std = @import("std");
const http = @import("http.zig");
const reqlog = @import("reqlog.zig");
const ctx_limit = @import("ctx_limit.zig");
const grammar_req = @import("../tok/grammar_req.zig");
const stream_decoder = @import("../tok/stream_decoder.zig");
const bpe = @import("../tok/bpe.zig");
const tools = @import("../tools/tools.zig");
const prefetch = @import("agent_input.zig");
const Image = @import("../engine/session.zig").Image;
const engine = @import("../engine/model.zig");
const zstats = @import("stats.zig");
const stops = @import("stops.zig");
const shutdown = @import("../sys/shutdown.zig");
const conv_ids = @import("conv_ids.zig");
const chat = @import("../tok/chat.zig");
const agent_api = @import("agent_api.zig");
const think_req = @import("think_req.zig");
const loop = tools.loop;
const Value = std.json.Value;

pub const Request = struct {
    /// A chat request body in `api`'s shape: messages, tools?, tool_choice?, sampling.
    body: []const u8,
    /// Anthropic and Responses: their server-tool entries pick the tools (agent_api.zig).
    api: chat.Api = .openai,
    /// Names the workspace and the approvals; "" makes a fresh one for this turn.
    conversation: []const u8 = "",
    /// File ids from POST /zinc/files, for the last user message.
    attachments: []const []const u8 = &.{},
    /// The client's socket: the turn stops when it leaves (keep-alives go through sink.tick).
    fd: ?std.c.fd_t = null,
    /// Untrusted content is already in the conversation (earlier turns' pages and files).
    tainted: bool = false,
    /// The stored history `body` came from: its replies' own ids go in (conv_ids.zig).
    msgs: []const Value = &.{},
    /// Put tools.guard first; false: the body's system prompt has it (ZInC's chats).
    guard: bool = true,
};

/// Whether this /v1/chat/completions request runs zn's tools: only when it opts in, with
/// "zinc_tools": true (every built-in) or a standard server-tool entry in `tools`
/// ({"type":"web_search"}: web_search and fetch_url only). Off by default: a harness or a
/// plain chat client never gets tools it did not ask for. ZInC's own clients go through
/// /zinc/conversations, which follow /zinc/settings.
pub fn wants(alloc: std.mem.Allocator, cfg: http.ServerConfig, req: []const u8) bool {
    if (cfg.tools == null) return false;
    const body = if (std.mem.indexOf(u8, req, "\r\n\r\n")) |o| req[o + 4 ..] else return false;
    var p = std.json.parseFromSlice(Value, alloc, body, .{}) catch return false;
    defer p.deinit();
    if (p.value != .object) return false;
    if (webSearchOnly(p.value.object)) return true;
    const v = p.value.object.get("zinc_tools") orelse return false;
    return v == .bool and v.bool;
}

/// A server-tool entry: OpenAI's {"type":"web_search"} / "web_search_preview", Anthropic's
/// {"type":"web_search_YYYYMMDD"}.
fn isWebSearchEntry(t: Value) bool {
    if (t != .object) return false;
    const ty = t.object.get("type") orelse return false;
    return ty == .string and std.mem.startsWith(u8, ty.string, "web_search");
}

/// The request opts in to web search only (a server-tool entry, no "zinc_tools": true).
fn webSearchOnly(root: std.json.ObjectMap) bool {
    if (root.get("zinc_tools")) |v| if (v == .bool and v.bool) return false;
    const list = root.get("tools") orelse return false;
    if (list != .array) return false;
    for (list.array.items) |t| if (isWebSearchEntry(t)) return true;
    return false;
}

/// One turn with zn's tools: pasted URLs and attachments into the last user message, the
/// built-ins beside the request's tools, then the loop. The caller holds the model
/// (http.lockModel, or the seat /v1 routes take) and deinits the outcome.
pub fn chatTurn(alloc: std.mem.Allocator, cfg: http.ServerConfig, req: Request, sink: loop.Sink) !loop.Outcome {
    const rt = cfg.tools orelse return error.ToolsOff;
    const tok = cfg.tokenizer orelse return error.NoTokenizer;
    var o: loop.Outcome = .{ .arena = .init(alloc) };
    errdefer o.deinit();
    const a = o.arena.allocator();
    o.tainted = req.tainted;
    const root_v = std.json.parseFromSliceLeaky(Value, a, req.body, .{}) catch return error.InvalidRequest;
    if (root_v != .object) return error.InvalidRequest;
    var root = root_v.object;
    const conv = if (req.conversation.len > 0) req.conversation else try freshId(a, cfg.io);
    var env: loop.Env = .{ .tok = tok, .gen = undefined, .reg = &rt.reg, .tenv = &rt.env, .mode = tools.settings.get().mode, .max_steps = rt.max_steps };
    var list: []Value = undefined;
    if (req.api == .openai) {
        try prefetch.input(a, env, &o, &root, conv, req.attachments, sink);
        const sub = try a.create(tools.tool.Registry);
        sub.* = .{ .gpa = a };
        list = try withTools(a, rt, &root, sub, req.guard);
        env.reg = sub; // a client tool named like a built-in goes back to the client
    } else { // the app's server-tool entry is its consent: no approvals
        const p = try agent_api.prepare(a, req.api, rt, &root);
        env.reg = p.reg;
        env.mode = .auto;
        list = p.list;
    }
    const merged: Value = .{ .array = std.json.Array.fromOwnedSlice(a, list) };
    const body = try std.json.Stringify.valueAlloc(a, Value{ .object = root }, .{});

    var prompt = try http.promptIds(alloc, tok, req.api, body, cfg.chat);
    defer prompt.deinit(alloc);
    if (req.msgs.len > 0) {
        const ids = try alloc.dupe(u32, try conv_ids.spliceTok(a, tok, prompt.ids, req.msgs));
        alloc.free(prompt.ids);
        prompt.ids = ids;
    }
    var vis = try http.withImages(alloc, cfg, tok, &prompt);
    defer if (vis) |*v| v.deinit(alloc);
    var gp = http.parseGenParams(alloc, body, cfg.max_tokens, cfg.default_sample);
    var stop_buf: [stops.max_stops][]const u8 = undefined;
    gp.stops = stops.parse(root, &stop_buf);
    if (try ctx_limit.budget(root, prompt.ids.len, http.contextSize(cfg))) |b| gp.max_tokens = @min(gp.max_tokens, b);
    var gen: Gen = .{ .gpa = alloc, .cfg = cfg, .tok = tok, .root = root, .api = req.api, .tools = list, .images = if (vis) |v| v.images else &.{}, .gp = gp, .fd = req.fd, .thinking = prompt.thinking, .seed = gp.seed orelse cfg.fresh_seed(cfg.io) };
    var e = env;
    e.gen = .{ .ctx = &gen, .step = Gen.step };
    try loop.runInto(&o, e, .{ .prompt = prompt.ids, .thinking = prompt.thinking, .tools = merged, .conversation = conv }, sink);
    return o;
}

/// The guard first (if `guard`), the built-ins after the request's own tools (a client tool
/// of the same name wins); a server-tool entry ({"type":"web_search"}) brings web_search and
/// fetch_url only. Returns the merged list, also put in `root`; `added` gets the built-ins in it.
fn withTools(a: std.mem.Allocator, rt: *const tools.Runtime, root: *std.json.ObjectMap, added: ?*tools.tool.Registry, guard: bool) ![]Value {
    if (guard) try tools.guard.inject(a, root);
    const web_only = webSearchOnly(root.*);
    var list: std.ArrayList(Value) = .empty;
    if (root.get("tools")) |t| if (t == .array) for (t.array.items) |x| if (!isWebSearchEntry(x)) try list.append(a, x);
    for (try rt.reg.values(a), rt.reg.list.items) |b, t| {
        const name = t.name;
        if (web_only and !std.mem.eql(u8, name, "web_search") and !std.mem.eql(u8, name, "fetch_url")) continue;
        if (hasTool(list.items, name)) continue;
        try list.append(a, b);
        if (added) |r| try r.add(t);
    }
    try root.put(a, "tools", .{ .array = std.json.Array.fromOwnedSlice(a, list.items) });
    return list.items;
}

/// A chat's `body` as chatTurn renders it (tools; its system prompt has the guard; no pasted
/// URLs or attachments), for a prefix that matches its prompts.
pub fn toolBody(a: std.mem.Allocator, cfg: http.ServerConfig, body: []const u8) ![]const u8 {
    const rt = cfg.tools orelse return body;
    const v = try std.json.parseFromSliceLeaky(Value, a, body, .{});
    if (v != .object) return error.InvalidRequest;
    var root = v.object;
    _ = try withTools(a, rt, &root, null, false);
    return std.json.Stringify.valueAlloc(a, Value{ .object = root }, .{});
}

pub fn hasTool(list: []const Value, name: []const u8) bool {
    for (list) |t| {
        if (t != .object) continue;
        const f = t.object.get("function") orelse t;
        const n = if (f == .object) f.object.get("name") orelse continue else continue;
        if (n == .string and std.mem.eql(u8, n.string, name)) return true;
    }
    return false;
}

fn freshId(a: std.mem.Allocator, io: ?std.Io) ![]const u8 {
    return std.fmt.allocPrint(a, "chat-{x:0>16}", .{http.freshSeed(io)});
}

/// One generation on the server's sessions (slots, scheduler or the single session).
const Gen = struct {
    gpa: std.mem.Allocator,
    cfg: http.ServerConfig,
    tok: *const bpe.Tokenizer,
    root: std.json.ObjectMap,
    api: chat.Api = .openai,
    tools: []const Value,
    images: []const Image,
    gp: http.ReqGenParams,
    fd: ?std.c.fd_t,
    thinking: bool,
    seed: u64,
    n: u64 = 0,

    fn step(ctx: *anyopaque, a: std.mem.Allocator, prompt: []const u32, choice: loop.Choice, sink: loop.Sink) anyerror!loop.StepOut {
        const g: *Gen = @ptrCast(@alignCast(ctx));
        const lm = try http.sessionFor(g.cfg, prompt, g.images);
        defer http.doneWith(g.cfg);
        defer lm.images = &.{};
        lm.prng = .init(g.seed +% g.n);
        g.n += 1;
        var root = try g.root.clone(a);
        switch (choice) {
            .request => {},
            .auto => try root.put(a, "tool_choice", .{ .string = "auto" }),
            .none => try root.put(a, "tool_choice", .{ .string = "none" }),
        }
        const eos = lm.model.cfg.eos_token_id;
        const im_end = g.tok.special_to_id.get("<|im_end|>");
        const active = if (g.cfg.grammar) try grammar_req.start(g.gpa, g.tok, g.cfg.grammar_vocab, lm.model.cfg.vocab_size, g.api, root, g.tools, g.thinking, .{ im_end orelse eos, eos }) else null;
        lm.constraint = if (active) |x| &x.c else null;
        defer {
            lm.constraint = null;
            if (active) |x| x.deinit(g.gpa);
        }
        // keep-alives between prefill chunks: the sink's tick (it also sees a client that left)
        var hook_sink = sink;
        if (sink.tick != null) lm.st.chunk_hook = .{ .ctx = @ptrCast(&hook_sink), .f = Live.ping };
        defer lm.st.chunk_hook = null;
        var usage: engine.Session.GenerationUsage = .{ .begin_ns = engine.Session.monoNs() }; // (ttft: from the step's start)
        lm.generation_usage = &usage;
        defer lm.generation_usage = null;
        var think = try think_req.budget(a, g.tok, root, g.thinking);
        if (sink.answer_now != null and think != null) think.?.answer_now = sink.answer_now;
        lm.think = if (think) |*b| b else null;
        defer lm.think = null;
        var live: Live = .{ .a = a, .tok = g.tok, .dec = .initWithThinking(a, g.thinking), .sink = sink, .fd = g.fd, .filt = .{ .stops = g.gp.stops } };
        _ = lm.generateStream(a, prompt, g.gp.max_tokens, im_end, g.gp.sample, &live, Live.onToken) catch |e| if (e != error.StopSequence) return e;
        try live.dec.feed(live.filt.rest(), &live, Live.onEvent);
        try live.dec.flush(&live, Live.onEvent);
        if (live.filt.hit != null or live.stopped) live.calls.clearRetainingCapacity(); // a stop string ends the turn
        const asked = if (think) |b| b.asked else false;
        if (asked) live.calls.clearRetainingCapacity(); // the bridge closed the thinking: this reply is the answer
        return .{ .ids = live.ids.items, .calls = live.calls.items, .truncated = lm.truncated or live.dec.cut_tool, .answered_now = asked, .stop = live.filt.hit, .reused = lm.reused_tokens, .prompt_ns = usage.prompt_ns, .work_ns = usage.work_ns, .ttft_ns = usage.ttftNs() };
    }
};

const Live = struct {
    a: std.mem.Allocator,
    tok: *const bpe.Tokenizer,
    dec: stream_decoder.StreamDecoder,
    sink: loop.Sink,
    fd: ?std.c.fd_t,
    ids: std.ArrayList(u32) = .empty,
    calls: std.ArrayList([]const u8) = .empty,
    text: std.ArrayList(u8) = .empty,
    filt: stops.StopFilter,
    safe: std.ArrayList(u8) = .empty,
    stopped: bool = false, // the server is shutting down

    fn ping(ctx: *anyopaque) anyerror!void {
        const s: *loop.Sink = @ptrCast(@alignCast(ctx));
        try s.tick.?(s.ctx);
    }

    fn onToken(l: *Live, id: u32) !void {
        try l.ids.append(l.a, id);
        l.text.clearRetainingCapacity();
        try l.tok.appendDecodedToken(l.a, &l.text, id);
        try l.filt.push(l.a, l.text.items, &l.safe);
        try l.dec.feed(l.safe.items, l, onEvent);
        if (l.filt.hit != null) return error.StopSequence;
        if (shutdown.requested()) { // a clean, short reply; no further steps
            l.calls.clearRetainingCapacity();
            l.stopped = true;
            return error.StopSequence;
        }
        if (l.fd) |f| try http.checkConnection(f);
    }

    fn onEvent(l: *Live, ev: stream_decoder.Event) !void {
        switch (ev.kind) {
            .thinking => try l.sink.send(.{ .reasoning = ev.data }),
            .text => try l.sink.send(.{ .content = ev.data }),
            .tool_call => try l.calls.append(l.a, try l.a.dupe(u8, ev.data)),
            .stop => {},
        }
    }
};

/// /v1/chat/completions with zn's tools: SSE (deltas + `event: zinc`) or one JSON reply.
pub fn serve(alloc: std.mem.Allocator, cfg: http.ServerConfig, req: []const u8, fd: std.c.fd_t) void {
    const body = if (std.mem.indexOf(u8, req, "\r\n\r\n")) |o| req[o + 4 ..] else "";
    const stream = http.wantsStream(alloc, req);
    var conv: []const u8 = "";
    var parsed = std.json.parseFromSlice(Value, alloc, body, .{}) catch return http.reportChatFailure(fd, .openai, error.InvalidRequest, false);
    defer parsed.deinit();
    if (parsed.value == .object) if (parsed.value.object.get("zinc_conversation")) |c| if (c == .string) {
        conv = c.string;
    };
    const gp = http.parseGenParams(alloc, body, cfg.max_tokens, cfg.default_sample);
    http.startChunks();
    const zinc_events = parsed.value == .object and if (parsed.value.object.get("zinc_tools")) |z| z == .bool and z.bool else false;
    var out: Out = .{ .zinc_events = zinc_events, .alloc = alloc, .fd = fd, .stream = stream, .usage = gp.include_usage, .timings = gp.include_usage or gp.timings_per_token, .raw = gp.raw_reasoning };
    // headers go out with the first event: a request refused before that gets its 4xx
    var o = chatTurn(alloc, cfg, .{ .body = body, .conversation = conv, .fd = fd }, out.sink()) catch |e| return http.reportChatFailure(fd, .openai, e, out.headers);
    defer o.deinit();
    (if (stream) out.end(&o) else out.reply(&o)) catch {};
}

const Timings = struct { prompt_n: usize = 0, cache_n: usize = 0, prompt_ms: f64 = 0, predicted_n: usize = 0, predicted_ms: f64 = 0, ttft_ms: ?f64 = null };

/// The turn's figures in llama.cpp's shape: prefill and decode over all steps; cache_n is
/// what the first step reused (later steps reuse everything by construction).
fn timingsOf(r: *const loop.Outcome) Timings {
    var t: Timings = .{};
    for (r.gens, 0..) |g, i| {
        if (i == 0) t.cache_n = g.reused;
        if (i == 0) if (g.ttft_ns) |ns| {
            t.ttft_ms = @as(f64, @floatFromInt(ns)) / std.time.ns_per_ms;
        };
        t.prompt_n += g.prompt -| g.reused;
        t.predicted_n += g.produced;
        t.prompt_ms += @as(f64, @floatFromInt(g.prompt_ns)) / std.time.ns_per_ms;
        t.predicted_ms += @as(f64, @floatFromInt(g.work_ns)) / std.time.ns_per_ms;
    }
    zstats.record(t.prompt_n, t.cache_n, t.prompt_ms, t.predicted_n, t.predicted_ms, t.ttft_ms);
    reqlog.timings(t.prompt_n, t.cache_n, t.prompt_ms, t.predicted_n, t.predicted_ms);
    return t;
}

const choice_open = "\"choices\":[{\"index\":0,\"delta\":";

/// The HTTP side of the sink.
const Out = struct {
    alloc: std.mem.Allocator,
    fd: std.c.fd_t,
    stream: bool,
    calls: usize = 0,
    usage: bool = false, // stream_options.include_usage
    timings: bool = false, // and llama.cpp's timings chunk
    raw: bool = false, // reasoning_format "none": reasoning inline as <think>...</think>
    think_open: bool = false,
    headers: bool = false,
    zinc_events: bool = false,

    fn head(o: *Out) !void {
        if (o.headers or !o.stream) return;
        o.headers = true;
        try http.writeAll(o.fd, http.sse_headers);
        const role = try http.roleChunk(o.alloc, "}\n\n");
        defer o.alloc.free(role);
        try http.writeAll(o.fd, role);
    }

    fn text(o: *Out, field: []const u8, s: []const u8) !void {
        var b: std.ArrayList(u8) = .empty;
        defer b.deinit(o.alloc);
        try b.appendSlice(o.alloc, http.chunkHead());
        try b.appendSlice(o.alloc, choice_open);
        try b.print(o.alloc, "{{\"{s}\":\"", .{field});
        try http.appendJsonEscaped(o.alloc, &b, s);
        try b.appendSlice(o.alloc, "\"},\"finish_reason\":null}]}\n\n");
        try http.writeAll(o.fd, b.items);
    }

    fn closeThink(o: *Out) !void {
        if (!o.think_open) return;
        o.think_open = false;
        try o.text("content", "</think>");
    }

    fn sink(o: *Out) loop.Sink {
        return .{ .ctx = o, .f = f, .tick = tick, .can_ask = o.stream };
    }

    fn f(ctx: *anyopaque, ev: loop.Event) anyerror!void {
        const o: *Out = @ptrCast(@alignCast(ctx));
        if (!o.stream) return;
        try o.head();
        var b: std.ArrayList(u8) = .empty;
        defer b.deinit(o.alloc);
        switch (ev) {
            .reasoning => |s| {
                if (!o.raw) return o.text("reasoning_content", s);
                if (!o.think_open) try o.text("content", "<think>");
                o.think_open = true;
                return o.text("content", s);
            },
            .content => |s| {
                try o.closeThink();
                return o.text("content", s);
            },
            // zinc's extension: only for a client that sent "zinc_tools": true
            .zinc => |z| if (o.zinc_events) try b.print(o.alloc, "event: zinc\ndata: {s}\n\n", .{z}) else return,
            .step, .answer_now => return,
            .client_call => |c| {
                try o.closeThink();
                try b.appendSlice(o.alloc, http.chunkHead());
                try b.appendSlice(o.alloc, choice_open);
                try b.print(o.alloc, "{{\"tool_calls\":[{{\"index\":{d},\"id\":\"call_zinc_{x}_{d}\",\"type\":\"function\",\"function\":{{\"name\":\"", .{ o.calls, http.freshSeed(null), o.calls });
                try http.appendJsonEscaped(o.alloc, &b, c.name);
                try b.appendSlice(o.alloc, "\",\"arguments\":\"");
                try http.appendJsonEscaped(o.alloc, &b, c.arguments);
                try b.appendSlice(o.alloc, "\"}}]},\"finish_reason\":null}]}\n\n");
                o.calls += 1;
                reqlog.tool();
            },
        }
        try http.writeAll(o.fd, b.items);
    }

    fn tick(ctx: *anyopaque) anyerror!void {
        const o: *Out = @ptrCast(@alignCast(ctx));
        try http.checkConnection(o.fd);
        if (!o.stream) return;
        try o.head();
        try http.writeAll(o.fd, ": keep-alive\n\n");
    }

    fn end(o: *Out, r: *const loop.Outcome) !void {
        var b: [512]u8 = undefined;
        try o.head();
        try o.closeThink();
        const t = timingsOf(r);
        if (o.timings) {
            const rec = try std.json.Stringify.valueAlloc(o.alloc, .{ .id = "chatcmpl-zinc", .object = "chat.completion.chunk", .created = http.created_at, .model = http.model_id, .choices = [0]u32{}, .timings = t }, .{});
            defer o.alloc.free(rec);
            try http.writeAll(o.fd, "data: ");
            try http.writeAll(o.fd, rec);
            try http.writeAll(o.fd, "\n\n");
        }
        try http.writeAll(o.fd, http.chunkHead());
        try http.writeAll(o.fd, choice_open);
        try http.writeAll(o.fd, try std.fmt.bufPrint(&b, "{{}},\"finish_reason\":\"{s}\"}}]}}\n\n", .{r.finish()}));
        if (o.usage) {
            const prompt = if (r.gens.len > 0) r.gens[0].prompt else 0;
            try http.writeAll(o.fd, try std.fmt.bufPrint(&b, "{s}\"choices\":[],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}\n\n", .{ http.chunkHead(), prompt, t.predicted_n, prompt + t.predicted_n }));
        }
        try http.writeAll(o.fd, "data: [DONE]\n\n");
    }

    fn reply(o: *Out, r: *const loop.Outcome) !void {
        const a = o.alloc;
        var calls: std.ArrayList(struct { id: []const u8, type: []const u8 = "function", function: loop.Call }) = .empty;
        defer calls.deinit(a);
        var ids: std.ArrayList([]u8) = .empty;
        defer {
            for (ids.items) |x| a.free(x);
            ids.deinit(a);
        }
        for (r.client_calls, 0..) |c, i| {
            try ids.append(a, try std.fmt.allocPrint(a, "call_zinc_{x}_{d}", .{ http.freshSeed(null), i }));
            try calls.append(a, .{ .id = ids.items[i], .function = c });
        }
        const prompt = if (r.gens.len > 0) r.gens[0].prompt else 0;
        const content = if (o.raw and r.reasoning.len > 0) try std.mem.concat(a, u8, &.{ "<think>", r.reasoning, "</think>", r.content }) else r.content;
        defer if (content.ptr != r.content.ptr) a.free(content);
        const msg: struct { role: []const u8 = "assistant", content: []const u8, reasoning_content: ?[]const u8 = null, tool_calls: ?@TypeOf(calls.items) = null } = .{
            .content = content,
            .reasoning_content = if (r.reasoning.len > 0 and !o.raw) r.reasoning else null,
            .tool_calls = if (calls.items.len > 0) calls.items else null,
        };
        const doc = try std.json.Stringify.valueAlloc(a, .{
            .id = "chatcmpl-zinc",
            .object = "chat.completion",
            .created = http.created_at,
            .model = http.model_id,
            .choices = .{.{ .index = 0, .message = msg, .finish_reason = r.finish() }},
            .usage = .{ .prompt_tokens = prompt, .completion_tokens = r.ids.len -| prompt, .total_tokens = r.ids.len },
            .timings = timingsOf(r),
            .zinc_tools = r.steps,
        }, .{ .emit_null_optional_fields = false });
        defer a.free(doc);
        http.sendHttp(o.fd, "200 OK", "application/json", doc);
    }
};

test {
    _ = @import("agent_test.zig");
}

test "a client tool named like a built-in is not run as the built-in" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const T = struct {
        fn call(_: *const tools.tool.Tool, _: *tools.tool.Ctx, _: std.json.ObjectMap) anyerror!tools.tool.Result {
            unreachable;
        }
    };
    var rt: tools.Runtime = .{ .reg = .{ .gpa = a } };
    for ([_][]const u8{ "web_search", "fetch_url", "run_code", "read_file" }) |n| try rt.reg.add(.{ .name = n, .description = "", .schema = "{}", .call = T.call });
    var root = (try std.json.parseFromSliceLeaky(Value, a, "{\"tools\":[{\"type\":\"web_search\"},{\"type\":\"function\",\"function\":{\"name\":\"run_code\"}}]}", .{})).object;
    var sub: tools.tool.Registry = .{ .gpa = a };
    _ = try withTools(a, &rt, &root, &sub, true);
    try std.testing.expect(sub.find("web_search") != null and sub.find("fetch_url") != null);
    try std.testing.expect(sub.find("run_code") == null and sub.find("read_file") == null);
}
