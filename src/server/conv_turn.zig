//! POST /zinc/conversations/:id/messages and /regenerate: the prompt is the stored history
//! (chat template, reasoning kept, so each turn extends the last one's prefix), the reply
//! streams as OpenAI chunks plus `event: zinc` events (docs/29) and is stored when it ends,
//! when it ends and every 2 s on the way (`streaming: true` until then). /stop ends it (the
//! session state is kept: a normal end); a client that leaves does not: the turn goes on
//! and GET .../stream reattaches (conv_live.zig). The tool loop plugs in at `runTurn`.
const std = @import("std");
const http = @import("http.zig");
const cs = @import("conv_store.zig");
const settings_api = @import("settings_api.zig");
const sd = @import("../tok/stream_decoder.zig");
const engine = @import("../engine/model.zig");
const Value = std.json.Value;
const live = @import("conv_live.zig");
const conv_ids = @import("conv_ids.zig");
const shutdown = @import("../sys/shutdown.zig");
const conv_tools = @import("conv_tools.zig");
const tools_mod = @import("../tools/tools.zig");
const agent = @import("agent.zig");
const sys_prompt = @import("sys_prompt.zig");
const prompt_srv = @import("prompt_srv.zig");
const think_req = @import("think_req.zig");
const files_mod = @import("../tools/files.zig");

pub const Kind = enum { message, regenerate };

/// `POST /zinc/conversations/<id>/messages|regenerate`; null for anything else.
pub fn route(req: []const u8) ?struct { kind: Kind, id: []const u8 } {
    if (!std.mem.startsWith(u8, req, "POST ")) return null;
    const target = std.mem.sliceTo(req[5..], ' ');
    const s = @import("conv_api.zig").split(std.mem.sliceTo(target, '?')) orelse return null;
    const kind: Kind = if (std.mem.eql(u8, s.rest, "/messages")) .message else if (std.mem.eql(u8, s.rest, "/regenerate")) .regenerate else return null;
    return .{ .kind = kind, .id = s.id };
}

/// POST /zinc/conversations/:id/stop: true when a turn was running.
pub fn stop(id: []const u8) bool {
    return live.stop(id);
}

/// POST /zinc/conversations/:id/answer-now: true when a turn was running.
pub fn answerNow(id: []const u8) bool {
    return live.answerNow(id);
}

/// SSE out to the client and to the turn's replay buffer; a client that left gets no more.
pub const Sink = struct {
    fd: std.c.fd_t,
    gone: bool = false,
    live: ?*live.Live = null,

    pub fn write(s: *Sink, data: []const u8) void {
        if (s.live) |l| live.append(l, data);
        s.send(data);
    }
    fn send(s: *Sink, data: []const u8) void {
        if (s.gone) return;
        http.writeAll(s.fd, data) catch {
            s.gone = true;
        };
    }
    /// An OpenAI chunk delta; `field` is "content" or "reasoning_content".
    pub fn delta(s: *Sink, a: std.mem.Allocator, field: []const u8, text: []const u8) void {
        const line = std.fmt.allocPrint(a, "data: {f}\n\n", .{std.json.fmt(.{ .id = "chatcmpl-zinc", .object = "chat.completion.chunk", .model = http.model_id, .choices = .{.{ .index = 0, .delta = Delta{ .field = field, .text = text }, .finish_reason = null }} }, .{})}) catch return;
        defer a.free(line);
        s.write(line);
    }
    /// An `event: zinc` record (any JSON-serializable value with a "type").
    pub fn zinc(s: *Sink, a: std.mem.Allocator, v: anytype) void {
        const line = std.fmt.allocPrint(a, "event: zinc\ndata: {f}\n\n", .{std.json.fmt(v, .{})}) catch return;
        defer a.free(line);
        s.write(line);
    }
};

const Delta = struct {
    field: []const u8,
    text: []const u8,
    pub fn jsonStringify(d: Delta, j: anytype) !void {
        try j.beginObject();
        try j.objectField(d.field);
        try j.write(d.text);
        try j.endObject();
    }
};

/// llama.cpp's `timings` (+ stopped, truncated): the final chunk's and the stored `stats`.
pub const Stats = struct {
    prompt_n: usize = 0,
    prompt_ms: f64 = 0,
    prompt_per_token_ms: f64 = 0,
    prompt_per_second: f64 = 0,
    predicted_n: usize = 0,
    predicted_ms: f64 = 0,
    predicted_per_token_ms: f64 = 0,
    predicted_per_second: f64 = 0,
    cache_n: usize = 0,
    restored_n: usize = 0,
    restore_ms: f64 = 0,
    total_ms: f64 = 0,
    stopped: bool = false,
    truncated: bool = false,

    pub fn rates(s: *Stats) void {
        const f = struct {
            fn per(ms: f64, n: usize) [2]f64 {
                if (n == 0 or ms <= 0) return .{ 0, 0 };
                const k: f64 = @floatFromInt(n);
                return .{ ms / k, k * 1000 / ms };
            }
        }.per;
        s.prompt_per_token_ms, s.prompt_per_second = f(s.prompt_ms, s.prompt_n);
        s.predicted_per_token_ms, s.predicted_per_second = f(s.predicted_ms, s.predicted_n);
    }
};

/// One assistant turn: what runTurn reads and fills.
pub const Turn = struct {
    /// An arena for the turn.
    a: std.mem.Allocator,
    cfg: http.ServerConfig,
    conv_id: []const u8,
    /// The OpenAI chat request for the history (messages, reasoning_effort, sampling).
    body: []const u8,
    /// The stored history `body` was made from (its replies' generated ids are reused).
    msgs: []const Value = &.{},
    sink: *Sink,
    stop: *const std.atomic.Value(bool),
    /// "Answer now" (conv_live.zig); null outside conversation turns.
    answer_now: ?*const std.atomic.Value(bool) = null,
    content: std.ArrayList(u8) = .empty,
    reasoning: std.ArrayList(u8) = .empty,
    /// Tool steps (the tool_end records), stored on the message as `tools`.
    tools: std.ArrayList(Value) = .empty,
    stats: Stats = .{},
    /// The reply's generated ids (stored with it). after_end_think: generated after
    /// `</think>`; ids_steps: they start in the tool steps' turn (replies + tool turns).
    ids: std.ArrayList(u32) = .empty,
    after_end_think: bool = false,
    ids_steps: bool = false,
    /// Through zn's tool loop (conv_tools.zig) when serve has tools and they are on.
    use_tools: bool = false,
    attachments: []const []const u8 = &.{},
    /// Untrusted content is in the history already / came in this turn.
    history_tainted: bool = false,
    tainted: bool = false,
    /// Called every 2 s while text comes (the server stores the reply so far).
    progress: ?*const fn (*Turn) void = null,
    progress_ctx: ?*anyopaque = null,
};

/// One turn: zn's tool loop, or a plain generation over `t.body`.
pub fn runTurn(t: *Turn) !void {
    if (t.use_tools and t.cfg.tools != null and tools_mod.settings.get().enabled) return conv_tools.run(t, t.attachments, t.history_tainted);
    return generate(t);
}

/// Stream one reply to `t.body` into the sink and `t`.
pub fn generate(t: *Turn) !void {
    const tok = t.cfg.tokenizer orelse return error.NoTokenizer;
    var prompt = try http.promptIds(t.a, tok, .openai, t.body, t.cfg.chat);
    prompt.ids = @constCast(try conv_ids.spliceTok(t.a, tok, prompt.ids, t.msgs));
    var vis = try http.withImages(t.a, t.cfg, tok, &prompt);
    defer if (vis) |*v| v.deinit(t.a);
    t.after_end_think = !prompt.thinking;
    const gp = http.parseGenParams(t.a, t.body, t.cfg.max_tokens, t.cfg.default_sample);
    const lm = try http.sessionFor(t.cfg, prompt.ids, if (vis) |o| o.images else &.{});
    defer lm.images = &.{};
    defer http.doneWith(t.cfg);
    if (prompt.ids.len == 0 or prompt.ids.len >= lm.max_context) return error.ContextTooLong;
    http.reseed(t.cfg, lm, gp.seed);
    var usage: engine.Session.GenerationUsage = .{};
    lm.generation_usage = &usage;
    defer lm.generation_usage = null;
    const root = std.json.parseFromSliceLeaky(std.json.Value, t.a, t.body, .{}) catch null;
    var think = try think_req.budget(t.a, tok, if (root) |r| (if (r == .object) r.object else null) else null, prompt.thinking);
    if (t.answer_now != null and think != null) think.?.answer_now = t.answer_now;
    lm.think = if (think) |*b| b else null;
    defer lm.think = null;
    var g: Gen = .{ .t = t, .lm = lm, .dec = .initWithThinking(t.a, prompt.thinking) };
    lm.st.chunk_hook = .{ .ctx = &g, .f = Gen.onChunk };
    defer lm.st.chunk_hook = null;
    const n = lm.generateStream(t.a, prompt.ids, gp.max_tokens, tok.special_to_id.get("<|im_end|>"), gp.sample, &g, Gen.onToken) catch |e| blk: {
        // /stop in the prefill, or a server stop (sys/shutdown.zig) anywhere: what came stays
        if ((e == error.ClientDisconnected and g.stopped) or shutdown.requested()) {
            g.stopped = true;
            break :blk t.ids.items.len;
        }
        return e;
    };
    try g.dec.flush(&g, Gen.onEvent);
    t.stats = .{
        .prompt_n = prompt.ids.len -| lm.reused_tokens,
        .cache_n = lm.reused_tokens,
        .predicted_n = n,
        .prompt_ms = @as(f64, @floatFromInt(usage.prompt_ns)) / std.time.ns_per_ms,
        .predicted_ms = @as(f64, @floatFromInt(usage.work_ns)) / std.time.ns_per_ms,
        .restored_n = lm.restored_tokens,
        .restore_ms = @as(f64, @floatFromInt(lm.restore_ns)) / std.time.ns_per_ms,
        .total_ms = if (usage.begin_ns == 0) 0 else @as(f64, @floatFromInt(engine.Session.monoNs() -| usage.begin_ns)) / std.time.ns_per_ms,
        .stopped = g.stopped,
        .truncated = lm.truncated and !g.stopped,
    };
    t.stats.rates();
    @import("reqlog.zig").timings(t.stats.prompt_n, t.stats.cache_n, t.stats.prompt_ms, t.stats.predicted_n, t.stats.predicted_ms);
    zstats.record(t.stats.prompt_n, t.stats.cache_n, t.stats.prompt_ms, t.stats.predicted_n, t.stats.predicted_ms, null); // TTFT not tracked for conversation turns yet
    http.noteRate(usage);
}

const zstats = @import("stats.zig");

const Gen = struct {
    t: *Turn,
    lm: *engine.Session,
    dec: sd.StreamDecoder,
    buf: std.ArrayList(u8) = .empty,
    stopped: bool = false,
    saved_ms: i64 = 0,

    fn halt(g: *Gen) bool {
        g.stopped = g.stopped or g.t.stop.load(.acquire) or shutdown.requested();
        return g.stopped;
    }
    /// Between prefill chunks: a keep-alive, and /stop ends it there.
    fn onChunk(ctx: *anyopaque) anyerror!void {
        const g: *Gen = @ptrCast(@alignCast(ctx));
        g.t.sink.send(": keep-alive\n\n");
        if (g.halt()) return error.ClientDisconnected;
    }
    fn onToken(g: *Gen, id: u32) !void {
        g.lm.st.chunk_hook = null;
        if (g.halt()) return error.StopSequence; // a normal end: the reply so far stays
        try g.t.ids.append(g.t.a, id);
        g.buf.clearRetainingCapacity();
        try g.t.cfg.tokenizer.?.appendDecodedToken(g.t.a, &g.buf, id);
        try g.dec.feed(g.buf.items, g, onEvent);
    }
    fn onEvent(g: *Gen, ev: sd.Event) !void {
        switch (ev.kind) {
            .thinking => {
                try g.t.reasoning.appendSlice(g.t.a, ev.data);
                g.t.sink.delta(g.t.a, "reasoning_content", ev.data);
            },
            .text, .tool_call => {
                try g.t.content.appendSlice(g.t.a, ev.data);
                g.t.sink.delta(g.t.a, "content", ev.data);
            },
            .stop => {},
        }
        const now = cs.nowMs();
        if (g.t.progress) |f| if (now - g.saved_ms >= 2000) {
            if (g.saved_ms != 0) f(g.t);
            g.saved_ms = now;
        };
    }
};

/// Turn settings: the saved /zinc/settings under the request's `settings`.
pub const TurnSettings = struct {
    prompt: sys_prompt.Options = .{},
    /// The system turns made from `prompt` (prompt_srv.forChat): the stable text, then the
    /// runtime block, dated by the conversation's start so each turn extends the last.
    system: []const u8 = "",
    runtime: []const u8 = "",
    thinking: []const u8,
    temperature: ?f64 = null,
    top_p: ?f64 = null,
    top_k: ?i64 = null,
    seed: ?i64 = null,
    max_tokens: ?i64 = null,
    tools: bool = true,
    tool_choice: ?[]const u8 = null,
    /// The web UI's rich answers: rich.zig's section after the stable text, before the runtime block.
    rich: bool = false,
};

/// conv_ids.spliceTok for draft.zig (a draft's prompt is the send's, ids spliced).
pub fn spliceFor(a: std.mem.Allocator, tok: *const @import("../tok/bpe.zig").Tokenizer, ids: []const u32, msgs: []const Value) ![]const u32 {
    return conv_ids.spliceTok(a, tok, ids, msgs);
}

fn effortName(thinking: []const u8) []const u8 {
    return if (std.mem.eql(u8, thinking, "off")) "none" else thinking;
}

/// The OpenAI request for `msgs` (+ `extra` user text, for titles).
/// cfg stores no files here (conv_turn renders) — files via `s.files`.
pub fn requestBody(a: std.mem.Allocator, msgs: []const Value, s: TurnSettings, extra: ?[]const u8) ![]u8 {
    return requestBodyFiles(a, msgs, s, extra, null, "");
}

/// `msgs` as a turn renders them, with attachments before the typed text in every user
/// message (documents-first, docs/29 read-ahead): text parts from `store`, images as
/// vision parts. Null store: the stored text/ids alone (tests, no tools runtime).
pub fn requestBodyFiles(a: std.mem.Allocator, msgs: []const Value, s: TurnSettings, extra: ?[]const u8, store: ?*const files_mod.Store, conv: []const u8) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    var j: std.json.Stringify = .{ .writer = &out.writer, .options = .{ .emit_null_optional_fields = false } };
    try j.beginObject();
    // auto: no field, so the budget follows the message (think_level.zig)
    if (extra != null or !std.mem.eql(u8, s.thinking, "auto")) {
        try j.objectField("reasoning_effort");
        try j.write(effortName(if (extra != null) "off" else s.thinking));
    }
    inline for (.{ "temperature", "top_p", "top_k", "max_tokens", "seed", "tool_choice" }) |k| if (@field(s, k)) |v| if (extra == null) {
        try j.objectField(k);
        try j.write(v);
    };
    try j.objectField("messages");
    try j.beginArray();
    if (s.system.len > 0) try j.write(.{ .role = "system", .content = s.system });
    if (s.rich) try j.write(.{ .role = "system", .content = @import("rich.zig").text });
    if (s.runtime.len > 0) try j.write(.{ .role = "system", .content = s.runtime });
    for (msgs) |m| {
        const role = cs.str(m.object, "role") orelse continue;
        if (!std.mem.eql(u8, role, "user") and !std.mem.eql(u8, role, "assistant") and !std.mem.eql(u8, role, "system")) continue;
        // a reply's tool steps go first: its calls, then their results
        if (m.object.get("tools")) |st| if (st == .array and std.mem.eql(u8, role, "assistant")) try conv_tools.writeSteps(&j, a, st.array.items);
        if (std.mem.eql(u8, role, "user")) {
            try writeUser(&j, a, m, store, conv);
        } else {
            try j.write(.{ .role = role, .content = cs.str(m.object, "content") orelse "", .reasoning_content = if (std.mem.eql(u8, role, "assistant")) cs.str(m.object, "reasoning") else null });
        }
    }
    if (extra) |e| try j.write(.{ .role = "user", .content = e });
    try j.endArray();
    try j.endObject();
    return out.written();
}

/// One user message: attachments (documents first, then images) before its typed text,
/// the same in every history turn, so the prefix is stable and a draft can reuse it.
/// A stored attachment {id, kind?, name?} resolves through `store`; a kind pinned by the
/// UI is trusted only as a hint (the file's own kind wins when the store knows it).
fn writeUser(j: *std.json.Stringify, a: std.mem.Allocator, m: Value, store: ?*const files_mod.Store, conv: []const u8) !void {
    const typed = cs.str(m.object, "content") orelse "";
    const atts = m.object.get("attachments") orelse {
        try j.write(.{ .role = "user", .content = typed });
        return;
    };
    if (atts != .array or atts.array.items.len == 0) {
        try j.write(.{ .role = "user", .content = typed });
        return;
    }
    var parts: std.ArrayList(Value) = .empty;
    for (atts.array.items) |x| {
        if (x != .object) continue;
        const id = cs.str(x.object, "id") orelse continue;
        const hint = cs.str(x.object, "kind") orelse "";
        const info = if (store) |st| st.info(a, id) catch null else null;
        const kind_name = if (info) |f| @tagName(f.kind) else hint;
        const name = if (info) |f| f.name else (cs.str(x.object, "name") orelse id);
        const is_image = std.mem.eql(u8, kind_name, "image");
        if (is_image) {
            // the encoder sees the bytes; no "[Attached image]" note
            if (info != null) {
                const st = store.?;
                const data = try st.read(a, id);
                if (conv.len > 0) st.writeWorkspace(a, conv, name, data) catch {};
                const b64 = try a.alloc(u8, std.base64.standard.Encoder.calcSize(data.len));
                _ = std.base64.standard.Encoder.encode(b64, data);
                const url = try std.mem.concat(a, u8, &.{ "data:", mediaType(name), ";base64,", b64 });
                var p: std.json.ObjectMap = .empty;
                try p.put(a, "type", .{ .string = "image_url" });
                var iu: std.json.ObjectMap = .empty;
                try iu.put(a, "url", .{ .string = url });
                try p.put(a, "image_url", .{ .object = iu });
                try parts.append(a, .{ .object = p });
            }
            continue;
        }
        // document/code/archive: its text (or the too-large note) before the typed text
        var block: []const u8 = "";
        if (info) |f| {
            const st = store.?;
            // workspace copy, as attachBlock did, without its leading "\n\n" (documents-first)
            _ = st.attachBlock(a, null, conv, id) catch {};
            block = if (f.tokens > st.max_doc_tokens)
                try std.fmt.allocPrint(a, "[Attached file {s}: about {d} tokens, too large to include whole. Use search_files to find passages and read_file to read parts.]\n\n", .{ f.name, f.tokens })
            else
                try std.fmt.allocPrint(a, "[Attached file {s}]\n{s}\n\n", .{ f.name, try st.text(a, id) });
            if (std.mem.eql(u8, kind_name, "archive")) block = try std.fmt.allocPrint(a, "[Attached archive {s}, in the workspace]\n\n", .{f.name});
        } else if (hint.len == 0 or std.mem.eql(u8, hint, "document") or std.mem.eql(u8, hint, "code") or std.mem.eql(u8, hint, "archive")) {
            block = try std.fmt.allocPrint(a, "[Attached file {s}]\n\n", .{name});
        }
        if (block.len == 0) continue;
        var p: std.json.ObjectMap = .empty;
        try p.put(a, "type", .{ .string = "text" });
        try p.put(a, "text", .{ .string = block });
        try parts.append(a, .{ .object = p });
    }
    var tp: std.json.ObjectMap = .empty;
    try tp.put(a, "type", .{ .string = "text" });
    try tp.put(a, "text", .{ .string = typed });
    try parts.append(a, .{ .object = tp });
    try j.beginObject();
    try j.objectField("role");
    try j.write("user");
    try j.objectField("content");
    try j.beginArray();
    for (parts.items) |p| try j.write(p);
    try j.endArray();
    try j.endObject();
}

fn mediaType(name: []const u8) []const u8 {
    const exts = [_]struct { e: []const u8, m: []const u8 }{ .{ .e = ".png", .m = "image/png" }, .{ .e = ".jpg", .m = "image/jpeg" }, .{ .e = ".jpeg", .m = "image/jpeg" }, .{ .e = ".gif", .m = "image/gif" }, .{ .e = ".webp", .m = "image/webp" }, .{ .e = ".bmp", .m = "image/bmp" } };
    for (exts) |x| if (std.ascii.endsWithIgnoreCase(name, x.e)) return x.m;
    return "image/png";
}

/// The files store, when serve set one (cfg.tools env; else none).
pub fn fileStore(cfg: http.ServerConfig) ?*const files_mod.Store {
    const rt = cfg.tools orelse return null;
    return rt.env.store;
}

/// The body a turn runs: documents-first rendering (requestBodyFiles).
fn bodyFor(a: std.mem.Allocator, cfg: http.ServerConfig, msgs: []const Value, s: TurnSettings, conv: []const u8) ![]u8 {
    return requestBodyFiles(a, msgs, s, null, fileStore(cfg), conv);
}

pub fn settingsFor(a: std.mem.Allocator, cfg: http.ServerConfig, req_settings: ?Value) TurnSettings {
    const saved: settings_api.Settings = if (cfg.home) |h| settings_api.load(a, cfg.io.?, h) else .{};
    var s: TurnSettings = .{ .prompt = settings_api.promptOptions(saved), .thinking = saved.thinking, .tools = saved.tools.enabled };
    const o = (req_settings orelse return s);
    if (o != .object) return s;
    if (cs.str(o.object, "instructions")) |v| s.prompt.instructions = v;
    if (o.object.get("tools")) |v| if (v == .bool) {
        s.tools = v.bool;
    };
    if (o.object.get("rich")) |v| if (v == .bool) {
        s.rich = v.bool;
    };
    if (cs.str(o.object, "tool_choice")) |v| s.tool_choice = v;
    if (cs.str(o.object, "thinking")) |v| for ([_][]const u8{ "auto", "off", "low", "medium", "high", "xhigh" }) |t| if (std.mem.eql(u8, t, v)) {
        s.thinking = t;
    };
    inline for (.{ "temperature", "top_p" }) |k| if (o.object.get(k)) |v| switch (v) {
        .float => |f| @field(s, k) = f,
        .integer => |i| @field(s, k) = @floatFromInt(i),
        else => {},
    };
    inline for (.{ "top_k", "max_tokens", "seed" }) |k| if (o.object.get(k)) |v| if (v == .integer) {
        @field(s, k) = v.integer;
    };
    return s;
}

fn plain(fd: std.c.fd_t, status: []const u8, msg: []const u8) void {
    var buf: [512]u8 = undefined;
    const body = std.fmt.bufPrint(&buf, "{{\"error\":{{\"message\":\"{s}\"}}}}", .{msg}) catch return;
    var head: [256]u8 = undefined;
    const h = std.fmt.bufPrint(&head, "HTTP/1.1 {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{ status, body.len }) catch return;
    http.writeAll(fd, h) catch return;
    http.writeAll(fd, body) catch {};
}

/// Answer a messages or regenerate request on `fd` (the caller holds the model).
pub fn serve(gpa: std.mem.Allocator, cfg: http.ServerConfig, req: []const u8, fd: std.c.fd_t, kind: Kind, id: []const u8) void {
    var sent = false;
    serveOr(gpa, cfg, req, fd, kind, id, &sent) catch |e| fail(fd, sent, e);
}

/// An error out of serveOr: a plain 500 before the SSE headers went out, an SSE error
/// and the end of the stream after (a second status line would corrupt it).
pub fn fail(fd: std.c.fd_t, headers_sent: bool, e: anyerror) void {
    if (!headers_sent) return plain(fd, "500 Internal Server Error", @errorName(e));
    var buf: [256]u8 = undefined;
    const ev = std.fmt.bufPrint(&buf, "data: {{\"error\":{{\"message\":\"{s}\"}}}}\n\ndata: [DONE]\n\n", .{@errorName(e)}) catch return;
    http.writeAll(fd, ev) catch {};
}

fn serveOr(gpa: std.mem.Allocator, cfg: http.ServerConfig, req: []const u8, fd: std.c.fd_t, kind: Kind, id: []const u8, sent: *bool) !void {
    const store = cfg.conv_store orelse return plain(fd, "503 Service Unavailable", "no conversation store");
    if (cfg.tokenizer == null or (cfg.slots == null and cfg.loaded_model == null)) return plain(fd, "503 Service Unavailable", "no model loaded");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var conv = store.load(a, id) catch return plain(fd, "404 Not Found", "no such conversation");
    const b = live.claim(id) orelse return plain(fd, "409 Conflict", "a reply is already being written in this conversation");
    defer live.finish(b);

    const body_text = if (std.mem.indexOf(u8, req, "\r\n\r\n")) |o| req[o + 4 ..] else "";
    const body = std.json.parseFromSliceLeaky(Value, a, if (body_text.len == 0) "{}" else body_text, .{}) catch return plain(fd, "400 Bad Request", "body must be JSON");
    if (body != .object) return plain(fd, "400 Bad Request", "body must be an object");
    var s = settingsFor(a, cfg, body.object.get("settings"));
    var user_id: ?[]const u8 = null;
    switch (kind) {
        .message => {
            const content = cs.str(body.object, "content") orelse return plain(fd, "400 Bad Request", "{\"content\": \"...\"} is required");
            var m = try cs.message(a, try cs.newId(a, cfg.io.?, 'm'), "user", content);
            // a first message keeps the start time its draft rendered (draft.zig)
            var first = true;
            for (conv.msgs.items) |x| first = first and !std.mem.eql(u8, cs.str(x.object, "role") orelse "", "user");
            if (first) if (@import("draft.zig").takeStart(id, cs.nowMs())) |ms| try m.object.put(a, "time", .{ .integer = ms });
            if (body.object.get("attachments")) |x| if (x == .array) try m.object.put(a, "attachments", try attachments(a, x));
            if (body.object.get("settings")) |x| if (x == .object) try m.object.put(a, "settings", x);
            try store.putMsg(a, id, m);
            try conv.msgs.append(a, m);
            user_id = cs.str(m.object, "id");
        },
        .regenerate => {
            while (conv.msgs.items.len > 0 and std.mem.eql(u8, cs.str(conv.msgs.getLast().object, "role") orelse "", "assistant")) {
                try store.dropMsg(a, id, cs.str(conv.msgs.pop().?.object, "id") orelse "");
            }
            if (conv.msgs.items.len == 0) return plain(fd, "400 Bad Request", "nothing to regenerate");
        },
    }
    const tools_on = s.tools and cfg.tools != null and tools_mod.settings.get().enabled; // as runTurn
    const parts = try prompt_srv.forChat(a, cfg, s.prompt, tools_on, prompt_srv.startedMs(conv.msgs.items, conv.created));
    s.system = parts.system;
    s.runtime = parts.runtime;

    var sink: Sink = .{ .fd = fd };
    sink.send(http.sse_headers);
    sent.* = true;
    sink.live = b;
    const reply_id = try cs.newId(a, cfg.io.?, 'm');
    sink.zinc(a, .{ .type = "start", .conversation = id, .user = user_id, .assistant = reply_id });
    var progress: Progress = .{ .store = store, .conv = id, .reply_id = reply_id };
    progress.save(a, "", "") catch {};
    var t: Turn = .{ .a = a, .cfg = cfg, .conv_id = id, .body = try bodyFor(a, cfg, conv.msgs.items, s, id), .msgs = conv.msgs.items, .use_tools = s.tools, .attachments = try conv_tools.lastAttachments(a, conv.msgs.items), .history_tainted = conv_tools.taintedHistory(conv.msgs.items), .sink = &sink, .stop = &b.stop, .answer_now = &b.answer_now, .progress = Progress.f, .progress_ctx = &progress };
    const failed: ?anyerror = if (runTurn(&t)) |_| null else |e| e;

    // stored whatever happened: a stopped or broken reply keeps what was written
    var m = try cs.message(a, reply_id, "assistant", t.content.items);
    if (t.reasoning.items.len > 0) try m.object.put(a, "reasoning", .{ .string = t.reasoning.items });
    if (t.ids.items.len > 0) {
        try m.object.put(a, "ids", .{ .string = try conv_ids.encode(a, t.ids.items) });
        if (t.after_end_think) try m.object.put(a, "ids_after", .{ .string = "end_think" });
        if (t.ids_steps) try m.object.put(a, "ids_span", .{ .string = "steps" });
    }
    if (t.tainted) try m.object.put(a, "tainted", .{ .bool = true });
    if (t.tools.items.len > 0) try m.object.put(a, "tools", .{ .array = .fromOwnedSlice(a, t.tools.items) });
    var stats = try @import("conv_io.zig").cloneValue(a, try jsonValue(a, t.stats));
    if (failed) |e| try stats.object.put(a, "error", .{ .string = @errorName(e) });
    try m.object.put(a, "stats", stats);
    try store.putMsg(a, id, m);
    try conv.msgs.append(a, m);

    if (failed) |e| sink.write(try std.fmt.allocPrint(a, "data: {{\"error\":{{\"message\":\"{s}\"}}}}\n\n", .{@errorName(e)}));
    const finish = if (t.stats.truncated) "length" else "stop";
    sink.write(try std.fmt.allocPrint(a, "data: {f}\n\n", .{std.json.fmt(.{ .id = "chatcmpl-zinc", .object = "chat.completion.chunk", .model = http.model_id, .choices = .{.{ .index = 0, .delta = struct {}{}, .finish_reason = finish }}, .timings = t.stats }, .{})}));
    sink.zinc(a, .{ .type = "stored", .id = reply_id, .stats = t.stats });

    // an automatic title after the first exchange, while the model is still ours
    var users: usize = 0;
    for (conv.msgs.items) |x| users += @intFromBool(std.mem.eql(u8, cs.str(x.object, "role") orelse "", "user"));
    if (conv.title.len == 0 and users == 1 and failed == null and !t.stats.stopped) {
        const title = makeTitle(a, cfg, conv.msgs.items, s, id) catch fallbackTitle(conv.msgs.items);
        if (title.len > 0) {
            store.rename(a, id, title) catch {};
            sink.zinc(a, .{ .type = "title", .title = title });
        }
        primePrefix(a, cfg, conv.msgs.items, s, id) catch {};
    }
    sink.write("data: [DONE]\n\n");
}

/// The reply so far as a `streaming: true` message (replaced by the final one).
const Progress = struct {
    store: *cs.Store,
    conv: []const u8,
    reply_id: []const u8,

    fn save(p: *Progress, a: std.mem.Allocator, content: []const u8, reasoning: []const u8) !void {
        var m = try cs.message(a, p.reply_id, "assistant", content);
        if (reasoning.len > 0) try m.object.put(a, "reasoning", .{ .string = reasoning });
        try m.object.put(a, "streaming", .{ .bool = true });
        try p.store.putMsg(a, p.conv, m);
    }
    fn f(t: *Turn) void {
        const p: *Progress = @ptrCast(@alignCast(t.progress_ctx.?));
        p.save(t.a, t.content.items, t.reasoning.items) catch {};
    }
};

/// Attachments as stored: [{id, name?, kind?}] (a bare id becomes {id}).
fn attachments(a: std.mem.Allocator, v: Value) !Value {
    var out: std.json.Array = .init(a);
    for (v.array.items) |x| switch (x) {
        .string => |sid| {
            var o: std.json.ObjectMap = .empty;
            try o.put(a, "id", .{ .string = sid });
            try out.append(.{ .object = o });
        },
        .object => try out.append(x),
        else => {},
    };
    return .{ .array = out };
}

/// GET /zinc/conversations/:id/stream: the running reply's events so far, then the rest;
/// 404 when none is running.
pub fn follow(fd: std.c.fd_t, id: []const u8) void {
    const W = struct {
        fn w(f: std.c.fd_t, d: []const u8) bool {
            http.writeAll(f, d) catch return false;
            return true;
        }
    };
    if (!live.running(id)) return plain(fd, "404 Not Found", "no reply is being written in this conversation");
    http.writeAll(fd, http.sse_headers) catch return;
    _ = live.follow(id, fd, W.w);
}

fn jsonValue(a: std.mem.Allocator, v: anytype) !Value {
    return std.json.parseFromSliceLeaky(Value, a, try std.json.Stringify.valueAlloc(a, v, .{}), .{});
}

const title_ask = "Write a title of at most six words for this conversation. Reply with the title only.";

/// A short title: the conversation plus one instruction (so it reuses the prefix), thinking
/// off, greedy, at most 12 tokens.
fn makeTitle(a: std.mem.Allocator, cfg: http.ServerConfig, msgs: []const Value, s: TurnSettings, conv: []const u8) ![]const u8 {
    const tok = cfg.tokenizer.?;
    var prompt = try http.promptIds(a, tok, .openai, try requestBodyFiles(a, msgs, s, title_ask, fileStore(cfg), conv), cfg.chat);
    prompt.ids = @constCast(try conv_ids.spliceTok(a, tok, prompt.ids, msgs));
    const lm = try http.sessionFor(cfg, prompt.ids, &.{});
    defer http.doneWith(cfg);
    if (prompt.ids.len + 12 >= lm.max_context) return error.ContextTooLong;
    const ids = try lm.generate(a, prompt.ids, 12, tok.special_to_id.get("<|im_end|>"), .{ .temperature = 0 });
    demote(cfg, prompt.ids);
    const text = try tok.decode(a, ids);
    return clean(text) orelse fallbackTitle(msgs);
}

/// After the title: the conversation so far (to its last <|im_end|>) back into the session,
/// so the next turn extends it. Once, on a short history.
fn primePrefix(a: std.mem.Allocator, cfg: http.ServerConfig, msgs: []const Value, s: TurnSettings, conv: []const u8) !void {
    const ids = (try prefixIdsConv(a, cfg, msgs, s, conv)) orelse return;
    const lm = try http.sessionFor(cfg, ids, &.{});
    defer http.doneWith(cfg);
    if (ids.len >= lm.max_context) return;
    _ = try lm.generate(a, ids, 0, null, .{ .temperature = 0 });
}

/// `msgs` as the next turn's prompt renders them (system parts, tools, runtime block),
/// without the open assistant turn: what primePrefix prefills and a draft extends.
pub fn prefixIds(a: std.mem.Allocator, cfg: http.ServerConfig, msgs: []const Value, s: TurnSettings) !?[]const u32 {
    return prefixIdsConv(a, cfg, msgs, s, "");
}

/// prefixIds with the conversation's files (a draft: its conv, "new" before it exists).
pub fn prefixIdsConv(a: std.mem.Allocator, cfg: http.ServerConfig, msgs: []const Value, s: TurnSettings, conv: []const u8) !?[]const u32 {
    const body = try requestBodyFiles(a, msgs, s, null, fileStore(cfg), conv);
    const with_tools = s.tools and cfg.tools != null and tools_mod.settings.get().enabled; // as runTurn
    const p = try @import("../tok/chat.zig").encode(a, .openai, if (with_tools) try agent.toolBody(a, cfg, body) else body, cfg.chat);
    const k: usize = if (p.effort == .off) 3 else 2; // the open assistant turn: im_start, <think>[, </think>]
    if (p.segments.len <= k) return null;
    const tok = cfg.tokenizer.?;
    const all = try conv_ids.spliceTok(a, tok, try tok.encodeSegments(a, p.segments), msgs);
    const open_turn = try tok.encodeSegments(a, p.segments[p.segments.len - k ..]);
    if (all.len <= open_turn.len) return null;
    return all[0 .. all.len - open_turn.len];
}

/// With slots, the title's state is of no further use: make its slot the first to reuse
/// (the conversation goes on in the slot primePrefix picks).
fn demote(cfg: http.ServerConfig, title_prompt: []const u32) void {
    const sl = cfg.slots orelse return;
    while (!sl.lock.tryLock()) std.atomic.spinLoopHint();
    defer sl.lock.unlock();
    for (sl.sessions, sl.stats) |*x, *st| if (x.*) |*sess| if (std.mem.eql(u32, sess.snap_tokens.items, title_prompt)) {
        st.used = 0;
    };
}

/// The first line, without quotes, markup or a closing period; null if nothing is left.
fn clean(text: []const u8) ?[]const u8 {
    var t = text;
    if (std.mem.indexOf(u8, t, "</think>")) |e| t = t[e + 8 ..];
    t = std.mem.trim(u8, t, " \t\r\n");
    t = t[0 .. std.mem.indexOfScalar(u8, t, '\n') orelse t.len];
    t = std.mem.trim(u8, t, " \t\"'*#`.");
    for (t) |ch| if (ch < 0x20) return null;
    if (t.len == 0) return null;
    return t[0..cs.utf8Cut(t, 80)];
}

/// The first user message's first six words.
fn fallbackTitle(msgs: []const Value) []const u8 {
    for (msgs) |m| if (std.mem.eql(u8, cs.str(m.object, "role") orelse "", "user")) {
        const c = std.mem.trim(u8, cs.str(m.object, "content") orelse "", " \t\r\n");
        var words: usize = 0;
        var end: usize = 0;
        var it = std.mem.tokenizeAny(u8, c, " \t\r\n");
        while (it.next()) |w| : (words += 1) {
            if (words == 6) break;
            end = @intFromPtr(w.ptr) - @intFromPtr(c.ptr) + w.len;
        }
        const t = c[0..end];
        return t[0..cs.utf8Cut(t, 80)];
    };
    return "";
}

test "titles: cleaned, else the first words" {
    try std.testing.expectEqualStrings("Cats and purring", clean("  \"Cats and purring.\"\nmore").?);
    try std.testing.expect(clean("\n\n") == null);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const msgs = [_]Value{try cs.message(arena.allocator(), "m", "user", "why do cats purr when they are happy?")};
    try std.testing.expectEqualStrings("why do cats purr when they", fallbackTitle(&msgs));
}

test "rich answers: a system section only when the turn asks" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const msgs = [_]Value{try cs.message(a, "m", "user", "hi")};
    const off = try requestBody(a, &msgs, .{ .system = "Be brief.", .runtime = "Now.", .thinking = "high" }, null);
    try std.testing.expectEqualStrings("{\"reasoning_effort\":\"high\",\"messages\":[{\"role\":\"system\",\"content\":\"Be brief.\"},{\"role\":\"system\",\"content\":\"Now.\"},{\"role\":\"user\",\"content\":\"hi\"}]}", off);
    // auto sends no effort: the budget follows the message
    const auto = try requestBody(a, &msgs, .{ .thinking = "auto" }, null);
    try std.testing.expectEqualStrings("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", auto);
    // after the stable text (the prefix new chats share), before the runtime block
    const on = try requestBody(a, &msgs, .{ .system = "Be brief.", .runtime = "Now.", .thinking = "high", .rich = true }, null);
    const v = try std.json.parseFromSliceLeaky(Value, a, on, .{});
    const m = v.object.get("messages").?.array.items;
    try std.testing.expectEqual(4, m.len);
    try std.testing.expectEqualStrings(@import("rich.zig").text, m[1].object.get("content").?.string);
    try std.testing.expectEqualStrings("Now.", m[2].object.get("content").?.string);
    const req = try std.json.parseFromSliceLeaky(Value, a, "{\"rich\":true}", .{});
    try std.testing.expect(settingsFor(a, .{}, req).rich);
    try std.testing.expect(!settingsFor(a, .{}, null).rich);
}
