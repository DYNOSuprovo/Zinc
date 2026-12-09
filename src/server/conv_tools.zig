//! A conversation turn through zn's tool loop (agent.chatTurn, docs/29): its events go to
//! the turn's stream, its steps are stored as the reply's `tools` (with the whole result
//! in `text`, so later turns resend the calls and results), and untrusted content in the
//! history marks the next turns tainted.
const std = @import("std");
const agent = @import("agent.zig");
const tools = @import("../tools/tools.zig");
const cs = @import("conv_store.zig");
const ct = @import("conv_turn.zig");
const shutdown = @import("../sys/shutdown.zig");
const Value = std.json.Value;

/// Run `t` with the tools (the caller holds the model, as for any conversation turn).
pub fn run(t: *ct.Turn, attachments: []const []const u8, tainted: bool) !void {
    var tap: Tap = .{ .t = t };
    var o = try agent.chatTurn(t.a, t.cfg, .{ .body = t.body, .msgs = t.msgs, .conversation = t.conv_id, .attachments = attachments, .tainted = tainted, .guard = false }, tap.sink());
    defer o.deinit();
    const a = t.a;
    t.content.clearRetainingCapacity();
    try t.content.appendSlice(a, o.content);
    t.reasoning.clearRetainingCapacity();
    try t.reasoning.appendSlice(a, o.reasoning);
    for (o.steps) |s| try t.tools.append(a, try std.json.parseFromSliceLeaky(Value, a, try std.json.Stringify.valueAlloc(a, s, .{}), .{}));
    t.tainted = o.tainted;
    // the turn's tokens after its first prompt: replies and tool turns (conv_ids.splice)
    t.ids.clearRetainingCapacity();
    if (o.gens.len > 0 and o.ids.len >= o.gens[0].prompt and o.client_calls.len == 0) {
        try t.ids.appendSlice(a, o.ids[o.gens[0].prompt..]);
        t.after_end_think = !o.thinking;
        t.ids_steps = o.gens.len > 1;
    }
    var s: ct.Stats = .{ .stopped = tap.stopped, .truncated = o.truncated and !tap.stopped };
    for (o.gens, 0..) |g, i| {
        if (i == 0) s.cache_n = g.reused;
        s.prompt_n += g.prompt -| g.reused;
        s.predicted_n += g.produced;
        s.prompt_ms += @as(f64, @floatFromInt(g.prompt_ns)) / std.time.ns_per_ms;
        s.predicted_ms += @as(f64, @floatFromInt(g.work_ns)) / std.time.ns_per_ms;
    }
    s.rates();
    t.stats = s;
}

/// The loop's events into the turn's stream; /stop or a server stop ends the generation
/// at the next token (a normal end: what came stays).
const Tap = struct {
    t: *ct.Turn,
    stopped: bool = false,
    saved_ms: i64 = 0,

    fn sink(p: *Tap) tools.loop.Sink {
        return .{ .ctx = p, .f = f, .tick = tick, .answer_now = p.t.answer_now };
    }
    fn f(ctx: *anyopaque, ev: tools.loop.Event) anyerror!void {
        const p: *Tap = @ptrCast(@alignCast(ctx));
        const t = p.t;
        switch (ev) {
            .reasoning => |x| {
                try t.reasoning.appendSlice(t.a, x);
                t.sink.delta(t.a, "reasoning_content", x);
            },
            .content => |x| {
                try t.content.appendSlice(t.a, x);
                t.sink.delta(t.a, "content", x);
            },
            .zinc => |z| t.sink.write(try std.fmt.allocPrint(t.a, "event: zinc\ndata: {s}\n\n", .{z})),
            .client_call, .step, .answer_now => {}, // conversations send no client tools
        }
        const now = cs.nowMs();
        if (t.progress) |cb| if (now - p.saved_ms >= 2000) {
            if (p.saved_ms != 0) cb(t);
            p.saved_ms = now;
        };
        if (t.stop.load(.acquire) or shutdown.requested()) {
            p.stopped = true;
            return error.StopSequence;
        }
    }
    fn tick(ctx: *anyopaque) anyerror!void {
        const p: *Tap = @ptrCast(@alignCast(ctx));
        p.t.sink.write(": keep-alive\n\n");
    }
};

/// Whether an earlier reply brought untrusted content in (its `tainted` flag).
pub fn taintedHistory(msgs: []const Value) bool {
    for (msgs) |m| if (m.object.get("tainted")) |v| if (v == .bool and v.bool) return true;
    return false;
}

/// The last user message's attachment ids.
pub fn lastAttachments(a: std.mem.Allocator, msgs: []const Value) ![]const []const u8 {
    var i = msgs.len;
    while (i > 0) {
        i -= 1;
        const o = msgs[i].object;
        if (!std.mem.eql(u8, cs.str(o, "role") orelse "", "user")) continue;
        var out: std.ArrayList([]const u8) = .empty;
        if (o.get("attachments")) |v| if (v == .array) for (v.array.items) |x| switch (x) {
            .string => |s| try out.append(a, s),
            .object => |xo| if (cs.str(xo, "id")) |id| try out.append(a, id),
            else => {},
        };
        return out.items;
    }
    return &.{};
}

/// The stored steps of an assistant message as the OpenAI messages before its answer: an
/// assistant message with the calls, then one tool message per result.
pub fn writeSteps(j: *std.json.Stringify, a: std.mem.Allocator, steps: []const Value) !void {
    var any = false;
    for (steps) |s| any = any or s == .object;
    if (!any) return;
    try j.beginObject();
    try j.objectField("role");
    try j.write("assistant");
    try j.objectField("content");
    try j.write("");
    try j.objectField("tool_calls");
    try j.beginArray();
    for (steps) |s| if (s == .object) {
        const args = try std.json.Stringify.valueAlloc(a, s.object.get("args") orelse Value{ .object = .empty }, .{});
        try j.write(.{ .id = cs.str(s.object, "id") orelse "", .type = "function", .function = .{ .name = cs.str(s.object, "name") orelse "", .arguments = args } });
    };
    try j.endArray();
    try j.endObject();
    for (steps) |s| if (s == .object) {
        try j.write(.{ .role = "tool", .tool_call_id = cs.str(s.object, "id") orelse "", .content = cs.str(s.object, "text") orelse cs.str(s.object, "preview") orelse "" });
    };
}
