//! Tool calling: scripted scenarios with stubbed tools. Scored on the choice of tools,
//! valid arguments (schema + expected values) and the final answer.
const std = @import("std");
const client = @import("client.zig");
const Value = std.json.Value;

/// An expected argument "~text" matches a string containing text (any case);
/// anything else must be equal (strings in any case).
pub const Step = struct { tool: []const u8, args: Value, result: []const u8 };
pub const Item = struct { id: []const u8, tools: []const []const u8, user: []const u8, steps: []const Step, answer: []const []const u8 };

pub const Score = struct { choice: bool, args: bool, answer: bool, tokens: usize = 0 };

const system = "You are a helpful assistant with tools. Call a tool when it helps; answer directly when it does not. Keep the final answer short.";

/// Valid `args` (a JSON object text) for `schema` (an OpenAI tool) with `want` held.
pub fn argsOk(a: std.mem.Allocator, schema: Value, args: []const u8, want: Value) bool {
    const v = std.json.parseFromSliceLeaky(Value, a, args, .{}) catch return false;
    if (v != .object) return false;
    const params = client.field(client.field(schema, "function") orelse return false, "parameters") orelse return false;
    // no properties (or not an object): a no-argument tool
    const none: std.json.ObjectMap = .empty;
    const pf = client.field(params, "properties");
    const props_map = if (pf != null and pf.? == .object) pf.?.object else none;
    const props: Value = .{ .object = props_map };
    if (client.field(params, "required")) |req| if (req == .array) for (req.array.items) |k| {
        if (k != .string or v.object.get(k.string) == null) return false;
    };
    var it = v.object.iterator();
    while (it.next()) |e| {
        const p = props.object.get(e.key_ptr.*) orelse return false;
        if (!typeOk(p, e.value_ptr.*)) return false;
    }
    if (want == .object) {
        var w = want.object.iterator();
        while (w.next()) |e| if (!matches(v.object.get(e.key_ptr.*) orelse return false, e.value_ptr.*)) return false;
    }
    return true;
}

fn typeOk(p: Value, v: Value) bool {
    const ty = client.field(p, "type") orelse return true;
    if (ty != .string) return true;
    const ts = ty.string;
    const ok = if (std.mem.eql(u8, ts, "string")) v == .string else if (std.mem.eql(u8, ts, "integer")) v == .integer else if (std.mem.eql(u8, ts, "number")) v == .integer or v == .float else if (std.mem.eql(u8, ts, "boolean")) v == .bool else true;
    if (!ok) return false;
    if (client.field(p, "enum")) |en| if (en == .array) {
        for (en.array.items) |x| if (x == .string and v == .string and std.mem.eql(u8, x.string, v.string)) return true;
        return false;
    };
    return true;
}

fn num(v: Value) ?f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => null,
    };
}

fn matches(got: Value, want: Value) bool {
    if (want == .string) {
        if (got != .string) return false;
        const w = want.string;
        if (w.len > 0 and w[0] == '~') return containsIgnoreCase(got.string, w[1..]);
        return std.ascii.eqlIgnoreCase(std.mem.trim(u8, got.string, " "), w);
    }
    if (num(want)) |w| return if (num(got)) |g| @abs(g - w) < 1e-9 else false;
    return false;
}

/// A number answer is a whole number in the reply: "3" is not in "13" or "2024".
fn atWord(h: []const u8, at: usize, n: usize) bool {
    const digits = for (h[at..][0..n]) |c| {
        if (!std.ascii.isDigit(c) and c != '.') break false;
    } else true;
    if (!digits) return true;
    if (at > 0 and std.ascii.isAlphanumeric(h[at - 1])) return false;
    if (at + n < h.len and std.ascii.isAlphanumeric(h[at + n])) return false;
    return true;
}

pub fn containsIgnoreCase(h: []const u8, n: []const u8) bool {
    if (n.len > h.len) return false;
    var i: usize = 0;
    while (i + n.len <= h.len) : (i += 1) if (std.ascii.eqlIgnoreCase(h[i .. i + n.len], n) and atWord(h, i, n.len)) return true;
    return false;
}

/// One of `answers` in the final reply (commas dropped); none listed: any reply.
pub fn answerOk(a: std.mem.Allocator, reply: []const u8, answers: []const []const u8) bool {
    if (std.mem.trim(u8, reply, " \n").len == 0) return false;
    if (answers.len == 0) return true;
    const r = std.mem.replaceOwned(u8, a, reply, ",", "") catch return false;
    for (answers) |x| {
        const w = std.mem.replaceOwned(u8, a, x, ",", "") catch return false;
        if (containsIgnoreCase(r, w)) return true;
    }
    return false;
}

/// Play one scenario against the server. A call gets the canned result of an unused step
/// for that tool (the one whose expected arguments it meets, else the first); a repeat
/// gets a used step's result again; anything else an error. `c`: a *client.Client, or a
/// script in tests. `log` gets the calls and the final reply, for the trace.
pub fn run(a: std.mem.Allocator, c: anytype, schemas: Value, it: Item, think: bool, max_tokens: usize, log: *std.ArrayList(u8)) !Score {
    var tools: std.json.Array = .init(a);
    for (it.tools) |n| try tools.append(schemas.object.get(n) orelse return error.BadDataset);
    var msgs: std.ArrayList(client.Msg) = .empty;
    try msgs.appendSlice(a, &.{ .{ .role = "system", .content = system }, .{ .role = "user", .content = it.user } });
    var s: Score = .{ .choice = true, .args = true, .answer = false };
    const used = try a.alloc(bool, it.steps.len);
    @memset(used, false);
    var turn: usize = 0;
    while (turn < it.steps.len + 3) : (turn += 1) {
        const r = try c.chat(a, msgs.items, .{ .think = think, .max_tokens = max_tokens, .tools = .{ .array = tools } });
        s.tokens += r.tokens;
        if (r.calls.len == 0) {
            s.answer = answerOk(a, r.content, it.answer);
            try log.print(a, "final: {s}", .{r.content[0..@min(r.content.len, 500)]});
            break;
        }
        var out = try a.alloc(client.OutCall, r.calls.len);
        var results = try a.alloc(client.Msg, r.calls.len);
        for (r.calls, 0..) |call, i| {
            try log.print(a, "{s}({s}); ", .{ call.name, call.arguments[0..@min(call.arguments.len, 300)] });
            const id = if (call.id.len > 0) call.id else try std.fmt.allocPrint(a, "call_{d}_{d}", .{ turn, i });
            out[i] = .{ .id = id, .function = .{ .name = call.name, .arguments = call.arguments } };
            var res: []const u8 = "{\"error\":\"no such tool or not expected here\"}";
            var pick: ?usize = null;
            var fits = false;
            for (it.steps, used, 0..) |st, u, k| {
                if (u or !std.mem.eql(u8, st.tool, call.name)) continue;
                if (argsOk(a, schemas.object.get(st.tool).?, call.arguments, st.args)) {
                    pick = k;
                    fits = true;
                    break;
                }
                if (pick == null) pick = k;
            }
            if (pick) |k| {
                used[k] = true;
                if (!fits) s.args = false;
                res = it.steps[k].result;
            } else if (earlier(it.steps, used, call.name)) |st| {
                res = st.result;
            } else s.choice = false;
            results[i] = .{ .role = "tool", .tool_call_id = id, .content = res };
        }
        try msgs.append(a, .{ .role = "assistant", .content = r.content, .tool_calls = out });
        try msgs.appendSlice(a, results);
    }
    for (used) |u| if (!u) {
        s.choice = false;
    };
    return s;
}

fn earlier(steps: []const Step, used: []const bool, name: []const u8) ?Step {
    for (steps, used) |st, u| if (u and std.mem.eql(u8, st.tool, name)) return st;
    return null;
}

const t = std.testing;
const schema_json =
    \\{"type":"function","function":{"name":"get_weather","parameters":{"type":"object",
    \\"properties":{"city":{"type":"string"},"days":{"type":"integer"},"units":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city"]}}}
;

test "tools: argument validity" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const schema = try std.json.parseFromSliceLeaky(Value, a, schema_json, .{});
    const want = try std.json.parseFromSliceLeaky(Value, a, "{\"city\":\"~lisbon\"}", .{});
    const none: Value = .null;
    try t.expect(argsOk(a, schema, "{\"city\":\"Lisbon, PT\"}", want));
    try t.expect(argsOk(a, schema, "{\"city\":\"x\",\"days\":3,\"units\":\"celsius\"}", none));
    try t.expect(!argsOk(a, schema, "{\"city\":\"Porto\"}", want)); // wrong value
    try t.expect(!argsOk(a, schema, "{\"days\":3}", none)); // required missing
    try t.expect(!argsOk(a, schema, "{\"city\":\"x\",\"days\":\"3\"}", none)); // wrong type
    try t.expect(!argsOk(a, schema, "{\"city\":\"x\",\"units\":\"kelvin\"}", none)); // not in enum
    try t.expect(!argsOk(a, schema, "{\"city\":\"x\",\"zip\":1}", none)); // unknown key
    try t.expect(!argsOk(a, schema, "not json", none));
    const exact = try std.json.parseFromSliceLeaky(Value, a, "{\"days\":3}", .{});
    try t.expect(argsOk(a, schema, "{\"city\":\"x\",\"days\":3}", exact));
    try t.expect(!argsOk(a, schema, "{\"city\":\"x\",\"days\":4}", exact));
}

test "tools: final answers" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try t.expect(answerOk(a, "It is 6,375 yen.", &.{"6375"}));
    try t.expect(answerOk(a, "CAIRO is warmer", &.{"cairo"}));
    try t.expect(!answerOk(a, "It is 19 degrees", &.{"21"}));
    try t.expect(answerOk(a, "Saved.", &.{}));
    try t.expect(!answerOk(a, "  ", &.{}));
}

test "tools: a scripted conversation is scored by step" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const Script = struct {
        replies: []const client.Reply,
        i: usize = 0,
        fn chat(self: *@This(), _: std.mem.Allocator, msgs: []const client.Msg, _: client.Opts) !client.Reply {
            if (self.i > 0) try t.expectEqualStrings("tool", msgs[msgs.len - 1].role);
            self.i += 1;
            return self.replies[self.i - 1];
        }
    };
    const schemas = try std.json.parseFromSliceLeaky(Value, a, "{\"get_weather\":" ++ schema_json ++ "}", .{});
    const want = try std.json.parseFromSliceLeaky(Value, a, "{\"city\":\"~oslo\"}", .{});
    const it: Item = .{ .id = "w", .tools = &.{"get_weather"}, .user = "Oslo?", .steps = &.{.{ .tool = "get_weather", .args = want, .result = "{\"temp\":24}" }}, .answer = &.{"24"} };
    const call: client.Call = .{ .name = "get_weather", .arguments = "{\"city\":\"Oslo\"}" };
    var log: std.ArrayList(u8) = .empty;
    var good: Script = .{ .replies = &.{ .{ .calls = &.{call} }, .{ .content = "24 F" } } };
    try t.expectEqual(Score{ .choice = true, .args = true, .answer = true }, try run(a, &good, schemas, it, false, 64, &log));
    // a wrong tool, then no answer with the number
    var bad: Script = .{ .replies = &.{ .{ .calls = &.{.{ .name = "search", .arguments = "{}" }} }, .{ .content = "unsure" } } };
    try t.expectEqual(Score{ .choice = false, .args = true, .answer = false }, try run(a, &bad, schemas, it, false, 64, &log));
    // the right tool with the wrong city
    var args: Script = .{ .replies = &.{ .{ .calls = &.{.{ .name = "get_weather", .arguments = "{\"city\":\"Rome\"}" }} }, .{ .content = "24" } } };
    try t.expectEqual(Score{ .choice = true, .args = false, .answer = true }, try run(a, &args, schemas, it, false, 64, &log));
    // answered without the tool
    var skip: Script = .{ .replies = &.{.{ .content = "24" }} };
    try t.expect(!(try run(a, &skip, schemas, it, false, 64, &log)).choice);
}

test "tools: two calls to one tool, in either order" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const Script = struct {
        replies: []const client.Reply,
        i: usize = 0,
        fn chat(self: *@This(), _: std.mem.Allocator, _: []const client.Msg, _: client.Opts) !client.Reply {
            self.i += 1;
            return self.replies[self.i - 1];
        }
    };
    const schemas = try std.json.parseFromSliceLeaky(Value, a, "{\"get_weather\":" ++ schema_json ++ "}", .{});
    const cairo = try std.json.parseFromSliceLeaky(Value, a, "{\"city\":\"~cairo\"}", .{});
    const oslo = try std.json.parseFromSliceLeaky(Value, a, "{\"city\":\"~oslo\"}", .{});
    const it: Item = .{ .id = "two", .tools = &.{"get_weather"}, .user = "?", .steps = &.{ .{ .tool = "get_weather", .args = cairo, .result = "31" }, .{ .tool = "get_weather", .args = oslo, .result = "4" } }, .answer = &.{"cairo"} };
    var log: std.ArrayList(u8) = .empty;
    var s: Script = .{ .replies = &.{
        .{ .calls = &.{.{ .name = "get_weather", .arguments = "{\"city\":\"Oslo\"}" }} },
        .{ .calls = &.{.{ .name = "get_weather", .arguments = "{\"city\":\"Cairo\"}" }} },
        .{ .content = "Cairo" },
    } };
    try t.expectEqual(Score{ .choice = true, .args = true, .answer = true }, try run(a, &s, schemas, it, false, 64, &log));
    try t.expect(std.mem.indexOf(u8, log.items, "final: Cairo") != null);
}

test "tools: a no-argument tool without properties, and numbers that are whole" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const schema = try std.json.parseFromSliceLeaky(Value, a, "{\"type\":\"function\",\"function\":{\"name\":\"ping\",\"parameters\":{\"type\":\"object\"}}}", .{});
    try t.expect(argsOk(a, schema, "{}", .null));
    try t.expect(!argsOk(a, schema, "{\"x\":1}", .null));
    try t.expect(!answerOk(a, "There are 13 open issues", &.{ "3", "three" }));
    try t.expect(!answerOk(a, "in 2024", &.{"24"}));
    try t.expect(answerOk(a, "There are 3 open issues.", &.{"3"}));
    try t.expect(answerOk(a, "That is 1,240 in all", &.{"1240"}));
}
