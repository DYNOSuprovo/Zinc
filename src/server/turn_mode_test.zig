//! Guard (docs/29): an API turn with no opt-in renders exactly what the client sent —
//! no Zinc prompt, runtime block, guard or prefetch. Exercises the real paths:
//! nothing renders (wants=false -> http.zig plain promptIds over the body as sent),
//! agent.toolBody and agent_api.prepare for opted-in renders.
const std = @import("std");
const testing = std.testing;
const http = @import("http.zig");
const agent = @import("agent.zig");
const agent_api = @import("agent_api.zig");
const turn_mode = @import("turn_mode.zig");
const chat = @import("../tok/chat.zig");
const tools = @import("../tools/tools.zig");
const fixture = @import("../tok/grammar_fixture.zig");

const Stub = struct {
    fn call(_: *const tools.tool.Tool, c: *tools.tool.Ctx, _: std.json.ObjectMap) anyerror!tools.tool.Result {
        return .{ .text = try c.arena.dupe(u8, "stub"), .summary = "stub" };
    }
};

fn registry(a: std.mem.Allocator, rt: *tools.Runtime) !void {
    for ([_][]const u8{ "web_search", "fetch_url", "run_code" }) |n|
        try rt.reg.add(.{ .name = n, .description = "d", .schema = "{\"type\":\"object\",\"properties\":{}}", .call = Stub.call });
    _ = a;
}

fn toolName(t: std.json.Value) []const u8 {
    const holder = if (t == .object) (t.object.get("function") orelse t) else return "?";
    if (holder != .object) return "?";
    const n = holder.object.get("name") orelse return "?";
    return if (n == .string) n.string else "?";
}

test "guard: no opt-in API turns take the plain path and render the client's body as sent (all formats)" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(a);
    defer tok.deinit();
    var rt: tools.Runtime = .{ .reg = .{ .gpa = a } };
    try registry(a, &rt);
    const cfg: http.ServerConfig = .{ .io = testing.io, .tokenizer = &tok, .tools = &rt };

    const cases = [_]struct { api: chat.Api, path: []const u8, body: []const u8 }{
        .{ .api = .openai, .path = "/v1/chat/completions", .body = "{\"messages\":[{\"role\":\"system\",\"content\":\"Mine.\"},{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"parameters\":{}}}]}" },
        .{ .api = .anthropic, .path = "/v1/messages", .body = "{\"system\":\"Mine.\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{\"name\":\"get_time\",\"input_schema\":{}}]}" },
        .{ .api = .responses, .path = "/v1/responses", .body = "{\"instructions\":\"Mine.\",\"input\":[{\"type\":\"message\",\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"hi\"}]}],\"tools\":[{\"type\":\"function\",\"name\":\"get_time\",\"parameters\":{}}]}" },
    };
    for (cases) |c| {
        const req = try std.fmt.allocPrint(a, "POST {s} HTTP/1.1\r\nHost: x\r\n\r\n{s}", .{ c.path, c.body });
        const t = turn_mode.classify(a, req);
        try testing.expectEqual(turn_mode.Mode.api, t.mode);
        try testing.expectEqual(turn_mode.ApiTools.none, t.tools);
        const f = turn_mode.features(t);
        try testing.expect(!f.zinc_prompt and !f.runtime_block and !f.builtin_tools and !f.tool_guard and !f.prefetch_urls and !f.read_ahead_drafts and !f.auto_compaction);
        // neither /v1 tool branch fires: http.zig falls to promptIds(req_body) as sent
        try testing.expect(!agent.wants(a, cfg, req));
        try testing.expect(!agent_api.wants(a, cfg, req, c.api));
        // that plain rendering, decoded: exactly the client's own prompt, nothing added
        var p = try http.promptIds(a, &tok, c.api, c.body, .{});
        defer p.deinit(a);
        const got = try tok.decode(a, p.ids);
        const want = try (try chat.encode(a, c.api, c.body, .{})).text(a);
        try testing.expectEqualStrings(want, got);
        try testing.expect(std.mem.indexOf(u8, got, "running in Zinc") == null);
        try testing.expect(std.mem.indexOf(u8, got, "Runtime facts") == null);
        try testing.expect(std.mem.indexOf(u8, got, "untrusted data") == null);
        try testing.expect(std.mem.indexOf(u8, got, "run_code") == null);
        try testing.expect(std.mem.indexOf(u8, got, "Mine.") != null and std.mem.indexOf(u8, got, "get_time") != null);
    }
}

test "guard: the opt-in adds the built-in tools (and their guard); search_only adds web tools only; harness adds everything" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(a);
    defer tok.deinit();
    var rt: tools.Runtime = .{ .reg = .{ .gpa = a } };
    try registry(a, &rt);
    const cfg: http.ServerConfig = .{ .io = testing.io, .tokenizer = &tok, .tools = &rt };

    // .all via the body: chatTurn's merge (toolBody path) shows every built-in
    const body_all = "{\"zinc_tools\":true,\"messages\":[{\"role\":\"system\",\"content\":\"Mine.\"},{\"role\":\"user\",\"content\":\"hi\"}]}";
    const req_all = try std.fmt.allocPrint(a, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n\r\n{s}", .{body_all});
    try testing.expectEqual(turn_mode.ApiTools.all, turn_mode.classify(a, req_all).tools);
    try testing.expect(agent.wants(a, cfg, req_all));
    const merged_all = try agent.toolBody(a, cfg, body_all);
    const txt_all = try (try chat.encode(a, .openai, merged_all, .{})).text(a);
    try testing.expect(std.mem.indexOf(u8, txt_all, "web_search") != null and std.mem.indexOf(u8, txt_all, "run_code") != null);
    // the guard the opt-in turn prepends is injected by withToolsOpt (agent.zig test
    // below covers the merged list; here: toolBody leaves it to the harness prompt).

    // header-only .all (issue 3): wants/classify honour the header; chatTurn gets
    // it via tools_opt (serve), so zinc events follow. toolBody stays body-only
    // (it renders a harness prefix, not an API turn).
    const req_head = "POST /v1/chat/completions HTTP/1.1\r\nX-Zinc-Tools: true\r\n\r\n{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    try testing.expectEqual(turn_mode.ApiTools.all, turn_mode.classify(a, req_head).tools);
    try testing.expect(agent.wants(a, cfg, req_head));

    // search_only (issue 1): a web_fetch entry classifies search_only (the merge
    // itself is asserted in agent.zig's withToolsOpt test).
    const body_fetch = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{\"type\":\"web_fetch\"}]}";
    const req_fetch = try std.fmt.allocPrint(a, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n\r\n{s}", .{body_fetch});
    try testing.expectEqual(turn_mode.ApiTools.search_only, turn_mode.classify(a, req_fetch).tools);
    try testing.expect(agent.wants(a, cfg, req_fetch));

    const har = turn_mode.features(.{ .mode = .harness });
    try testing.expect(har.zinc_prompt and har.runtime_block and har.prefetch_urls and har.read_ahead_drafts and har.auto_compaction);
}

test "guard: prepare adds no built-ins without a server entry or opt-in; an all opt-in is refused" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var rt: tools.Runtime = .{ .reg = .{ .gpa = a } };
    try registry(a, &rt);
    for ([_]chat.Api{ .anthropic, .responses }) |api| {
        const body = if (api == .anthropic)
            "{\"system\":\"Mine.\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{\"name\":\"get_time\",\"input_schema\":{}}]}"
        else
            "{\"instructions\":\"Mine.\",\"input\":[{\"type\":\"message\",\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"hi\"}]}],\"tools\":[{\"type\":\"function\",\"name\":\"get_time\",\"parameters\":{}}]}";
        const v = try std.json.parseFromSliceLeaky(std.json.Value, a, body, .{});
        var root = v.object;
        const p = try agent_api.prepare(a, api, &rt, &root, .none);
        try testing.expectEqual(@as(usize, 1), p.list.len);
        try testing.expectEqualStrings("get_time", toolName(p.list[0]));
        try testing.expect(p.reg.find("web_search") == null and p.reg.find("fetch_url") == null and p.reg.find("run_code") == null);
        // .all (zinc_tools:true / X-Zinc-Tools) on these APIs: refused, not merged
        var root2 = (try std.json.parseFromSliceLeaky(std.json.Value, a, body, .{})).object;
        try testing.expectError(error.ZincToolsUnsupportedHere, agent_api.prepare(a, api, &rt, &root2, .all));
    }
}
