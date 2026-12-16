//! Server-tool opt-in on /v1/messages and /v1/responses over a socket, tiny model, stub
//! web_search: Claude Code's captured WebSearch request, the blocks and items each API
//! expects, max_uses, domains, refusals, a client tool beside them.
const std = @import("std");
const testing = std.testing;
const http = @import("http.zig");
const hf = @import("http_fuzz.zig");
const engine = @import("../engine/model.zig");
const fixture = @import("../tok/grammar_fixture.zig");
const tools = @import("../tools/tools.zig");

const Web = struct {
    fn call(_: *const tools.tool.Tool, c: *tools.tool.Ctx, _: std.json.ObjectMap) anyerror!tools.tool.Result {
        const title = if (c.domains != null) "filtered" else "Zig";
        const src = try c.arena.dupe(tools.tool.Source, &.{.{ .n = c.first_source, .title = title, .url = "https://ziglang.org/" }});
        return .{ .text = try std.fmt.allocPrint(c.arena, "[{d}] {s}\nhttps://ziglang.org/\nfast\n\n", .{ c.first_source, title }), .summary = "Found 1 results", .sources = src };
    }
};

/// Claude Code 2.1.339's WebSearch side request, captured (user id and billing header
/// dropped, max_tokens lowered for the tiny model).
const captured =
    \\{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":[{"type":"text","text":"Perform a web search for the query: zig language"}]}],
    \\"system":[{"type":"text","text":"You are a Claude agent, built on Anthropic's Claude Agent SDK."},{"type":"text","text":"You run a web search for another Claude model, which is waiting on the result and can search again. Search once, then reply with a brief summary of the results."}],
    \\"tools":[{"type":"web_search_20250305","name":"web_search","allowed_domains":["ziglang.org"],"max_uses":8}],
    \\"tool_choice":{"type":"auto"},"max_tokens":40,"output_config":{"effort":"medium"},"stream":true}
;

fn post(a: std.mem.Allocator, cfg: http.ServerConfig, path: []const u8, body: []const u8) ![]const u8 {
    const req = try std.fmt.allocPrint(a, "POST {s} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ path, body.len, body });
    const r = try hf.exchange(testing.allocator, cfg, req);
    defer testing.allocator.free(r);
    return a.dupe(u8, r);
}

fn has(s: []const u8, part: []const u8) bool {
    return std.mem.indexOf(u8, s, part) != null;
}

const forced = "{\"seed\":3,\"thinking\":{\"type\":\"disabled\"},\"max_tokens\":400,\"stream\":true,\"tool_choice\":{\"type\":\"any\"},\"messages\":[{\"role\":\"user\",\"content\":\"zig?\"}],";

test "server tools on /v1/messages and /v1/responses: blocks, items, limits, refusals" {
    const gpa = testing.allocator;
    try http.ignoreSigpipe(null);
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tok = try fixture.tokenizer(gpa);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(gpa, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(gpa, &model, null);
    defer session.deinit();
    session.max_context = 8192;
    var rt: tools.Runtime = .{ .reg = .{ .gpa = gpa }, .max_steps = 2 };
    defer rt.reg.deinit();
    try rt.reg.add(.{ .name = "web_search", .description = "Search the web", .schema = "{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\",\"enum\":[\"zig\"]}},\"required\":[\"query\"]}", .verb = "Searching", .subject = "query", .untrusted = true, .call = Web.call });
    try rt.reg.add(.{ .name = "run_code", .description = "Run code", .schema = "{\"type\":\"object\"}", .call = Web.call });
    const cfg: http.ServerConfig = .{ .io = testing.io, .loaded_model = &session, .tokenizer = &tok, .max_tokens = 400, .read_timeout_ms = 5000, .tools = &rt };

    // Claude Code's request as sent: answered as a stream, no zinc events, no other built-in
    const cc = try post(a, cfg, "/v1/messages", captured);
    try testing.expect(std.mem.startsWith(u8, cc, "HTTP/1.1 200") and has(cc, "event: message_start") and std.mem.endsWith(u8, cc, "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"));
    try testing.expect(!has(cc, "event: zinc") and !has(cc, "run_code"));

    // a search: server_tool_use, then its result with the text sealed; usage counts it
    const s = try post(a, cfg, "/v1/messages", forced ++ "\"tools\":[{\"type\":\"web_search_20250305\",\"name\":\"web_search\",\"allowed_domains\":[\"ziglang.org\"]}]}");
    try testing.expect(has(s, "\"content_block\":{\"type\":\"server_tool_use\",\"id\":\"srvtoolu_t") and has(s, "\"name\":\"web_search\""));
    try testing.expect(has(s, "\"partial_json\":\"{\\\"query\\\":\\\"zig\\\"}\""));
    try testing.expect(has(s, "\"content_block\":{\"type\":\"web_search_tool_result\",\"tool_use_id\":\"srvtoolu_t"));
    try testing.expect(has(s, "\"type\":\"web_search_result\",\"url\":\"https://ziglang.org/\",\"title\":\"filtered\",\"encrypted_content\":\"zinc:"));
    try testing.expect(has(s, "\"server_tool_use\":{\"web_search_requests\":") and !has(s, "\"web_search_requests\":0")); // the tiny model may search twice
    try testing.expect(!has(s, "\"type\":\"tool_use\""));

    // max_uses 0: the call is answered with the error, not run
    const m = try post(a, cfg, "/v1/messages", forced ++ "\"tools\":[{\"type\":\"web_search_20250305\",\"name\":\"web_search\",\"max_uses\":0}]}");
    try testing.expect(has(m, "\"content\":{\"type\":\"web_search_tool_result_error\",\"error_code\":\"max_uses_exceeded\"}"));

    // one JSON message when not streamed
    const j = try post(a, cfg, "/v1/messages", "{\"seed\":3,\"thinking\":{\"type\":\"disabled\"},\"max_tokens\":400,\"tool_choice\":{\"type\":\"any\"},\"messages\":[{\"role\":\"user\",\"content\":\"zig?\"}],\"tools\":[{\"type\":\"web_search_20250305\",\"name\":\"web_search\"}]}");
    const jb = j[(std.mem.indexOf(u8, j, "\r\n\r\n") orelse return error.NoBody) + 4 ..];
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, jb, .{});
    const content = v.object.get("content").?.array.items;
    // the tiny model may take two search rounds (sampling defaults changed
    // its seeded path): server_tool_use/result pairs, in order, no tool_use
    try testing.expect(content.len >= 2);
    var pairs: usize = 0;
    for (content) |c| {
        const ty = c.object.get("type").?.string;
        if (std.mem.eql(u8, ty, "server_tool_use")) pairs += 1;
        try testing.expect(!std.mem.eql(u8, ty, "tool_use"));
    }
    try testing.expect(pairs >= 1);
    try testing.expectEqualStrings("server_tool_use", content[0].object.get("type").?.string);
    // Serial event order (/v1): each use right before its result, not
    // both uses then both results.
    try testing.expectEqualStrings("web_search_tool_result", content[1].object.get("type").?.string);
    try testing.expectEqualStrings(content[0].object.get("id").?.string["srvtoolu_".len..], content[1].object.get("tool_use_id").?.string["srvtoolu_".len..]);
    try testing.expectEqualStrings("message", v.object.get("type").?.string);

    // a client tool beside it: its call goes back as tool_use
    const ct = try post(a, cfg, "/v1/messages", "{\"seed\":3,\"thinking\":{\"type\":\"disabled\"},\"max_tokens\":400,\"stream\":true,\"tool_choice\":{\"type\":\"tool\",\"name\":\"lookup\"},\"messages\":[{\"role\":\"user\",\"content\":\"zig?\"}],\"tools\":[{\"type\":\"web_search_20250305\",\"name\":\"web_search\"},{\"name\":\"lookup\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"k\":{\"type\":\"string\",\"enum\":[\"a\"]}},\"required\":[\"k\"]}}]}");
    try testing.expect(has(ct, "\"type\":\"tool_use\",\"id\":\"toolu_zinc_") and has(ct, "\"stop_reason\":\"tool_use\""));

    // other server tools are refused; both domain lists too
    const bad = try post(a, cfg, "/v1/messages", "{\"max_tokens\":9,\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"tools\":[{\"type\":\"code_execution_20250825\",\"name\":\"code_execution\"}]}");
    try testing.expect(std.mem.startsWith(u8, bad, "HTTP/1.1 400") and has(bad, "web_search and web_fetch server tools"));
    const both = try post(a, cfg, "/v1/messages", "{\"max_tokens\":9,\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"tools\":[{\"type\":\"web_search_20250305\",\"name\":\"web_search\",\"allowed_domains\":[\"a.com\"],\"blocked_domains\":[\"b.com\"]}]}");
    try testing.expect(std.mem.startsWith(u8, both, "HTTP/1.1 400"));

    // Responses: a web_search_call item (searching, then completed) with the query and sources
    // (seed 2: the guard prompt (description and update sentences) changed the tiny model's path)
    const r = try post(a, cfg, "/v1/responses", "{\"seed\":2,\"reasoning\":{\"effort\":\"none\"},\"max_output_tokens\":400,\"stream\":true,\"tool_choice\":\"required\",\"input\":\"zig?\",\"tools\":[{\"type\":\"web_search\"}]}");
    try testing.expect(has(r, "event: response.web_search_call.searching") and has(r, "event: response.completed"));
    try testing.expect(has(r, "\"type\":\"web_search_call\",\"id\":\"ws_") and has(r, "\"action\":{\"type\":\"search\",\"query\":\"zig\",\"sources\":[{\"type\":\"url\",\"url\":\"https://ziglang.org/\"}]}"));
    const rj = try post(a, cfg, "/v1/responses", "{\"seed\":3,\"reasoning\":{\"effort\":\"none\"},\"max_output_tokens\":400,\"tool_choice\":\"required\",\"input\":\"zig?\",\"tools\":[{\"type\":\"web_search_preview\"}]}");
    try testing.expect(std.mem.startsWith(u8, rj, "HTTP/1.1 200") and has(rj, "\"type\":\"web_search_call\"") and has(rj, "\"object\":\"response\""));
    const rbad = try post(a, cfg, "/v1/responses", "{\"input\":\"x\",\"tools\":[{\"type\":\"file_search\"}]}");
    try testing.expect(std.mem.startsWith(u8, rbad, "HTTP/1.1 400"));

    // zinc_tools:true (all built-ins) is refused on these APIs (issue 2): no result
    // shape for non-free tools, and it must not bypass settings approval mode.
    const all = try post(a, cfg, "/v1/messages", "{\"zinc_tools\":true,\"max_tokens\":9,\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}");
    try testing.expect(std.mem.startsWith(u8, all, "HTTP/1.1 400") and has(all, "zinc_tools (all built-ins) is not available"));
    const all_r = try post(a, cfg, "/v1/responses", "{\"zinc_tools\":true,\"input\":\"x\"}");
    try testing.expect(std.mem.startsWith(u8, all_r, "HTTP/1.1 400") and has(all_r, "not available"));
}
