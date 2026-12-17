//! Standard server-tool entries on /v1/messages and /v1/responses (docs/29): the app opts in
//! to zn running web search (Anthropic web_search_YYYYMMDD; Responses web_search*, which
//! also opens pages) and web fetch (Anthropic web_fetch_YYYYMMDD). Other server tools are
//! refused. Each entry's max_uses and domain lists bind the tools this turn offers.
const std = @import("std");
const chat = @import("../tok/chat.zig");
const tools = @import("../tools/tools.zig");
const Domains = tools.domains.Domains;
const Value = std.json.Value;
const Obj = std.json.ObjectMap;

pub const Kind = enum { search, fetch };

pub const Entry = struct {
    on: bool = false,
    max_uses: ?usize = null,
    domains: Domains = .{},
    used: usize = 0,
};

pub const Opt = struct {
    search: Entry = .{},
    fetch: Entry = .{},
    /// A server tool zn does not run (a 400).
    refused: bool = false,
    /// Responses: web_search opens pages too, so fetch_url counts against search's max_uses.
    fetch_shares_search: bool = false,

    pub fn any(o: Opt) bool {
        return o.search.on or o.fetch.on or o.refused;
    }
};

fn str(o: Obj, key: []const u8) ?[]const u8 {
    const v = o.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

const anthropic_refused = [_][]const u8{ "code_execution_", "tool_search_tool_", "mcp_toolset", "advisor_" };
const responses_refused = [_][]const u8{ "file_search", "code_interpreter", "image_generation", "mcp" };

/// What a `tools` entry is: one of ours, a refused server tool, or neither (null).
pub fn kindOf(api: chat.Api, t: Value) ?union(enum) { kind: Kind, refused } {
    if (t != .object) return null;
    const ty = str(t.object, "type") orelse return null;
    switch (api) {
        .anthropic => {
            if (std.mem.startsWith(u8, ty, "web_search_")) return .{ .kind = .search };
            if (std.mem.startsWith(u8, ty, "web_fetch_")) return .{ .kind = .fetch };
            for (anthropic_refused) |p| if (std.mem.startsWith(u8, ty, p)) return .refused;
        },
        .responses => {
            if (std.mem.startsWith(u8, ty, "web_search")) return .{ .kind = .search };
            for (responses_refused) |p| if (std.mem.eql(u8, ty, p)) return .refused;
        },
        .openai => {},
    }
    return null;
}

fn list(a: std.mem.Allocator, v: ?Value) ![]const []const u8 {
    const x = v orelse return &.{};
    if (x != .array) return error.BadDomains;
    const out = try a.alloc([]const u8, x.array.items.len);
    for (x.array.items, out) |e, *o| {
        if (e != .string or !tools.domains.valid(e.string)) return error.BadDomains;
        o.* = e.string;
    }
    return out;
}

/// The request's server-tool entries.
pub fn parse(a: std.mem.Allocator, api: chat.Api, root: Obj) !Opt {
    var o: Opt = .{};
    const tv = root.get("tools") orelse return o;
    if (tv != .array) return o;
    for (tv.array.items) |t| {
        const k = kindOf(api, t) orelse continue;
        const kind = switch (k) {
            .refused => {
                o.refused = true;
                continue;
            },
            .kind => |x| x,
        };
        const src = if (api == .responses) (if (t.object.get("filters")) |f| (if (f == .object) f.object else Obj.empty) else Obj.empty) else t.object;
        var e: Entry = .{ .on = true, .domains = .{ .allowed = try list(a, src.get("allowed_domains")), .blocked = try list(a, src.get("blocked_domains")) } };
        if (e.domains.allowed.len > 0 and e.domains.blocked.len > 0) return error.BadDomains;
        if (t.object.get("max_uses")) |m| if (m != .null) {
            // an integral float (8.0) is 8; anything else would be dropped, meaning unlimited
            const n: i64 = switch (m) {
                .integer => |i| i,
                .float => |f| if (f >= 0 and f < 1e15 and f == @floor(f)) @intFromFloat(f) else return error.BadMaxUses,
                else => return error.BadMaxUses,
            };
            if (n < 0) return error.BadMaxUses;
            e.max_uses = @intCast(n);
        };
        if (kind == .search) o.search = e else o.fetch = e;
        if (api == .responses and kind == .search) {
            o.fetch = e; // web_search opens pages too
            o.fetch_shares_search = true;
        }
    }
    return o;
}

/// One opted-in tool: the real one behind its entry's limits.
const Wrap = struct { inner: *const tools.tool.Tool, entry: *Entry };

fn call(t: *const tools.tool.Tool, c: *tools.tool.Ctx, args: Obj) anyerror!tools.tool.Result {
    const w: *Wrap = @ptrCast(@alignCast(t.ctx.?));
    // atomic: parallel calls (a harness round) must not pass the cap together; a refused one rolls back
    const prev = @atomicRmw(usize, &w.entry.used, .Add, 1, .monotonic);
    if (w.entry.max_uses) |m| if (prev >= m) {
        _ = @atomicRmw(usize, &w.entry.used, .Sub, 1, .monotonic);
        return .{ .ok = false, .text = try std.fmt.allocPrint(c.arena, "error: max_uses_exceeded (at most {d} this turn)", .{m}), .summary = "max_uses_exceeded" };
    };
    if (!w.entry.domains.empty()) c.domains = &w.entry.domains;
    return w.inner.call(w.inner, c, args);
}

/// A registry with web_search and fetch_url as `opt` allows (from `from`); in `a`.
pub fn registry(a: std.mem.Allocator, from: *const tools.tool.Registry, opt: *Opt) !tools.tool.Registry {
    var reg: tools.tool.Registry = .{ .gpa = a };
    inline for (.{ .{ "web_search", &opt.search }, .{ "fetch_url", &opt.fetch } }) |p| if (p[1].on) {
        if (from.find(p[0])) |inner| {
            const w = try a.create(Wrap);
            w.* = .{ .inner = inner, .entry = if (comptime std.mem.eql(u8, p[0], "fetch_url")) (if (opt.fetch_shares_search) &opt.search else p[1]) else p[1] };
            var t = inner.*;
            t.ctx = w;
            t.call = call;
            try reg.add(t);
        }
    };
    return reg;
}

/// A built-in in the API's own tool shape (for the prompt).
pub fn shape(a: std.mem.Allocator, api: chat.Api, t: tools.tool.Tool) !Value {
    var o: Obj = .empty;
    const schema = try std.json.parseFromSliceLeaky(Value, a, t.schema, .{});
    if (api == .responses) try o.put(a, "type", .{ .string = "function" });
    try o.put(a, "name", .{ .string = t.name });
    try o.put(a, "description", .{ .string = t.description });
    try o.put(a, if (api == .anthropic) "input_schema" else "parameters", schema);
    return .{ .object = o };
}

test "server-tool entries: kinds, limits, domains, refusals" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const P = struct {
        fn of(al: std.mem.Allocator, api: chat.Api, body: []const u8) !Opt {
            return parse(al, api, (try std.json.parseFromSliceLeaky(Value, al, body, .{})).object);
        }
    };
    // what Claude Code's WebSearch sends (captured)
    const cc = try P.of(a, .anthropic, "{\"tools\":[{\"type\":\"web_search_20250305\",\"name\":\"web_search\",\"allowed_domains\":[\"ziglang.org\"],\"max_uses\":8}]}");
    try std.testing.expect(cc.search.on and !cc.fetch.on and !cc.refused);
    try std.testing.expectEqual(@as(?usize, 8), cc.search.max_uses);
    try std.testing.expectEqualStrings("ziglang.org", cc.search.domains.allowed[0]);
    const f = try P.of(a, .anthropic, "{\"tools\":[{\"type\":\"web_fetch_20260318\",\"name\":\"web_fetch\"},{\"name\":\"x\",\"input_schema\":{}}]}");
    try std.testing.expect(f.fetch.on and !f.search.on);
    try std.testing.expect((try P.of(a, .anthropic, "{\"tools\":[{\"type\":\"code_execution_20250825\",\"name\":\"code_execution\"}]}")).refused);
    try std.testing.expectError(error.BadDomains, P.of(a, .anthropic, "{\"tools\":[{\"type\":\"web_search_20250305\",\"allowed_domains\":[\"a.com\"],\"blocked_domains\":[\"b.com\"]}]}"));
    try std.testing.expectError(error.BadDomains, P.of(a, .anthropic, "{\"tools\":[{\"type\":\"web_search_20250305\",\"allowed_domains\":[\"*.a.com\"]}]}"));
    const r = try P.of(a, .responses, "{\"tools\":[{\"type\":\"web_search\",\"filters\":{\"blocked_domains\":[\"b.com\"]}},{\"type\":\"function\",\"name\":\"f\"}]}");
    try std.testing.expect(r.search.on and r.fetch.on);
    try std.testing.expectEqualStrings("b.com", r.fetch.domains.blocked[0]);
    try std.testing.expect((try P.of(a, .responses, "{\"tools\":[{\"type\":\"file_search\"}]}")).refused);
    try std.testing.expect(!(try P.of(a, .anthropic, "{\"tools\":[{\"type\":\"bash_20250124\",\"name\":\"bash\"}]}")).any());
    // memory_20250818 is a client-executed Anthropic tool, not ours: never refused,
    // never dropped (chat.zig supplies its built-in schema when none is sent)
    const mo = try P.of(a, .anthropic, "{\"tools\":[{\"type\":\"memory_20250818\",\"name\":\"memory\"}]}");
    try std.testing.expect(!mo.any() and !mo.refused);
    // a cap that is not a non-negative integer is a 400, not unlimited
    for ([_][]const u8{ "8.5", "\"8\"", "true", "-1", "-2.0" }) |bad|
        try std.testing.expectError(error.BadMaxUses, P.of(a, .anthropic, try std.fmt.allocPrint(a, "{{\"tools\":[{{\"type\":\"web_search_20250305\",\"max_uses\":{s}}}]}}", .{bad})));
    const ok8 = try P.of(a, .anthropic, "{\"tools\":[{\"type\":\"web_search_20250305\",\"max_uses\":8.0}]}");
    try std.testing.expectEqual(@as(?usize, 8), ok8.search.max_uses);
    // Responses: search and fetch share one count
    var rs = try P.of(a, .responses, "{\"tools\":[{\"type\":\"web_search\",\"max_uses\":1}]}");
    const Fake = struct {
        fn run(_: *const tools.tool.Tool, _: *tools.tool.Ctx, _: Obj) anyerror!tools.tool.Result {
            return .{ .text = "x", .summary = "x" };
        }
    };
    var from: tools.tool.Registry = .{ .gpa = a };
    inline for (.{ "web_search", "fetch_url" }) |n| try from.add(.{ .name = n, .description = "d", .schema = "{}", .call = Fake.run });
    const reg = try registry(a, &from, &rs);
    var ctx: tools.tool.Ctx = undefined;
    const w = reg.find("web_search").?;
    const f2 = reg.find("fetch_url").?;
    try std.testing.expect(!w.serial and !f2.serial); // stay parallel: the count is atomic
    try std.testing.expect((try w.call(w, &ctx, .empty)).ok);
    ctx.arena = a;
    try std.testing.expect(!(try f2.call(f2, &ctx, .empty)).ok);
}
