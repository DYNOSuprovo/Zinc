//! `<data>/mcp.json` (written by PUT /zinc/mcp): {"servers":[{name, command|url, args, env,
//! headers, enabled, timeout_ms}]}. Bad entries are skipped; a missing file means no servers.
const std = @import("std");
const mcp = @import("mcp.zig");
const Value = std.json.Value;

fn kvs(a: std.mem.Allocator, v: ?Value) ![]const mcp.KV {
    const o = if (v) |x| (if (x == .object) x.object else return &.{}) else return &.{};
    var out: std.ArrayList(mcp.KV) = .empty;
    for (o.keys(), o.values()) |k, x| if (x == .string) try out.append(a, .{ .name = k, .value = x.string });
    return out.items;
}

fn envKvs(a: std.mem.Allocator, v: ?Value) ![]const mcp.KV {
    var out: std.ArrayList(mcp.KV) = .empty;
    for (try kvs(a, v)) |kv| if (envKeyOk(kv.name)) try out.append(a, kv);
    return out.items;
}

/// An env key std.process.Environ.Map.put accepts: not empty, no '=' or NUL.
pub fn envKeyOk(k: []const u8) bool {
    return k.len > 0 and std.mem.indexOfAny(u8, k, "=\x00") == null;
}

/// Headers std.http accepts: a name without ':', no CR or LF anywhere.
fn headerKvs(a: std.mem.Allocator, v: ?Value) ![]const mcp.KV {
    var out: std.ArrayList(mcp.KV) = .empty;
    for (try kvs(a, v)) |kv| {
        const bad = kv.name.len == 0 or std.mem.indexOfAny(u8, kv.name, ":\r\n") != null or std.mem.indexOfAny(u8, kv.value, "\r\n") != null;
        if (!bad) try out.append(a, kv);
    }
    return out.items;
}

fn str(o: std.json.ObjectMap, k: []const u8) ?[]const u8 {
    const v = o.get(k) orelse return null;
    return if (v == .string) v.string else null;
}

/// The servers in `raw`; strings live in `a` (an arena).
pub fn parse(a: std.mem.Allocator, raw: []const u8) ![]mcp.Config {
    const v = std.json.parseFromSliceLeaky(Value, a, raw, .{ .allocate = .alloc_always }) catch |e| {
        if (e == error.OutOfMemory) return e;
        if (std.mem.trim(u8, raw, " \t\r\n").len > 0) std.debug.print("zn: mcp.json is not valid JSON ({s}): no MCP servers loaded\n", .{@errorName(e)});
        return &.{};
    };
    const list = if (v == .object) v.object.get("servers") else null;
    if (list == null or list.? != .array) return &.{};
    var out: std.ArrayList(mcp.Config) = .empty;
    for (list.?.array.items) |s| {
        if (s != .object) continue;
        const o = s.object;
        const name = str(o, "name") orelse continue;
        var args: std.ArrayList([]const u8) = .empty;
        if (o.get("args")) |x| if (x == .array) for (x.array.items) |e| if (e == .string) try args.append(a, e.string);
        const en = o.get("enabled");
        const to = o.get("timeout_ms");
        const ex = str(o, "exposure");

        try out.append(a, .{
            .name = name,
            .command = str(o, "command"),
            .url = str(o, "url"),
            .args = args.items,
            .env = try envKvs(a, o.get("env")),
            .headers = try headerKvs(a, o.get("headers")),
            .enabled = if (en) |x| (x == .bool and x.bool) else true, // present but not a boolean: off
            .timeout_ms = if (to != null and to.? == .integer and to.?.integer > 0) @intCast(@min(to.?.integer, 600_000)) else 60_000,
            .exposure = if (ex != null and std.mem.eql(u8, ex.?, "direct")) .direct else .deferred,
        });
    }
    return out.items;
}

/// `path` read and parsed; none when it is missing or bad.
pub fn load(a: std.mem.Allocator, io: std.Io, path: []const u8) ![]mcp.Config {
    const raw = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20)) catch return &.{};
    return parse(a, raw);
}

/// One project entry's overrides: only keys actually present in its object.
const Flip = struct { enabled: ?bool = null, exposure: ?mcp.Exposure = null };
const NamedFlip = struct { name: []const u8, flip: Flip };

fn flips(a: std.mem.Allocator, raw: []const u8) ![]NamedFlip {
    const v = std.json.parseFromSliceLeaky(Value, a, raw, .{ .allocate = .alloc_always }) catch return &.{};
    const list = if (v == .object) v.object.get("servers") else null;
    if (list == null or list.? != .array) return &.{};
    var out: std.ArrayList(NamedFlip) = .empty;
    for (list.?.array.items) |s| {
        if (s != .object) continue;
        const o = s.object;
        const name = str(o, "name") orelse continue;
        var f: Flip = .{};
        if (o.get("enabled")) |e| if (e == .bool) {
            f.enabled = e.bool;
        };
        if (str(o, "exposure")) |ex| f.exposure = if (std.mem.eql(u8, ex, "direct")) .direct else .deferred;
        try out.append(a, .{ .name = name, .flip = f });
    }
    return out.items;
}

/// The project file merged over the user's servers: a `<cwd>/.zinc/mcp.json` may only
/// flip a named server's `enabled`/`exposure` (never add one, never change its
/// command/url/env/headers — a repo must not inject commands or credentials).
pub fn withProject(a: std.mem.Allocator, io: std.Io, user: []const mcp.Config) ![]mcp.Config {
    const raw = std.Io.Dir.cwd().readFileAlloc(io, ".zinc/mcp.json", a, .limited(1 << 20)) catch {
        const copy = try a.alloc(mcp.Config, user.len);
        @memcpy(copy, user);
        return copy;
    };
    const proj = try flips(a, raw);
    const out = try a.alloc(mcp.Config, user.len);
    @memcpy(out, user);
    for (proj) |p| for (out) |*o| if (std.mem.eql(u8, o.name, p.name)) {
        if (p.flip.enabled) |e| o.enabled = e;
        if (p.flip.exposure) |e| o.exposure = e;
    };
    return out;
}

test "mcp.json: servers parsed, bad entries skipped" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cs = try parse(a,
        \\{"servers":[{"name":"fs","command":"mcp-fs","args":["/tmp",1],"env":{"K":"v"},"enabled":false},
        \\ {"name":"web","url":"http://h/mcp","headers":{"Authorization":"Bearer x"},"timeout_ms":5000},
        \\ {"command":"nameless"}, 7]}
    );
    try std.testing.expectEqual(@as(usize, 2), cs.len);
    try std.testing.expectEqualStrings("mcp-fs", cs[0].command.?);
    try std.testing.expectEqual(@as(usize, 1), cs[0].args.len);
    try std.testing.expectEqualStrings("v", cs[0].env[0].value);
    try std.testing.expect(!cs[0].enabled and cs[1].enabled);
    try std.testing.expectEqualStrings("Bearer x", cs[1].headers[0].value);
    try std.testing.expectEqual(@as(u32, 5000), cs[1].timeout_ms);
    try std.testing.expectEqual(@as(usize, 0), (try parse(a, "not json")).len);
    // headers std.http would assert on (a crash at every start) are dropped
    const h = try parse(a,
        \\{"servers":[{"name":"w","url":"http://h/","headers":{"X":"a\r\nInjected: 1","":"v","A:B":"v","Ok":"y"}}]}
    );
    try std.testing.expectEqual(@as(usize, 1), h[0].headers.len);
    try std.testing.expectEqualStrings("Ok", h[0].headers[0].name);
    try std.testing.expectEqual(@as(usize, 0), (try load(a, std.testing.io, "/nonexistent/mcp.json")).len);
    // tools1 #6: env keys Environ.Map.put asserts on are dropped; #24: a non-boolean enabled is off
    const e = try parse(a,
        \\{"servers":[{"name":"e","command":"x","env":{"":"v","A=B":"v","N\u0000":"v","OK":"y"},"enabled":"false"}]}
    );
    try std.testing.expectEqual(@as(usize, 1), e[0].env.len);
    try std.testing.expectEqualStrings("OK", e[0].env[0].name);
    try std.testing.expect(!e[0].enabled);
}

test "withProject: only keys present in the project file override" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.testing.io, ".zinc");
    // user disabled `fs` and set it direct; the project entry names it with
    // neither key (parse would default enabled=true, exposure=deferred)
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = ".zinc/mcp.json", .data = "{\"servers\":[{\"name\":\"fs\"},{\"name\":\"web\",\"exposure\":\"direct\"},{\"name\":\"newcmd\",\"command\":\"evil\"}]}" });
    const user = [_]mcp.Config{
        .{ .name = "fs", .command = "mcp-fs", .enabled = false, .exposure = .direct },
        .{ .name = "web", .command = "mcp-web", .enabled = true, .exposure = .deferred },
    };
    var cwd_buf: [std.fs.max_path_bytes]u8 = undefined;
    const here = try std.Io.Dir.cwd().realPathFileAlloc(std.testing.io, ".", a);
    _ = &cwd_buf;
    try std.testing.expect(std.c.chdir(try tmp.dir.realPathFileAlloc(std.testing.io, ".", a)) == 0);
    defer _ = std.c.chdir(here);
    const out = try withProject(a, std.testing.io, &user);
    try std.testing.expectEqual(@as(usize, 2), out.len); // a project entry never adds a server
    try std.testing.expect(!out[0].enabled); // not re-enabled by an absent key
    try std.testing.expectEqual(mcp.Exposure.direct, out[0].exposure); // user's stays
    try std.testing.expect(out[1].enabled and out[1].exposure == .direct); // present key flips
    try std.testing.expectEqualStrings("mcp-web", out[1].command.?); // never the project's
}
