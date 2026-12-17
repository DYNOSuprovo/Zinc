//! MCP client (stdio or Streamable HTTP): initialize, tools/list, tools/call. `Manager` runs the
//! configured servers and names their tools `mcp__<server>__<tool>`.
const std = @import("std");
const jr = @import("mcp_rpc.zig");
const Stdio = @import("mcp_stdio.zig");
const Http = @import("mcp_http.zig");

pub const KV = jr.KV;
pub const Manager = @import("mcp_manager.zig").Manager;
pub const manager = @import("mcp_manager.zig");
pub const config = @import("mcp_config.zig");

/// Protocol versions we speak, newest first.
pub const versions = [_][]const u8{ "2025-06-18", "2025-03-26", "2024-11-05" };

/// How a server's tools reach the model: `direct` (full schemas in the prompt) or
/// `deferred` (names only until `tool_search` loads the ones asked for).
pub const Exposure = enum { direct, deferred };

pub const Config = struct {
    name: []const u8,
    command: ?[]const u8 = null,
    args: []const []const u8 = &.{},
    env: []const KV = &.{},
    url: ?[]const u8 = null,
    headers: []const KV = &.{}, // HTTP only, e.g. Authorization
    enabled: bool = true,
    exposure: Exposure = .deferred,
    timeout_ms: u32 = 60_000,
    init_timeout_ms: u32 = 15_000,
};

/// A server's tool name we pass on to the model: 1-64 of [A-Za-z0-9_.-].
pub fn validToolName(s: []const u8) bool {
    if (s.len == 0 or s.len > 64) return false;
    for (s) |c| if (!(std.ascii.isAlphanumeric(c) or c == '_' or c == '-' or c == '.')) return false;
    return true;
}

pub const ToolDef = struct {
    name: []u8,
    description: []u8,
    schema_json: []u8,

    pub fn deinit(t: ToolDef, a: std.mem.Allocator) void {
        a.free(t.name);
        a.free(t.description);
        a.free(t.schema_json);
    }
};

pub fn freeTools(a: std.mem.Allocator, tools: []ToolDef) void {
    for (tools) |t| t.deinit(a);
    a.free(tools);
}

pub const Result = struct {
    text: []u8,
    is_error: bool,

    pub fn deinit(r: Result, a: std.mem.Allocator) void {
        a.free(r.text);
    }
};

const Reply = struct {
    parsed: std.json.Parsed(std.json.Value),
    result: std.json.Value,
};

pub const Client = struct {
    a: std.mem.Allocator,
    io: std.Io,
    cfg: Config,
    t: union(enum) { stdio: Stdio, http: Http },
    lock: std.Io.Mutex = .init,
    next_id: u64 = 1,
    version: []const u8 = versions[0],
    err_buf: [512]u8 = undefined,
    err_len: usize = 0,

    /// Spawns or connects, then initializes. `cfg`'s strings must outlive the client.
    pub fn start(a: std.mem.Allocator, io: std.Io, cfg: Config) !*Client {
        const c = try a.create(Client);
        errdefer a.destroy(c);
        c.* = .{ .a = a, .io = io, .cfg = cfg, .t = undefined };
        if (cfg.command) |cmd| {
            c.t = .{ .stdio = try Stdio.spawn(a, io, cmd, cfg.args, cfg.env) };
        } else if (cfg.url) |u| {
            c.t = .{ .http = try Http.init(a, io, u, cfg.headers) };
        } else return error.NoTransport;
        errdefer c.close();
        try c.initialize();
        return c;
    }

    /// A stdio server that exited or closed its pipe, or an HTTP one whose session re-init
    /// failed (version is only null then: start() needs initialize): the manager restarts it.
    pub fn dead(c: *const Client) bool {
        return (c.t == .stdio and c.t.stdio.dead) or (c.t == .http and c.t.http.version == null);
    }

    /// The server's message from the last JSON-RPC error.
    pub fn lastError(c: *const Client) []const u8 {
        return c.err_buf[0..c.err_len];
    }

    pub fn stop(c: *Client) void {
        c.close();
        c.a.destroy(c);
    }

    fn close(c: *Client) void {
        switch (c.t) {
            .stdio => |*s| s.deinit(),
            .http => |*h| h.deinit(),
        }
    }

    fn initialize(c: *Client) !void {
        const params = try std.fmt.allocPrint(c.a, "{{\"protocolVersion\":\"{s}\",\"capabilities\":{{}},\"clientInfo\":{{\"name\":\"zinc\",\"version\":\"1\"}}}}", .{versions[0]});
        defer c.a.free(params);
        var r = try c.rpc("initialize", params, c.cfg.init_timeout_ms);
        defer r.parsed.deinit();
        const v = if (r.result == .object) r.result.object.get("protocolVersion") else null;
        if (v == null or v.? != .string) return error.BadResponse;
        c.version = for (versions) |known| {
            if (std.mem.eql(u8, known, v.?.string)) break known;
        } else return error.UnsupportedProtocolVersion;
        if (c.t == .http) c.t.http.version = c.version;
        try c.notify("{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}");
    }

    fn notify(c: *Client, msg: []const u8) !void {
        switch (c.t) {
            .stdio => |*s| try s.send(msg, jr.now(c.io) + c.cfg.init_timeout_ms),
            .http => |*h| try h.notify(msg, jr.now(c.io) + c.cfg.init_timeout_ms),
        }
    }

    fn rpc(c: *Client, method: []const u8, params: []const u8, timeout_ms: u32) !Reply {
        c.lock.lockUncancelable(c.io);
        defer c.lock.unlock(c.io);
        const id = c.next_id;
        c.next_id += 1;
        const msg = try std.fmt.allocPrint(c.a, "{{\"jsonrpc\":\"2.0\",\"id\":{d},\"method\":\"{s}\",\"params\":{s}}}", .{ id, method, params });
        defer c.a.free(msg);
        const deadline = jr.now(c.io) + timeout_ms;
        const raw = switch (c.t) {
            .stdio => |*s| s.request(msg, id, deadline),
            .http => |*h| h.request(msg, id, deadline),
        } catch |e| {
            if (e == error.Timeout) {
                var buf: [160]u8 = undefined;
                const n = std.fmt.bufPrint(&buf, "{{\"jsonrpc\":\"2.0\",\"method\":\"notifications/cancelled\",\"params\":{{\"requestId\":{d},\"reason\":\"timeout\"}}}}", .{id}) catch unreachable;
                c.notify(n) catch {};
            }
            return e;
        };
        defer c.a.free(raw);
        const parsed = try std.json.parseFromSlice(std.json.Value, c.a, raw, .{ .allocate = .alloc_always });
        errdefer parsed.deinit();
        const o = parsed.value.object;
        if (o.get("error")) |e| {
            const m = if (e == .object) e.object.get("message") else null;
            const s = if (m != null and m.? == .string) m.?.string else "error";
            c.err_len = @min(s.len, c.err_buf.len);
            @memcpy(c.err_buf[0..c.err_len], s[0..c.err_len]);
            return error.RpcError;
        }
        return .{ .parsed = parsed, .result = o.get("result") orelse return error.BadResponse };
    }

    /// `rpc`, re-initializing once when an HTTP session expired.
    fn call0(c: *Client, method: []const u8, params: []const u8) !Reply {
        return c.rpc(method, params, c.cfg.timeout_ms) catch |e| switch (e) {
            error.SessionExpired => {
                c.a.free(c.t.http.session.?);
                c.t.http.session = null;
                c.t.http.version = null;
                try c.initialize();
                return c.rpc(method, params, c.cfg.timeout_ms);
            },
            else => e,
        };
    }

    /// All tools, following `nextCursor`. Free with `freeTools`.
    pub fn listTools(c: *Client) ![]ToolDef {
        var out: std.ArrayList(ToolDef) = .empty;
        errdefer {
            for (out.items) |t| t.deinit(c.a);
            out.deinit(c.a);
        }
        var cursor: ?[]u8 = null;
        defer if (cursor) |s| c.a.free(s);
        for (0..1000) |_| {
            const params = if (cursor) |s| try std.fmt.allocPrint(c.a, "{{\"cursor\":{f}}}", .{std.json.fmt(s, .{})}) else try c.a.dupe(u8, "{}");
            defer c.a.free(params);
            var r = try c.call0("tools/list", params);
            defer r.parsed.deinit();
            if (r.result != .object) return error.BadResponse;
            const tools = r.result.object.get("tools") orelse return error.BadResponse;
            if (tools != .array) return error.BadResponse;
            for (tools.array.items) |t| {
                if (t != .object) continue;
                const name = t.object.get("name") orelse continue;
                if (name != .string or !validToolName(name.string)) continue;
                const d = t.object.get("description");
                const schema = t.object.get("inputSchema") orelse std.json.Value{ .object = .empty };
                const def: ToolDef = .{
                    .name = try c.a.dupe(u8, name.string),
                    .description = try c.a.dupe(u8, if (d != null and d.? == .string) d.?.string else ""),
                    .schema_json = try std.fmt.allocPrint(c.a, "{f}", .{std.json.fmt(schema, .{})}),
                };
                try out.append(c.a, def);
            }
            const next = r.result.object.get("nextCursor") orelse break;
            if (next != .string) break;
            // a cursor that does not move would page the same tools a thousand times
            if (cursor) |s| if (std.mem.eql(u8, s, next.string)) return error.BadResponse;
            const nc = try c.a.dupe(u8, next.string);
            if (cursor) |s| c.a.free(s);
            cursor = nc;
        }
        return out.toOwnedSlice(c.a);
    }

    /// Calls a tool. Tool failures and JSON-RPC errors come back as `is_error` results.
    pub fn call(c: *Client, name: []const u8, args_json: []const u8) !Result {
        const args = if (std.mem.trim(u8, args_json, " \n\r\t").len == 0) "{}" else args_json;
        if (!(std.json.validate(c.a, args) catch false)) return error.BadArguments;
        const params = try std.fmt.allocPrint(c.a, "{{\"name\":{f},\"arguments\":{s}}}", .{ std.json.fmt(name, .{}), args });
        defer c.a.free(params);
        var r = c.call0("tools/call", params) catch |e| switch (e) {
            error.RpcError => return .{ .text = try std.fmt.allocPrint(c.a, "error: {s}", .{c.lastError()}), .is_error = true },
            else => return e,
        };
        defer r.parsed.deinit();
        if (r.result != .object) return error.BadResponse;
        const is_err = r.result.object.get("isError");
        return .{ .text = try summarize(c.a, r.result.object), .is_error = is_err != null and is_err.? == .bool and is_err.?.bool };
    }
};

fn str(o: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = o.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

/// Text blocks as they are; images, audio and binary resources as one-line notes.
fn summarize(a: std.mem.Allocator, res: std.json.ObjectMap) ![]u8 {
    var w: std.Io.Writer.Allocating = .init(a);
    defer w.deinit();
    const content = res.get("content");
    if (content != null and content.? == .array) for (content.?.array.items, 0..) |b, i| {
        if (b != .object) continue;
        if (i > 0) try w.writer.writeByte('\n');
        const o = b.object;
        const ty = str(o, "type") orelse "";
        if (std.mem.eql(u8, ty, "text")) {
            try w.writer.writeAll(str(o, "text") orelse "");
        } else if (std.mem.eql(u8, ty, "image") or std.mem.eql(u8, ty, "audio")) {
            const data: []const u8 = str(o, "data") orelse "";
            const n = data.len / 4 * 3;
            try w.writer.print("[{s}: {s}, {d} bytes]", .{ ty, str(o, "mimeType") orelse "?", n });
        } else if (std.mem.eql(u8, ty, "resource")) {
            const r = o.get("resource");
            const ro = if (r != null and r.? == .object) r.?.object else std.json.ObjectMap.empty;
            if (str(ro, "text")) |t| try w.writer.writeAll(t) else try w.writer.print("[resource: {s}]", .{str(ro, "uri") orelse "?"});
        } else if (std.mem.eql(u8, ty, "resource_link")) {
            try w.writer.print("[link: {s} {s}]", .{ str(o, "name") orelse "", str(o, "uri") orelse "?" });
        } else try w.writer.print("[{s} content]", .{ty});
    };
    if (w.written().len == 0) if (res.get("structuredContent")) |sc| try w.writer.print("{f}", .{std.json.fmt(sc, .{})});
    return w.toOwnedSlice();
}

test {
    _ = jr;
    _ = config;
    _ = @import("mcp_test.zig");
}
