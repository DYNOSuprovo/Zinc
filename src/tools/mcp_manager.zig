//! The configured MCP servers: `init` starts none; the first catalog scan
//! (`catalogAll`, via `listTools`/`addMcp` at serve boot) starts every enabled
//! server, and dead ones restart on the next call/search. Tools are named
//! `mcp__<server>__<tool>`. Calls to one server are serialized; servers run
//! in parallel. Unique to the manager: the catalog (resolved once) and the
//! append-only list of tools the model has loaded (searched or called).
const std = @import("std");
const mcp = @import("mcp.zig");
const rpc = @import("mcp_rpc.zig");
const bm25 = @import("bm25.zig");

const retry_ms = 1_000;

pub const prefix = "mcp__";
pub const search_tool = "tool_search";
pub const search_description = "Find MCP tools by what they do: searches the names and descriptions of tools that are not loaded yet and returns the matching tools' full definitions, which you may then call. Call this before using an unloaded MCP tool.";
pub const search_schema =
    \\{"type":"object","properties":{"query":{"type":"string"},"limit":{"type":"integer","minimum":1,"maximum":8}},"required":["query"]}
;

/// Defer when there are more than this many MCP tools in total, or their
/// schemas exceed about this many bytes (roughly 2,000 tokens).
pub const defer_count: usize = 8;
pub const defer_bytes: usize = 8 * 1024;

const Entry = struct {
    cfg: mcp.Config,
    client: ?*mcp.Client = null,
    err: ?anyerror = null,
    failed_at: i64 = 0,
    lock: std.Io.Mutex = .init,
};

/// [A-Za-z0-9_-]+ without "__" (that separates server and tool).
pub fn validName(s: []const u8) bool {
    if (s.len == 0 or s.len > 64 or std.mem.indexOf(u8, s, "__") != null) return false;
    for (s) |c| if (!(std.ascii.isAlphanumeric(c) or c == '-' or c == '_')) return false;
    return true;
}

/// One-line stub description: the tool's first line, clipped.
pub fn oneLine(a: std.mem.Allocator, d: []const u8) ![]const u8 {
    const nl = std.mem.indexOfScalar(u8, d, '\n') orelse d.len;
    const line = std.mem.trim(u8, d[0..nl], " \t\r");
    if (line.len <= 120) return a.dupe(u8, line);
    var n: usize = 117;
    while (n > 0 and (line[n] & 0xC0) == 0x80) n -= 1;
    return std.fmt.allocPrint(a, "{s}...", .{line[0..n]});
}

/// Should this catalog register lazily (enough tools, or enough schema)?
pub fn shouldDefer(cat: []const mcp.ToolDef) bool {
    if (cat.len > defer_count) return true;
    var total: usize = 0;
    for (cat) |t| total += t.name.len + t.description.len + t.schema_json.len;
    return total > defer_bytes;
}

pub const Manager = struct {
    a: std.mem.Allocator,
    io: std.Io,
    entries: []Entry,
    catalog: ?[]mcp.ToolDef = null,
    catalog_lock: std.Io.Mutex = .init,
    loaded: std.ArrayList([]const u8) = .empty,
    loaded_seq: u64 = 0,
    lock: std.Io.Mutex = .init,

    /// Configures the servers without starting any of them.
    pub fn init(a: std.mem.Allocator, io: std.Io, cfgs: []const mcp.Config) !Manager {
        const es = try a.alloc(Entry, cfgs.len);
        for (es, cfgs, 0..) |*e, c, i| {
            const dup = for (cfgs[0..i]) |p| {
                if (std.mem.eql(u8, p.name, c.name)) break true;
            } else false; // calls route by name: a second "fs" would reach the first
            e.* = .{ .cfg = c, .err = if (!validName(c.name)) error.BadServerName else if (dup) error.DuplicateServerName else null };
        }
        return .{ .a = a, .io = io, .entries = es };
    }

    pub fn deinit(m: *Manager) void {
        if (m.catalog) |t| mcp.freeTools(m.a, t);
        for (m.loaded.items) |n| m.a.free(n);
        m.loaded.deinit(m.a);
        for (m.entries) |*e| if (e.client) |c| c.stop();
        m.a.free(m.entries);
    }

    /// Why server `name` is not running, or null when it is (or not configured).
    pub fn status(m: *Manager, name: []const u8) ?anyerror {
        for (m.entries) |*e| if (std.mem.eql(u8, e.cfg.name, name)) return e.err;
        return null;
    }

    /// The running client, (re)started if needed. Call with `e.lock` held.
    /// `fast` (a call/search that needs it): restart now, ignoring the retry
    /// floor; the prompt-head catalog scan respects it.
    fn client(m: *Manager, e: *Entry, fast: bool) !*mcp.Client {
        if (e.client) |c| {
            if (!c.dead()) return c;
            c.stop();
            e.client = null;
        }
        if (e.err) |err| if (err == error.BadServerName or err == error.DuplicateServerName or (!fast and rpc.now(m.io) - e.failed_at < retry_ms)) return err;
        const c = mcp.Client.start(m.a, m.io, e.cfg) catch |err| {
            e.err = err;
            e.failed_at = rpc.now(m.io);
            return err;
        };
        e.client = c;
        e.err = null;
        return c;
    }

    /// Every enabled server's tools, namespaced; resolved once (starting the
    /// servers lazily), then cached. Manager-owned: do not free.
    pub fn catalogAll(m: *Manager) ![]mcp.ToolDef {
        m.catalog_lock.lockUncancelable(m.io);
        defer m.catalog_lock.unlock(m.io);
        if (m.catalog) |t| return t;
        var out: std.ArrayList(mcp.ToolDef) = .empty;
        errdefer {
            for (out.items) |t| t.deinit(m.a);
            out.deinit(m.a);
        }
        for (m.entries) |*e| {
            if (!e.cfg.enabled) continue;
            e.lock.lockUncancelable(m.io);
            defer e.lock.unlock(m.io);
            const c = m.client(e, false) catch continue;
            const tools = c.listTools() catch |err| {
                e.err = err;
                continue;
            };
            defer m.a.free(tools);
            for (tools) |*t| {
                const full = try std.fmt.allocPrint(m.a, prefix ++ "{s}__{s}", .{ e.cfg.name, t.name });
                m.a.free(t.name);
                t.name = full;
            }
            try out.appendSlice(m.a, tools);
        }
        m.catalog = try out.toOwnedSlice(m.a);
        return m.catalog.?;
    }

    pub fn listTools(m: *Manager) ![]mcp.ToolDef {
        return m.catalogAll();
    }

    pub fn markLoaded(m: *Manager, full: []const u8) !void {
        m.lock.lockUncancelable(m.io);
        defer m.lock.unlock(m.io);
        for (m.loaded.items) |n| if (std.mem.eql(u8, n, full)) return;
        m.loaded_seq += 1;
        try m.loaded.append(m.a, try m.a.dupe(u8, full));
    }

    pub fn isLoaded(m: *Manager, full: []const u8) bool {
        m.lock.lockUncancelable(m.io);
        defer m.lock.unlock(m.io);
        for (m.loaded.items) |n| if (std.mem.eql(u8, n, full)) return true;
        return false;
    }

    /// Names loaded so far, in first-loaded order, copied into `a`.
    pub fn loadedNames(m: *Manager, a: std.mem.Allocator) ![][]const u8 {
        m.lock.lockUncancelable(m.io);
        defer m.lock.unlock(m.io);
        const out = try a.alloc([]const u8, m.loaded.items.len);
        for (out, m.loaded.items) |*o, n| o.* = try a.dupe(u8, n);
        return out;
    }

    /// Bump for every tool newly loaded (rendering watches it).
    pub fn loadedCount(m: *Manager) usize {
        return m.loaded_seq;
    }

    /// Search the deferred catalog (BM25 over name+description+schema); the
    /// matches are marked loaded and their full defs returned.
    pub fn search(m: *Manager, query: []const u8, limit: usize) ![]mcp.ToolDef {
        const cat = try m.catalogAll();
        var chunks: std.ArrayList(bm25.Chunk) = .empty;
        var owned: std.ArrayList([]u8) = .empty;
        defer {
            for (owned.items) |s| m.a.free(s);
            owned.deinit(m.a);
            chunks.deinit(m.a);
        }
        for (cat) |t| {
            const text = try std.fmt.allocPrint(m.a, "{s} {s} {s}", .{ t.name, t.description, t.schema_json });
            try owned.append(m.a, text);
            try chunks.append(m.a, .{ .doc = t.name, .text = text, .line = 1 });
        }
        // bm25 never frees its token lists: an arena keeps a long-running serve flat
        var arena = std.heap.ArenaAllocator.init(m.a);
        defer arena.deinit();
        const top = try bm25.search(arena.allocator(), chunks.items, query, @min(limit, 8));
        var out: std.ArrayList(mcp.ToolDef) = .empty;
        for (top) |h| for (cat) |t| if (std.mem.eql(u8, t.name, h.doc)) {
            m.markLoaded(t.name) catch {};
            try out.append(m.a, t);
        };
        return out.toOwnedSlice(m.a);
    }

    /// The full def for `full` (manager-owned), or null.
    pub fn find(m: *Manager, full: []const u8) ?mcp.ToolDef {
        const cat = m.catalog orelse return null;
        for (cat) |t| if (std.mem.eql(u8, t.name, full)) return t;
        return null;
    }

    /// The server's configured exposure for `full`, `.deferred` if unknown.
    pub fn exposureOf(m: *Manager, full: []const u8) mcp.Exposure {
        if (!std.mem.startsWith(u8, full, prefix)) return .deferred;
        const rest = full[prefix.len..];
        const sep = std.mem.indexOf(u8, rest, "__") orelse return .deferred;
        for (m.entries) |*e| if (std.mem.eql(u8, e.cfg.name, rest[0..sep])) return e.cfg.exposure;
        return .deferred;
    }

    /// Calls `mcp__<server>__<tool>`. A server that died is restarted on the
    /// next call, not this one: a tools/call it may have run is never replayed.
    /// On success the tool counts as loaded.
    pub fn call(m: *Manager, full: []const u8, args_json: []const u8) !mcp.Result {
        if (!std.mem.startsWith(u8, full, prefix)) return error.UnknownTool;
        const rest = full[prefix.len..];
        const sep = std.mem.indexOf(u8, rest, "__") orelse return error.UnknownTool;
        for (m.entries) |*e| {
            if (!e.cfg.enabled or !std.mem.eql(u8, e.cfg.name, rest[0..sep])) continue;
            e.lock.lockUncancelable(m.io);
            defer e.lock.unlock(m.io);
            const c = try m.client(e, true);
            const r = c.call(rest[sep + 2 ..], args_json) catch |err| {
                e.err = err;
                return err;
            };
            m.markLoaded(full) catch {};
            return r;
        }
        return error.UnknownTool;
    }
};

test {
    _ = @import("mcp_lazy_test.zig");
}
