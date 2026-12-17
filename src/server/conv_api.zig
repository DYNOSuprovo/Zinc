//! /zinc/conversations routes that do not generate: list/search, create, get, rename,
//! delete, export, import. (messages, regenerate and stop: conv_turn.zig.)
const std = @import("std");
const cs = @import("conv_store.zig");
const cio = @import("conv_io.zig");

pub const Reply = struct { status: []const u8, content_type: []const u8 = "application/json", body: []u8 };

const prefix = "/zinc/conversations";

/// The id and the rest of `/zinc/conversations/<id>[/rest]`; null for other paths.
pub fn split(path: []const u8) ?struct { id: []const u8, rest: []const u8 } {
    if (!std.mem.startsWith(u8, path, prefix ++ "/")) return null;
    const tail = path[prefix.len + 1 ..];
    const slash = std.mem.indexOfScalar(u8, tail, '/') orelse tail.len;
    return .{ .id = tail[0..slash], .rest = tail[slash..] };
}

fn json(a: std.mem.Allocator, status: []const u8, v: anytype) !Reply {
    return .{ .status = status, .body = try std.json.Stringify.valueAlloc(a, v, .{}) };
}

pub fn fail(a: std.mem.Allocator, status: []const u8, msg: []const u8) !Reply {
    return json(a, status, .{ .@"error" = .{ .message = msg } });
}

/// Null when the route is not one of these. `a` is an arena.
pub fn handle(a: std.mem.Allocator, store: *cs.Store, method: []const u8, target: []const u8, body: []const u8) !?Reply {
    const path = std.mem.sliceTo(target, '?');
    const query = if (std.mem.indexOfScalar(u8, target, '?')) |q| target[q + 1 ..] else "";
    const eq = std.mem.eql;
    if (eq(u8, path, prefix)) {
        if (eq(u8, method, "GET")) {
            const items = try store.list(a, try param(a, query, "q"));
            const Item = struct { id: []const u8, title: []const u8, updated: i64, messages: usize, preview: []const u8 };
            const out = try a.alloc(Item, items.len);
            for (items, out) |e, *o| o.* = .{ .id = e.id, .title = e.title, .updated = e.updated, .messages = e.messages, .preview = e.preview };
            return try json(a, "200 OK", out);
        }
        if (eq(u8, method, "POST")) {
            const v = std.json.parseFromSliceLeaky(std.json.Value, a, if (body.len == 0) "{}" else body, .{}) catch return try fail(a, "400 Bad Request", "body must be JSON");
            const title = if (v == .object) cs.str(v.object, "title") orelse "" else "";
            return try json(a, "200 OK", .{ .id = try store.create(a, title) });
        }
        return null;
    }
    if (eq(u8, path, prefix ++ "/import") and eq(u8, method, "POST")) {
        const ids = cio.import(a, store, body) catch |e| return try switch (e) {
            error.InvalidImport => fail(a, "400 Bad Request", "not a conversation export (ours or the llama.cpp UI's)"),
            error.TooManyConversations => fail(a, "400 Bad Request", "too many conversations in one import (the most is 1000)"),
            else => blk: {
                std.debug.print("zn serve: import: {s}\n", .{@errorName(e)});
                break :blk fail(a, "500 Internal Server Error", "the import failed (see the server log); nothing was kept");
            },
        };
        return try json(a, "200 OK", .{ .id = ids[0], .ids = ids });
    }
    const s = split(path) orelse return null;
    if (!cs.validId(s.id)) return try fail(a, "404 Not Found", "no such conversation");
    if (s.rest.len == 0) {
        if (eq(u8, method, "GET")) {
            const c = store.load(a, s.id) catch |e| return try notFound(a, e);
            // a reply left `streaming` by a server that stopped is not streaming any more
            if (!@import("conv_live.zig").running(s.id)) for (c.msgs.items) |*m| if (m.object.getPtr("streaming")) |v| {
                v.* = .{ .bool = false };
            };
            return try json(a, "200 OK", .{ .id = c.id, .title = c.title, .created = c.created, .updated = c.updated, .messages = c.msgs.items, .compactions = try compactionInfo(a, c.compactions.items) });
        }
        if (eq(u8, method, "PATCH")) {
            const v = std.json.parseFromSliceLeaky(std.json.Value, a, body, .{}) catch return try fail(a, "400 Bad Request", "body must be JSON");
            const title = (if (v == .object) cs.str(v.object, "title") else null) orelse return try fail(a, "400 Bad Request", "{\"title\": \"...\"}");
            store.rename(a, s.id, title) catch |e| return try notFound(a, e);
            return try json(a, "200 OK", .{ .id = s.id, .title = title });
        }
        if (eq(u8, method, "DELETE")) {
            store.delete(a, s.id) catch |e| return try notFound(a, e);
            return try json(a, "200 OK", .{ .deleted = s.id });
        }
        return null;
    }
    if (eq(u8, s.rest, "/rewind") and eq(u8, method, "POST")) {
        // claims the conversation like /compact (409 while a reply is written);
        // takes the newest compaction back; all: true takes every one
        const lv = @import("conv_live.zig");
        if (lv.running(s.id)) return try fail(a, "409 Conflict", "a reply is being written in this conversation");
        const b = lv.claim(s.id) orelse return try fail(a, "409 Conflict", "a reply is being written in this conversation");
        defer lv.finish(b);
        const v = std.json.parseFromSliceLeaky(std.json.Value, a, if (body.len == 0) "{}" else body, .{}) catch return try fail(a, "400 Bad Request", "body must be JSON");
        const all = v == .object and (if (v.object.get("all")) |x| x == .bool and x.bool else false);
        var c = store.load(a, s.id) catch |e| return try notFound(a, e);
        @import("compact_run.zig").forget(s.id);
        var n: usize = 0;
        while (try @import("compact_run.zig").rewind(a, store, &c)) |_| {
            n += 1;
            if (!all) break;
        }
        return try json(a, "200 OK", .{ .rewound = n });
    }
    if (eq(u8, s.rest, "/export") and eq(u8, method, "GET")) {
        const c = store.load(a, s.id) catch |e| return try notFound(a, e);
        if (eq(u8, try param(a, query, "format"), "md")) return .{ .status = "200 OK", .content_type = "text/markdown; charset=utf-8", .body = try cio.exportMd(a, &c) };
        return .{ .status = "200 OK", .body = try cio.exportJson(a, &c) };
    }
    return null;
}

/// Compactions as clients see them: where they cut and what they saved, summary text included.
fn compactionInfo(a: std.mem.Allocator, comps: []const std.json.Value) ![]const std.json.Value {
    var out: std.ArrayList(std.json.Value) = .empty;
    for (comps) |r| {
        var o: std.json.ObjectMap = .empty;
        inline for (.{ "id", "through", "tokens_before", "tokens_after", "time", "dropped", "lines", "summary" }) |k| if (r.object.get(k)) |v| try o.put(a, k, v);
        try out.append(a, .{ .object = o });
    }
    return out.items;
}

fn notFound(a: std.mem.Allocator, e: anyerror) !Reply {
    if (e == error.NotFound or e == error.BadId) return fail(a, "404 Not Found", "no such conversation");
    return e;
}

/// A query parameter, percent- and plus-decoded ("" when absent).
pub fn param(a: std.mem.Allocator, query: []const u8, name: []const u8) ![]const u8 {
    var it = std.mem.splitScalar(u8, query, '&');
    while (it.next()) |kv| {
        const e = std.mem.indexOfScalar(u8, kv, '=') orelse kv.len;
        if (!std.mem.eql(u8, kv[0..e], name)) continue;
        const raw = if (e < kv.len) kv[e + 1 ..] else "";
        var out: std.ArrayList(u8) = .empty;
        var i: usize = 0;
        while (i < raw.len) : (i += 1) {
            if (raw[i] == '+') try out.append(a, ' ') else if (raw[i] == '%' and i + 2 < raw.len and std.ascii.isHex(raw[i + 1]) and std.ascii.isHex(raw[i + 2])) {
                const b = std.fmt.parseInt(u8, raw[i + 1 .. i + 3], 16) catch unreachable;
                try out.append(a, b);
                i += 2;
            } else try out.append(a, raw[i]);
        }
        return out.items;
    }
    return "";
}

test "query parameters decode" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("caf\xc3\xa9 au lait", try param(a, "x=1&q=caf%C3%A9+au%20lait", "q"));
    try std.testing.expectEqualStrings("", try param(a, "x=1", "q"));
    try std.testing.expectEqualStrings("a%", try param(a, "q=a%", "q"));
    try std.testing.expectEqualStrings("abc", split("/zinc/conversations/abc/export").?.id);
    try std.testing.expect(split("/zinc/conversation") == null);
}

test "query parameters: a sign is not a hex digit in a percent escape" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("% 4", try param(a, "q=%+4", "q"));
    try std.testing.expectEqualStrings("%-0", try param(a, "q=%-0", "q"));
    try std.testing.expectEqualStrings("aA", try param(a, "q=a%41", "q"));
    try std.testing.expectEqualStrings("+", try param(a, "q=%2B", "q"));
}
