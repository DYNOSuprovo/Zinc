//! What the chat shows about the server it talks to: the banner line, /stats, /model.
const std = @import("std");
const Remote = @import("remote.zig").Remote;
const Chat = @import("repl.zig").Chat;
const running = @import("../running.zig");

pub fn banner(r: *Remote, c: *Chat) !void {
    try c.note("via the server at http://127.0.0.1:{d} · context {d} · images {s} · {d} conversations at once", .{ r.port, r.n_ctx, if (r.vision) "on" else "off", r.slots });
}

fn int(o: std.json.ObjectMap, k: []const u8) i64 {
    const v = o.get(k) orelse return 0;
    return if (v == .integer) v.integer else 0;
}

/// The server's counters from /health.
pub fn stats(r: *Remote, c: *Chat) !void {
    var arena = std.heap.ArenaAllocator.init(r.gpa);
    defer arena.deinit();
    const h = running.probe(arena.allocator(), r.port) orelse return c.fail("the server at port {d} does not answer", .{r.port});
    var live: usize = 0;
    if (h.get("sessions")) |s| if (s == .array) for (s.array.items) |x| {
        if (x != .object) continue;
        if (int(x.object, "tokens") > 0) live += 1;
    };
    try c.note("conversation: {d} messages · server: {d} conversations held, {d} tokens generated, {d} prefix reuses, {d:.1} tok/s last", .{
        c.convo.msgs.items.len, live, int(h, "tokens_generated"), int(h, "prefix_reuses"), rate(h),
    });
    if (h.get("prefix_cache")) |p| if (p == .object) {
        try c.note("prefix cache: {d} entries, {d} hits; batch: {d} steps, up to {d} streams", .{
            int(p.object, "entries"), int(p.object, "hits"), if (h.get("batch")) |b| (if (b == .object) int(b.object, "steps") else 0) else 0, if (h.get("batch")) |b| (if (b == .object) int(b.object, "max_streams") else 0) else 0,
        });
    };
}

pub fn rate(h: std.json.ObjectMap) f64 {
    const v = h.get("last_tok_s") orelse return 0;
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => 0,
    };
}

pub fn model(r: *Remote, c: *Chat) !void {
    try c.note("model {s} (on the server at http://127.0.0.1:{d})", .{ r.model_path, r.port });
    try c.note("context {d} · images {s} · {d} conversations at once", .{ r.n_ctx, if (r.vision) "on" else "off", r.slots });
}
