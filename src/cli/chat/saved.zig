//! `zn chat` in the conversation store the server uses (docs/29): each conversation is saved
//! after every reply, `/history` lists them, `--resume [id]` and `/history N` continue one.
const std = @import("std");
const cs = @import("../../server/conv_store.zig");
const convo_zig = @import("convo.zig");
const Chat = @import("repl.zig").Chat;
const Value = std.json.Value;
const tl = @import("../../tok/think_level.zig");

/// A stored message: its id and a hash of what it says.
pub const Saved = struct { id: []u8, hash: u64 };

/// The level in the server's settings words (off, low, high, xhigh); "high" reads back as auto.
fn storedLevel(l: tl.Level) []const u8 {
    return switch (l) {
        .off => "off",
        .auto => "high",
        .tokens => |n| if (n >= tl.xhigh) "xhigh" else if (n <= tl.low) "low" else "high",
    };
}

fn hashOf(role: []const u8, content: []const u8, reasoning: []const u8) u64 {
    var h = std.hash.Wyhash.init(0);
    for ([_][]const u8{ role, content, reasoning }) |p| {
        h.update(p);
        h.update("\x00");
    }
    return h.final();
}

/// The user's own part of a system text: what comes before a project-instructions block
/// ("[Instructions from ..." at the start or after a blank line), as 1.1.1 stored them joined.
pub fn userPart(s: []const u8) []const u8 {
    const marker = "[Instructions from ";
    var from: usize = 0;
    while (std.mem.indexOfPos(u8, s, from, marker)) |at| {
        if (at == 0 or std.mem.endsWith(u8, s[0..at], "\n\n")) return std.mem.trim(u8, s[0..at], " \t\r\n");
        from = at + marker.len;
    }
    return std.mem.trim(u8, s, " \t\r\n");
}

/// Bring the store up to the conversation by appending: new messages, changed ones (a
/// retry) under their ids, dropped ones (/undo). What else the server stored on a message
/// (tools, stats, attachments) stays.
pub fn persist(c: *Chat) !void {
    const store = c.store orelse return;
    if (c.convo.msgs.items.len == 0 and c.conv_id == null) return; // an undo to nothing still drops the stored messages
    var arena = std.heap.ArenaAllocator.init(c.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    if (c.conv_id == null) c.conv_id = try store.create(c.gpa, firstWords(c.convo));
    const id = c.conv_id.?;
    // the store keeps the user's own system text, never the project-instructions block
    // (it is re-read from the files on every start, so an edit or another directory counts)
    const sys = userPart(if (c.system_user.len > 0) c.system_user else c.convo.system);
    if (sys.len > 0 or c.saved_system != null) {
        const h = hashOf("system", sys, "");
        if (c.saved_system == null or c.saved_system.?.hash != h) {
            const sid = if (c.saved_system) |x| x.id else try cs.newId(c.gpa, c.io, 'm');
            try store.putMsg(a, id, try cs.message(a, sid, "system", sys));
            c.saved_system = .{ .id = sid, .hash = h };
        }
    }
    while (c.saved.items.len > c.convo.msgs.items.len) {
        const x = c.saved.items[c.saved.items.len - 1];
        try store.dropMsg(a, id, x.id); // forget it only once the store has
        _ = c.saved.pop();
        c.gpa.free(x.id);
    }
    for (c.convo.msgs.items, 0..) |m, i| {
        const h = hashOf(@tagName(m.role), m.content, m.reasoning);
        if (i < c.saved.items.len and c.saved.items[i].hash == h) continue;
        const is_new = i >= c.saved.items.len;
        const mid = if (!is_new) c.saved.items[i].id else try cs.newId(c.gpa, c.io, 'm');
        // a new id is kept before the write: a failed write retries under it, not under a second one
        if (is_new) c.saved.append(c.gpa, .{ .id = mid, .hash = ~h }) catch |e| {
            c.gpa.free(mid);
            return e;
        };
        var v = try cs.message(a, mid, @tagName(m.role), m.content);
        if (m.reasoning.len > 0) try v.object.put(a, "reasoning", .{ .string = m.reasoning });
        if (m.role == .user) { // the effort, as the server's turns record it
            var st: std.json.ObjectMap = .empty;
            try st.put(a, "thinking", .{ .string = storedLevel(c.convo.think) });
            try v.object.put(a, "settings", .{ .object = st });
        }
        if (m.image) |img| {
            var att: std.json.ObjectMap = .empty;
            try att.put(a, "kind", .{ .string = "image" });
            try att.put(a, "mime", .{ .string = m.mime });
            try att.put(a, "data", .{ .string = img });
            var list: std.json.Array = .init(a);
            try list.append(.{ .object = att });
            try v.object.put(a, "attachments", .{ .array = list });
        }
        try store.putMsg(a, id, v);
        c.saved.items[i].hash = h;
    }
}

fn firstWords(cv: convo_zig.Convo) []const u8 {
    for (cv.msgs.items) |m| if (m.role == .user) {
        var end: usize = 0;
        var n: usize = 0;
        var it = std.mem.tokenizeAny(u8, m.content, " \t\r\n");
        while (it.next()) |w| : (n += 1) {
            if (n == 6) break;
            end = @intFromPtr(w.ptr) - @intFromPtr(m.content.ptr) + w.len;
        }
        return m.content[0..cs.utf8Cut(m.content[0..end], 80)];
    };
    return "";
}

/// The message, then the error a --resume turns into a usage exit (never a fresh chat).
fn notFound(c: *Chat, comptime fmt: []const u8, args: anytype) !void {
    try c.fail(fmt, args);
    return error.NoConversation;
}

/// Continue a stored conversation: `id`, or the latest when empty.
pub fn resumeFrom(c: *Chat, id: []const u8) !void {
    const store = c.store orelse return notFound(c, "no conversation store", .{});
    var arena = std.heap.ArenaAllocator.init(c.gpa);
    defer arena.deinit();
    const want = if (id.len > 0) id else blk: {
        const all = try store.list(arena.allocator(), "");
        if (all.len == 0) return notFound(c, "no saved conversations yet", .{});
        break :blk all[0].id;
    };
    var conv = store.load(c.gpa, want) catch return notFound(c, "no conversation {s}", .{want});
    defer conv.deinit();
    try c.convo.clear();
    try c.convo.setSystem("");
    c.newConversation();
    for (conv.msgs.items) |m| {
        const o = m.object;
        const role = cs.str(o, "role") orelse continue;
        const content = cs.str(o, "content") orelse "";
        const mid = cs.str(o, "id") orelse "";
        if (std.mem.eql(u8, role, "system")) {
            // no --system: the stored prompt's user part (a 1.1.1 save also holds the old
            // instructions block: dropped) is the session's own; the instructions loaded now
            // join it, and the store keeps only the user part
            if (c.system_user.len == 0) try c.setSystemText(userPart(content)) else try c.convo.setSystem(content);
            const sid = try c.gpa.dupe(u8, mid);
            if (c.saved_system) |x| c.gpa.free(x.id);
            c.saved_system = .{ .id = sid, .hash = hashOf("system", content, "") };
            continue;
        }
        if (o.get("settings")) |st| if (st == .object) if (cs.str(st.object, "thinking")) |t| {
            if (std.mem.eql(u8, t, "high")) c.convo.think = .auto else if (tl.parse(t)) |l| {
                c.convo.think = l;
            }
        };
        var msg: convo_zig.Msg = .{ .role = std.meta.stringToEnum(convo_zig.Role, role) orelse continue, .content = content, .reasoning = cs.str(o, "reasoning") orelse "" };
        if (o.get("attachments")) |atts| if (atts == .array) for (atts.array.items) |at| if (at == .object) {
            if (cs.str(at.object, "data")) |d| {
                msg.image = d;
                msg.mime = cs.str(at.object, "mime") orelse "image/png";
            }
        };
        try c.convo.add(msg);
        const mid_own = try c.gpa.dupe(u8, mid);
        errdefer c.gpa.free(mid_own);
        try c.saved.append(c.gpa, .{ .id = mid_own, .hash = hashOf(role, msg.content, msg.reasoning) });
    }
    c.conv_id = try c.gpa.dupe(u8, conv.id);
    c.conv_title = try c.gpa.dupe(u8, conv.title);
    try c.note("resumed \"{s}\": {d} messages", .{ if (conv.title.len > 0) conv.title else conv.id, c.convo.msgs.items.len });
}

/// /history in a running chat: a missing conversation was already said; the chat goes on.
fn inSession(r: anytype) !void {
    r catch |e| if (e != error.NoConversation) return e;
}

/// `/history`: the latest 20; `/history N` or `/history <id>` resumes one.
pub fn history(c: *Chat, arg: []const u8) !void {
    const store = c.store orelse return c.fail("no conversation store", .{});
    var arena = std.heap.ArenaAllocator.init(c.gpa);
    defer arena.deinit();
    const all = try store.list(arena.allocator(), "");
    if (arg.len > 0) {
        const n = std.fmt.parseInt(usize, arg, 10) catch return inSession(resumeFrom(c, arg));
        if (n == 0 or n > all.len) return c.fail("pick 1 to {d}", .{all.len});
        return inSession(resumeFrom(c, all[n - 1].id));
    }
    if (all.len == 0) return c.note("no saved conversations yet", .{});
    const now = cs.nowMs();
    for (all[0..@min(all.len, 20)], 1..) |e, i| {
        const mins: u64 = @intCast(@divTrunc(@max(0, now - e.updated), 60_000));
        var ab: [16]u8 = undefined;
        const age = if (mins < 60) std.fmt.bufPrint(&ab, "{d}m", .{mins}) catch "" else if (mins < 48 * 60) std.fmt.bufPrint(&ab, "{d}h", .{mins / 60}) catch "" else std.fmt.bufPrint(&ab, "{d}d", .{mins / 1440}) catch "";
        try c.note("{d:>2}. {s} · {d} messages · {s} ago · {s}", .{ i, if (e.title.len > 0) e.title else "(untitled)", e.messages, age, e.id });
    }
    try c.note("/history N continues one", .{});
}
