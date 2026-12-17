//! POST /zinc/conversations/:id/draft (docs/29, read-ahead): the web UI sends what the user
//! has typed or pasted; the server prefills the conversation plus that text as the next turn
//! will render it, in the scheduler's free time (a lowest-priority ticket, scheduler.zig), so
//! the send only has the tail left. Only the latest draft of a conversation lives; a real
//! request, a newer draft or a leaving client ends it. Nothing is ever refused with an
//! error: a draft that does not fit answers {"status":"skipped","reason":...}.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const http = @import("http.zig");
const cs = @import("conv_store.zig");
const ct = @import("conv_turn.zig");
const live = @import("conv_live.zig");
const lane = @import("lane.zig");
const prompt_srv = @import("prompt_srv.zig");
const shutdown = @import("../sys/shutdown.zig");
const files_mod = @import("../tools/files.zig");

/// `POST /zinc/conversations/<id>/draft`: the id.
pub fn route(req: []const u8) ?[]const u8 {
    if (!std.mem.startsWith(u8, req, "POST ")) return null;
    const s = @import("conv_api.zig").split(std.mem.sliceTo(std.mem.sliceTo(req[5..], ' '), '?')) orelse return null;
    return if (std.mem.eql(u8, s.rest, "/draft")) s.id else null;
}

// One entry per conversation with a draft: the running ticket, and the time its first
// message will carry (the runtime block names the start, to the minute: a draft and the
// send must agree or the whole prompt differs).
const Entry = struct { used: bool = false, id: [64]u8 = undefined, len: usize = 0, t: ?*lane.Ticket = null, start_ms: i64 = 0, stamp: i64 = 0 };
var entries: [16]Entry = @splat(.{});
var flag: std.atomic.Value(bool) = .init(false);
/// The id a chat without a conversation drafts under.
pub const new_key = "new";
const start_ttl_ms: i64 = 30 * 60 * 1000;

fn lock() void {
    while (flag.cmpxchgWeak(false, true, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
}
fn unlock() void {
    flag.store(false, .release);
}

fn find(id: []const u8) ?*Entry {
    for (&entries) |*e| if (e.used and std.mem.eql(u8, e.id[0..e.len], id)) return e;
    return null;
}

fn entry(id: []const u8, now: i64) ?*Entry {
    if (find(id)) |e| return e;
    var old: ?*Entry = null;
    for (&entries) |*e| {
        if (!e.used or (e.t == null and now - e.stamp > start_ttl_ms)) {
            old = e;
            break;
        }
        if (e.t == null and (old == null or e.stamp < old.?.stamp)) old = e;
    }
    const e = old orelse return null;
    e.* = .{ .used = true, .len = id.len, .start_ms = 0, .stamp = now };
    @memcpy(e.id[0..id.len], id);
    return e;
}

/// End the conversation's draft (a newer one, or a cleared box).
fn cancel(id: []const u8) void {
    lock();
    defer unlock();
    if (find(id)) |e| if (e.t) |t| t.cancel.store(true, .release);
}

/// A draft of `id` is queued or running (its entry holds a ticket): compaction must
/// give way — a swap under its tokens strands its cache entry (compact_run.draftRace).
pub fn running(id: []const u8) bool {
    lock();
    defer unlock();
    const e = find(id) orelse return false;
    return e.t != null;
}

/// The time a first message of `id` should carry: its draft's (null: none, or too old).
pub fn takeStart(id: []const u8, now: i64) ?i64 {
    lock();
    defer unlock();
    const e = find(id) orelse find(new_key) orelse return null;
    defer if (e.t == null) {
        e.used = false;
    };
    return if (e.start_ms != 0 and now - e.stamp <= start_ttl_ms) e.start_ms else null;
}

fn reply(fd: libc.fd_t, status: []const u8, comptime fmt: []const u8, args: anytype) void {
    var buf: [512]u8 = undefined;
    const body = std.fmt.bufPrint(&buf, fmt, args) catch return;
    var head: [256]u8 = undefined;
    const h = std.fmt.bufPrint(&head, "HTTP/1.1 {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{ status, body.len }) catch return;
    http.writeAll(fd, h) catch return;
    http.writeAll(fd, body) catch {};
}

fn skipped(fd: libc.fd_t, why: []const u8) void {
    reply(fd, "200 OK", "{{\"status\":\"skipped\",\"reason\":\"{s}\"}}", .{why});
}

/// A draft's attachments [{id, kind?, name?}] from the body (validated ids only).
fn draftAttachments(a: std.mem.Allocator, cfg: http.ServerConfig, v: ?std.json.Value) ![]std.json.Value {
    const store = ct.fileStore(cfg) orelse return &.{};
    const arr = (v orelse return &.{});
    if (arr != .array) return &.{};
    var out: std.ArrayList(std.json.Value) = .empty;
    for (arr.array.items) |x| {
        const id = if (x == .string) x.string else if (x == .object) (cs.str(x.object, "id") orelse continue) else continue;
        const info = store.info(a, id) catch continue;
        var o: std.json.ObjectMap = .empty;
        try o.put(a, "id", .{ .string = id });
        try o.put(a, "kind", .{ .string = @tagName(info.kind) });
        try o.put(a, "name", .{ .string = info.name });
        try out.append(a, .{ .object = o });
    }
    return out.items;
}

fn attachmentsValue(a: std.mem.Allocator, atts: []std.json.Value) !std.json.Value {
    return .{ .array = std.json.Array.fromOwnedSlice(a, atts) };
}

/// The text up to its last whitespace (the word still being typed is left out: its tokens
/// change with the next key), null when there is none.
pub fn cutAtWhitespace(text: []const u8) ?[]const u8 {
    var i = text.len;
    while (i > 0) : (i -= 1) {
        if (std.ascii.isWhitespace(text[i - 1])) break;
    }
    while (i > 0 and std.ascii.isWhitespace(text[i - 1])) i -= 1;
    return if (i == 0) null else text[0..i];
}

pub fn serve(gpa: std.mem.Allocator, cfg: http.ServerConfig, req: []const u8, fd: libc.fd_t, id: []const u8) void {
    serveOr(gpa, cfg, req, fd, id) catch |e| skipped(fd, @errorName(e));
}

fn serveOr(gpa: std.mem.Allocator, cfg: http.ServerConfig, req: []const u8, fd: libc.fd_t, id: []const u8) !void {
    const sched = cfg.scheduler orelse return skipped(fd, "serial");
    const store = cfg.conv_store orelse return skipped(fd, "no conversation store");
    const tok = cfg.tokenizer orelse return skipped(fd, "no tokenizer");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    cancel(id); // a newer draft, or none: the old one ends either way
    const body_text = if (std.mem.indexOf(u8, req, "\r\n\r\n")) |o| req[o + 4 ..] else "";
    const body = std.json.parseFromSliceLeaky(std.json.Value, a, if (body_text.len == 0) "{}" else body_text, .{}) catch return skipped(fd, "body must be JSON");
    if (body != .object) return skipped(fd, "body must be an object");
    const content = cs.str(body.object, "content") orelse "";
    const text = cutAtWhitespace(content) orelse return skipped(fd, "short");
    const atts = try draftAttachments(a, cfg, body.object.get("attachments"));
    if (live.running(id)) return skipped(fd, "a reply is running");
    // "new": the chat the user has not sent a first message in (the conversation does not
    // exist yet; its draft's tokens are the same, and its start time is taken by the send)
    var conv: cs.Conv = if (std.mem.eql(u8, id, new_key)) .{ .arena = undefined, .id = id, .created = cs.nowMs() } else store.load(a, id) catch return reply(fd, "404 Not Found", "{{\"error\":{{\"message\":\"no such conversation\"}}}}", .{});

    var s = ct.settingsFor(a, cfg, body.object.get("settings"));
    var m = try cs.message(a, "draft", "user", text);
    if (atts.len > 0) try m.object.put(a, "attachments", try attachmentsValue(a, atts));
    var first = true;
    for (conv.msgs.items) |x| first = first and !std.mem.eql(u8, cs.str(x.object, "role") orelse "", "user");
    const now = cs.nowMs();
    if (first) { // the send takes this time (takeStart), so both render the same start
        var start: i64 = 0;
        lock();
        if (entry(id, now)) |x| {
            if (x.start_ms == 0 or now - x.stamp > start_ttl_ms) x.start_ms = now;
            x.stamp = now;
            start = x.start_ms;
        }
        unlock();
        // (outside the spinlock: an allocation failure there would leave it held)
        if (start != 0) try m.object.put(a, "time", .{ .integer = start });
    }
    try conv.msgs.append(a, m);
    const tools_on = s.tools and cfg.tools != null and @import("../tools/tools.zig").settings.get().enabled;
    const parts = try prompt_srv.forChat(a, cfg, s.prompt, tools_on, prompt_srv.startedMs(conv.msgs.items, conv.created));
    s.system = parts.system;
    s.runtime = parts.runtime;
    const rendered0 = try ct.requestBodyFiles(a, conv.msgs.items, s, null, ct.fileStore(cfg), id);
    const rendered = if (tools_on) try @import("agent.zig").toolBody(a, cfg, rendered0) else rendered0;
    var hp = try http.promptIds(a, tok, .openai, rendered, cfg.chat);
    hp.ids = @constCast(try ct.spliceFor(a, tok, hp.ids, conv.msgs.items));
    defer hp.deinit(a);
    var vis = try http.withImagesHook(a, cfg, tok, &hp, &sched.preempt);
    defer if (vis) |*v| v.deinit(a);

    // the message's end (<|im_end|>) is not there yet, and the last token may still merge
    // with the next key: leave the user turn's close and one token out
    const end_id = tok.special_to_id.get("<|im_end|>") orelse return skipped(fd, "no im_end");
    var n = hp.ids.len;
    while (n > 0 and hp.ids[n - 1] != end_id) n -= 1;
    if (n == 0) return skipped(fd, "no user turn");
    n -= 1; // the <|im_end|>
    n -|= 1; // the last token
    if (n == 0 or n >= sched.slots.settings.max_context) return skipped(fd, "short");
    const ids = hp.ids[0..n];

    var t: lane.Ticket = .{ .prompt = ids, .images = if (vis) |v| v.images else &.{}, .max_tokens = 0, .stop_id = null, .params = .{}, .prng = .init(0), .spec = true };
    defer t.out.deinit(sched.gpa);
    lock();
    if (entry(id, now)) |e| e.t = &t;
    unlock();
    defer {
        lock();
        if (find(id)) |e| if (e.t == &t) { // a newer draft's registration stays
            e.t = null;
            e.stamp = cs.nowMs();
        };
        unlock();
    }
    sched.queue.submit(sched.queue.ctx, &t);
    var gone = false;
    while (true) {
        t.take();
        const d = t.done;
        t.lock.unlock();
        if (d) break;
        if (!gone and (shutdown.requested() or std.meta.isError(http.checkConnection(fd)))) {
            gone = true;
            t.cancel.store(true, .release);
        }
        std.Io.sleep(sched.queue.io, .fromMilliseconds(1), .awake) catch {};
    }
    if (gone) return;
    if (t.err) |e| return skipped(fd, switch (e) {
        error.Busy => "busy",
        error.NoRoom => "no room",
        else => @errorName(e),
    });
    reply(fd, "200 OK", "{{\"status\":\"{s}\",\"tokens\":{d},\"reused\":{d},\"read\":{d}}}", .{ if (t.ended) "done" else "cut", ids.len, t.reused, t.fed - t.start });
}

test "the draft's text stops at its last whitespace" {
    try std.testing.expectEqualStrings("hello big", cutAtWhitespace("hello big wor").?);
    try std.testing.expectEqualStrings("a b", cutAtWhitespace("a b \n").?);
    try std.testing.expect(cutAtWhitespace("word") == null);
    try std.testing.expect(cutAtWhitespace("") == null);
}
