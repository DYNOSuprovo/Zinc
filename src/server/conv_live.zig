//! Turns in progress, one per conversation: the stop flag and everything streamed so far,
//! which GET /zinc/conversations/:id/stream replays and then follows (a reload reattaches).
const std = @import("std");
const libc = @import("../sys/pc.zig").c;

pub const Live = struct {
    used: bool = false, // the slot is taken (a turn, or readers still on it)
    running: bool = false,
    id: [64]u8 = undefined,
    len: usize = 0,
    stop: std.atomic.Value(bool) = .init(false),
    answer_now: std.atomic.Value(bool) = .init(false),
    buf: std.ArrayList(u8) = .empty,
    readers: usize = 0,

    fn is(l: *const Live, id: []const u8) bool {
        return l.used and std.mem.eql(u8, l.id[0..l.len], id);
    }
};

const gpa = std.heap.c_allocator;
var lives: [32]Live = @splat(.{});
var lock_flag: std.atomic.Value(bool) = .init(false);

fn lock() void {
    while (lock_flag.cmpxchgWeak(false, true, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
}
fn unlock() void {
    lock_flag.store(false, .release);
}

/// A turn starts in `id`; null when one is running there already (or all slots are busy).
pub fn claim(id: []const u8) ?*Live {
    if (id.len > 64) return null;
    lock();
    defer unlock();
    for (&lives) |*l| if (l.is(id) and l.running) return null;
    for (&lives) |*l| if (!l.used) {
        l.used = true;
        l.running = true;
        l.len = id.len;
        @memcpy(l.id[0..id.len], id);
        l.stop.store(false, .release);
        l.answer_now.store(false, .release);
        l.buf.clearRetainingCapacity();
        return l;
    };
    return null;
}

/// Streamed bytes, kept for readers that come later.
pub fn append(l: *Live, data: []const u8) void {
    lock();
    defer unlock();
    l.buf.appendSlice(gpa, data) catch {};
}

fn freeIfDone(l: *Live) void {
    if (l.running or l.readers > 0) return;
    l.buf.clearAndFree(gpa);
    l.used = false;
}

/// The turn is over (readers finish what is buffered).
pub fn finish(l: *Live) void {
    lock();
    defer unlock();
    l.running = false;
    freeIfDone(l);
}

/// POST /zinc/conversations/:id/stop: true when a turn was running.
pub fn stop(id: []const u8) bool {
    lock();
    defer unlock();
    for (&lives) |*l| if (l.is(id) and l.running) {
        l.stop.store(true, .release);
        return true;
    };
    return false;
}

/// POST /zinc/conversations/:id/answer-now: the turn stops thinking/tool use at the next
/// safe point and answers with what it has; true when a turn was running.
pub fn answerNow(id: []const u8) bool {
    lock();
    defer unlock();
    for (&lives) |*l| if (l.is(id) and l.running) {
        l.answer_now.store(true, .release);
        return true;
    };
    return false;
}

pub fn running(id: []const u8) bool {
    lock();
    defer unlock();
    for (&lives) |*l| if (l.is(id) and l.running) return true;
    return false;
}

/// Send `write` everything `id`'s turn streamed and follow it to its end; false when no
/// turn is running there.
pub fn follow(id: []const u8, ctx: anytype, comptime write: fn (@TypeOf(ctx), []const u8) bool) bool {
    var l: *Live = undefined;
    {
        lock();
        defer unlock();
        l = for (&lives) |*x| (if (x.is(id) and x.running) break x) else return false;
        l.readers += 1;
    }
    defer {
        lock();
        l.readers -= 1;
        freeIfDone(l);
        unlock();
    }
    var sent: usize = 0;
    var chunk: [16 << 10]u8 = undefined;
    while (true) {
        var n: usize = 0;
        var over = false;
        {
            lock();
            defer unlock();
            n = @min(chunk.len, l.buf.items.len - sent);
            @memcpy(chunk[0..n], l.buf.items[sent..][0..n]);
            over = !l.running and sent + n == l.buf.items.len;
        }
        if (n > 0) {
            if (!write(ctx, chunk[0..n])) return true;
            sent += n;
        }
        if (over or @import("../sys/shutdown.zig").requested()) return true;
        if (n == 0) {
            var ts: libc.timespec = .{ .sec = 0, .nsec = 20 * std.time.ns_per_ms };
            _ = libc.nanosleep(&ts, null);
        }
    }
}

test "live turns: one per conversation, replayed to a late reader" {
    const a = claim("c1").?;
    try std.testing.expect(claim("c1") == null);
    try std.testing.expect(running("c1") and !running("c2"));
    append(a, "data: one\n\n");
    const R = struct {
        fn w(out: *std.ArrayList(u8), d: []const u8) bool {
            out.appendSlice(std.testing.allocator, d) catch return false;
            return true;
        }
        fn late(l: *Live) void {
            var ts: libc.timespec = .{ .sec = 0, .nsec = 50 * std.time.ns_per_ms };
            _ = libc.nanosleep(&ts, null);
            append(l, "data: two\n\n");
            finish(l);
        }
    };
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(std.testing.allocator);
    const t = try std.Thread.spawn(.{}, R.late, .{a});
    try std.testing.expect(follow("c1", &out, R.w));
    t.join();
    try std.testing.expectEqualStrings("data: one\n\ndata: two\n\n", out.items);
    try std.testing.expect(stop("c1") == false);
    try std.testing.expect(!follow("c1", &out, R.w));
    const b = claim("c1").?; // free again
    try std.testing.expect(stop("c1"));
    try std.testing.expect(b.stop.load(.acquire));
    finish(b);
    const c = claim("c1").?;
    try std.testing.expect(answerNow("c1") and c.answer_now.load(.acquire));
    try std.testing.expect(!c.stop.load(.acquire));
    finish(c);
}
