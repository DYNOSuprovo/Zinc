//! Politeness toward search hosts, shared by every call in the process: two requests to a
//! host are at least its gap apart (calls running at once queue for their turn), and a host
//! that refused rests, 30 s doubling to 10 min, while the chain asks the next engine.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;

pub const Pacer = struct {
    mu: std.Io.Mutex = .init,
    hosts: [48]Host = undefined,
    n: usize = 0,
    rest_ms: i64 = 30_000, // the first rest; doubles per refusal in a row
    max_wait_ms: i64 = 10_000, // a turn further off than this: skip the host

    const Host = struct { key: [96]u8, len: usize, next_ms: i64 = 0, rest_until: i64 = 0, strikes: u6 = 0 };

    fn find(p: *Pacer, key: []const u8) *Host {
        const k = key[0..@min(key.len, 96)];
        for (p.hosts[0..p.n]) |*h| if (std.mem.eql(u8, h.key[0..h.len], k)) return h;
        const i = if (p.n < p.hosts.len) blk: {
            p.n += 1;
            break :blk p.n - 1;
        } else oldest(p);
        p.hosts[i] = .{ .key = undefined, .len = k.len };
        @memcpy(p.hosts[i].key[0..k.len], k);
        return &p.hosts[i];
    }

    fn oldest(p: *Pacer) usize {
        var best: usize = 0;
        for (p.hosts[0..p.n], 0..) |h, i| if (h.next_ms < p.hosts[best].next_ms) {
            best = i;
        };
        return best;
    }

    /// Reserve `key`'s slot without asking: true (and the slot booked) when the host could
    /// be asked now or soon (resting, or the turn beyond max_wait_ms: false, nothing booked).
    /// The caller sleeps elsewhere, so other engines can run meanwhile (chain.zig races them).
    pub fn reserve(p: *Pacer, io: std.Io, key: []const u8, gap_ms: u64) bool {
        return p.slot(io, key, gap_ms) != null;
    }

    /// Free a reservation (the loser of a race): the gap's slot is handed back when it is
    /// still the host's next one, so asking promptly after costs no wait.
    pub fn release(p: *Pacer, io: std.Io, key: []const u8, slot_ms: i64, gap_ms: u64) void {
        p.mu.lockUncancelable(io);
        defer p.mu.unlock(io);
        // find without creating: the booked slot, if the host is known
        const k = key[0..@min(key.len, 96)];
        for (p.hosts[0..p.n]) |*h| if (std.mem.eql(u8, h.key[0..h.len], k)) {
            if (h.next_ms == slot_ms + @as(i64, @intCast(gap_ms))) h.next_ms = slot_ms;
        };
    }

    pub fn slot(p: *Pacer, io: std.Io, key: []const u8, gap_ms: u64) ?i64 {
        p.mu.lockUncancelable(io);
        defer p.mu.unlock(io);
        const t = nowMs();
        const h = p.find(key);
        if (t < h.rest_until) return null;
        const s = @max(t, h.next_ms);
        if (s - t > p.max_wait_ms) return null;
        h.next_ms = s + @as(i64, @intCast(gap_ms));
        return s;
    }

    /// Wait for `key`'s turn (at least `gap_ms` after the last); false: it is resting, or its
    /// turn is too far off. Then ask.
    pub fn turn(p: *Pacer, io: std.Io, key: []const u8, gap_ms: u64) bool {
        const s = p.slot(io, key, gap_ms) orelse return false;
        if (s > nowMs()) std.Io.sleep(io, .fromMilliseconds(@intCast(s - nowMs())), .awake) catch {};
        return true;
    }

    /// `key` refused (202, 429, a bot page): rest it, longer each time in a row.
    pub fn refused(p: *Pacer, io: std.Io, key: []const u8) i64 {
        p.mu.lockUncancelable(io);
        defer p.mu.unlock(io);
        const h = p.find(key);
        const ms = @min(p.rest_ms << @min(h.strikes, 5), 600_000);
        h.strikes +|= 1;
        h.rest_until = nowMs() + ms;
        return ms;
    }

    pub fn answered(p: *Pacer, io: std.Io, key: []const u8) void {
        p.mu.lockUncancelable(io);
        defer p.mu.unlock(io);
        p.find(key).strikes = 0;
    }
};

/// The process's pacer (web.Options.pacer overrides it in tests).
pub var global: Pacer = .{};

fn nowMs() i64 {
    var ts: libc.timespec = undefined;
    _ = libc.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, @intCast(ts.sec)) * 1000 + @divTrunc(@as(i64, @intCast(ts.nsec)), 1_000_000);
}

test "a host's requests are a gap apart; a refusal rests it, longer each time" {
    const io = std.testing.io;
    var p: Pacer = .{ .rest_ms = 80 };
    try std.testing.expect(p.turn(io, "a", 60));
    const t0 = nowMs();
    try std.testing.expect(p.turn(io, "a", 60)); // waits for its turn
    try std.testing.expect(nowMs() - t0 >= 50);
    try std.testing.expect(p.turn(io, "b", 60)); // another host: no wait
    try std.testing.expectEqual(@as(i64, 80), p.refused(io, "b"));
    try std.testing.expect(!p.turn(io, "b", 60)); // resting: skipped, not waited for
    try std.testing.expectEqual(@as(i64, 160), p.refused(io, "b"));
    p.answered(io, "b");
    try std.testing.expectEqual(@as(i64, 80), p.refused(io, "b"));
    var q: Pacer = .{ .max_wait_ms = 20 };
    const slot_a = p.slot(io, "a", 60).?;
    p.release(io, "a", slot_a, 60);
    // release handed the slot back: an ask at once is not pushed a full gap out
    // (slot_a was booked at >= now + gap, so the next ask lands within the gap of it)
    const again = p.slot(io, "a", 60).?;
    try std.testing.expect(again < slot_a + 60);
    try std.testing.expect(q.turn(io, "c", 1000));
    try std.testing.expect(!q.turn(io, "c", 1000)); // too far off
}
