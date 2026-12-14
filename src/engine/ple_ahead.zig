//! Decode's PLE read-ahead: helper threads read the next token's rows into the row cache
//! while the layers before the PLE layer run. Replaces madvise(WILLNEED), which reads
//! synchronously on a compressed btrfs file (320-800 ms for 8192 rows).
const std = @import("std");
const prio = @import("../gov/prio.zig");
const ple = @import("ple.zig");
const Config = @import("config.zig").Config;

const n_threads = 16; // reads block: threads are the queue depth (Strata: 16)
pub const max_rows = 256; // a verify round's tokens (16 rows each) fit

pub const Ahead = struct {
    io: std.Io,
    cfg: Config, // a copy: the Model is moved after load
    p: *const ple.Ple,
    // rows of the last two posts; a slow reader of an older post just reads a valid row
    rows: [2][max_rows]std.atomic.Value(u64) = @splat(@splat(.init(0))),
    cnt: [2]std.atomic.Value(u32) = @splat(.init(0)), // rows in each of the two posts
    work: std.atomic.Value(u64) = .init(0), // post count << 16 | next row to claim
    wake: std.atomic.Value(u32) = .init(0),
    stopping: std.atomic.Value(bool) = .init(false),
    threads: [n_threads]std.Thread = undefined,
    n_threads: usize = 0,

    /// Threads for `p` (its cache set); null if the rows do not fit or no thread starts.
    pub fn create(io: std.Io, cfg: *const Config, p: *const ple.Ple) !?*Ahead {
        if (p.n_heads > max_rows or p.cache == null) return null;
        const a = try std.heap.page_allocator.create(Ahead);
        a.* = .{ .io = io, .cfg = cfg.*, .p = p }; // post 0 has no rows
        for (&a.threads) |*t| {
            t.* = std.Thread.spawn(.{}, worker, .{a}) catch break;
            a.n_threads += 1;
        }
        if (a.n_threads == 0) {
            std.heap.page_allocator.destroy(a);
            return null;
        }
        return a;
    }

    pub fn destroy(a: *Ahead) void {
        a.stopping.store(true, .release);
        _ = a.wake.fetchAdd(1, .release);
        a.io.futexWake(u32, &a.wake.raw, std.math.maxInt(u32));
        for (a.threads[0..a.n_threads]) |t| t.join();
        std.heap.page_allocator.destroy(a);
    }

    /// Read `token`'s rows (hist: its history, most recent first) on the helpers.
    pub fn post(a: *Ahead, hist: []const u32, token: u32) void {
        const gen = (a.work.load(.monotonic) >> 16) + 1;
        var it = ple.RowIds.init(&a.cfg, a.p, hist, token);
        var i: usize = 0;
        while (it.next()) |r| : (i += 1) a.rows[gen & 1][i].store(r, .monotonic);
        a.publish(gen, i);
    }

    /// Read these rows (the first max_rows) on the helpers, a post replacing the last.
    pub fn postRows(a: *Ahead, rows: []const u64) void {
        const gen = (a.work.load(.monotonic) >> 16) + 1;
        const n = @min(rows.len, max_rows);
        for (rows[0..n], 0..) |r, i| a.rows[gen & 1][i].store(r, .monotonic);
        a.publish(gen, n);
    }

    fn publish(a: *Ahead, gen: u64, n: usize) void {
        a.cnt[gen & 1].store(@intCast(n), .monotonic);
        a.work.store(gen << 16, .release);
        _ = a.wake.fetchAdd(1, .release);
        a.io.futexWake(u32, &a.wake.raw, @intCast(@min(n, a.n_threads)));
    }

    fn worker(a: *Ahead) void {
        _ = prio.set(.helper); // docs/26 §5.3 says normal (critical path); one line to flip
        const cache = a.p.cache.?;
        var buf: [ple.max_row_bytes]u8 align(16) = undefined;
        while (!a.stopping.load(.acquire)) {
            const seen = a.wake.load(.acquire);
            const w = a.work.load(.acquire);
            if (w & 0xffff >= a.cnt[(w >> 16) & 1].load(.monotonic)) {
                a.io.futexWaitUncancelable(u32, &a.wake.raw, seen);
                continue;
            }
            if (a.work.cmpxchgWeak(w, w + 1, .acq_rel, .monotonic) != null) continue;
            const r = a.rows[(w >> 16) & 1][w & 0xffff].load(.monotonic);
            if (cache.has(r)) continue;
            const raw = buf[0..cache.row_bytes];
            ple.fetchRaw(a.p, r, raw); // the slow part: the row read in
            cache.put(r, raw);
            if (a.p.tables.len != 0) if (a.p.tables[0].hotRow(raw)) |h| std.mem.doNotOptimizeAway(h[0] +% h[h.len - 1]); // its side row read in
        }
    }
};
