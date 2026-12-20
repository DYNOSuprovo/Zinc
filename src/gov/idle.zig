//! Idle cost. After ZINC_IDLE_RELEASE_MIN minutes with no request (default 15, 0: never)
//! the governor releases: the experts' RAM copy goes back to the file mapping (xtier), the
//! PLE row cache to zero ways, the VRAM expert cache and resident layers to zero (xadapt).
//! Idle refills the page cache with the experts at low priority, so the next request moves
//! them back from RAM; pause (POST /zinc/pause, `zn pause`) also drops that page cache, for
//! near-zero RAM. The process and trunk stay; the next request (or resume) brings the rest
//! back in the background while it is served from the file. Outputs never change.
const std = @import("std");
const RowCache = @import("../engine/ple_cache.zig").RowCache;
const ways = @import("../engine/ple_cache.zig").ways;
const xtier = @import("../engine/xtier.zig");
const warm = @import("../engine/warm.zig");
const xadapt = @import("../engine/xadapt.zig");
const filemap = @import("../engine/filemap.zig");
const os = @import("../sys/os.zig");

pub const State = enum(u8) { active, idle, paused };
const max_caches = 32;

pub const Idle = struct {
    caches: []const *RowCache = &.{},
    state: std.atomic.Value(State) = .init(.active),
    budget: u64 = 0, // the tiers' budget before the release
    saved_ways: [max_caches]u32 = @splat(ways), // each PLE cache's live ways at release
    releases: u64 = 0,
    resumes: u64 = 0,
    release_ms: f64 = 0,
    resume_ms: f64 = 0, // until every expert was back (background)
    mu: std.atomic.Mutex = .unlocked,
    filler: ?std.Thread = null,
    /// First in a release, and before the governor's tier rung and idle unlock (gate held): drop what page-locks the experts copy (serve:
    /// Dev.dropXpf, the prefill streamer's lock and the cache's), or the remap frees
    /// nothing and the refill doubles it.
    unpin: ?struct { ctx: *anyopaque, f: *const fn (*anyopaque) void } = null,
    cancel: std.atomic.Value(bool) = .init(false), // stops the filler between chunks

    /// Give memory back (the caller holds the governor's gate: no request runs).
    pub fn release(i: *Idle, to: State) void {
        std.debug.assert(to != .active);
        while (!i.mu.tryLock()) std.atomic.spinLoopHint();
        defer i.mu.unlock();
        const from = i.state.load(.acquire);
        if (from == to or (from == .paused and to == .idle)) return;
        if (@import("../engine/warm.zig").busy()) return; // the copy is still moving in
        i.join();
        const t0 = os.monoNs();
        if (from == .active) {
            if (xtier.current) |t| {
                if (i.unpin) |h| h.f(h.ctx);
                i.budget = t.budget.load(.acquire);
                t.setBudget(0);
            }
            for (i.caches, 0..) |c, k| {
                if (k < max_caches) i.saved_ways[k] = c.live.load(.monotonic); // the ladder's rung stays
                c.setWays(0);
            }
            if (xadapt.active) |a| a.release(); // the governor's next VRAM polls shrink it all
            i.releases += 1;
        }
        if (xtier.current) |t| {
            const b = experts(t);
            if (to == .paused) dropCache(b) else i.filler = std.Thread.spawn(.{}, fill, .{ b, &i.cancel }) catch null;
        }
        i.release_ms = @as(f64, @floatFromInt(os.monoNs() - t0)) / 1e6;
        i.state.store(to, .release);
    }

    /// A request arrived or resume was asked: caches back now, the experts in the
    /// background (requests read them from the file meanwhile). Cheap when active.
    pub fn wake(i: *Idle) void {
        if (i.state.load(.acquire) == .active) return;
        while (!i.mu.tryLock()) std.atomic.spinLoopHint();
        defer i.mu.unlock();
        if (i.state.load(.acquire) == .active) return;
        i.join();
        for (i.caches, 0..) |c, k| c.setWays(if (k < max_caches) i.saved_ways[k] else ways);
        if (xadapt.active) |a| a.restore();
        if (xtier.current != null) {
            warm.cancel.store(&i.cancel, .release); // join() ends the copy at its next chunk
            _ = warm.moving.fetchAdd(1, .acq_rel); // the request may start a prefill first
            i.filler = std.Thread.spawn(.{}, refill, .{ i, i.budget }) catch blk: {
                _ = warm.moving.fetchSub(1, .acq_rel);
                break :blk null;
            };
        }
        i.resumes += 1;
        i.state.store(.active, .release);
    }

    fn join(i: *Idle) void {
        i.cancel.store(true, .release); // a wake must not wait for 13 GiB of readahead
        if (i.filler) |f| f.join();
        i.filler = null;
        i.cancel.store(false, .release);
    }

    pub fn deinit(i: *Idle) void {
        i.join();
        _ = warm.cancel.cmpxchgStrong(&i.cancel, null, .acq_rel, .acquire);
    }

    fn refill(i: *Idle, budget: u64) void {
        defer _ = warm.moving.fetchSub(1, .acq_rel);
        const t0 = os.monoNs();
        if (xtier.current) |t| t.setBudget(budget);
        i.resume_ms = @as(f64, @floatFromInt(os.monoNs() - t0)) / 1e6;
    }

    pub fn json(i: *const Idle, w: *std.Io.Writer) !void {
        try w.print("{{\"state\":\"{s}\",\"releases\":{d},\"resumes\":{d},\"release_ms\":{d:.1},\"resume_ms\":{d:.1}", .{ @tagName(i.state.load(.acquire)), i.releases, i.resumes, i.release_ms, i.resume_ms });
        if (xtier.current) |t| {
            try w.writeAll(",\"experts\":");
            try t.json(w);
        }
        try w.writeAll("}");
    }
};

/// Minutes with no request before release (ZINC_IDLE_RELEASE_MIN, default 15, 0: never).
pub fn releaseMs() u64 {
    const v = std.c.getenv("ZINC_IDLE_RELEASE_MIN") orelse return 15 * 60_000;
    return (std.fmt.parseInt(u64, std.mem.span(v), 10) catch 15) * 60_000;
}

/// The bytes all the tiers' experts span (one mapping).
fn experts(t: *const xtier.Tiers) []const u8 {
    var lo: usize = std.math.maxInt(usize);
    var hi: usize = 0;
    for (t.layers) |l| for (l.gu, l.dn) |g, d| {
        lo = @min(lo, @intFromPtr(g.data), @intFromPtr(d.data), @intFromPtr(g.scales), @intFromPtr(d.scales));
        hi = @max(hi, @intFromPtr(g.data), @intFromPtr(d.data), @intFromPtr(g.scales), @intFromPtr(d.scales));
    };
    if (hi <= lo) return &.{};
    hi += 2 << 20; // past the last expert's start (clamped to the mapping below)
    return @as([*]const u8, @ptrFromInt(lo))[0 .. hi - lo];
}

/// Read the experts' file pages in at idle priority (clean cache the kernel can take).
fn fill(b: []const u8, cancel: *const std.atomic.Value(bool)) void {
    if (!os.linux) return;
    _ = @import("prio.zig").set(.background);
    // one piece per mapped part: a ZIR shard's file ends where the next part begins
    var p = @intFromPtr(b.ptr);
    const end = p + b.len;
    while (p < end and !cancel.load(.acquire)) {
        const f = filemap.piece(p) orelse return;
        const len = @min(end, f.hi) - p;
        fillRange(f.fd, @intCast(f.off), len, cancel);
        p += len;
    }
}

/// readahead in chunks: one call over the whole span is capped by the kernel, and only
/// chunks can be cancelled. Where readahead leaves a chunk mostly uncached (compressed
/// btrfs: the test below failed with readahead alone) the chunk is read through instead.
pub fn fillRange(fd: c_int, off: i64, len: usize, cancel: *const std.atomic.Value(bool)) void {
    const dio = @import("../sys/dio.zig");
    const chunk = 8 << 20;
    const scratch = std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(dio.page), 1 << 20) catch return;
    defer std.heap.page_allocator.free(scratch);
    var at: usize = 0;
    while (at < len and !cancel.load(.acquire)) : (at += chunk) {
        const n: usize = @min(chunk, len - at);
        const o = off + @as(i64, @intCast(at));
        if (readahead(fd, o, n) < 0) return;
        if (dio.cachedPages(fd, @intCast(o), n) * dio.page * 10 >= n * 9) continue;
        var p: usize = 0;
        while (p < n and !cancel.load(.acquire)) : (p += scratch.len) {
            if (std.c.pread(fd, scratch.ptr, @min(scratch.len, n - p), o + @as(i64, @intCast(p))) <= 0) return;
        }
    }
}

fn dropCache(b: []const u8) void {
    if (!os.linux) return;
    var p = @intFromPtr(b.ptr);
    const end = p + b.len;
    while (p < end) {
        const f = filemap.piece(p) orelse return;
        const len = @min(end, f.hi) - p;
        _ = posix_fadvise(f.fd, @intCast(f.off), @intCast(len), 4); // DONTNEED
        p += len;
    }
}

extern "c" fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) c_int;
fn readahead(fd: c_int, off: i64, len: usize) isize {
    if (!os.linux) return 0;
    return @bitCast(std.os.linux.syscall3(.readahead, @bitCast(@as(isize, fd)), @bitCast(off), len));
}

fn sleepMs(ms: u64) void {
    var ts: std.c.timespec = .{ .sec = 0, .nsec = @intCast(ms * std.time.ns_per_ms) };
    _ = std.c.nanosleep(&ts, &ts);
}

test "fill: chunked readahead brings a 64 MB file into the page cache, and cancel stops it" {
    if (!os.linux) return error.SkipZigTest;
    const t = std.testing;
    const dio = @import("../sys/dio.zig");
    const pages = (64 << 20) / dio.page;
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const path = dio.testFile(".zig-cache", "idle-fill.bin", pages, &pb) catch return error.SkipZigTest;
    defer _ = std.c.unlink(path);
    const fd = std.c.open(path, .{ .ACCMODE = .RDONLY });
    try t.expect(fd >= 0);
    defer _ = std.c.close(fd);
    _ = std.c.fsync(fd);
    _ = posix_fadvise(fd, 0, 0, 4);
    var cancel: std.atomic.Value(bool) = .init(true); // cancelled before it starts: nothing read
    fillRange(fd, 0, pages * dio.page, &cancel);
    sleepMs(200);
    try t.expect(dio.cachedPages(fd, 0, pages * dio.page) < pages / 10);
    cancel.store(false, .release);
    fillRange(fd, 0, pages * dio.page, &cancel);
    var got: usize = 0;
    for (0..100) |_| { // readahead is asynchronous: up to 5 s
        got = dio.cachedPages(fd, 0, pages * dio.page);
        if (got * 10 >= pages * 9) break;
        sleepMs(50);
    }
    try t.expect(got * 10 >= pages * 9);
    _ = posix_fadvise(fd, 0, 0, 4);
}
