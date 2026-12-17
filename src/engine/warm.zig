//! Warm start: serve answers once the trunk is on the GPU; the experts get into RAM behind
//! it. Copied: chunk by chunk into anonymous memory, each chunk moved over the file mapping
//! with mremap, so every address stays valid and readers see the same bytes throughout.
//! Locked: the pages are faulted in under their lock. /health shows the progress.
const std = @import("std");
const vmem = @import("../sys/vmem.zig");
const linux = std.os.linux;

/// charge: populate under a cgroup floor, making sure the pages count to our cgroup.
pub const Mode = enum { copy, populate, charge };
pub const Phase = enum(u8) { idle, pending, experts, done };

pub var phase: std.atomic.Value(Phase) = .init(.idle);
/// The attached experts are fully resident (ram/locked/cgroup, set by cli/load from
/// experts_mode; mapped stays false). The prefetcher's default gate reads it (prefetch.zig).
pub var fully_resident: bool = false;
pub var done_bytes: std.atomic.Value(u64) = .init(0);
pub var total_bytes: u64 = 0;
/// Called (on the warm thread) when it finishes: the memory governor's hook.
pub var on_done: ?*const fn () void = null;
/// No line when done (chat: it would land in the middle of the display).
pub var quiet = false;

var dest: []const u8 = &.{};
var mode: Mode = .copy;
var thread: ?std.Thread = null;
var stopping: std.atomic.Value(bool) = .init(false);
var t_start: u64 = 0;

/// Chunk size, and a test hook run after each chunk.
pub var chunk: usize = 64 << 20;
pub var after_chunk: ?*const fn () void = null;
/// Set while a refill runs (gov/idle.zig): a set flag ends swapIn and the tier's rounds
/// early, so a pause or shutdown never waits out a copy of the whole budget.
pub var cancel: std.atomic.Value(?*const std.atomic.Value(bool)) = .init(null);

pub fn cancelled() bool {
    return if (cancel.load(.acquire)) |c| c.load(.acquire) else false;
}

/// Warm `bytes` later (start) as `m`. Until then, budgets leave room for it (pending).
pub fn plan(bytes: []const u8, m: Mode) void {
    dest = bytes;
    mode = m;
    total_bytes = bytes.len;
    done_bytes.store(0, .release);
    phase.store(.pending, .release);
}

/// RAM the planned copy will still take (0 when populating: the file pages count already).
pub fn pendingBytes() u64 {
    const p = phase.load(.acquire);
    if (mode != .copy or (p != .pending and p != .experts)) return 0;
    return total_bytes -| done_bytes.load(.acquire);
}

pub fn start() void {
    if (phase.load(.acquire) != .pending) return;
    stopping.store(false, .release);
    phase.store(.experts, .release);
    t_start = @import("startup.zig").now();
    thread = std.Thread.spawn(.{}, run, .{}) catch {
        run();
        return;
    };
}

/// Stop early (shutdown) and wait: the thread must be gone before the mapping is.
pub fn stop() void {
    stopping.store(true, .release);
    wait();
}

pub fn wait() void {
    if (thread) |t| t.join();
    thread = null;
    if (phase.load(.acquire) == .pending) phase.store(.idle, .release);
}

pub fn busy() bool {
    const p = phase.load(.acquire);
    return p == .pending or p == .experts;
}

/// Tier moves under way (xtier: a release, the idle refill, a round), and a tier driver that
/// moves pages at any time (no_pin): the pages under the experts change meanwhile.
pub var moving: std.atomic.Value(u32) = .init(0);
pub var no_pin = false;

/// A page-lock of the experts now would hold pages about to be replaced (the remap would
/// free nothing, and the next copy would double the RAM): xpf uses its pinned ring instead.
pub fn pinUnsafe() bool {
    return busy() or no_pin or moving.load(.acquire) > 0;
}

pub const Status = struct { active: bool, phase: []const u8, done_bytes: u64, total_bytes: u64, progress: f64 };

/// For /props (the UI's stats): idle and done show active false.
pub fn status() Status {
    const d = done_bytes.load(.acquire);
    return .{ .active = busy(), .phase = @tagName(phase.load(.acquire)), .done_bytes = d, .total_bytes = total_bytes, .progress = if (total_bytes == 0) 1 else @as(f64, @floatFromInt(d)) / @as(f64, @floatFromInt(total_bytes)) };
}

/// `"warming":{...},` while busy, else nothing; for /health and /props.
pub fn json(a: std.mem.Allocator) ![]u8 {
    if (!busy()) return a.dupe(u8, "");
    const d = done_bytes.load(.acquire);
    const frac = if (total_bytes == 0) 0 else @as(f64, @floatFromInt(d)) / @as(f64, @floatFromInt(total_bytes));
    return std.fmt.allocPrint(a, "\"warming\":{{\"phase\":\"experts\",\"mode\":\"{s}\",\"done_bytes\":{d},\"total_bytes\":{d},\"progress\":{d:.3}}},", .{ @tagName(mode), d, total_bytes, frac });
}

/// The background copy's end, as a startup row (--verbose: the old line).
fn say(what: []const u8, secs: f64, ok: bool) void {
    const ui = @import("../sys/ui.zig");
    if (ui.verbose()) return std.debug.print("zn: experts {s} in {d:.1}s (in the background){s}\n", .{ what, secs, if (ok) "" else "; some stay file-mapped" });
    var buf: [200]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    const st = ui.Style.detect(2);
    w.writeAll("  ") catch return;
    st.mark(&w, if (ok) .ok else .warn) catch return;
    w.print(" {s: <9} {s: >11}  {s: <20}{d: >6.1} s{s}\n", .{ "experts", "", what, secs, if (ok) "" else "  some stay file-mapped" }) catch return;
    ui.writeErr(w.buffered());
}

fn run() void {
    const ok = switch (mode) {
        .copy => swapIn(dest),
        .populate => populate(dest),
        .charge => charge(dest),
    };
    const secs = @as(f64, @floatFromInt(@import("startup.zig").now() - t_start)) / 1e9;
    if (!quiet and !stopping.load(.acquire) and !@import("builtin").is_test) say(if (mode == .copy) "copied to RAM" else "faulted in", secs, ok);
    phase.store(.done, .release);
    if (on_done) |f| f();
}

const huge = 2 << 20;

/// The next chunk end after `at`: on a 2 MB boundary where it can be (huge pages move whole).
fn chunkEnd(at: usize, hi: usize) usize {
    if (chunk < huge) return @min(hi, at + chunk); // (tests)
    const want = std.mem.alignBackward(usize, at + chunk, huge);
    return @min(hi, if (want > at) want else std.mem.alignForward(usize, at + 1, huge));
}

/// Move `bytes` (a read-only file mapping) into anonymous memory in place. False if a
/// step failed: the rest stays file-mapped, which reads the same.
pub fn swapIn(bytes: []const u8) bool {
    if (@import("builtin").os.tag != .linux) return false;
    const page = std.heap.pageSize();
    const lo = std.mem.alignForward(usize, @intFromPtr(bytes.ptr), page);
    const hi = std.mem.alignBackward(usize, @intFromPtr(bytes.ptr) + bytes.len, page);
    if (hi <= lo) return true;
    vmem.madvise(@ptrFromInt(lo), hi - lo, vmem.MADV.SEQUENTIAL) catch {};
    done_bytes.store(bytes.len - (hi - lo), .release); // the partial pages stay file-backed
    var s: Swap = .{ .cursor = .init(lo), .hi = hi };
    // several threads take chunks in turn: parallel faults keep the disk busy
    var ts: [8]?std.Thread = @splat(null);
    for (ts[0..@min(threads, ts.len) -| 1]) |*t| t.* = std.Thread.spawn(.{}, Swap.run, .{&s}) catch null;
    s.run();
    for (ts) |t| if (t) |th| th.join();
    // a cancel after the last chunk was taken still left a whole copy
    return !s.failed.load(.acquire) and (s.cursor.load(.acquire) >= s.hi or !cancelled());
}

/// Threads swapIn uses (tests: 1, so the chunk hook sees every chunk in order).
pub var threads: usize = 4;

const Swap = struct {
    cursor: std.atomic.Value(usize),
    hi: usize,
    failed: std.atomic.Value(bool) = .init(false),

    fn run(s: *Swap) void {
        while (!stopping.load(.acquire) and !cancelled() and !s.failed.load(.acquire)) {
            var at = s.cursor.load(.acquire);
            const end = while (at < s.hi) {
                const e = chunkEnd(at, s.hi);
                at = s.cursor.cmpxchgWeak(at, e, .acq_rel, .acquire) orelse break e;
            } else return;
            if (!moveChunk(at, end - at)) s.failed.store(true, .release);
            _ = done_bytes.fetchAdd(end - at, .acq_rel);
            if (after_chunk) |f| f();
        }
    }
};

pub fn moveChunk(at: usize, n: usize) bool {
    if (@import("builtin").os.tag != .linux) return false; // mremap is Linux-only; swapIn gates on it too
    const raw = vmem.mmap(null, n + huge, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0) catch return false;
    const r0 = @intFromPtr(raw.ptr);
    // the same offset within a 2 MB page as the destination
    var base = std.mem.alignForward(usize, r0, huge) + at % huge;
    if (base + n > r0 + raw.len) base -= huge;
    const tmp: [*]align(std.heap.page_size_min) u8 = @ptrFromInt(base);
    vmem.madvise(tmp, n, vmem.MADV.HUGEPAGE) catch {};
    const src: [*]const u8 = @ptrFromInt(at);
    @memcpy(tmp[0..n], src[0..n]);
    // drop the file's cached pages first (no 2x RAM); a read in between faults them back
    _ = linux.madvise(@ptrFromInt(at), n, 21); // MADV_PAGEOUT
    const rc = linux.mremap(tmp, n, n, .{ .MAYMOVE = true, .FIXED = true }, @ptrFromInt(at));
    const moved = linux.errno(rc) == .SUCCESS;
    // what is left of the temporary mapping: the slack around it (all of it on failure)
    if (moved) {
        if (base > r0) _ = linux.munmap(@ptrFromInt(r0), base - r0);
        if (base + n < r0 + raw.len) _ = linux.munmap(@ptrFromInt(base + n), r0 + raw.len - base - n);
    } else vmem.munmap(raw);
    return moved;
}

/// Fault every page in (they lock as they come, under mlock ONFAULT).
fn populate(bytes: []const u8) bool {
    if (@import("builtin").os.tag != .linux) return false;
    const page = std.heap.pageSize();
    const lo = std.mem.alignBackward(usize, @intFromPtr(bytes.ptr), page);
    const hi = @intFromPtr(bytes.ptr) + bytes.len;
    var at = lo;
    while (at < hi and !stopping.load(.acquire)) {
        const end = @min(hi, at + chunk);
        const len = std.mem.alignForward(usize, end - at, page);
        if (linux.errno(linux.madvise(@ptrFromInt(at), len, 22)) != .SUCCESS) { // MADV_POPULATE_READ
            const p: [*]const volatile u8 = @ptrFromInt(at);
            var i: usize = 0;
            while (i < end - at) : (i += page) _ = p[i];
        }
        done_bytes.store(end - @intFromPtr(bytes.ptr), .release);
        at = end;
        if (after_chunk) |f| f();
    }
    return true;
}

/// Populate, then check the pages count to our cgroup: its floor guards only those, and a
/// page cached earlier stays charged to whoever read it first. If short, page out (pages
/// only we map) and fault in again.
fn charge(bytes: []const u8) bool {
    _ = populate(bytes);
    const g = @import("../sys/cgroup.zig").Cg.self("") orelse return true;
    const have = g.fileCharge() orelse return true;
    if (have >= bytes.len / 10 * 9 or stopping.load(.acquire)) return true;
    const page = std.heap.pageSize();
    const lo = std.mem.alignBackward(usize, @intFromPtr(bytes.ptr), page);
    _ = linux.madvise(@ptrFromInt(lo), @intFromPtr(bytes.ptr) + bytes.len - lo, 21); // MADV_PAGEOUT
    return populate(bytes);
}

/// Back to idle (tests).
pub fn reset() void {
    stop();
    stopping.store(false, .release);
    phase.store(.idle, .release);
    done_bytes.store(0, .release);
    total_bytes = 0;
    dest = &.{};
    after_chunk = null;
    chunk = 64 << 20;
    threads = 4;
}

test {
    _ = @import("warm_test.zig");
}
