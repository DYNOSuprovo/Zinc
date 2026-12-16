//! Per-GPU kernel autotune: time each eligible variant once on this card, cache the
//! winners. Design after gizlang's tune.giz (Apache-2.0; hw/gpu/tune.giz, ideas only):
//! opaque i64 choice + a closure launching it, one validity pass per choice, 3 rounds
//! minimum of host wall clock around a synchronising run, persistent per-GPU file.
//! Deviations: the cache key is a struct (kind, rows, cols, n, dtype) under a file
//! versioned by device name + cc + driver + zn commit, and there is a hard time budget.
//! Only variants bit-identical to the default compete: the spec kernels at the
//! default T across RW (mv_spec_test), and mm_q8q8_tc80 vs ...80s against each
//! other (same int32 mma accumulate and scale math per element; ktune's GPU test
//! asserts equality). ZINC_TUNE=0: today's choices, no timing, no file.
const std = @import("std");
const os = @import("../sys/os.zig");

pub const budget_ms: u64 = 5_000;
pub const rounds = 3;

pub const Kind = enum { mv, gemm };

/// A hot (kernel, shape). The model's shapes are the keys; a bare string key would
/// silently reuse a stale choice at a new shape (gizlang's footgun).
pub const Key = struct {
    kind: Kind,
    fmt: []const u8,
    rows: u32,
    cols: u32,
    n: u32 = 1,
};

pub const Header = struct { gpu: []const u8, cc: []const u8, driver: []const u8, zn: []const u8 };

pub const Entry = struct {
    kind: []const u8,
    fmt: []const u8,
    rows: u32,
    cols: u32,
    n: u32 = 1,
    choice: i64,
    ns_per: u64,
};

/// The picks for this GPU + driver + zn version: one file holding every key tuned.
pub const File = struct {
    version: u32 = 1,
    gpu: []const u8,
    cc: []const u8,
    driver: []const u8,
    zn: []const u8,
    entries: []const Entry,

    pub fn parse(a: std.mem.Allocator, text: []const u8) ?File {
        return std.json.parseFromSliceLeaky(File, a, text, .{ .ignore_unknown_fields = true }) catch null;
    }
    /// Trusted only whole: version and header must match exactly.
    pub fn valid(f: File, h: Header) bool {
        return f.version == 1 and std.mem.eql(u8, f.gpu, h.gpu) and std.mem.eql(u8, f.cc, h.cc) and
            std.mem.eql(u8, f.driver, h.driver) and std.mem.eql(u8, f.zn, h.zn);
    }
    pub fn find(f: File, k: Key) ?Entry {
        for (f.entries) |e| if (std.mem.eql(u8, e.kind, @tagName(k.kind)) and std.mem.eql(u8, e.fmt, k.fmt) and
            e.rows == k.rows and e.cols == k.cols and (e.n == 0 or e.n == k.n)) return e;
        return null;
    }
};

pub const Result = struct { choice: i64, ns_per: u64, timed: usize, dropped: usize };

/// One validity pass per choice (a variant whose launch errors is excluded, never
/// fatal), then `rounds` rounds of wall clock around a synchronising run, keeping
/// each choice's minimum. `validity` (optional) runs the choice, syncs, downloads
/// and compares against the reference; false: dropped. Past `budget_ns` the
/// incumbent (or the first choice) stands with whatever was timed.
pub fn tune(
    choices: []const i64,
    budget_ns: u64,
    now: *const fn (ctx: *anyopaque) u64,
    nctx: *anyopaque,
    run: *const fn (ctx: *anyopaque, choice: i64) anyerror!void,
    rctx: *anyopaque,
    validity: ?*const fn (ctx: *anyopaque, choice: i64) bool,
    vctx: *anyopaque,
) Result {
    var ok: []bool = std.heap.page_allocator.alloc(bool, choices.len) catch return .{ .choice = choices[0], .ns_per = 0, .timed = 0, .dropped = 0 };
    defer std.heap.page_allocator.free(ok);
    @memset(ok, true);
    var dropped: usize = 0;
    for (choices, 0..) |c, i| {
        const good = if (validity) |v| v(vctx, c) else blk: {
            run(rctx, c) catch break :blk false;
            break :blk true;
        };
        if (!good) {
            ok[i] = false;
            dropped += 1;
        }
    }
    var mins: []u64 = std.heap.page_allocator.alloc(u64, choices.len) catch return .{ .choice = choices[0], .ns_per = 0, .timed = 0, .dropped = dropped };
    defer std.heap.page_allocator.free(mins);
    @memset(mins, std.math.maxInt(u64));
    const t_end = now(nctx) +| budget_ns;
    var timed: usize = 0;
    outer: for (0..rounds) |_| {
        for (choices, 0..) |c, i| {
            if (!ok[i]) continue;
            if (now(nctx) >= t_end) break :outer;
            const t0 = now(nctx);
            run(rctx, c) catch {
                ok[i] = false;
                dropped += 1;
                continue;
            };
            const dt = now(nctx) -% t0;
            if (dt < mins[i]) mins[i] = dt;
            timed += 1;
        }
    }
    var best: i64 = choices[0];
    var best_ns: u64 = std.math.maxInt(u64);
    for (choices, 0..) |c, i| if (ok[i] and mins[i] < best_ns) {
        best_ns = mins[i];
        best = c;
    };
    if (best_ns == std.math.maxInt(u64)) best_ns = 0;
    return .{ .choice = best, .ns_per = best_ns, .timed = timed, .dropped = dropped };
}

pub fn monoNow(_: *anyopaque) u64 {
    return os.monoNs();
}

/// Hash/equality by contents (fmt is a slice; a pointer hash would miss).
pub const KeyCtx = struct {
    pub fn hash(_: @This(), k: Key) u64 {
        var h = std.hash.Wyhash.init(0);
        h.update(@tagName(k.kind));
        h.update(k.fmt);
        h.update(std.mem.asBytes(&k.rows));
        h.update(std.mem.asBytes(&k.cols));
        h.update(std.mem.asBytes(&k.n));
        return h.final();
    }
    pub fn eql(_: @This(), a: Key, b: Key) bool {
        return a.kind == b.kind and std.mem.eql(u8, a.fmt, b.fmt) and a.rows == b.rows and a.cols == b.cols and a.n == b.n;
    }
};

/// ZINC_TUNE=0: today's choices, no autotuning, no cache reads or writes.
pub fn disabled(v: ?[]const u8) bool {
    return if (v) |s| std.mem.eql(u8, s, "0") else false;
}

test "ktune: cache round trip; a changed key or header invalidates" {
    const a = std.testing.allocator;
    const f: File = .{ .gpu = "RTX 3070 Ti", .cc = "8.6", .driver = "620.85.02", .zn = "abc123", .entries = &.{
        .{ .kind = "mv", .fmt = "q8q8", .rows = 12352, .cols = 2048, .choice = 32, .ns_per = 90000 },
    } };
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    try std.json.Stringify.value(f, .{}, &out.writer);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const got = File.parse(arena.allocator(), out.written()).?;
    try std.testing.expectEqual(@as(i64, 32), File.find(got, .{ .kind = .mv, .fmt = "q8q8", .rows = 12352, .cols = 2048 }).?.choice);
    try std.testing.expect(File.find(got, .{ .kind = .mv, .fmt = "q8q8", .rows = 4096, .cols = 2048 }) == null); // shape in the key
    try std.testing.expect(File.find(got, .{ .kind = .gemm, .fmt = "q8q8", .rows = 12352, .cols = 2048, .n = 128 }) == null);
    const h: Header = .{ .gpu = "RTX 3070 Ti", .cc = "8.6", .driver = "620.85.02", .zn = "abc123" };
    try std.testing.expect(File.valid(got, h));
    try std.testing.expect(!File.valid(got, .{ .gpu = "RTX 4070 Ti Super", .cc = h.cc, .driver = h.driver, .zn = h.zn }));
    try std.testing.expect(!File.valid(got, .{ .gpu = h.gpu, .cc = "12.0", .driver = h.driver, .zn = h.zn }));
    try std.testing.expect(!File.valid(got, .{ .gpu = h.gpu, .cc = h.cc, .driver = "1.0", .zn = h.zn }));
    try std.testing.expect(!File.valid(got, .{ .gpu = h.gpu, .cc = h.cc, .driver = h.driver, .zn = "deadbeef" }));
}

test "ktune: ZINC_TUNE=0 keeps today's choices (no timing, no cache)" {
    try std.testing.expect(disabled("0"));
    try std.testing.expect(!disabled("1"));
    try std.testing.expect(!disabled(null));
    try std.testing.expect(!disabled(""));
}

test "ktune: a failing variant is skipped; the budget keeps the incumbent" {
    const Ctx = struct {
        clock: u64 = 0,
        fn now(ctx: *anyopaque) u64 {
            return @as(*@This(), @ptrCast(@alignCast(ctx))).clock;
        }
        fn run(ctx: *anyopaque, c: i64) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (c == 2) return error.Boom;
            self.clock += @as(u64, @intCast(c)) * 100;
        }
    };
    const choices = [_]i64{ 3, 2, 1 }; // slowest first, cheapest last
    var ctx: Ctx = .{};
    const r = tune(&choices, 1 << 40, Ctx.now, &ctx, Ctx.run, &ctx, null, &ctx);
    try std.testing.expectEqual(@as(i64, 1), r.choice);
    try std.testing.expectEqual(@as(usize, 1), r.dropped);
    try std.testing.expectEqual(@as(usize, 2 * rounds), r.timed);
    try std.testing.expectEqual(@as(u64, 100), r.ns_per);
    // zero budget: validity runs, timing stops at once, first surviving choice stands
    ctx.clock = 0;
    const r0 = tune(&choices, 0, Ctx.now, &ctx, Ctx.run, &ctx, null, &ctx);
    try std.testing.expectEqual(@as(i64, 3), r0.choice);
    try std.testing.expectEqual(@as(usize, 0), r0.timed);
    try std.testing.expectEqual(@as(usize, 1), r0.dropped);
}

test "ktune: a variant that mismatches the reference is dropped" {
    const Ctx = struct {
        clock: u64 = 0,
        fn now(ctx: *anyopaque) u64 {
            return @as(*@This(), @ptrCast(@alignCast(ctx))).clock;
        }
        fn run(ctx: *anyopaque, c: i64) anyerror!void {
            @as(*@This(), @ptrCast(@alignCast(ctx))).clock += @as(u64, @intCast(c)) * 100;
        }
        fn vfy(_: *anyopaque, c: i64) bool {
            return c == 1; // only choice 1 is bit-identical
        }
    };
    var ctx: Ctx = .{};
    const r = tune(&.{ 2, 1 }, 1 << 40, Ctx.now, &ctx, Ctx.run, &ctx, Ctx.vfy, &ctx);
    try std.testing.expectEqual(@as(i64, 1), r.choice);
    try std.testing.expectEqual(@as(usize, 1), r.dropped);
}
