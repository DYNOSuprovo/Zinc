//! Lazy CPU embedding model loader: zero RAM and zero startup cost until the first request.
const std = @import("std");
const bert = @import("bert.zig");

pub const Lazy = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    threads: usize = 2,
    retry_cooldown_ns: i64 = 5 * std.time.ns_per_s,
    lock: std.atomic.Mutex = .unlocked,
    model: ?bert.Model = null,
    failed: bool = false,
    fail_err: ?anyerror = null,
    last_fail_ns: ?i64 = null,

    fn nowNs(l: *Lazy) i64 {
        const ts = std.Io.Clock.awake.now(l.io);
        return @intCast(@min(ts.nanoseconds, std.math.maxInt(i64)));
    }

    pub fn isLoaded(l: *Lazy) bool {
        l.acquire();
        defer l.lock.unlock();
        return l.model != null;
    }

    pub fn isFailed(l: *Lazy) bool {
        l.acquire();
        defer l.lock.unlock();
        return l.failed;
    }

    fn acquire(l: *Lazy) void {
        while (!l.lock.tryLock()) {
            std.Io.sleep(l.io, .fromMilliseconds(5), .awake) catch std.atomic.spinLoopHint();
        }
    }

    /// Return the loaded model, loading it on first call; retries failed loads after retry_cooldown_ns.
    pub fn get(l: *Lazy) ?*const bert.Model {
        l.acquire();
        defer l.lock.unlock();
        if (l.model == null) {
            const now = l.nowNs();
            if (l.last_fail_ns) |t| {
                if (now - t < l.retry_cooldown_ns) return null;
            }
            l.model = bert.Model.loadDir(l.gpa, l.io, l.dir, l.threads) catch |e| blk: {
                l.failed = true;
                l.fail_err = e;
                l.last_fail_ns = now;
                std.debug.print("zn serve: embedding model failed to load ({s}): {s}\n", .{ l.dir, @errorName(e) });
                break :blk null;
            };
            if (l.model != null) {
                l.failed = false;
                l.fail_err = null;
                l.last_fail_ns = null;
            }
        }
        return if (l.model) |*m| m else null;
    }

    pub fn deinit(l: *Lazy) void {
        if (l.model) |*m| m.deinit();
        l.model = null;
    }
};

test "lazy embedder stays unloaded until first get and loads cleanly" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try bert.writeSyntheticDir(io, a, tmp.dir);
    var pbuf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const root = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    var lazy: Lazy = .{ .gpa = a, .io = io, .dir = root, .threads = 1 };
    defer lazy.deinit();
    try std.testing.expect(!lazy.isLoaded());

    const m = lazy.get().?;
    try std.testing.expect(lazy.isLoaded());
    const r = try m.embedText(a, "hello", null);
    defer a.free(r.vec);
    try std.testing.expectEqual(@as(usize, 8), r.vec.len);
}

test "lazy embedder retries after cooldown once model directory appears" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const root = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    var lazy: Lazy = .{ .gpa = a, .io = io, .dir = root, .threads = 1, .retry_cooldown_ns = 0 };
    defer lazy.deinit();

    // directory exists but has no config.json yet -> fails transiently
    try std.testing.expect(lazy.get() == null);
    try std.testing.expect(lazy.isFailed());

    // once checkpoint files arrive, the next get() succeeds without restart
    try bert.writeSyntheticDir(io, a, tmp.dir);
    const m = lazy.get().?;
    try std.testing.expect(lazy.isLoaded());
    try std.testing.expect(!lazy.isFailed());
    const r = try m.embedText(a, "hello", null);
    defer a.free(r.vec);
    try std.testing.expectEqual(@as(usize, 8), r.vec.len);
}
