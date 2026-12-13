//! Lazy CPU embedding model loader: zero RAM and zero startup cost until the first request.
const std = @import("std");
const bert = @import("bert.zig");

pub const Lazy = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    threads: usize = 2,
    lock: std.atomic.Mutex = .unlocked,
    model: ?bert.Model = null,
    failed: bool = false,
    fail_err: ?anyerror = null,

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

    /// Return the loaded model, loading it on first call; null if loading failed.
    pub fn get(l: *Lazy) ?*const bert.Model {
        l.acquire();
        defer l.lock.unlock();
        if (l.model == null and !l.failed) {
            l.model = bert.Model.loadDir(l.gpa, l.io, l.dir, l.threads) catch |e| blk: {
                l.failed = true;
                l.fail_err = e;
                std.debug.print("zn serve: embedding model failed to load ({s}): {s}\n", .{ l.dir, @errorName(e) });
                break :blk null;
            };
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
