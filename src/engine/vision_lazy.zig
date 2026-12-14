//! The vision encoder, loaded on the first image instead of at startup.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const vision = @import("vision.zig");
const Checkpoint = @import("checkpoint.zig").Checkpoint;

pub const Lazy = struct {
    ckpt: *const Checkpoint,
    c: vision.VConfig,
    arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator),
    lock: std.atomic.Mutex = .unlocked,
    v: ?vision.Vision = null,
    failed: bool = false,

    /// The encoder, loaded now if it is not yet; null if it cannot load.
    pub fn get(l: *Lazy) ?*const vision.Vision {
        while (!l.lock.tryLock()) std.atomic.spinLoopHint();
        defer l.lock.unlock();
        if (l.v == null and !l.failed) {
            l.v = vision.Vision.init(l.arena.allocator(), l.ckpt, l.c) catch blk: {
                l.failed = true;
                break :blk null;
            };
        }
        return if (l.v) |*v| v else null;
    }

    pub fn deinit(l: *Lazy) void {
        l.arena.deinit();
    }
};

/// Load at startup anyway (ZINC_LAZY=0: the vision tower and MTP head before serving).
pub fn eager() bool {
    const v = libc.getenv("ZINC_LAZY") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "0");
}

test "lazy vision on a model without one stays null" {
    var ck = Checkpoint.init(std.testing.allocator);
    defer ck.deinit();
    var l: Lazy = .{ .ckpt = &ck, .c = .{} };
    defer l.deinit();
    try std.testing.expect(l.get() == null);
    try std.testing.expect(l.failed and l.get() == null);
}
