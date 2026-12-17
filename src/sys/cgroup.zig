//! cgroup v2 memory floors (memory.min/low) without privileges. A floor holds only as far
//! as every ancestor's reaches (from the root's children down), so on a stock systemd
//! desktop, where user.slice has none, a floor on a user scope stops nothing system-wide.
//! Plain libc file calls: the warm thread and the governor use it without an Io.
const std = @import("std");
const c = @import("pc.zig").c;
const psi = @import("../gov/psi.zig");

pub const Cg = struct {
    /// Prefix for /proc and /sys (tests: a fake tree).
    root: []const u8 = "",
    buf: [512]u8 = undefined,
    len: usize = 0,

    /// Our own cgroup (null: not cgroup v2).
    pub fn self(root: []const u8) ?Cg {
        var b: [1024]u8 = undefined;
        const t = readAt(root, "/proc/self/cgroup", "", &b) orelse return null;
        return at(root, psi.cgroupDir(t) orelse return null);
    }

    pub fn at(root: []const u8, p: []const u8) ?Cg {
        var g: Cg = .{ .root = root };
        if (p.len > g.buf.len) return null;
        @memcpy(g.buf[0..p.len], p);
        g.len = p.len;
        return g;
    }

    /// "/user.slice/..." ("/" is the root cgroup).
    pub fn path(g: *const Cg) []const u8 {
        return g.buf[0..g.len];
    }

    /// The floor all ancestors of `p` grant: the least, over each level below the root, of
    /// max(memory.min, memory.low). `p` itself is not counted.
    pub fn ancestorFloor(g: *const Cg, p: []const u8) u64 {
        var least: u64 = std.math.maxInt(u64);
        var i: usize = 1;
        while (std.mem.indexOfScalarPos(u8, p, i, '/')) |end| : (i = end + 1) {
            least = @min(least, g.floorOf(p[0..end]));
        }
        return least;
    }

    fn floorOf(g: *const Cg, p: []const u8) u64 {
        return @max(g.num(p, "memory.min") orelse 0, g.num(p, "memory.low") orelse 0);
    }

    /// Our own floor.
    pub fn floor(g: *const Cg) u64 {
        return g.floorOf(g.path());
    }

    /// Bytes we may still charge: the least, over our cgroup and every ancestor (the kernel
    /// enforces each level's memory.max), of memory.max less memory.current's part the kernel
    /// cannot drop (null: no limit known). Evictable page cache (the file LRUs: not mlocked
    /// experts, not tmpfs) is counted free, as MemAvailable counts it: mapped experts keep
    /// memory.current near the limit, reclaimed only there.
    pub fn headroom(g: *const Cg) ?u64 {
        var least: ?u64 = null;
        var p = g.path();
        while (true) {
            if (g.headroomAt(p)) |h| least = @min(least orelse h, h);
            const cut = std.mem.lastIndexOfScalar(u8, p, '/') orelse break;
            if (p.len <= 1) break;
            p = p[0..cut];
            if (p.len == 0) p = "/";
        }
        return least;
    }

    fn headroomAt(g: *const Cg, p: []const u8) ?u64 {
        const max = g.num(p, "memory.max") orelse return null;
        if (max == std.math.maxInt(u64)) return null;
        const cache = (g.stat(p, "active_file ") orelse 0) + (g.stat(p, "inactive_file ") orelse 0);
        return max -| ((g.num(p, "memory.current") orelse 0) -| cache);
    }

    /// A number file ("max": the most there is).
    pub fn num(g: *const Cg, p: []const u8, name: []const u8) ?u64 {
        var b: [64]u8 = undefined;
        const t = std.mem.trim(u8, g.read(p, name, &b) orelse return null, " \n");
        if (std.mem.eql(u8, t, "max")) return std.math.maxInt(u64);
        return std.fmt.parseInt(u64, t, 10) catch null;
    }

    fn read(g: *const Cg, p: []const u8, name: []const u8, b: []u8) ?[]const u8 {
        var pb: [640]u8 = undefined;
        const rel = std.fmt.bufPrint(&pb, "/sys/fs/cgroup{s}/", .{p}) catch return null;
        return readAt(g.root, rel, name, b);
    }

    /// memory.min and memory.low are ours to write.
    pub fn writable(g: *const Cg) bool {
        var pb: [700]u8 = undefined;
        for ([_][]const u8{ "memory.min", "memory.low" }) |n| {
            const f = full(&pb, g.root, g.path(), n) orelse return false;
            if (c.access(f, 2) != 0) return false; // W_OK
        }
        return true;
    }

    /// No process but `pid` in it (a floor on a shared cgroup protects the others' pages).
    pub fn sole(g: *const Cg, pid: i64) bool {
        var b: [256]u8 = undefined;
        const t = g.read(g.path(), "cgroup.procs", &b) orelse return false;
        var it = std.mem.tokenizeAny(u8, t, " \n");
        var n: usize = 0;
        while (it.next()) |w| : (n += 1) if ((std.fmt.parseInt(i64, w, 10) catch -1) != pid) return false;
        return n == 1;
    }

    /// Set memory.low and memory.min to `bytes` (0 lifts the floor).
    pub fn setFloor(g: *const Cg, bytes: u64) bool {
        var nb: [24]u8 = undefined;
        const v = std.fmt.bufPrint(&nb, "{d}", .{bytes}) catch unreachable;
        var ok = true;
        for ([_][]const u8{ "memory.low", "memory.min" }) |n| ok = write(g.root, g.path(), n, v) and ok;
        return ok;
    }

    /// File pages charged to us (memory.stat "file").
    pub fn fileCharge(g: *const Cg) ?u64 {
        return g.stat(g.path(), "file ");
    }

    /// A memory.stat line's value; `key` ends in its space.
    fn stat(g: *const Cg, p: []const u8, key: []const u8) ?u64 {
        var b: [8192]u8 = undefined;
        const t = g.read(p, "memory.stat", &b) orelse return null;
        var lines = std.mem.splitScalar(u8, t, '\n');
        while (lines.next()) |l| if (std.mem.startsWith(u8, l, key)) return std.fmt.parseInt(u64, l[key.len..], 10) catch null;
        return null;
    }
};

fn full(pb: []u8, root: []const u8, p: []const u8, name: []const u8) ?[*:0]const u8 {
    return (std.fmt.bufPrintSentinel(pb, "{s}/sys/fs/cgroup{s}/{s}", .{ root, p, name }, 0) catch return null).ptr;
}

fn readAt(root: []const u8, rel: []const u8, name: []const u8, b: []u8) ?[]const u8 {
    var pb: [700]u8 = undefined;
    const f = std.fmt.bufPrintSentinel(&pb, "{s}{s}{s}", .{ root, rel, name }, 0) catch return null;
    const fd = c.open(f, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
    if (fd < 0) return null;
    defer _ = c.close(fd);
    var n: usize = 0;
    while (n < b.len) {
        const r = c.read(fd, b[n..].ptr, b.len - n);
        if (r <= 0) break;
        n += @intCast(r);
    }
    return b[0..n];
}

fn write(root: []const u8, p: []const u8, name: []const u8, v: []const u8) bool {
    var pb: [700]u8 = undefined;
    const fd = c.open(full(&pb, root, p, name) orelse return false, .{ .ACCMODE = .WRONLY, .CLOEXEC = true, .TRUNC = true });
    if (fd < 0) return false;
    defer _ = c.close(fd);
    return c.write(fd, v.ptr, v.len) == @as(isize, @intCast(v.len));
}

test {
    _ = @import("cgroup_test.zig");
    _ = @import("resid_test.zig");
}
