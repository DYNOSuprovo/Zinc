//! How the experts stay in RAM, best first, none needing root: mlock (if RLIMIT_MEMLOCK
//! allows), a cgroup floor (our own cgroup, or a systemd user scope zn re-runs in), a copy
//! into anonymous memory (swappable under extreme pressure), else file-mapped.
const std = @import("std");
const libc = @import("pc.zig").c;
const cgroup = @import("cgroup.zig");

pub const Route = enum { lock, floor_here, rescope, copy, mapped };

pub const Facts = struct {
    lock: bool = false, // the memlock limit covers the file
    need: u64 = 0, // the floor wanted: experts + margin
    here_ok: bool = false, // our cgroup is writable and holds only zn
    here_floor: u64 = 0, // what our cgroup's ancestors grant
    scope_ok: bool = false, // systemd-run --user works, not re-run yet
    scope_floor: u64 = 0, // what a user scope's ancestors would grant
    copy: bool = false, // the copy fits in RAM
};

pub fn route(f: Facts) Route {
    if (f.lock) return .lock;
    if (f.here_ok and f.here_floor >= f.need) return .floor_here;
    if (f.scope_ok and f.scope_floor >= f.need) return .rescope;
    return if (f.copy) .copy else .mapped;
}

/// Margin over the experts: zn's own anonymous memory shares the floor.
pub const margin: u64 = 4 << 30;

pub fn need(file: u64) u64 {
    return file + margin;
}

/// The memlock limit covers `bytes` (root has no limit that matters).
pub fn lockFits(bytes: u64) bool {
    if (@import("builtin").os.tag != .linux) return false;
    if (libc.geteuid() == 0) return true;
    var lim: libc.rlimit = undefined;
    return libc.getrlimit(.MEMLOCK, &lim) == 0 and lim.cur >= bytes;
}

/// The user manager's cgroup ("/user.slice/user-1000.slice/user@1000.service") from ours,
/// or the usual place when we are outside it (an ssh session).
pub fn userManager(buf: []u8, own: []const u8, uid: u32) []const u8 {
    if (std.mem.indexOf(u8, own, "/user@")) |i| if (std.mem.indexOfScalarPos(u8, own, i + 1, '/')) |end| return own[0..end] else return own;
    return std.fmt.bufPrint(buf, "/user.slice/user-{d}.slice/user@{d}.service", .{ uid, uid }) catch "";
}

/// What a `systemd-run --user --scope` scope (it lands in app.slice) would be granted.
pub fn scopeFloor(g: *const cgroup.Cg, uid: u32) u64 {
    var mb: [256]u8 = undefined;
    var pb: [320]u8 = undefined;
    const p = std.fmt.bufPrint(&pb, "{s}/app.slice/x.scope", .{userManager(&mb, g.path(), uid)}) catch return 0;
    return g.ancestorFloor(p);
}

/// The levels above a user scope whose floor is short of `need`, space-separated names.
pub fn shortLevels(g: *const cgroup.Cg, uid: u32, need_b: u64, buf: []u8) []const u8 {
    var mb: [256]u8 = undefined;
    var pb: [320]u8 = undefined;
    const p = std.fmt.bufPrint(&pb, "{s}/app.slice", .{userManager(&mb, g.path(), uid)}) catch return "";
    var w: std.Io.Writer = .fixed(buf);
    var i: usize = 1;
    while (i <= p.len) {
        const end = std.mem.indexOfScalarPos(u8, p, i, '/') orelse p.len;
        if (levelShort(g, p[0..end], need_b)) w.print("{s}{s}", .{ if (w.end > 0) " " else "", p[i..end] }) catch break;
        i = end + 1;
    }
    return w.buffered();
}

fn levelShort(g: *const cgroup.Cg, p: []const u8, need_b: u64) bool {
    return @max(g.num(p, "memory.min") orelse 0, g.num(p, "memory.low") orelse 0) < need_b;
}

/// Our own cgroup's facts: writable and ours alone, and the ancestors' floor.
pub fn here(g: *const cgroup.Cg, f: *Facts) void {
    f.here_ok = g.writable() and g.sole(libc.getpid());
    f.here_floor = g.ancestorFloor(g.path());
}

test "route: best method first" {
    const t = std.testing;
    const n: u64 = 17 << 30;
    try t.expectEqual(Route.lock, route(.{ .lock = true, .need = n, .copy = true }));
    try t.expectEqual(Route.floor_here, route(.{ .need = n, .here_ok = true, .here_floor = n, .scope_ok = true, .scope_floor = n }));
    // a writable cgroup whose ancestors grant nothing protects nothing
    try t.expectEqual(Route.copy, route(.{ .need = n, .here_ok = true, .here_floor = 0, .copy = true }));
    try t.expectEqual(Route.rescope, route(.{ .need = n, .here_floor = n, .scope_ok = true, .scope_floor = std.math.maxInt(u64) }));
    try t.expectEqual(Route.copy, route(.{ .need = n, .scope_ok = true, .scope_floor = n - 1, .copy = true }));
    try t.expectEqual(Route.mapped, route(.{ .need = n }));
}

test "user manager from our cgroup" {
    const t = std.testing;
    var b: [128]u8 = undefined;
    try t.expectEqualStrings("/user.slice/user-1000.slice/user@1000.service", userManager(&b, "/user.slice/user-1000.slice/user@1000.service/app.slice/a.scope", 1000));
    try t.expectEqualStrings("/user.slice/user-7.slice/user@7.service", userManager(&b, "/user.slice/user-7.slice/session-3.scope", 7));
}
