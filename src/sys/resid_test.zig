//! A cgroup floor keeps a file's page cache resident under pressure (the mechanism only:
//! the pressure is a cgroup limit, as unprivileged as it gets; system-wide pressure also
//! needs floors on the slices above). Skips without a delegated systemd user scope.
const std = @import("std");
const vmem = @import("vmem.zig");
const libc = @import("pc.zig").c;
const linux = std.os.linux;
const t = std.testing;
const psi = @import("../gov/psi.zig");
const cgroup = @import("cgroup.zig");
const testkit = @import("../testkit.zig");

const MiB = 1 << 20;
const file_len = 256 * MiB;

test "cgroup floor: a file's cached pages survive a hog that evicts them without it" {
    if (@import("builtin").os.tag != .linux or libc.getenv("ZINC_TEST_NO_CGROUP") != null or libc.getenv("ZINC_OOM_TESTS") == null) return error.SkipZigTest; // a real OOM kill: final gate only
    // the floor only guards against the box's own limit: global reclaim ignores it (no floors
    // above), so on a machine already short of memory the result means nothing
    if (globalPressure()) |why| return testkit.skip("{s} before the test", .{why});
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    // a delegated scope: zn-test-<pid>, held by a sleep
    var nb: [64]u8 = undefined;
    const unit = try std.fmt.bufPrint(&nb, "--unit=zn-resid-test-{d}", .{libc.getpid()});
    var sleep = std.process.spawn(t.io, .{ .argv = &.{ "systemd-run", "--user", "--scope", "--quiet", "-p", "Delegate=yes", unit, "--", "sleep", "120" }, .stdin = .ignore, .stdout = .ignore, .stderr = .ignore }) catch return error.SkipZigTest;
    defer sleep.kill(t.io);
    var db: [512]u8 = undefined;
    const d = scopeDir(&db, sleep.id) orelse return error.SkipZigTest;
    defer for ([_][]const u8{ "box/a", "box/b", "box/mid/a", "box/mid", "box", "idle" }) |s| rmdir(d, s);
    var pid_b: [16]u8 = undefined;
    const sleep_pid = try std.fmt.bufPrint(&pid_b, "{d}", .{@import("win_proc.zig").pidOf(sleep.id.?)});
    // no process may stay in a cgroup that hands controllers down
    const ok = mk(d, "idle") and put(d, "idle/cgroup.procs", sleep_pid) and put(d, "cgroup.subtree_control", "+memory") and
        mk(d, "box") and put(d, "box/cgroup.subtree_control", "+memory") and put(d, "box/memory.max", "402653184") and
        put(d, "box/memory.swap.max", "0") and mk(d, "box/a") and mk(d, "box/b") and
        mk(d, "box/mid") and put(d, "box/mid/cgroup.subtree_control", "+memory") and mk(d, "box/mid/a");
    if (!ok) return error.SkipZigTest;

    const f = try tmp.dir.createFile(t.io, "experts", .{ .read = true });
    defer f.close(t.io);
    const zeros: [MiB]u8 = @splat(0x5a);
    for (0..file_len / MiB) |_| try f.writeStreamingAll(t.io, &zeros);
    _ = linux.fsync(f.handle);
    const map = try vmem.mmap(null, file_len, .{ .READ = true }, .{ .TYPE = .SHARED }, f.handle, 0);
    defer vmem.munmap(map);

    // without a floor the hog pushes the file out; with one the file stays; a floor under a
    // level that grants none does nothing (resid.zig's ancestor rule)
    const without = try round(d, "box/a", f.handle, map, 0) orelse return error.SkipZigTest;
    const with = try round(d, "box/a", f.handle, map, 320 * MiB) orelse return error.SkipZigTest;
    const nested = try round(d, "box/mid/a", f.handle, map, 320 * MiB) orelse return error.SkipZigTest;
    try t.expect(without < 0.6);
    if (with <= 0.95) if (globalPressure()) |why| return testkit.skip("{s}: global reclaim took the floored pages", .{why});
    try t.expect(with > 0.95);
    try t.expect(nested < 0.6);
}

/// The fraction of the file resident after a reader in `sub` caches it and a hog in box/b runs.
fn round(d: []const u8, sub: []const u8, fd: std.posix.fd_t, map: []const u8, floor: u64) !?f64 {
    var pb: [600]u8 = undefined;
    const g = cgroup.Cg.at("", try std.fmt.bufPrint(&pb, "{s}/{s}", .{ d["/sys/fs/cgroup".len..], sub })).?;
    var ab: [600]u8 = undefined;
    var bb: [600]u8 = undefined;
    const a = try std.fmt.bufPrintSentinel(&ab, "{s}/{s}/cgroup.procs", .{ d, sub }, 0);
    const b = try std.fmt.bufPrintSentinel(&bb, "{s}/box/b/cgroup.procs", .{d}, 0);
    if (!g.setFloor(floor)) return null;
    _ = linux.fadvise(fd, 0, 0, 4); // DONTNEED: uncached, so the reader is charged
    if (!inChild(a, fd, reader)) return null;
    if (resident(map) < 0.95) return null; // the reader could not cache it all
    _ = inChild(b, fd, hog); // with the floor the hog is OOM-killed: fine
    return resident(map);
}

/// Why global reclaim may be running (MemAvailable under 2 GiB, or memory PSI), or null.
fn globalPressure() ?[]const u8 {
    var b: [4096]u8 = undefined;
    const m = psi.meminfo(slurp("/proc/meminfo", &b)) orelse return null;
    if (m.avail < 2 << 30) return "MemAvailable under 2 GiB";
    const p = psi.psi(slurp("/proc/pressure/memory", &b)) orelse return null;
    if (p.some10 > 1) return "memory pressure (PSI some avg10 > 1%)";
    return null;
}

fn slurp(path: [*:0]const u8, b: []u8) []const u8 {
    const fd = std.c.open(path, .{ .ACCMODE = .RDONLY });
    if (fd < 0) return "";
    defer _ = std.c.close(fd);
    return b[0..@intCast(@max(std.c.read(fd, b.ptr, b.len), 0))];
}

fn reader(fd: std.posix.fd_t) void {
    var buf: [64 << 10]u8 = undefined;
    var off: i64 = 0;
    while (off < file_len) : (off += buf.len) _ = linux.pread(fd, &buf, buf.len, off);
}

fn hog(_: std.posix.fd_t) void {
    const len = 320 * MiB;
    const p = linux.mmap(null, len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    if (linux.errno(p) != .SUCCESS) return;
    const m: [*]volatile u8 = @ptrFromInt(p);
    var i: usize = 0;
    while (i < len) : (i += 4096) m[i] = 1;
}

/// Fork, join cgroup `procs`, run `work`, exit; whether it joined (raw syscalls only).
fn inChild(procs: [*:0]const u8, fd: std.posix.fd_t, comptime work: fn (std.posix.fd_t) void) bool {
    const pid: i32 = @intCast(@as(isize, @bitCast(linux.fork())));
    if (pid == 0) {
        const cfd: i32 = @intCast(@as(isize, @bitCast(linux.open(procs, .{ .ACCMODE = .WRONLY }, 0))));
        if (cfd < 0 or @as(isize, @bitCast(linux.write(cfd, "0", 1))) != 1) linux.exit(3); // "0": this process
        work(fd);
        linux.exit(0);
    }
    if (pid < 0) return false;
    var st: i32 = 0;
    _ = linux.waitpid(pid, &st, 0);
    const s: u32 = @bitCast(st);
    return !(linux.W.IFEXITED(s) and linux.W.EXITSTATUS(s) == 3);
}

fn resident(map: []const u8) f64 {
    var vec: [file_len / 4096]u8 = undefined;
    if (linux.errno(linux.mincore(@constCast(map.ptr), map.len, &vec)) != .SUCCESS) return 0;
    var n: usize = 0;
    for (vec) |v| n += v & 1;
    return @as(f64, @floatFromInt(n)) / vec.len;
}

/// The delegated scope's directory once the sleep is in it (null: no delegation here).
fn scopeDir(buf: []u8, pid: ?libc.pid_t) ?[]const u8 {
    var pb: [64]u8 = undefined;
    const p = std.fmt.bufPrintSentinel(&pb, "/proc/{d}/cgroup", .{pid orelse return null}, 0) catch return null;
    for (0..60) |_| { // systemd-run execs sleep once the scope exists
        var b: [512]u8 = undefined;
        const fd = libc.open(p, .{ .ACCMODE = .RDONLY });
        if (fd < 0) return null;
        const n = libc.read(fd, &b, b.len);
        _ = libc.close(fd);
        const cg = psi.cgroupDir(b[0..@intCast(@max(n, 0))]) orelse return null;
        if (std.mem.indexOf(u8, cg, "zn-resid-test") != null) return std.fmt.bufPrint(buf, "/sys/fs/cgroup{s}", .{cg}) catch null;
        var ts: linux.timespec = .{ .sec = 0, .nsec = 50_000_000 };
        _ = linux.nanosleep(&ts, null);
    }
    return null;
}

fn mk(d: []const u8, sub: []const u8) bool {
    var b: [600]u8 = undefined;
    const p = std.fmt.bufPrintSentinel(&b, "{s}/{s}", .{ d, sub }, 0) catch return false;
    return libc.mkdir(p, 0o755) == 0;
}

fn rmdir(d: []const u8, sub: []const u8) void {
    var b: [600]u8 = undefined;
    const p = std.fmt.bufPrintSentinel(&b, "{s}/{s}", .{ d, sub }, 0) catch return;
    _ = libc.rmdir(p);
}

fn put(d: []const u8, sub: []const u8, v: []const u8) bool {
    var b: [600]u8 = undefined;
    const p = std.fmt.bufPrintSentinel(&b, "{s}/{s}", .{ d, sub }, 0) catch return false;
    const fd = libc.open(p, .{ .ACCMODE = .WRONLY, .CLOEXEC = true });
    if (fd < 0) return false;
    defer _ = libc.close(fd);
    return libc.write(fd, v.ptr, v.len) == @as(isize, @intCast(v.len));
}
