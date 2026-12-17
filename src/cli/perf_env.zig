//! Machine facts for `zn bench model`: /proc and /sys (sysctl on macOS), read soft (missing: 0 or "").
const std = @import("std");
const os = @import("../sys/os.zig");
const vmem = @import("../sys/vmem.zig");
const libc = @import("../sys/pc.zig").c;

pub const Proc = struct { name: []const u8 = "", pid: u32 = 0, rss_mib: u64 = 0 };

/// Counters read before and after the measured window.
pub const Counters = struct {
    majflt: u64 = 0, // ours, file-backed too (the PLE rows are read from disk by design)
    swap_pages: u64 = 0, // pswpin + pswpout
    swap_out: u64 = 0, // pswpout: our cgroup's, else the system's
    anon_refault: u64 = 0, // anonymous pages faulted back in: our cgroup's, else the system's

    pub fn now(io: std.Io) Counters {
        if (os.macMem()) |m| return .{ .majflt = majflt(), .swap_pages = m.swapins + m.swapouts, .swap_out = m.swapouts };
        var buf: [16384]u8 = undefined;
        const vm = read(io, "/proc/vmstat", &buf);
        var c: Counters = .{ .majflt = majflt(), .swap_pages = field(vm, "pswpin ") + field(vm, "pswpout "), .swap_out = field(vm, "pswpout ") };
        c.anon_refault = field(vm, "workingset_refault_anon ");
        var cb: [512]u8 = undefined;
        const cg = std.mem.trimEnd(u8, read(io, "/proc/self/cgroup", &cb), "\n");
        if (std.mem.startsWith(u8, cg, "0::/")) {
            var pb: [600]u8 = undefined;
            const p = std.fmt.bufPrint(&pb, "/sys/fs/cgroup{s}/memory.stat", .{cg[3..]}) catch return c;
            var mb: [8192]u8 = undefined;
            const ms = read(io, p, &mb);
            if (std.mem.indexOf(u8, ms, "workingset_refault_anon ") != null) c.anon_refault = field(ms, "workingset_refault_anon ");
            // (other jobs' swapping is load, not this run's pages)
            if (std.mem.indexOf(u8, ms, "\npswpout ") != null) c.swap_out = field(ms, "pswpout ");
        }
        return c;
    }
};

fn majflt() u64 {
    if (!os.linux and !os.darwin) return 0;
    return @intCast(std.posix.getrusage(std.posix.rusage.SELF).majflt);
}

/// Fault every page of `b` in (MADV_POPULATE_READ, else a read a page).
pub fn populate(b: []const u8) void {
    if (b.len == 0) return;
    const page = std.heap.pageSize();
    const start = std.mem.alignBackward(usize, @intFromPtr(b.ptr), page);
    const p: [*]align(std.heap.page_size_min) u8 = @ptrFromInt(start);
    if (vmem.madvise(p, @intFromPtr(b.ptr) + b.len - start, 22)) |_| return else |_| {}
    var sum: u8 = 0;
    var i: usize = 0;
    while (i < b.len) : (i += page) sum +%= @as(*const volatile u8, &b[i]).*;
    std.mem.doNotOptimizeAway(sum);
}

pub fn read(io: std.Io, path: []const u8, buf: []u8) []const u8 {
    return std.Io.Dir.cwd().readFile(io, path, buf) catch "";
}

/// The number after `key` at a line start ("MemTotal:", "pswpin ").
pub fn field(body: []const u8, key: []const u8) u64 {
    var lines = std.mem.splitScalar(u8, body, '\n');
    while (lines.next()) |l| {
        if (!std.mem.startsWith(u8, l, key)) continue;
        var it = std.mem.tokenizeAny(u8, l[key.len..], " \t");
        return std.fmt.parseInt(u64, it.next() orelse return 0, 10) catch 0;
    }
    return 0;
}

/// The text after "key: " on its line ("model name").
pub fn text(a: std.mem.Allocator, body: []const u8, key: []const u8) []const u8 {
    var lines = std.mem.splitScalar(u8, body, '\n');
    while (lines.next()) |l| {
        if (!std.mem.startsWith(u8, l, key)) continue;
        const c = std.mem.indexOfScalar(u8, l, ':') orelse continue;
        return a.dupe(u8, std.mem.trim(u8, l[c + 1 ..], " \t")) catch "";
    }
    return "";
}

pub fn line(a: std.mem.Allocator, io: std.Io, path: []const u8) []const u8 {
    var buf: [256]u8 = undefined;
    return a.dupe(u8, std.mem.trim(u8, read(io, path, &buf), " \n")) catch "";
}

/// 1-minute load average.
pub fn load1(io: std.Io) f64 {
    if (os.darwin) {
        var l: [1]f64 = .{0};
        return if (getloadavg(&l, 1) == 1) l[0] else 0;
    }
    var buf: [128]u8 = undefined;
    var it = std.mem.tokenizeScalar(u8, read(io, "/proc/loadavg", &buf), ' ');
    return std.fmt.parseFloat(f64, it.next() orelse return 0) catch 0;
}

extern "c" fn getloadavg(out: [*]f64, n: c_int) c_int;

pub fn hostName(a: std.mem.Allocator, io: std.Io) []const u8 {
    if (!os.darwin) return line(a, io, "/proc/sys/kernel/hostname");
    var buf: [256]u8 = @splat(0);
    if (std.c.gethostname(&buf, buf.len - 1) != 0) return "";
    return a.dupe(u8, std.mem.sliceTo(&buf, 0)) catch "";
}

pub fn cpuName(a: std.mem.Allocator, io: std.Io) []const u8 {
    var buf: [8192]u8 = undefined;
    if (os.darwin) return a.dupe(u8, os.sysctlStr("machdep.cpu.brand_string", &buf) orelse "") catch "";
    return text(a, read(io, "/proc/cpuinfo", &buf), "model name");
}

/// MemTotal, MemAvailable, SwapTotal, SwapFree in bytes.
pub fn mem(io: std.Io) [4]u64 {
    if (os.macMem()) |m| return .{ m.total, m.avail, m.swap_total, m.swap_total -| m.swap_used };
    var buf: [8192]u8 = undefined;
    const t = read(io, "/proc/meminfo", &buf);
    return .{ field(t, "MemTotal:") << 10, field(t, "MemAvailable:") << 10, field(t, "SwapTotal:") << 10, field(t, "SwapFree:") << 10 };
}

/// The `n` other processes holding the most RAM.
pub fn topRss(a: std.mem.Allocator, io: std.Io, n: usize) []Proc {
    var all: std.ArrayList(Proc) = .empty;
    const self: u32 = @intCast(libc.getpid());
    if (os.darwin) return biggest(macAll(a, self), n);
    var d = std.Io.Dir.cwd().openDir(io, "/proc", .{ .iterate = true }) catch return &.{};
    defer d.close(io);
    var it = d.iterate();
    while (it.next(io) catch null) |e| {
        const pid = std.fmt.parseInt(u32, e.name, 10) catch continue;
        if (pid == self) continue;
        var pb: [64]u8 = undefined;
        const path = std.fmt.bufPrint(&pb, "/proc/{d}/status", .{pid}) catch continue;
        var buf: [4096]u8 = undefined;
        const st = read(io, path, &buf);
        const rss = field(st, "VmRSS:") >> 10;
        if (rss == 0) continue;
        all.append(a, .{ .name = text(a, st, "Name"), .pid = pid, .rss_mib = rss }) catch break;
    }
    return biggest(all.items, n);
}

fn biggest(all: []Proc, n: usize) []Proc {
    std.mem.sort(Proc, all, {}, struct {
        fn gt(_: void, x: Proc, y: Proc) bool {
            return x.rss_mib > y.rss_mib;
        }
    }.gt);
    return all[0..@min(n, all.len)];
}

/// macOS (libproc): the processes we may inspect, as topRss reads them from /proc.
fn macAll(a: std.mem.Allocator, self: u32) []Proc {
    const cap = 4096;
    const pid = a.alloc(c_int, cap) catch return &.{};
    const rss = a.alloc(u64, cap) catch return &.{};
    const name = a.alloc([32]u8, cap) catch return &.{};
    const got = os.macProcs(pid, rss, name);
    var all: std.ArrayList(Proc) = .empty;
    for (0..got) |i| {
        if (pid[i] <= 0 or @as(u32, @intCast(pid[i])) == self or rss[i] < 1 << 20) continue;
        const nm = a.dupe(u8, std.mem.sliceTo(&name[i], 0)) catch break;
        all.append(a, .{ .name = nm, .pid = @intCast(pid[i]), .rss_mib = rss[i] >> 20 }) catch break;
    }
    return all.items;
}

/// A name with a secret word between its underscores (ZINC_API_KEY, HF_TOKEN): never saved to
/// history. Whole words only, so tuning names like ZINC_GPU_PASSES or ZINC_VRAM_KEEP stay.
pub fn secretName(name: []const u8) bool {
    const words = [_][]const u8{ "KEY", "KEYS", "APIKEY", "TOKEN", "TOKENS", "SECRET", "SECRETS", "PASS", "PASSWD", "PASSWORD", "AUTH", "CRED", "CREDS", "CREDENTIAL", "CREDENTIALS", "COOKIE", "COOKIES", "BEARER" };
    var it = std.mem.splitScalar(u8, name, '_');
    while (it.next()) |w| for (words) |x| if (std.ascii.eqlIgnoreCase(w, x)) return true;
    return false;
}

/// A value with credentials in a URL (scheme://user:pass@host).
pub fn urlCredentials(v: []const u8) bool {
    var rest = v;
    while (std.mem.indexOf(u8, rest, "://")) |i| {
        rest = rest[i + 3 ..];
        const end = std.mem.indexOfAny(u8, rest, "/?# ,;") orelse rest.len;
        if (std.mem.indexOfScalar(u8, rest[0..end], '@') != null) return true;
    }
    return false;
}

/// `NAME=value` of every ZINC_* variable set (secret-looking names left out): they change what is measured.
pub fn zincEnv(a: std.mem.Allocator) []const []const u8 {
    var l: std.ArrayList([]const u8) = .empty;
    var i: usize = 0;
    while (libc.environ[i]) |e| : (i += 1) {
        const s = std.mem.span(e);
        const name = s[0 .. std.mem.indexOfScalar(u8, s, '=') orelse s.len];
        const value = if (name.len < s.len) s[name.len + 1 ..] else "";
        if (std.mem.startsWith(u8, s, "ZINC_") and !secretName(name) and !urlCredentials(value)) l.append(a, s) catch break;
    }
    std.mem.sort([]const u8, l.items, {}, struct {
        fn lt(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.lt);
    return l.items;
}

test "secret-looking env names are not saved" {
    try std.testing.expect(secretName("ZINC_API_KEY"));
    try std.testing.expect(secretName("ZINC_hf_token"));
    try std.testing.expect(!secretName("ZINC_MLP_FORK"));
    try std.testing.expect(!secretName("ZINC_GPU_PASSES") and !secretName("ZINC_VRAM_KEEP") and !secretName("ZINC_KEEPALIVE"));
    try std.testing.expect(urlCredentials("https://u:p@host/x") and urlCredentials("a=1,http://tok@h"));
    try std.testing.expect(!urlCredentials("https://host/a@b") and !urlCredentials("8080"));
}

test "fields from proc text" {
    const t = "MemTotal:  100 kB\npswpin 7\npswpout 9\nmodel name\t: Ryzen 9\n";
    try std.testing.expectEqual(@as(u64, 100), field(t, "MemTotal:"));
    try std.testing.expectEqual(@as(u64, 16), field(t, "pswpin ") + field(t, "pswpout "));
    try std.testing.expectEqual(@as(u64, 0), field(t, "SwapFree:"));
    var a = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer a.deinit();
    try std.testing.expectEqualStrings("Ryzen 9", text(a.allocator(), t, "model name"));
    const top = topRss(a.allocator(), std.testing.io, 3);
    if (os.darwin) try std.testing.expect(top.len > 0 and top[0].rss_mib > 0 and top[0].name.len > 0);
    populate(try a.allocator().alloc(u8, 3 << 16));
}
