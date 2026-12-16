//! Local facts for the runtime block (sys_prompt.zig): the machine, read once at serve
//! start, and the local time zone. Nothing here leaves the machine but in the prompt.
const std = @import("std");
const builtin = @import("builtin");
const os = @import("../sys/os.zig");
const perf_env = @import("../cli/perf_env.zig");
const Zone = @import("sys_prompt.zig").Zone;

/// The GPU serve runs on, if any: its name and total VRAM.
pub const Gpu = struct { name: []const u8, vram: u64 };

/// "NVIDIA GeForce RTX 3070 Ti (8 GB VRAM); AMD Ryzen 7 5800X (16 threads); 31 GB RAM; CachyOS (Linux 7.3.7)".
pub fn machine(a: std.mem.Allocator, io: std.Io, gpu: ?Gpu) ![]const u8 {
    var parts: std.ArrayList([]const u8) = .empty;
    if (gpu) |g| try parts.append(a, try std.fmt.allocPrint(a, "{s} ({d} GB VRAM)", .{ g.name, gb(g.vram) })) else try parts.append(a, "no GPU in use");
    var buf: [256]u8 = undefined;
    const cpu = if (builtin.os.tag == .linux) perf_env.cpuName(a, io) else os.sysctlStr("machdep.cpu.brand_string", &buf) orelse "";
    const threads = std.Thread.getCpuCount() catch 0;
    if (cpu.len > 0) try parts.append(a, try std.fmt.allocPrint(a, "{s} ({d} threads)", .{ try a.dupe(u8, cpu), threads }));
    const ram = if (builtin.os.tag == .linux or builtin.os.tag.isDarwin()) perf_env.mem(io)[0] else 0;
    if (ram > 0) try parts.append(a, try std.fmt.allocPrint(a, "{d} GB RAM", .{gb(ram)}));
    try parts.append(a, try osName(a, io));
    return std.mem.join(a, "; ", parts.items);
}

fn gb(b: u64) u64 {
    return (b + (512 << 20)) >> 30;
}

fn osName(a: std.mem.Allocator, io: std.Io) ![]const u8 {
    var buf: [256]u8 = undefined;
    if (builtin.os.tag.isDarwin()) return std.fmt.allocPrint(a, "macOS {s}", .{os.sysctlStr("kern.osproductversion", &buf) orelse ""});
    if (builtin.os.tag != .linux) return @tagName(builtin.os.tag);
    const kernel = perf_env.line(a, io, "/proc/sys/kernel/osrelease");
    var rb: [4096]u8 = undefined;
    const rel = perf_env.read(io, "/etc/os-release", &rb);
    var it = std.mem.splitScalar(u8, rel, '\n');
    const pretty = while (it.next()) |l| (if (std.mem.startsWith(u8, l, "PRETTY_NAME=")) break std.mem.trim(u8, l[12..], "\"") else {}) else "";
    if (pretty.len == 0) return std.fmt.allocPrint(a, "Linux {s}", .{kernel});
    return std.fmt.allocPrint(a, "{s} (Linux {s})", .{ pretty, kernel });
}

const Tm = @import("../sys/pc.zig").Tm;
const localtime_r = @import("../sys/pc.zig").localtime_r;

/// The local zone at `ms` (UTC where libc has no localtime_r). Strings live in `a`.
pub fn zone(a: std.mem.Allocator, ms: i64) Zone {
    if (builtin.os.tag == .windows) return .{};
    var tm: Tm = undefined;
    const s: i64 = @divFloor(ms, 1000);
    if (localtime_r(&s, &tm) == null) return .{};
    const abbr = if (tm.zone) |z| a.dupe(u8, std.mem.span(z)) catch "" else "";
    return .{ .offset_s = @intCast(tm.gmtoff), .abbr = abbr, .name = ianaName(a) };
}

/// TZ, else where /etc/localtime points (".../zoneinfo/America/New_York"); "" if neither.
fn ianaName(a: std.mem.Allocator) []const u8 {
    if (std.c.getenv("TZ")) |t| {
        const v = std.mem.trimStart(u8, std.mem.span(t), ":");
        if (std.mem.indexOf(u8, v, "/") != null and !std.mem.startsWith(u8, v, "/")) return a.dupe(u8, v) catch "";
    }
    var buf: [512]u8 = undefined;
    const n = std.c.readlink("/etc/localtime", &buf, buf.len);
    if (n <= 0) return "";
    const p = buf[0..@intCast(n)];
    const at = std.mem.indexOf(u8, p, "zoneinfo/") orelse return "";
    return a.dupe(u8, p[at + 9 ..]) catch "";
}

test "machine and zone describe this computer" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const m = try machine(a, std.testing.io, .{ .name = "Test GPU", .vram = 8 << 30 });
    try std.testing.expect(std.mem.startsWith(u8, m, "Test GPU (8 GB VRAM); "));
    try std.testing.expect(std.mem.startsWith(u8, try machine(a, std.testing.io, null), "no GPU in use"));
    const z = zone(a, 1796756580_000);
    try std.testing.expect(z.offset_s > -14 * 3600 and z.offset_s < 15 * 3600);
}
