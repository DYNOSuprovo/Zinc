//! `ZINC_BENCH_DISK=DIR zn bench long`: what KV spilled to disk would cost. A 2 GiB file in
//! DIR, random 4 KiB O_DIRECT reads (a group's NVFP4 rows, 2368 bytes a layer, in a page),
//! one thread and eight: us a read, and ms a token if every selected group (512 a layer, 10
//! layers) came from disk.
const std = @import("std");
const c = std.c;

const size: usize = 2 << 30;
const page = 4096;

pub fn run(dir: []const u8, out: *std.Io.Writer) !void {
    if (comptime @import("builtin").os.tag != .linux) return out.writeAll("\nKV spill reads: Linux only (O_DIRECT)\n");
    return runLinux(dir, out);
}

fn runLinux(dir: []const u8, out: *std.Io.Writer) !void {
    var pbuf: [512]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&pbuf, "{s}/kv_spill.bin", .{dir}, 0);
    try fill(path);
    const fd = c.open(path, .{ .ACCMODE = .RDONLY, .DIRECT = true });
    if (fd < 0) return error.OpenFailed;
    defer _ = c.close(fd);
    try out.writeAll("\nKV spilled to disk (2 GiB file, random 4 KiB O_DIRECT reads)\n");
    for ([_]usize{ 1, 8 }) |th| {
        const n = 20000;
        var ts: [8]std.Thread = undefined;
        const t0 = now();
        for (ts[0..th], 0..) |*t, i| t.* = try std.Thread.spawn(.{}, reads, .{ fd, n / th, i });
        for (ts[0..th]) |t| t.join();
        const us = @as(f64, @floatFromInt(now() - t0)) / 1e3 / n;
        try out.print("  {d} thread(s): {d:.1} us a read; a token with all 5120 groups on disk {d:.1} ms ({d} failed)\n", .{ th, us, us * 5120 / 1e3, bad.swap(0, .monotonic) });
    }
}

fn now() u64 {
    var ts: c.timespec = undefined;
    _ = c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

/// The file with real bytes (a sparse one would read without the disk).
fn fill(path: [*:0]const u8) !void {
    const rd = c.open(path, .{ .ACCMODE = .RDONLY });
    if (rd >= 0) {
        const end = c.lseek(rd, 0, c.SEEK.END);
        _ = c.close(rd);
        if (end >= size) return;
    }
    const fd = c.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(c.mode_t, 0o644));
    if (fd < 0) return error.OpenFailed;
    defer _ = c.close(fd);
    var buf: [1 << 20]u8 = undefined;
    for (&buf, 0..) |*b, i| b.* = @truncate(i *% 2654435761);
    var w: usize = 0;
    while (w < size) : (w += buf.len) if (c.write(fd, &buf, buf.len) != buf.len) return error.WriteFailed;
}

var bad = std.atomic.Value(usize).init(0); // short or failed reads

fn reads(fd: c.fd_t, n: usize, seed: usize) void {
    var mem: ?*anyopaque = null;
    if (c.posix_memalign(&mem, page, page) != 0) return;
    defer c.free(mem);
    var prng = std.Random.DefaultPrng.init(seed + 1);
    const r = prng.random();
    for (0..n) |_| {
        const off: c.off_t = @intCast(r.uintLessThan(usize, size / page) * page);
        if (c.pread(fd, @ptrCast(mem.?), page, off) != page) _ = bad.fetchAdd(1, .monotonic);
    }
}
