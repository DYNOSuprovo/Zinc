//! Restore time of saved conversations (engine/conv_file.zig) at 8K/32K/128K tokens, in
//! the real model's shapes (10 attention layers of 2 KV heads x 256, index keys of 128
//! per 4 tokens, 30 GDN layers): synthetic files, cold (evicted from the page cache)
//! and warm, against re-prefill at a given rate. `zig build bench-conv -- [DIR] [TOK/S]`
const std = @import("std");
const libc = @import("sys/pc.zig").c;
const conv_file = @import("engine/conv_file.zig");
const Store = @import("engine/conv_store.zig").Store;
const linux = std.os.linux;

const attn_layers = 10;
const gdn_layers = 30;
const gdn_bytes = (32 * 128 * 128 + 3 * 8192) * 4; // recurrent memory and conv history
const rows = 256; // per page

const Codec = struct { name: []const u8, kv_row: usize };
const codecs = [_]Codec{ .{ .name = "bf16", .kv_row = 2 * 256 * 2 }, .{ .name = "nvfp4", .kv_row = 2 * 144 } };
const group_row = 128 * 4;

fn fileBytes(c: Codec, n: usize) u64 {
    return gdn_layers * gdn_bytes + attn_layers * (2 * n * c.kv_row + n / 4 * group_row);
}

fn write(io: std.Io, a: std.mem.Allocator, path: []const u8, size: u64) !void {
    const f = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer f.close(io);
    const buf = try a.alloc(u8, 8 << 20);
    defer a.free(buf);
    var rng = std.Random.DefaultPrng.init(1);
    rng.random().bytes(buf); // incompressible
    var at: u64 = 0;
    while (at < size) : (at += buf.len) try f.writePositionalAll(io, buf[0..@intCast(@min(buf.len, size - at))], at);
    try f.sync(io);
    _ = linux.fadvise(f.handle, 0, 0, linux.POSIX_FADV.DONTNEED);
}

/// Read as conv_file.load does: fresh pages per table, filled through Source.
fn restore(io: std.Io, a: std.mem.Allocator, path: []const u8, c: Codec, n: usize) !u64 {
    const t0 = std.Io.Timestamp.now(io, .awake).nanoseconds;
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    _ = linux.fadvise(f.handle, 0, 0, linux.POSIX_FADV.SEQUENTIAL);
    const buf = try a.alloc(u8, 8 << 20);
    defer a.free(buf);
    var src: conv_file.Source = .{ .f = f, .io = io, .buf = buf, .size = (try f.stat(io)).size };
    var pages: std.ArrayList([]u8) = .empty;
    defer {
        for (pages.items) |p| std.heap.page_allocator.free(p);
        pages.deinit(a);
    }
    const g = try std.heap.page_allocator.alloc(u8, gdn_bytes);
    defer std.heap.page_allocator.free(g);
    for (0..gdn_layers) |_| try src.get(g);
    for (0..attn_layers) |_| {
        for ([_]usize{ c.kv_row, c.kv_row, group_row }, [_]usize{ n, n, n / 4 }) |rb, count| {
            var left = count;
            while (left > 0) : (left -|= rows) {
                const p = try std.heap.page_allocator.alloc(u8, rb * rows);
                errdefer std.heap.page_allocator.free(p);
                try pages.append(a, p);
                try src.get(p[0 .. rb * @min(rows, left)]);
            }
        }
    }
    return @intCast(std.Io.Timestamp.now(io, .awake).nanoseconds - t0);
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const a = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const home = @import("config.zig").homeDir();
    const dir = if (args.len > 1) args[1] else try std.fmt.allocPrint(a, "{s}/.zinc/cache/conv-bench", .{home});
    const rate: f64 = if (args.len > 2) try std.fmt.parseFloat(f64, args[2]) else 245;
    _ = Store.init(io, a, dir, 0, 0); // makes the directory, uncompressed on btrfs
    const path = try std.fmt.allocPrint(a, "{s}/bench.conv", .{dir});
    var out_buf: [512]u8 = undefined;
    var w = std.Io.File.stdout().writer(io, &out_buf);
    const out = &w.interface;
    try out.print("tokens codec    MiB   cold s  warm s  cold GB/s  re-prefill s (at {d:.0} tok/s)\n", .{rate});
    for ([_]usize{ 8192, 32768, 131072 }) |n| for (codecs) |c| {
        const size = fileBytes(c, n);
        try write(io, a, path, size);
        const cold = try restore(io, a, path, c, n);
        const warm = try restore(io, a, path, c, n);
        const s = struct {
            fn s(ns: u64) f64 {
                return @as(f64, @floatFromInt(ns)) / 1e9;
            }
        }.s;
        try out.print("{d:>6} {s:<6} {d:>6} {d:>8.3} {d:>7.3} {d:>10.2} {d:>13.0}\n", .{ n, c.name, size >> 20, s(cold), s(warm), @as(f64, @floatFromInt(size)) / 1e9 / s(cold), @as(f64, @floatFromInt(n)) / rate });
        try out.flush();
        std.Io.Dir.cwd().deleteFile(io, path) catch {};
    };
    std.Io.Dir.cwd().deleteDir(io, dir) catch {};
}
