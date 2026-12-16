//! Rows taken into the row cache give their file pages back (ple.dropRow, filemap.drop),
//! checked with mincore: a PLE table far larger than RAM must not push a mapped experts
//! file out of the page cache.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const testing = std.testing;
const ple = @import("ple.zig");
const Mat = @import("mat.zig").Mat;
const Checkpoint = @import("model.zig").Checkpoint;

extern "c" fn mincore(addr: *anyopaque, len: usize, vec: [*]u8) c_int;
extern "c" fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) c_int;

fn resident(b: []const u8) !usize {
    const page = std.heap.pageSize();
    const lo = @intFromPtr(b.ptr) & ~(page - 1);
    const n = (@intFromPtr(b.ptr) + b.len - lo + page - 1) / page;
    var vec: [64]u8 = undefined;
    if (mincore(@ptrFromInt(lo), n * page, &vec) != 0) return error.Mincore;
    var k: usize = 0;
    for (vec[0..n]) |v| k += v & 1;
    return k;
}

test "PLE rows copied into the cache leave the page cache (mincore); others stay" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    // a loaded machine may reclaim a page between the read and the check: that attempt is
    // retried; the drops themselves are checked right after (microseconds), hard
    for (0..5) |_| if (try attempt()) return;
    return @import("../testkit.zig").skip("page cache reclaimed under memory pressure in 5 attempts", .{});
}

/// False when a page was evicted before a drop (memory pressure).
fn attempt() !bool {
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const cols = 2048;
    const rows = 64; // 4 KB BF16 rows: a page each
    const data = try a.alloc(u8, rows * cols * 2);
    defer a.free(data);
    @memset(data, 0x3f);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "t.bin", .data = data });
    const path = try std.fmt.allocPrintSentinel(a, ".zig-cache/tmp/{s}/t.bin", .{tmp.sub_path}, 0);
    defer a.free(path);
    // start cold, read at random (as the table is): one small page cache folio a row
    const fd = libc.open(path, .{ .ACCMODE = .RDONLY });
    defer _ = libc.close(fd);
    _ = libc.fsync(fd); // clean pages, as a model file's (not sync(): every disk on a busy box)
    _ = posix_fadvise(fd, 0, 0, 4);
    var ck = Checkpoint.init(a);
    defer ck.deinit();
    const map = try ck.mapFile(testing.io, path);
    var p: ple.Ple = undefined;
    p.shards = &.{Mat{ .enc = .bf16, .rows = rows, .cols = cols, .data = map }};
    p.tables = &.{};
    p.rows_per_shard = rows;
    p.shards[0].randomAccess();
    const before = ple.rowBytes(&p, 9);
    std.mem.doNotOptimizeAway(before[0]);
    if (try resident(before) != 1) return false; // evicted already: noise, try again
    ple.dropRow(&p, 9); // not marked droppable yet: kept
    try testing.expectEqual(@as(usize, 1), try resident(before));
    @import("filemap.zig").droppable(map);
    const a_row = ple.rowBytes(&p, 5);
    const b_row = ple.rowBytes(&p, 40);
    std.mem.doNotOptimizeAway(a_row[0] ^ a_row[a_row.len - 1] ^ b_row[0] ^ b_row[b_row.len - 1]);
    if (try resident(a_row) != 1 or try resident(b_row) != 1) return false;
    ple.dropRow(&p, 5);
    try testing.expectEqual(@as(usize, 0), try resident(a_row));
    try testing.expectEqual(@as(usize, 1), try resident(b_row)); // not dropped
    try testing.expectEqual(@as(u8, 0x3f), a_row[100]); // reads back from the file
    // bytes outside any model file mapping are left alone
    const anon = try a.alloc(u8, 3 * 4096);
    defer a.free(anon);
    @memset(anon, 7);
    @import("filemap.zig").drop(anon[4096..][0..4096]);
    try testing.expectEqual(@as(u8, 7), anon[5000]);
    return true;
}
