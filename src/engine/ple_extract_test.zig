//! q8 extracts with hot rows: what they hold, resuming, and converting a BF16 extract.
const std = @import("std");
const testing = std.testing;
const ple = @import("ple.zig");
const pf = @import("ple_file.zig");
const px = @import("ple_extract.zig");
const po = @import("ple_out.zig");
const hot_zig = @import("ple_hot.zig");
const rowq = @import("../quant/rowq.zig");
const shutdown = @import("../sys/shutdown.zig");
const Fixture = @import("ple_cache_test.zig").Fixture;

fn path(a: std.mem.Allocator, tmp: *const testing.TmpDir, name: []const u8) ![]const u8 {
    return std.fmt.allocPrint(a, "{s}/{s}/{s}", .{ testing.TmpDir.parent_dir_path, tmp.sub_path, name });
}

test "hot rows: the most read, sorted, at most max" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    const c = &f.model.cfg;
    const p = f.ple0();
    const all = try hot_zig.pick(testing.allocator, c, p, &f.seq, 1 << 20);
    defer testing.allocator.free(all);
    const five = try hot_zig.pick(testing.allocator, c, p, &f.seq, 5);
    defer testing.allocator.free(five);
    try testing.expectEqual(@as(usize, 5), five.len);
    try testing.expect(all.len > 5 and all.len <= f.seq.len * p.n_heads);
    for (all[1..], all[0 .. all.len - 1]) |b, a| try testing.expect(a < b);
    for (five) |r| try testing.expect(hot_zig.lowerBound(all, r) < all.len);
    try testing.expectEqual(@as(usize, 0), hot_zig.lowerBound(all, 0));
    try testing.expectEqual(all.len, hot_zig.lowerBound(all, all[all.len - 1] + 1));
}

test "q8 extract: hot rows exact, the rest q8g32, cached or not; a stopped run resumes to the same bytes" {
    const gpa = testing.allocator;
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    const p = f.ple0();
    const c = &f.model.cfg;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const hot = try hot_zig.pick(gpa, c, p, f.seq[0..48], 40);
    defer gpa.free(hot);
    const src = px.Src.of(p);
    const total = p.shards.len * p.rows_per_shard;
    const h = px.headerFor(src, pf.fingerprint(p), .q8g32, hot);
    const o: px.Opts = .{ .hot = hot, .chunk_rows = 7 };
    try testing.expectEqual(@as(usize, 0), try po.toFile(testing.io, src, h, try path(a, &tmp, "a"), total, o));

    // stopped after 3 chunks, then resumed
    var stop = o;
    stop.stop_after = 3;
    try testing.expectError(error.Interrupted, po.toFile(testing.io, src, h, try path(a, &tmp, "b"), total, stop));
    try testing.expectError(error.FileNotFound, tmp.dir.access(testing.io, "b", .{}));
    {
        const fd = try tmp.dir.openFile(testing.io, "b.new", .{});
        defer fd.close(testing.io);
        var other = h; // another hot list does not resume it
        other.hot_hash +%= 1;
        try testing.expectEqual(@as(usize, 0), px.resumeAt(fd.handle, other));
        try testing.expectEqual(@as(usize, 21), px.resumeAt(fd.handle, h));
    }
    // Ctrl+C: stops, keeps b.new as it was (resumable)
    shutdown.request();
    defer shutdown.reset();
    try testing.expectError(error.Interrupted, po.toFile(testing.io, src, h, try path(a, &tmp, "b"), total, o));
    shutdown.reset();
    try testing.expect(try tmp.dir.access(testing.io, "b.new", .{}) == {});
    try testing.expectEqual(@as(usize, 21), try po.toFile(testing.io, src, h, try path(a, &tmp, "b"), total, o));
    const bytes = try tmp.dir.readFileAlloc(testing.io, "a", a, .unlimited);
    try testing.expectEqualSlices(u8, bytes, try tmp.dir.readFileAlloc(testing.io, "b", a, .unlimited));
    try testing.expectEqual(h.fileBytes(), bytes.len);

    var q = p.*;
    try pf.use(a, &q, bytes, pf.header(p, .q8g32));
    try testing.expectEqual(hot_zig.hash(hot), q.tables[0].hot_id); // conv states key on it
    var x: [ple.max_row_bytes]f32 = undefined;
    var y: [ple.max_row_bytes]f32 = undefined;
    var enc: [ple.max_row_bytes]u8 = undefined;
    const d = p.row_dim;
    var n_hot: usize = 0;
    for (0..total) |r| {
        p.shards[r / p.rows_per_shard].row(r % p.rows_per_shard, x[0..d]);
        q.tables[r / p.rows_per_shard].row(r % p.rows_per_shard, y[0..d]);
        if (hot_zig.lowerBound(hot, r) < hot.len and hot[hot_zig.lowerBound(hot, r)] == r) {
            n_hot += 1;
        } else {
            const e = enc[0..rowq.Codec.q8g32.rowBytes(d)];
            rowq.encodeRow(.q8g32, x[0..d], e);
            rowq.decodeRow(.q8g32, e, x[0..d]);
        }
        try testing.expectEqualSlices(f32, x[0..d], y[0..d]);
    }
    try testing.expectEqual(hot.len, n_hot);

    // gathers: through the row cache the same as without
    const n = f.seq.len * c.ple_embed_dim;
    const want = try a.alloc(f32, n);
    const got = try a.alloc(f32, n);
    try f.gatherAll(&q, want);
    try ple.attachCache(testing.io, c, &q, 1 << 20);
    defer ple.release(&q);
    try f.gatherAll(&q, got);
    try testing.expectEqualSlices(f32, want, got);

    // a BF16 extract converts to the same file; an unfinished one is refused
    const hb = px.headerFor(src, pf.fingerprint(p), null, &.{});
    _ = try po.toFile(testing.io, src, hb, try path(a, &tmp, "bf"), total, .{});
    const bf = try tmp.dir.readFileAlloc(testing.io, "bf", a, .unlimited);
    const s = try po.bf16Src(a, bf);
    _ = try po.toFile(testing.io, s.src, px.headerFor(s.src, s.h.fingerprint, .q8g32, hot), try path(a, &tmp, "c"), total, o);
    try testing.expectEqualSlices(u8, bytes, try tmp.dir.readFileAlloc(testing.io, "c", a, .unlimited));
    const unfinished = try a.dupe(u8, bf);
    unfinished[@offsetOf(pf.Header, "pending")] = 5;
    try testing.expectError(error.NotAnExtract, po.bf16Src(a, unfinished));
    try testing.expectError(error.NotAnExtract, po.bf16Src(a, bf[0 .. bf.len - 1]));
}
