//! The PLE row cache, decode read-ahead and table extracts give the same rows.
const std = @import("std");
const testing = std.testing;
const model_zig = @import("model.zig");
const ple = @import("ple.zig");
const pf = @import("ple_file.zig");
const px = @import("ple_extract.zig");
const rowq = @import("../quant/rowq.zig");
const tiny = @import("testdata.zig");

pub const Fixture = struct {
    ckpt: model_zig.Checkpoint,
    model: model_zig.Model,
    st: model_zig.State,
    pool: *model_zig.Pool,
    seq: [96]u32,

    pub fn init(f: *Fixture) !void {
        const gpa = testing.allocator;
        f.ckpt = model_zig.Checkpoint.init(gpa);
        try f.ckpt.addSafetensors(tiny.model);
        f.model = try model_zig.Model.init(gpa, &f.ckpt, tiny.config);
        f.st = try model_zig.State.init(gpa, &f.model);
        f.pool = try model_zig.Pool.create(gpa, testing.io, 3);
        const c = &f.model.cfg;
        var prng = std.Random.DefaultPrng.init(7);
        const r = prng.random();
        for (&f.seq, 0..) |*t, i| t.* = if (i % 9 == 4) c.eos_token_id else if (i >= 48) f.seq[i - 48] else r.uintLessThan(u32, @intCast(c.vocab_size));
    }
    pub fn deinit(f: *Fixture) void {
        f.pool.destroy();
        f.st.deinit();
        f.model.deinit();
        f.ckpt.deinit();
    }
    pub fn ple0(f: *Fixture) *ple.Ple {
        for (f.model.layers) |*l| if (l.ple) |*p| return p;
        unreachable;
    }
    /// Every token's rows, one by one (prefetching each first), then again in chunks.
    pub fn gatherAll(f: *Fixture, p: *const ple.Ple, out: []f32) !void {
        const c = &f.model.cfg;
        const E = c.ple_embed_dim;
        var h: [2]u32 = .{ 0, 0 };
        var s: ple.PleState = .{ .hist = &h, .ring = &.{} };
        for (f.seq, 0..) |t, i| {
            ple.prefetch(c, p, &s, t);
            ple.gather(c, &f.st, p, &s, t, out[i * E ..][0..E]);
        }
        const ch = try testing.allocator.alloc(f32, out.len);
        defer testing.allocator.free(ch);
        h = .{ 0, 0 };
        f.st.pool = f.pool;
        defer f.st.pool = null;
        ple.gatherChunk(c, &f.st, p, &s, f.seq[0..50], ch[0 .. 50 * E]);
        ple.gatherChunk(c, &f.st, p, &s, f.seq[50..], ch[50 * E ..]);
        try testing.expectEqualSlices(f32, out, ch);
    }
};

test "cached rows equal uncached ones, BF16, recoded and tables, a tiny cache too" {
    const gpa = testing.allocator;
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    const p = f.ple0();
    const n = f.seq.len * f.model.cfg.ple_embed_dim;
    const want = try gpa.alloc(f32, n);
    defer gpa.free(want);
    const got = try gpa.alloc(f32, n);
    defer gpa.free(got);
    const rb = p.shards[0].rowBytes();
    for ([_]?rowq.Codec{ null, .q8g128, .q4g32, .q8g32 }) |cd| for ([_]bool{ false, true }) |as_tables| {
        const ts = if (as_tables) try ple.encodeTables(gpa, p, cd orelse continue) else &.{};
        defer if (as_tables) ple.freeTables(gpa, ts);
        var q = p.*;
        q.tables = ts;
        if (as_tables) q.shards = &.{} else try ple.setRecode(&q, cd);
        try f.gatherAll(&q, want);
        for ([_]usize{ 1 << 20, 3 * (8 * rb + 72) }) |budget| { // roomy, then 2 sets
            try ple.attachCache(testing.io, &f.model.cfg, &q, budget);
            defer ple.release(&q);
            try f.gatherAll(&q, got);
            try testing.expectEqualSlices(f32, want, got);
            const cc = q.cache.?;
            if (budget == 1 << 20) try testing.expect(cc.hits.load(.monotonic) > 0);
            // a copy given other tables does not read this cache
            var other = q;
            other.tables = &.{};
            other.shards = if (as_tables) p.shards else &.{};
            try testing.expect(ple.cacheOf(&other) == null);
        }
    };
}

test "decode read-ahead fills the cache before the gather" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    const p = f.ple0();
    const c = &f.model.cfg;
    try ple.attachCache(testing.io, c, p, 1 << 20);
    defer ple.release(p);
    var h: [2]u32 = .{ 3, 5 };
    const s: ple.PleState = .{ .hist = &h, .ring = &.{} };
    ple.prefetch(c, p, &s, 11);
    var it = ple.RowIds.init(c, p, &h, 11);
    while (it.next()) |r| while (!p.cache.?.has(r)) std.Thread.yield() catch {};
}

test "round read-ahead: every node's rows on each branch's path, only when switched on" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    const p = f.ple0();
    const c = &f.model.cfg;
    try ple.attachCache(testing.io, c, p, 1 << 20);
    defer ple.release(p);
    const was = ple.round_ahead;
    defer ple.round_ahead = was;
    var h: [2]u32 = .{ 3, 5 };
    const s: ple.PleState = .{ .hist = &h, .ring = &.{} };
    const toks = [_]u32{ 11, 12, 13, 21, 22 };
    const segs = [_]usize{ 3, 2 }; // two paths from the round's start
    ple.round_ahead = false;
    ple.prefetchRound(c, p, &s, &toks, &segs);
    try std.Io.sleep(testing.io, .fromMilliseconds(20), .awake);
    var it0 = ple.RowIds.init(c, p, &h, 11);
    while (it0.next()) |r| try testing.expect(!p.cache.?.has(r));
    ple.round_ahead = true;
    ple.prefetchRound(c, p, &s, &toks, &segs);
    var o: usize = 0;
    for (segs) |len| {
        var ph = h;
        for (toks[o..][0..len]) |t| {
            var it = ple.RowIds.init(c, p, &ph, t);
            while (it.next()) |r| while (!p.cache.?.has(r)) std.Thread.yield() catch {};
            ple.push(&ph, t);
        }
        o += len;
    }
}

test "an extract holds the checkpoint's rows bit for bit, or their codec encoding" {
    const gpa = testing.allocator;
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    const p = f.ple0();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const n = f.seq.len * f.model.cfg.ple_embed_dim;
    const want = try gpa.alloc(f32, n);
    defer gpa.free(want);
    const got = try gpa.alloc(f32, n);
    defer gpa.free(got);
    const total = p.shards.len * p.rows_per_shard;
    for ([_]?rowq.Codec{ null, .q8g128, .q4g32, .q8g32 }) |cd| {
        const file = try tmp.dir.createFile(testing.io, "t.ple", .{ .truncate = true });
        const hd = px.headerFor(px.Src.of(p), pf.fingerprint(p), cd, &.{});
        try px.write(px.Src.of(p), hd, file.handle, total, .{});
        file.close(testing.io);
        const bytes = try tmp.dir.readFileAlloc(testing.io, "t.ple", gpa, .unlimited);
        defer gpa.free(bytes);
        try testing.expectEqual(hd.fileBytes(), bytes.len);
        const body = bytes[pf.header_size..];
        if (cd) |codec| {
            const ts = try ple.encodeTables(gpa, p, codec);
            defer ple.freeTables(gpa, ts);
            for (ts, 0..) |t, s| try testing.expectEqualSlices(u8, t.data, body[s * t.data.len ..][0..t.data.len]);
        } else for (p.shards, 0..) |sh, s| try testing.expectEqualSlices(u8, sh.data, body[s * sh.data.len ..][0..sh.data.len]);

        var ref = p.*;
        try ple.setRecode(&ref, cd);
        try f.gatherAll(&ref, want);
        var q = p.*;
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const h = pf.header(p, cd);
        try pf.use(arena.allocator(), &q, bytes, h);
        try f.gatherAll(&q, got);
        try testing.expectEqualSlices(f32, want, got);
        var wrong = h;
        wrong.fingerprint +%= 1;
        var r = p.*;
        try testing.expectError(error.Mismatch, pf.use(arena.allocator(), &r, bytes, wrong));
        try testing.expectError(error.Mismatch, pf.use(arena.allocator(), &r, bytes[0 .. bytes.len - 1], h));
    }
}
