//! Paired bootstrap: coverage on a known distribution, identical candidates, JSON.
const std = @import("std");
const t = std.testing;
const paired = @import("kld_paired.zig");
const topk = @import("kld_topk.zig");
const engine = @import("../engine/model.zig");
const kld = @import("kld.zig");

test "bootstrap interval covers the true mean at ~95% over many seeds" {
    const a = t.allocator;
    // x ~ N(0.02, 0.25) by Box-Muller; true mean 0.02, sd 0.25 (docs/04 arithmetic)
    var covered: usize = 0;
    const seeds = 400;
    for (0..seeds) |s| {
        var rng = std.Random.DefaultPrng.init(10_000 + @as(u64, @intCast(s)));
        const r = rng.random();
        const xs = try a.alloc(f64, 512);
        defer a.free(xs);
        for (xs) |*x| {
            const uu = @max(r.float(f64), 1e-12);
            const vv = r.float(f64);
            const z = @sqrt(-2 * @log(uu)) * @cos(2 * std.math.pi * vv);
            x.* = 0.02 + 0.25 * z;
        }
        const ci = try paired.bootstrapMean(a, xs, 42, 200);
        // each CI's own seed is fixed; the sample varies, so coverage is over samples
        if (ci.lo <= 0.02 and 0.02 <= ci.hi) covered += 1;
    }
    const frac = @as(f64, @floatFromInt(covered)) / seeds;
    try t.expect(frac > 0.88 and frac < 0.99);
}

test "paired delta of identical candidates is 0 with a tight interval" {
    const a = t.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const al = arena.allocator();
    const n = 2000;
    const ka = try al.alloc(f64, n);
    const kb = try al.alloc(f64, n);
    const d = try al.alloc(f64, n);
    var rng = std.Random.DefaultPrng.init(7);
    const r = rng.random();
    for (ka, kb, d) |*x, *y, *dd| {
        x.* = r.float(f64);
        y.* = x.*;
        dd.* = y.* - x.*;
    }
    const pair = try paired.bootstrapPair(al, d, d, 42, 500);
    try t.expectApproxEqAbs(@as(f64, 0), pair[0].mean, 1e-12);
    try t.expectApproxEqAbs(@as(f64, 0), pair[0].lo, 1e-12);
    try t.expectApproxEqAbs(@as(f64, 0), pair[0].hi, 1e-12);
    try t.expectApproxEqAbs(@as(f64, 0), pair[0].sd, 0);
    // a real improvement: B = A - 0.01 on every row is found exactly
    for (d) |*dd| dd.* = -0.01;
    const pair2 = try paired.bootstrapPair(al, d, d, 42, 500);
    try t.expectApproxEqAbs(@as(f64, -0.01), pair2[0].mean, 1e-12);
    try t.expect(pair2[0].hi < 0);
}

test "requiredRows sizes a 0.005 delta; block bootstrap and report JSON" {
    try t.expectEqual(@as(usize, 0), paired.requiredRows(0));
    // sd 0.25: (1.96*0.25/0.0025)^2 = 38,416 rows for a half-width of 0.0025
    try t.expectEqual(@as(usize, 38_415), paired.requiredRows(0.25));
    try t.expect(paired.requiredRows(0.5) > paired.requiredRows(0.25));

    const a = t.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const al = arena.allocator();
    var ra: topk.Rows = .{};
    var rb: topk.Rows = .{};
    defer ra.deinit(al);
    defer rb.deinit(al);
    var rng = std.Random.DefaultPrng.init(3);
    const r = rng.random();
    for (0..4) |_| {
        var s_a: f64 = 0;
        var s_b: f64 = 0;
        var st_a: f64 = 0;
        var st_b: f64 = 0;
        for (0..50) |_| {
            const ka = r.float(f64) * 0.1;
            try ra.kl.append(al, ka);
            try rb.kl.append(al, ka * 0.9);
            try ra.top1.append(al, 1);
            try rb.top1.append(al, 1);
            s_a += ka;
            s_b += ka * 0.9;
            st_a += 1;
            st_b += 1;
        }
        try ra.win_sum.append(al, s_a);
        try rb.win_sum.append(al, s_b);
        try ra.win_top1_sum.append(al, st_a);
        try rb.win_top1_sum.append(al, st_b);
        try ra.win_n.append(al, 50);
        try rb.win_n.append(al, 50);
    }
    const rep = try paired.build(al, &.{"prose"}, &.{ra}, &.{rb}, .{
        .experts = "a.q4x",
    }, .{ .experts = "b.q4x" }, 65_536, 42, 500);
    try t.expectEqualStrings("zinc-paired-kl/1", rep.schema);
    try t.expectEqual(@as(usize, 1), rep.domains.len);
    try t.expect(rep.pooled.delta_kl.mean < 0);
    try t.expect(rep.pooled.delta_kl.hi < 0);
    try t.expect(rep.pooled.delta_kl.lo <= rep.pooled.delta_kl.mean and rep.pooled.delta_kl.mean <= rep.pooled.delta_kl.hi);
    try t.expectApproxEqAbs(@as(f64, 0), rep.pooled.delta_top1.mean, 1e-12);
    var w: std.Io.Writer.Allocating = .init(a);
    defer w.deinit();
    try std.json.Stringify.value(rep, .{}, &w.writer);
    const doc = try std.json.parseFromSliceLeaky(struct {
        schema: []const u8,
        seed: u64,
        resamples: usize,
        rows_per_domain: usize,
        a: struct { experts: []const u8 },
        b: struct { experts: []const u8 },
        domains: []struct {
            name: []const u8,
            positions: usize,
            kl_a: f64,
            kl_b: f64,
            delta_kl: struct { mean: f64, lo: f64, hi: f64, sd: f64, se: f64, block_lo: f64, block_hi: f64 },
            delta_top1: struct { mean: f64 },
            required_rows: usize,
        },
    }, al, w.written(), .{ .ignore_unknown_fields = true });
    try t.expectEqualStrings("a.q4x", doc.a.experts);
    try t.expectEqual(@as(usize, 200), doc.domains[0].positions);
    try t.expect(doc.domains[0].delta_kl.lo <= doc.domains[0].delta_kl.mean);
    try t.expect(doc.domains[0].delta_kl.hi >= doc.domains[0].delta_kl.mean);
}

test "paired end to end on the tiny model: same file twice is delta 0" {
    const io = t.io;
    const gpa = t.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = engine.testdata.config });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = engine.testdata.model });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data =
        \\{"model":{"type":"BPE","vocab":{"a":231,"b":101,"c":88,"d":175,"e":303,"f":257,"g":283,"h":173},"merges":[]}}
    });
    try tmp.dir.createDirPath(io, "kl");
    var txt: [96]u8 = undefined;
    for (0..12) |i| @memcpy(txt[i * 8 ..][0..8], "abcdefgh");
    try tmp.dir.writeFile(io, .{ .sub_path = "kl/code.txt", .data = &txt });
    const dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ t.TmpDir.parent_dir_path, tmp.sub_path });
    const p = struct {
        fn f(al: std.mem.Allocator, d: []const u8, n: []const u8) []const u8 {
            return std.fs.path.join(al, &.{ d, n }) catch unreachable;
        }
    }.f;
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    try t.expectEqual(0, try @import("quant.zig").run(io, gpa, a, &.{ "--model", dir, "--out", p(a, dir, "experts.q4x"), "--threads", "1" }, &out.writer));
    const common = [_][]const u8{ "--threads", "1", "--gpu", "off", "--batch", "7" };
    try t.expectEqual(0, try kld.run(io, gpa, a, &([_][]const u8{ "--model", dir, "--texts", p(a, dir, "kl"), "--save-topk", p(a, dir, "ref"), "--window", "40", "--topk", "16" } ++ common), &out.writer));
    out.clearRetainingCapacity();
    const json = p(a, dir, "paired.json");
    try t.expectEqual(0, try kld.run(io, gpa, a, &([_][]const u8{ "--model", dir, "--experts-a", p(a, dir, "experts.q4x"), "--experts-b", p(a, dir, "experts.q4x"), "--ref-topk", p(a, dir, "ref"), "--json", json, "--rows", "40", "--resamples", "200" } ++ common), &out.writer));
    try t.expect(std.mem.indexOf(u8, out.written(), "paired KL") != null);
    const body = try tmp.dir.readFileAlloc(io, "paired.json", a, .limited(1 << 20));
    const v = try std.json.parseFromSliceLeaky(struct {
        schema: []const u8,
        domains: []struct { name: []const u8, positions: usize, delta_kl: struct { mean: f64, lo: f64, hi: f64 } },
        pooled: struct { delta_kl: struct { mean: f64, lo: f64, hi: f64 } },
    }, a, body, .{ .ignore_unknown_fields = true });
    try t.expectEqualStrings("zinc-paired-kl/1", v.schema);
    try t.expectEqual(@as(usize, 40), v.domains[0].positions);
    try t.expectApproxEqAbs(@as(f64, 0), v.pooled.delta_kl.mean, 1e-9);
    try t.expectApproxEqAbs(@as(f64, 0), v.pooled.delta_kl.lo, 1e-9);
    try t.expectApproxEqAbs(@as(f64, 0), v.pooled.delta_kl.hi, 1e-9);
}
