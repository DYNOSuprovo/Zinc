const std = @import("std");
const testing = std.testing;
const xmat = @import("xmat.zig");
const bpx = @import("bpx.zig");
const Kind = xmat.Kind;
const XMat = xmat.XMat;
const G = xmat.G;

fn randMat(a: std.mem.Allocator, rnd: std.Random, k: Kind, rows: usize, cols: usize, codes: []u8) !XMat {
    const nrt = (rows + 7) / 8;
    const ng = cols / G;
    const data = try a.alignedAlloc(u8, .@"64", nrt * ng * k.tileBytes() + 64); // bp3 gemm reads past
    const sc = try a.alloc(u16, nrt * ng * 8);
    for (codes) |*c| c.* = @intCast(rnd.uintLessThan(u16, k.levels()));
    for (sc) |*s| s.* = @bitCast(@as(f16, @floatCast(0.01 + rnd.float(f32) * 0.02)));
    for (0..nrt) |rt| for (0..ng) |g| {
        var tc: [8][G]u8 = undefined;
        for (0..8) |rr| {
            const r = @min(rt * 8 + rr, rows - 1);
            @memcpy(&tc[rr], codes[r * cols + g * G ..][0..G]);
        }
        xmat.pack(k, &tc, data[(rt * ng + g) * k.tileBytes() ..]);
    };
    return XMat.init(k, rows, cols, data.ptr, sc.ptr);
}

test "every format packs and unpacks the same codes" {
    var prng = std.Random.DefaultPrng.init(71);
    const rnd = prng.random();
    for (Kind.all) |k| {
        var codes: [8][G]u8 = undefined;
        for (&codes) |*row| for (row) |*c| {
            c.* = @intCast(rnd.uintLessThan(u16, k.levels()));
        };
        var tile: [1024]u8 = undefined;
        xmat.pack(k, &codes, &tile);
        var got: [G]u8 = undefined;
        for (0..8) |rr| {
            xmat.unpack(k, tile[0..k.tileBytes()], rr, &got);
            try testing.expectEqualSlices(u8, &codes[rr], &got);
        }
    }
}

test "gemv of every format equals a scalar dot of its codes; gemm equals gemv exactly" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(72);
    const rnd = prng.random();
    const rows = 40;
    const cols = 256;
    const T = 9;
    const aq = try a.alignedAlloc(i8, .@"64", T * cols);
    const na = cols / bpx.ag;
    var sum: [T][na]i32 = undefined;
    var sc: [T][na]f32 = undefined;
    var ap: [T][*]const i8 = undefined;
    var sp: [T][*]const i32 = undefined;
    var cp: [T][*]const f32 = undefined;
    for (0..T) |t| {
        var x: [cols]f32 = undefined;
        for (&x) |*v| v.* = rnd.floatNorm(f32);
        bpx.quantAct(&x, aq[t * cols ..][0..cols], &sum[t], &sc[t]);
        ap[t] = aq[t * cols ..].ptr;
        sp[t] = &sum[t];
        cp[t] = &sc[t];
    }
    for (Kind.all) |k| {
        const codes = try a.alloc(u8, rows * cols);
        const m = try randMat(a, rnd, k, rows, cols, codes);
        var want: [T][rows]f32 = undefined;
        for (0..T) |t| {
            xmat.gemv(&m, ap[t], sp[t], cp[t], &want[t]);
            // the C scalar oracle of each format
            var orc: [rows]f32 = undefined;
            switch (k) {
                .bp2 => xmat.zinc_gemv_bp2g_oracle(&m.asBp2(), ap[t], sp[t], cp[t], &orc),
                .bp3 => @import("../quant/bp3.zig").quarry_gemv_bp3_oracle(&m.asBp3(), ap[t], sp[t], cp[t], &orc),
                .q4 => @import("../quant/q4.zig").zinc_gemv_q4_oracle(&m.asQ4(), ap[t], sp[t], cp[t], &orc),
                .q8 => xmat.zinc_gemv_q8_oracle(&m.asQ8(), ap[t], sp[t], cp[t], &orc),
                .q6, .q8s, .tcq3 => @panic("not in Kind.all: its own test below"),
            }
            for (orc, want[t]) |o, g| try testing.expectApproxEqAbs(o, g, 1e-4 * (1 + @abs(o)));
            for (0..rows) |r| {
                var ref: f64 = 0;
                for (0..cols) |c| {
                    const sf: f32 = @as(f16, @bitCast(m.scaleAt(r, c / G)));
                    ref += @as(f64, sf) * (@as(f64, @floatFromInt(codes[r * cols + c])) - k.zp()) * @as(f64, @floatFromInt(aq[t * cols + c])) * sc[t][c / bpx.ag];
                }
                try testing.expectApproxEqAbs(@as(f32, @floatCast(ref)), want[t][r], 1e-3 * (1 + @abs(want[t][r])));
            }
        }
        // the rows a code row at a time match
        var got_codes: [cols]u8 = undefined;
        for (0..rows) |r| {
            m.rowCodes(r, &got_codes);
            try testing.expectEqualSlices(u8, codes[r * cols ..][0..cols], &got_codes);
        }
        // batched, whole and over a partial view of the row tiles
        var v = m.tiles(1, m.n_row_tiles);
        v.rows -= 3;
        for ([_]XMat{ m, v }) |mm| {
            var ref: [T][rows]f32 = undefined;
            for (0..T) |t| xmat.gemv(&mm, ap[t], sp[t], cp[t], &ref[t]);
            for ([_]usize{ 1, 2, 5, T }) |nt| {
                var got: [T][rows]f32 = @splat(@splat(0));
                var yp: [T][*]f32 = undefined;
                for (0..nt) |t| yp[t] = &got[t];
                xmat.gemm(&mm, ap[0..nt], sp[0..nt], cp[0..nt], yp[0..nt]);
                for (0..nt) |t| try testing.expectEqualSlices(u32, @ptrCast(ref[t][0..mm.rows]), @ptrCast(got[t][0..mm.rows]));
            }
        }
    }
}

test "tcq3: gemv equals a scalar dot of the weights its codebook gives, the states tail-bite" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(73);
    const rnd = prng.random();
    const tcq = @import("../quant/tcq.zig");
    const rows = 40;
    const cols = 256;
    const data = try a.alignedAlloc(u8, .@"64", rows / 8 * cols / G * 384);
    rnd.bytes(data); // any bits are a valid stream
    const sc = try a.alloc(u16, rows / 8 * cols / G * 8);
    for (sc) |*s| s.* = @bitCast(@as(f16, @floatCast(0.01 + rnd.float(f32) * 0.02)));
    var table: xmat.TcqTable = undefined;
    for (&table, tcq.cb7) |*t, c| t.* = @intCast(@as(i16, c) + 128);
    var m = XMat.init(.tcq3, rows, cols, data.ptr, sc.ptr);
    m.table = &table;
    // states: row r's weight (step s, j) reads the 7 bits ending 2 past its own 3
    var st: [G]u8 = undefined;
    xmat.unpack(.tcq3, data[0..384], 3, &st);
    for (0..16) |s| for (0..8) |j| {
        const p = 3 * 8 + j;
        try testing.expectEqual(tcq.stepState(7, data[s * 24 ..][0..24], p), st[s * 8 + j]);
    };
    var x: [cols]f32 = undefined;
    for (&x) |*v| v.* = rnd.floatNorm(f32);
    var aq: [cols]i8 align(64) = undefined;
    var sum: [cols / bpx.ag]i32 = undefined;
    var asc: [cols / bpx.ag]f32 = undefined;
    bpx.quantAct(&x, &aq, &sum, &asc);
    var y: [rows]f32 = undefined;
    xmat.gemv(&m, &aq, &sum, &asc, &y);
    var orc: [rows]f32 = undefined;
    xmat.zinc_gemv_tcq3_oracle(&m.asTcq(), &aq, &sum, &asc, &orc);
    try testing.expectEqualSlices(u32, @ptrCast(&orc), @ptrCast(&y));
    var codes: [cols]u8 = undefined;
    for (0..rows) |r| {
        m.rowCodes(r, &codes);
        var ref: f64 = 0;
        for (0..cols) |c| {
            const sf: f32 = @as(f16, @bitCast(m.scaleAt(r, c / G)));
            ref += @as(f64, sf) * (@as(f64, @floatFromInt(codes[c])) - Kind.tcq3.zp()) * @as(f64, @floatFromInt(aq[c])) * asc[c / bpx.ag];
        }
        try testing.expectApproxEqAbs(@as(f32, @floatCast(ref)), y[r], 1e-3 * (1 + @abs(y[r])));
    }
}

test "q6 and q8s: pack and unpack every code value through the split sub-tiles" {
    for ([_]Kind{ .q6, .q8s }) |k| {
        var codes: [8][G]u8 = undefined;
        for (0..8) |rr| for (0..G) |c| {
            codes[rr][c] = @intCast((rr * G + c) % k.levels()); // 1024 slots cover 0..63 and 0..255
        };
        var tile: [1024]u8 = undefined;
        xmat.pack(k, &codes, &tile);
        var got: [G]u8 = undefined;
        for (0..8) |rr| {
            xmat.unpack(k, tile[0..k.tileBytes()], rr, &got);
            try testing.expectEqualSlices(u8, &codes[rr], &got);
        }
    }
}

test "q6 and q8s: gemv equals an f64 dequantize-then-dot within 1e-4 relative (1e-4 absolute near 0)" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(74);
    const rnd = prng.random();
    const rows = 16;
    const cols = 256;
    var x: [cols]f32 = undefined;
    for (&x) |*v| v.* = rnd.floatNorm(f32);
    var aq: [cols]i8 align(64) = undefined;
    var sum: [cols / bpx.ag]i32 = undefined;
    var asc: [cols / bpx.ag]f32 = undefined;
    bpx.quantAct(&x, &aq, &sum, &asc);
    for ([_]Kind{ .q6, .q8s }) |k| {
        const codes = try a.alloc(u8, rows * cols);
        const m = try randMat(a, rnd, k, rows, cols, codes);
        var y: [rows]f32 = undefined;
        xmat.gemv(&m, &aq, &sum, &asc, &y);
        for (0..rows) |r| {
            var ref: f64 = 0;
            for (0..cols) |c| {
                const sf: f32 = @as(f16, @bitCast(m.scaleAt(r, c / G)));
                ref += @as(f64, sf) * (@as(f64, @floatFromInt(codes[r * cols + c])) - k.zp()) * @as(f64, @floatFromInt(aq[c])) * asc[c / bpx.ag];
            }
            const want: f32 = @floatCast(ref);
            try testing.expectApproxEqAbs(want, y[r], 1e-4 * (1 + @abs(want)));
        }
    }
}

test "q6 and q8s: tile bytes, zero points, and the header codes" {
    try testing.expectEqual(@as(usize, 768), Kind.q6.tileBytes());
    try testing.expectEqual(@as(usize, 1024), Kind.q8s.tileBytes());
    try testing.expectEqual(@as(u16, 64), Kind.q6.levels());
    try testing.expectEqual(@as(u16, 256), Kind.q8s.levels());
    try testing.expectEqual(@as(f32, 31.5), Kind.q6.zp());
    try testing.expectEqual(@as(f32, 127.5), Kind.q8s.zp());
    try testing.expectEqual(@as(u8, 6), Kind.q6.bits());
    try testing.expectEqual(@as(u8, 8), Kind.q8s.bits());
    try testing.expectEqual(@as(u8, 0x88), Kind.q8s.code());
    try testing.expectEqual(Kind.q6, Kind.ofBits(6).?);
    try testing.expectEqual(Kind.q8, Kind.ofBits(8).?);
    try testing.expectEqual(Kind.q8s, Kind.parse("q8s").?);
    try testing.expectEqual(Kind.q6, Kind.parse("q6").?);
    try testing.expectEqual(Kind.q8s, Kind.ofCode(0x88).?); // plans and files carry both
    try testing.expectEqual(Kind.q6, Kind.ofCode(6).?);
    try testing.expectEqual(@as(?Kind, null), Kind.ofCode(7));
    try testing.expectEqual(@as(u16, 256), Kind.q8s.format().levels);
    try testing.expectEqual(@as(u16, 255), Kind.q8.format().levels); // the legacy q8 is unchanged
    try testing.expect(std.mem.indexOfScalar(Kind, &Kind.all, .q6) == null and std.mem.indexOfScalar(Kind, &Kind.measured, .q8s) != null);
}

fn randSplitInputs(a: std.mem.Allocator, rnd: std.Random, cols: usize, n_tok: usize, ng: usize) !struct { aq: [][]i8, sum: [][]i32, sc: [][]f32 } {
    const aq = try a.alloc([]i8, n_tok);
    const sum = try a.alloc([]i32, n_tok);
    const sc = try a.alloc([]f32, n_tok);
    for (0..n_tok) |t| {
        aq[t] = try a.alignedAlloc(i8, .@"64", cols);
        for (aq[t]) |*v| v.* = @intCast(@as(i32, rnd.int(u8)) - 128);
        sum[t] = try a.alloc(i32, 2 * ng);
        for (sum[t]) |*v| v.* = rnd.intRangeAtMost(i32, -4000, 4000);
        sc[t] = try a.alloc(f32, 2 * ng);
        for (sc[t]) |*v| v.* = 0.001 + rnd.float(f32) * 0.01;
    }
    return .{ .aq = aq, .sum = sum, .sc = sc };
}

test "q6 and q8s: the split gemv and gemm equal gemvSplit within 1e-6 relative (exact int32 dots, same float order)" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(91);
    const rnd = prng.random();
    const shapes = [_][2]usize{ .{ 8, 128 }, .{ 27, 256 }, .{ 64, 384 }, .{ 100, 512 } };
    for ([_]Kind{ .q6, .q8s }) |k| for (shapes) |sh| {
        const rows = sh[0];
        const cols = sh[1];
        const ng = cols / G;
        const codes = try a.alloc(u8, rows * cols);
        const m = try randMat(a, rnd, k, rows, cols, codes);
        const n_tok = 5;
        const in = try randSplitInputs(a, rnd, cols, n_tok, ng);
        // gemv: one token
        var y1: [100]f32 = undefined;
        var ref1: [100]f32 = undefined;
        xmat.gemv(&m, in.aq[0].ptr, in.sum[0].ptr, in.sc[0].ptr, &y1);
        xmat.gemvSplit(&m, in.aq[0].ptr, in.sum[0].ptr, in.sc[0].ptr, &ref1);
        for (0..rows) |r| try testing.expectApproxEqRel(ref1[r], y1[r], 1e-6);
        // gemm: n tokens
        const ys = try a.alloc([]f32, n_tok);
        const refs = try a.alloc([]f32, n_tok);
        const aqp = try a.alloc([*]const i8, n_tok);
        const sump = try a.alloc([*]const i32, n_tok);
        const scp = try a.alloc([*]const f32, n_tok);
        const yp = try a.alloc([*]f32, n_tok);
        for (0..n_tok) |t| {
            ys[t] = try a.alloc(f32, rows);
            refs[t] = try a.alloc(f32, rows);
            aqp[t] = in.aq[t].ptr;
            sump[t] = in.sum[t].ptr;
            scp[t] = in.sc[t].ptr;
            yp[t] = ys[t].ptr;
            xmat.gemvSplit(&m, in.aq[t].ptr, in.sum[t].ptr, in.sc[t].ptr, refs[t].ptr);
        }
        xmat.gemm(&m, aqp, sump, scp, yp);
        for (0..n_tok) |t| for (0..rows) |r| try testing.expectApproxEqRel(refs[t][r], ys[t][r], 1e-6);
    };
}

test "q8s: micro benchmark, gemvSplit reference vs the split kernel (printed, not asserted)" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(92);
    const rnd = prng.random();
    for ([_][2]usize{ .{ 512, 2048 }, .{ 2048, 512 } }) |sh| {
        const rows = sh[0];
        const cols = sh[1];
        const codes = try a.alloc(u8, rows * cols);
        const m = try randMat(a, rnd, .q8s, rows, cols, codes);
        const in = try randSplitInputs(a, rnd, cols, 1, cols / G);
        const y = try a.alloc(f32, rows);
        const iters = 20;
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &ts);
        const t0 = @as(i128, ts.sec) * 1_000_000_000 + ts.nsec;
        for (0..iters) |_| xmat.gemvSplit(&m, in.aq[0].ptr, in.sum[0].ptr, in.sc[0].ptr, y.ptr);
        _ = std.c.clock_gettime(.MONOTONIC, &ts);
        const t1 = @as(i128, ts.sec) * 1_000_000_000 + ts.nsec;
        for (0..iters) |_| xmat.gemv(&m, in.aq[0].ptr, in.sum[0].ptr, in.sc[0].ptr, y.ptr);
        _ = std.c.clock_gettime(.MONOTONIC, &ts);
        const t2 = @as(i128, ts.sec) * 1_000_000_000 + ts.nsec;
        std.debug.print("q8s {d}x{d}: reference {d} ns/gemv, split {d} ns/gemv\n", .{ rows, cols, @divTrunc(t1 - t0, iters), @divTrunc(t2 - t1, iters) });
    }
}
