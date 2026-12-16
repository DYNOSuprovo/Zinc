//! Int8 KV: signed codes per 32 values, one f32 scale (amax/127) per group.
//! A head row is the codes, then the scales. NaN encodes as 0, inf saturates.
const std = @import("std");
const fp8 = @import("fp8.zig");

pub const blk = 32;

pub fn rowBytes(dim: usize) usize {
    return dim + (dim / blk) * 4;
}

fn clampCode(x: f32, s: f32) i8 {
    if (std.math.isNan(x)) return 0;
    if (s <= 0) return 0;
    const v = fp8.rne(x / s);
    return @intFromFloat(std.math.clamp(v, -127, 127));
}

pub fn encodeRow(x: []const f32, out: []u8) void {
    const n = x.len;
    std.debug.assert(out.len == rowBytes(n) and n % blk == 0);
    const codes = out[0..n];
    for (0..n / blk) |g| {
        const xs = x[g * blk ..][0..blk];
        var m: f32 = 0;
        for (xs) |v| if (std.math.isFinite(v)) {
            m = @max(m, @abs(v));
        };
        const s = m / 127;
        std.mem.writeInt(u32, out[n + g * 4 ..][0..4], @bitCast(s), .little);
        for (xs, 0..) |v, i| codes[g * blk + i] = @bitCast(clampCode(v, s));
    }
}

fn scaleAt(row: []const u8, n: usize, g: usize) f32 {
    return @bitCast(std.mem.readInt(u32, row[n + g * 4 ..][0..4], .little));
}

pub fn decodeRow(row: []const u8, out: []f32) void {
    const n = out.len;
    for (out, 0..) |*o, i| {
        const c: i8 = @bitCast(row[i]);
        o.* = @as(f32, @floatFromInt(c)) * scaleAt(row, n, i / blk);
    }
}

pub fn dotRow(a: []const f32, row: []const u8) f32 {
    const n = a.len;
    var sum: f32 = 0;
    for (0..n / blk) |g| {
        var acc: f32 = 0;
        for (a[g * blk ..][0..blk], row[g * blk ..][0..blk]) |x, b| {
            const c: i8 = @bitCast(b);
            acc += x * @as(f32, @floatFromInt(c));
        }
        sum += acc * scaleAt(row, n, g);
    }
    return sum;
}

pub fn axpyRow(w: f32, row: []const u8, y: []f32) void {
    const n = y.len;
    for (0..n / blk) |g| {
        const ws = w * scaleAt(row, n, g);
        for (row[g * blk ..][0..blk], 0..) |b, i| {
            const c: i8 = @bitCast(b);
            y[g * blk + i] += ws * @as(f32, @floatFromInt(c));
        }
    }
}

const t = std.testing;

test "int8 kv row: gaussian error well under nvfp4's, dot/axpy match decode" {
    var prng = std.Random.DefaultPrng.init(0x18);
    const rnd = prng.random();
    var se: f64 = 0;
    var sx: f64 = 0;
    for (0..256) |_| {
        var x: [256]f32 = undefined;
        for (&x) |*v| v.* = rnd.floatNorm(f32);
        var row: [rowBytes(256)]u8 = undefined;
        encodeRow(&x, &row);
        var y: [256]f32 = undefined;
        decodeRow(&row, &y);
        for (x, y) |a, b| {
            se += (a - b) * (a - b);
            sx += a * a;
        }
        var want: f32 = 0;
        for (x, y) |a, b| want += a * b;
        try t.expectApproxEqRel(want, dotRow(&x, &row), 1e-5);
        var yy: [256]f32 = @splat(1);
        axpyRow(0.5, &row, &yy);
        for (yy, y) |got, d| try t.expectApproxEqAbs(1 + 0.5 * d, got, 1e-6);
    }
    const rel = @sqrt(se / sx);
    std.debug.print("int8 kv gaussian rel rms err {d:.4} (nvfp4 ~0.095)\n", .{rel});
    try t.expect(rel > 0.002 and rel < 0.02);
    try t.expectEqual(@as(usize, 288), rowBytes(256));
}

test "int8 kv row: zero, ties, saturation, non-finite, deterministic" {
    var row: [rowBytes(32)]u8 = undefined;
    var x: [32]f32 = @splat(0);
    encodeRow(&x, &row);
    var y: [32]f32 = undefined;
    decodeRow(&row, &y);
    for (y) |v| try t.expectEqual(@as(f32, 0), v);

    x[0] = 127; // scale 1
    x[1] = 0.5;
    x[2] = 1.5;
    x[3] = 2.5;
    x[4] = -0.5;
    x[5] = std.math.inf(f32);
    x[6] = std.math.nan(f32);
    x[7] = -127;
    encodeRow(&x, &row);
    decodeRow(&row, &y);
    try t.expectEqual(@as(usize, 36), row.len);
    try t.expectEqual(@as(f32, 127), y[0]);
    try t.expectEqual(@as(i8, 0), @as(i8, @bitCast(row[1]))); // 0.5 ties to even 0
    try t.expectEqual(@as(i8, 2), @as(i8, @bitCast(row[2])));
    try t.expectEqual(@as(i8, 2), @as(i8, @bitCast(row[3])));
    try t.expectEqual(@as(i8, 0), @as(i8, @bitCast(row[4])));
    try t.expectEqual(@as(i8, 127), @as(i8, @bitCast(row[5])));
    try t.expectEqual(@as(i8, 0), @as(i8, @bitCast(row[6])));
    try t.expectEqual(@as(i8, -127), @as(i8, @bitCast(row[7])));

    var a: [rowBytes(256)]u8 = undefined;
    var b: [rowBytes(256)]u8 = undefined;
    var big: [256]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(3);
    for (&big) |*v| v.* = prng.random().floatNorm(f32);
    @memset(&a, 0x00);
    @memset(&b, 0xFF);
    encodeRow(&big, &a);
    encodeRow(&big, &b);
    try t.expectEqualSlices(u8, &a, &b);
}
