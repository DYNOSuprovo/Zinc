//! Relative weight error ||W - W_hat||_F / ||W||_F for fake-quantized matrices, one entry per
//! format: int8 (rowq q8g128), int4 (the sensitivity probe's q4: 16 levels, f16 scale per 64),
//! NVFP4 (kv/nvfp4.zig, second-level scale per tensor), and SQ4 (quant/shifter.zig).
const std = @import("std");
const rowq = @import("rowq.zig");
const shifter = @import("shifter.zig");
const qmat = @import("../engine/qmat.zig");
const quantize = @import("../engine/quantize.zig");
const nvfp4 = @import("../kv/nvfp4.zig");
const fp8 = @import("../kv/fp8.zig");

pub const Format = enum {
    int8,
    int4,
    nvfp4,
    sq4_g8a1s1,
    sq4_g8a1s1_h512,
    sq4_g8a2s2,
    sq4_g8a2s2_h512,

    pub fn label(f: Format) []const u8 {
        return switch (f) {
            .int8 => "int8 q8g128",
            .int4 => "int4 q4g64",
            .nvfp4 => "NVFP4 g16",
            .sq4_g8a1s1 => "SQ4-G8A1S1 (repo preset)",
            .sq4_g8a1s1_h512 => "SQ4-G8A1S1 H512+ci4",
            .sq4_g8a2s2 => "SQ4-G8A2S2 (paper)",
            .sq4_g8a2s2_h512 => "SQ4-G8A2S2 H512+ci4",
        };
    }

    /// Nominal bits per weight, before per-row and per-tensor scales.
    pub fn bitsPerWeight(f: Format) f64 {
        return switch (f) {
            .int8 => 8 + 16.0 / 128.0,
            .int4 => 4 + 16.0 / 64.0,
            .nvfp4 => 4 + 8.0 / 16.0,
            .sq4_g8a1s1, .sq4_g8a1s1_h512 => shifter.Format.sq4_g8a1s1.bitsPerWeight(),
            .sq4_g8a2s2, .sq4_g8a2s2_h512 => shifter.Format.sq4_g8a2s2.bitsPerWeight(),
        };
    }
};

pub const Error = error{ ColsNotBlockAligned, RotationNeedsMultipleOf512, OutOfMemory } || std.mem.Allocator.Error;

/// NVFP4 tensor scale for a checkpoint tensor: amax over all its BF16 bytes / (6 * 448).
pub fn bf16TensorScale(data: []const u8) f32 {
    var amax: f32 = 0;
    var at: usize = 0;
    while (at + 2 <= data.len) : (at += 2) {
        const bits: u32 = std.mem.readInt(u16, data[at..][0..2], .little);
        amax = @max(amax, @abs(@as(f32, @bitCast(bits << 16))));
    }
    return amax / (6 * fp8.max);
}

/// Fake-quantize w (rows x cols, row-major) into out. tensor_scale is the NVFP4 second-level
/// scale (ignored by the other formats). Errors name a shape the format cannot take.
pub fn fakeQuant(gpa: std.mem.Allocator, f: Format, w: []const f32, rows: usize, cols: usize, out: []f32, tensor_scale: f32) Error!void {
    std.debug.assert(w.len == rows * cols and out.len == rows * cols);
    switch (f) {
        .int8 => {
            const bytes = try gpa.alloc(u8, rowq.Codec.q8g128.rowBytes(cols));
            defer gpa.free(bytes);
            for (0..rows) |r| {
                rowq.encodeRow(.q8g128, w[r * cols ..][0..cols], bytes);
                rowq.decodeRow(.q8g128, bytes, out[r * cols ..][0..cols]);
            }
        },
        .int4 => {
            const fmt: qmat.Format = .{ .bits = 4, .levels = 16 };
            var codes: [64]u8 = undefined;
            var scales: [1]f16 = undefined;
            for (0..rows) |r| {
                const row = w[r * cols ..][0..cols];
                const o = out[r * cols ..][0..cols];
                var at: usize = 0;
                while (at < cols) : (at += fmt.group) {
                    const end = @min(at + fmt.group, cols);
                    _ = quantize.rowCodes(fmt, quantize.rtn, row[at..end], &codes, &scales);
                    for (o[at..end], codes[0 .. end - at]) |*v, c| {
                        v.* = @as(f32, scales[0]) * quantize.qval(c, fmt.levels);
                    }
                }
            }
        },
        .nvfp4 => {
            if (cols % nvfp4.blk != 0) return error.ColsNotBlockAligned;
            const g = tensor_scale;
            const q = try gpa.alloc(u8, cols / 2);
            defer gpa.free(q);
            const s = try gpa.alloc(u8, cols / nvfp4.blk);
            defer gpa.free(s);
            for (0..rows) |r| {
                const row = w[r * cols ..][0..cols];
                if (g > 0) {
                    nvfp4.encode(row, g, q, s);
                    nvfp4.decode(q, s, g, out[r * cols ..][0..cols]);
                } else @memset(out[r * cols ..][0..cols], 0);
            }
        },
        .sq4_g8a1s1, .sq4_g8a1s1_h512, .sq4_g8a2s2, .sq4_g8a2s2_h512 => {
            const sq: shifter.Format = switch (f) {
                .sq4_g8a1s1, .sq4_g8a1s1_h512 => shifter.Format.sq4_g8a1s1,
                else => shifter.Format.sq4_g8a2s2,
            };
            const h512 = f == .sq4_g8a1s1_h512 or f == .sq4_g8a2s2_h512;
            try shifter.fakeQuant(gpa, sq, w, rows, cols, .{
                .rotate = h512,
                .iterations = if (h512) 4 else 0,
            }, out);
        },
    }
}

/// ||w - out||_F / ||w||_F, accumulated in f64.
pub fn relError(w: []const f32, out: []const f32) f64 {
    var num: f64 = 0;
    var den: f64 = 0;
    for (w, out) |a, b| {
        const d = @as(f64, a) - b;
        num += d * d;
        den += @as(f64, a) * a;
    }
    if (den == 0) return if (num == 0) 0 else std.math.inf(f64);
    return @sqrt(num / den);
}

const t = std.testing;

test "nvfp4 weights: values on the E2M1 x E4M3 grid survive exactly" {
    // One 16-block with amax 2688 gives g = 1 and block scale E4M3(448) = 448 exactly, so the
    // representable values are 448 * {0, 0.5, 1, 1.5, 2, 3, 4, 6} with signs.
    const grid = [_]f32{ 0, 224, 448, 672, 896, 1344, 1792, 2688, -0.0, -224, -448, -672, -896, -1344, -1792, -2688 };
    var out: [16]f32 = undefined;
    try fakeQuant(t.allocator, .nvfp4, &grid, 1, 16, &out, 1.0);
    try t.expectEqualSlices(f32, &grid, &out);
}

test "int8 weights: gaussian relative error below 1%" {
    var prng = std.Random.DefaultPrng.init(11);
    var w: [4 * 256]f32 = undefined;
    for (&w) |*v| v.* = @floatCast(prng.random().floatNorm(f64));
    var out: [4 * 256]f32 = undefined;
    try fakeQuant(t.allocator, .int8, &w, 4, 256, &out, 0);
    try t.expect(relError(&w, &out) < 0.01);
}

test "nvfp4 and int4 weights: gaussian relative error bounds" {
    var prng = std.Random.DefaultPrng.init(12);
    var w: [4 * 256]f32 = undefined;
    for (&w) |*v| v.* = @floatCast(prng.random().floatNorm(f64));
    var out: [4 * 256]f32 = undefined;
    var amax: f32 = 0;
    for (w) |v| amax = @max(amax, @abs(v));
    try fakeQuant(t.allocator, .nvfp4, &w, 4, 256, &out, amax / (6 * fp8.max));
    try t.expect(relError(&w, &out) < 0.15);
    try fakeQuant(t.allocator, .int4, &w, 4, 256, &out, 0);
    try t.expect(relError(&w, &out) < 0.15);
}

test "sq4 weights through the format table: shape errors surface" {
    var w: [2 * 40]f32 = @splat(1);
    var out: [2 * 40]f32 = undefined;
    try t.expectError(error.ColsNotBlockAligned, fakeQuant(t.allocator, .sq4_g8a2s2, &w, 2, 40, &out, 0));
    var w64: [2 * 64]f32 = @splat(1);
    var out64: [2 * 64]f32 = undefined;
    try t.expectError(error.RotationNeedsMultipleOf512, fakeQuant(t.allocator, .sq4_g8a1s1_h512, &w64, 2, 64, &out64, 0));
}
