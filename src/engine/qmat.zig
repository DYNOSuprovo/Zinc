//! Weight-only quantized matrices. Each row is padded to whole groups; a group is an f16
//! scale `d` and `group / 64` blocks of 64 codes, weight = d * (2c - (levels - 1)).
const std = @import("std");
const Pool = @import("pool.zig").Pool;

pub const block = 64;
pub const max_cols = 8192;

pub const Format = struct {
    bits: u8, // 2, 3 or 4
    levels: u16, // 2^bits, or 3 for ternary in 2 bits (256 for q8s)
    group: u16 = 64, // weights per scale: 64, 128 or 256

    /// The legacy expert files' formats only (2, 3 or 4 bits): q6 and q8s are Kind formats of
    /// the bitplane files and never pass here.
    pub fn valid(f: Format) bool {
        const lv_ok = switch (f.bits) {
            2 => f.levels == 3 or f.levels == 4,
            3 => f.levels == 8,
            4 => f.levels == 16,
            else => false,
        };
        // a power of two: paddedCols aligns with it, and max_cols stays whole groups
        return lv_ok and (f.group == 64 or f.group == 128 or f.group == 256);
    }
    pub fn blockBytes(f: Format) usize {
        return @as(usize, f.bits) * block / 8;
    }
    pub fn groupBytes(f: Format) usize {
        return 2 + f.group / block * f.blockBytes();
    }
    pub fn paddedCols(f: Format, cols: usize) usize {
        return std.mem.alignForward(usize, cols, f.group);
    }
    pub fn rowBytes(f: Format, cols: usize) usize {
        return f.paddedCols(cols) / f.group * f.groupBytes();
    }
    pub fn bitsPerWeight(f: Format) f64 {
        return @as(f64, @floatFromInt(f.groupBytes() * 8)) / @as(f64, @floatFromInt(f.group));
    }
};

pub const QMat = struct {
    fmt: Format,
    rows: usize,
    cols: usize,
    data: []const u8,

    pub fn rowsView(self: QMat, start: usize, n: usize) QMat {
        std.debug.assert(start + n <= self.rows);
        const rb = self.fmt.rowBytes(self.cols);
        return .{ .fmt = self.fmt, .rows = n, .cols = self.cols, .data = self.data[start * rb ..][0 .. n * rb] };
    }

    pub fn willNeed(self: QMat) void {
        const Mat = @import("mat.zig").Mat;
        (Mat{ .enc = .bf16, .rows = 0, .cols = 0, .data = self.data }).willNeed();
    }
};

const V16u8 = @Vector(16, u8);
const V16f = @Vector(16, f32);

/// Block layout. 2 bits: byte j holds weights j, j+16, j+32, j+48 (2 bits each, low first).
/// 3 bits: those low 2 bits, then 8 bytes of high bits: weight 16k+j is bit 2k + j/8 of byte j%8.
/// 4 bits: byte j holds weight j (low nibble) and j+32 (high nibble).
pub fn packBlock(bits: u8, codes: *const [block]u8, out: []u8) void {
    @memset(out[0 .. @as(usize, bits) * 8], 0);
    for (codes, 0..) |c, i| {
        const j = i % 16;
        const k = i / 16;
        switch (bits) {
            2, 3 => {
                out[j] |= @as(u8, c & 3) << @intCast(2 * k);
                if (bits == 3) out[16 + j % 8] |= @as(u8, c >> 2) << @intCast(2 * k + j / 8);
            },
            4 => out[i % 32] |= @as(u8, c) << @intCast(4 * (i / 32)),
            else => unreachable,
        }
    }
}

/// The 64 codes of a block as four vectors of 16, in weight order.
inline fn unpackBlock(comptime bits: u8, p: [*]const u8) [4]V16u8 {
    if (bits == 4) {
        const a: V16u8 = p[0..16].*;
        const b: V16u8 = p[16..32].*;
        const lo: V16u8 = @splat(15);
        return .{ a & lo, b & lo, a >> @splat(4), b >> @splat(4) };
    }
    const lo: V16u8 = p[0..16].*;
    var out: [4]V16u8 = undefined;
    inline for (0..4) |k| out[k] = (lo >> @splat(2 * k)) & @as(V16u8, @splat(3));
    if (bits == 3) {
        const h8: @Vector(8, u8) = p[16..24].*;
        const h: V16u8 = @shuffle(u8, h8, undefined, [16]i32{ 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7 });
        const half: @Vector(16, u3) = .{ 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1 };
        inline for (0..4) |k| {
            const sh = half + @as(@Vector(16, u3), @splat(2 * k));
            out[k] |= ((h >> sh) & @as(V16u8, @splat(1))) << @splat(2);
        }
    }
    return out;
}

/// The 64 codes of a block, in weight order.
pub fn blockCodes(bits: u8, p: [*]const u8) [block]u8 {
    const v = switch (bits) {
        inline 2, 3, 4 => |b| unpackBlock(b, p),
        else => unreachable,
    };
    var out: [block]u8 = undefined;
    inline for (0..4) |k| out[16 * k ..][0..16].* = v[k];
    return out;
}

fn rows(comptime bits: u8, q: QMat, x: []const f32, y: []f32, r0: usize, r1: usize) void {
    const pc = q.fmt.paddedCols(q.cols);
    var xp: [max_cols]f32 align(64) = undefined;
    @memcpy(xp[0..q.cols], x);
    @memset(xp[q.cols..pc], 0.0);
    const rb = q.fmt.rowBytes(q.cols);
    const bb = q.fmt.blockBytes();
    const blocks = q.fmt.group / block;
    const off: @Vector(16, i16) = @splat(@as(i16, @intCast(q.fmt.levels)) - 1);
    for (r0..r1) |r| {
        var p = q.data.ptr + r * rb;
        var acc: V16f = @splat(0.0);
        var col: usize = 0;
        while (col < pc) {
            const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, p[0..2], .little))));
            p += 2;
            var g: V16f = @splat(0.0);
            for (0..blocks) |_| {
                const cs = unpackBlock(bits, p);
                p += bb;
                inline for (0..4) |k| {
                    const c: @Vector(16, i16) = cs[k];
                    const w: V16f = @floatFromInt(c * @as(@Vector(16, i16), @splat(2)) - off);
                    g += w * @as(V16f, xp[col + 16 * k ..][0..16].*);
                }
                col += block;
            }
            acc += g * @as(V16f, @splat(d));
        }
        y[r] = @reduce(.Add, acc);
    }
}

pub fn matvecRange(q: QMat, x: []const f32, y: []f32, r0: usize, r1: usize) void {
    std.debug.assert(x.len == q.cols and y.len == q.rows and r1 <= q.rows and q.cols <= max_cols);
    switch (q.fmt.bits) {
        inline 2, 3, 4 => |b| rows(b, q, x, y, r0, r1),
        else => unreachable,
    }
}

pub fn matvec(q: QMat, x: []const f32, y: []f32) void {
    matvecRange(q, x, y, 0, q.rows);
}

pub fn poolMatvec(pool: *Pool, q: QMat, x: []const f32, y: []f32) void {
    if (q.rows == 0) return;
    const Job = struct {
        q: QMat,
        x: []const f32,
        y: []f32,
        chunk: usize,
        fn work(p: *anyopaque, i: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            const r0 = i * j.chunk;
            matvecRange(j.q, j.x, j.y, r0, @min(j.q.rows, r0 + j.chunk));
        }
    };
    const want = @min(q.rows, (pool.threads.len + 1) * 4);
    var job: Job = .{ .q = q, .x = x, .y = y, .chunk = (q.rows + want - 1) / want };
    pool.run((q.rows + job.chunk - 1) / job.chunk, &job, Job.work);
}

/// Row `r` as f32 into out[0..paddedCols] (vectorized; the padding is not zero).
pub fn dequantRowPadded(q: QMat, r: usize, out: []f32) void {
    switch (q.fmt.bits) {
        inline 2, 3, 4 => |b| dequantFast(b, q, r, out),
        else => unreachable,
    }
}

fn dequantFast(comptime bits: u8, q: QMat, r: usize, out: []f32) void {
    const pc = q.fmt.paddedCols(q.cols);
    std.debug.assert(out.len >= pc);
    const bb = q.fmt.blockBytes();
    const blocks = q.fmt.group / block;
    const off: @Vector(16, i16) = @splat(@as(i16, @intCast(q.fmt.levels)) - 1);
    var p = q.data.ptr + r * q.fmt.rowBytes(q.cols);
    var col: usize = 0;
    while (col < pc) {
        const d: V16f = @splat(@floatCast(@as(f16, @bitCast(std.mem.readInt(u16, p[0..2], .little)))));
        p += 2;
        for (0..blocks) |_| {
            const cs = unpackBlock(bits, p);
            p += bb;
            inline for (0..4) |k| {
                const c: @Vector(16, i16) = cs[k];
                const w: V16f = @floatFromInt(c * @as(@Vector(16, i16), @splat(2)) - off);
                out[col + 16 * k ..][0..16].* = w * d;
            }
            col += block;
        }
    }
}

/// Weights of row `r` as f32 (the first `cols` of them), for tests and checks.
pub fn dequantRow(q: QMat, r: usize, out: []f32) void {
    std.debug.assert(out.len == q.cols);
    var p = q.data.ptr + r * q.fmt.rowBytes(q.cols);
    var col: usize = 0;
    const lm1: f32 = @floatFromInt(q.fmt.levels - 1);
    while (col < q.cols) {
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, p[0..2], .little))));
        p += 2;
        for (0..q.fmt.group / block) |_| {
            const cs = blockCodes(q.fmt.bits, p);
            p += q.fmt.blockBytes();
            for (0..block) |i| {
                const c: f32 = @floatFromInt(cs[i]);
                if (col + i < q.cols) out[col + i] = d * (2.0 * c - lm1);
            }
            col += block;
        }
    }
}
