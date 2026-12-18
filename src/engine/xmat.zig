//! Expert matrices in any of the bitplane kernels' formats (BP2, BP3, Q4, Q8; 8x128 tiles,
//! one f16 scale a row and group, w = s (code - zp)). The format is a tag on the matrix, so
//! each layer can have its own; gemv/gemm dispatch on it. Activations pass through as given
//! (bpx.quantAct), so changes to them stay in the kernels.
const std = @import("std");
const bp2 = @import("../quant/bp2.zig");
const bp3 = @import("../quant/bp3.zig");
const q4 = @import("../quant/q4.zig");
const tcq = @import("../quant/tcq.zig");
const qmat = @import("qmat.zig");

pub const G = 128;

pub const Kind = enum(u8) {
    bp2 = 2,
    bp3 = 3,
    q4 = 4,
    /// 6 bits, 64 levels: the low nibble as a q4-layout sub-tile (tile bytes 0..512), the high
    /// 2 bits as a bp2-layout sub-tile (512..768). Not in `all`; GPU only on CUDA.
    q6 = 6,
    q8 = 8,
    /// 8 bits, 256 levels: the low nibble as a q4-layout sub-tile (0..512), the high nibble as
    /// a q4-layout sub-tile (512..1024). Not in `all`; GPU only on CUDA. Header code 0x88.
    q8s = 0x88,
    /// 3-bit trellis (docs/30 "tcqs7"): BP3-sized tiles where each 8x8 step's 24 bytes are a
    /// tail-biting bit stream; weight (r, j) of a step is cb[bits 3(8r + j) - 5 .. +7 mod 192],
    /// w = s cb (the file's 128-entry codebook, Header.tcq_cb). Not in `all` (uniform grids):
    /// in `measured`, which xerr measures and alloc may pick.
    tcq3 = 0x83,

    pub const all = [_]Kind{ .bp2, .bp3, .q4, .q8 };
    /// Everything `zn quant --errors` prices: `all` (legacy uniform grids, unchanged), then tcq3,
    /// q6, q8s. Appending keeps every older column index.
    pub const measured = all ++ [_]Kind{ .tcq3, .q6, .q8s };

    pub fn bits(k: Kind) u8 {
        return switch (k) {
            .tcq3 => 3,
            .q8s => 8,
            else => @backingInt(k),
        };
    }
    /// The header's code for the kind (bits, but tcq3 and q8s apart from bp3 and q8).
    pub fn code(k: Kind) u8 {
        return @backingInt(k);
    }
    pub fn tileBytes(k: Kind) usize {
        return @as(usize, k.bits()) * G; // 8 rows x 128 weights
    }
    pub fn levels(k: Kind) u16 {
        return if (k == .q8) 255 else @as(u16, 1) << @intCast(k.bits()); // q8: symmetric, zp 127
    }
    /// tcq3: the kernels' u8 table holds cb + 128.
    pub fn zp(k: Kind) f32 {
        if (k == .tcq3) return 128;
        return @as(f32, @floatFromInt(k.levels() - 1)) / 2;
    }
    pub fn format(k: Kind) qmat.Format {
        return .{ .bits = k.bits(), .levels = k.levels(), .group = G };
    }
    /// The uniform-grid kind of b bits (not tcq3).
    pub fn ofBits(b: u8) ?Kind {
        const k = std.enums.fromInt(Kind, b) orelse return null;
        return if (k == .tcq3 or k == .q8s) null else k;
    }
    /// The kind of a header code (q6 = 6, q8s = 0x88 included; older builds reject those codes).
    pub fn ofCode(c: u8) ?Kind {
        return std.enums.fromInt(Kind, c);
    }
    /// "bp2", "bp3", "q4", "q8", "tcq3", "q6", "q8s" (or the bit count).
    pub fn parse(s: []const u8) ?Kind {
        if (std.meta.stringToEnum(Kind, s)) |k| return k;
        return ofBits(std.fmt.parseInt(u8, s, 10) catch return null);
    }
};

pub const Q8Matrix = extern struct {
    rows: usize,
    cols: usize,
    n_groups: usize,
    n_row_tiles: usize,
    codes: [*]u8,
    scales_f16: [*]u16,
    zeros_f16: ?[*]u16 = null,
};
// activations: int8 with a sum and a scale per 64 values (bpx.quantAct)
pub extern "c" fn zinc_gemv_q8_oracle(m: *const Q8Matrix, aq: [*]const i8, sum: [*]const i32, scale: [*]const f32, y: [*]f32) void;
pub extern "c" fn zinc_gemv_bp2g_oracle(m: *const bp2.Bp2Matrix, aq: [*]const i8, sum: [*]const i32, scale: [*]const f32, y: [*]f32) void;
/// src/quant/quant_tcq.h
pub const TcqMatrix = extern struct {
    rows: usize,
    cols: usize,
    n_groups: usize,
    n_row_tiles: usize,
    tiles: [*]const u8,
    scales_f16: [*]const u16,
    table: [*]const u8,
};
pub extern "c" fn zinc_gemv_tcq3_oracle(m: *const TcqMatrix, aq: [*]const i8, sum: [*]const i32, scale: [*]const f32, y: [*]f32) void;
pub extern "c" fn zinc_gemv_tcq3_avx512(m: *const TcqMatrix, aq: [*]const i8, sum: [*]const i32, scale: [*]const f32, y: [*]f32) void;
const kern = @import("../cpu/kern.zig");

/// A tcq3 codebook as the kernels take it: 128 u8 entries, codebook + 128.
pub const TcqTable = [128]u8;

pub const XMat = struct {
    kind: Kind,
    rows: usize,
    cols: usize,
    n_groups: usize,
    n_row_tiles: usize,
    data: [*]u8,
    scales: [*]u16,
    table: ?*const TcqTable = null, // tcq3 only

    pub fn init(kind: Kind, rows: usize, cols: usize, data: [*]u8, scales: [*]u16) XMat {
        return .{ .kind = kind, .rows = rows, .cols = cols, .n_groups = cols / G, .n_row_tiles = (rows + 7) / 8, .data = data, .scales = scales };
    }
    pub fn ofBp3(m: bp3.Bp3Matrix) XMat {
        std.debug.assert(m.zeros_f16 == null);
        return .{ .kind = .bp3, .rows = m.rows, .cols = m.cols, .n_groups = m.n_groups, .n_row_tiles = m.n_row_tiles, .data = m.planes, .scales = m.scales_f16 };
    }
    pub fn ofQ4(m: q4.Q4Matrix) XMat {
        std.debug.assert(m.zeros_f16 == null);
        return .{ .kind = .q4, .rows = m.rows, .cols = m.cols, .n_groups = m.n_groups, .n_row_tiles = m.n_row_tiles, .data = m.nibbles, .scales = m.scales_f16 };
    }
    pub fn asBp2(m: XMat) bp2.Bp2Matrix {
        return .{ .rows = m.rows, .cols = m.cols, .n_groups = m.n_groups, .n_row_tiles = m.n_row_tiles, .ternary = false, .planes = m.data, .scales_f16 = m.scales, .zeros_f16 = null };
    }
    pub fn asBp3(m: XMat) bp3.Bp3Matrix {
        return .{ .rows = m.rows, .cols = m.cols, .n_groups = m.n_groups, .n_row_tiles = m.n_row_tiles, .planes = m.data, .scales_f16 = m.scales, .zeros_f16 = null };
    }
    pub fn asQ4(m: XMat) q4.Q4Matrix {
        return .{ .rows = m.rows, .cols = m.cols, .n_groups = m.n_groups, .n_row_tiles = m.n_row_tiles, .nibbles = m.data, .scales_f16 = m.scales, .zeros_f16 = null };
    }
    pub fn asQ8(m: XMat) Q8Matrix {
        return .{ .rows = m.rows, .cols = m.cols, .n_groups = m.n_groups, .n_row_tiles = m.n_row_tiles, .codes = m.data, .scales_f16 = m.scales };
    }
    pub fn asTcq(m: XMat) TcqMatrix {
        return .{ .rows = m.rows, .cols = m.cols, .n_groups = m.n_groups, .n_row_tiles = m.n_row_tiles, .tiles = m.data, .scales_f16 = m.scales, .table = m.table.? };
    }

    /// Row tiles [t0, t1) as a matrix of their own.
    pub fn tiles(m: XMat, t0: usize, t1: usize) XMat {
        var v = m;
        v.rows = (t1 - t0) * 8;
        v.n_row_tiles = t1 - t0;
        v.data = m.data + t0 * m.n_groups * m.kind.tileBytes();
        v.scales = m.scales + t0 * m.n_groups * 8;
        return v;
    }

    /// The f16 scale of (row r, group g).
    pub fn scaleAt(m: XMat, r: usize, g: usize) u16 {
        return m.scales[((r / 8) * m.n_groups + g) * 8 + r % 8];
    }

    /// Codes of row r (cols of them): w = s (code - kind.zp()); tcq3's through its table.
    pub fn rowCodes(m: XMat, r: usize, codes: []u8) void {
        const tb = m.kind.tileBytes();
        for (0..m.n_groups) |g| {
            const tile = m.data + ((r / 8) * m.n_groups + g) * tb;
            unpack(m.kind, tile[0..tb], r % 8, codes[g * G ..][0..G]);
        }
        if (m.kind == .tcq3) for (codes[0..m.cols]) |*c| {
            c.* = m.table.?[c.*];
        };
    }
};

/// y = W x for x as int8 (aq, with a sum and a scale per 64 values).
pub fn gemv(m: *const XMat, aq: [*]const i8, sum: [*]const i32, scale: [*]const f32, y: [*]f32) void {
    const k = kern.active();
    switch (m.kind) {
        .bp2 => k.bp2(&m.asBp2(), aq, sum, scale, y),
        .bp3 => k.bp3(&m.asBp3(), aq, sum, scale, y),
        .q4 => k.q4(&m.asQ4(), aq, sum, scale, y),
        .q8 => k.q8(&m.asQ8(), aq, sum, scale, y),
        .q6, .q8s => if (k.mm_split) |f| f(m.data, m.scales, m.rows, m.n_groups, m.n_row_tiles, @intFromBool(m.kind == .q8s), 1, &[_][*]const i8{aq}, &[_][*]const i32{sum}, &[_][*]const f32{scale}, &[_][*]f32{y}) else gemvSplit(m, aq, sum, scale, y),
        .tcq3 => k.tcq3(&m.asTcq(), aq, sum, scale, y),
    }
}

/// q6, q8s: the reference gemv, the C oracle's arithmetic (gemv_q8_oracle.c) in f32, the codes
/// from unpack. Per row, per group, per 64-block h: acc[h] += (act scale * weight scale) *
/// (dot - zp * act sum), dot = sum of code * aq; y = acc[0] + acc[1].
pub fn gemvSplit(m: *const XMat, aq: [*]const i8, sum: [*]const i32, scale: [*]const f32, y: [*]f32) void {
    const tb = m.kind.tileBytes();
    const zp = m.kind.zp();
    var codes: [G]u8 = undefined;
    for (0..m.rows) |r| {
        var acc = [2]f32{ 0, 0 };
        for (0..m.n_groups) |g| {
            const tile = m.data + ((r / 8) * m.n_groups + g) * tb;
            unpack(m.kind, tile[0..tb], r % 8, &codes);
            const ws: f32 = @as(f16, @bitCast(m.scaleAt(r, g)));
            for (0..2) |h| {
                var dot: i32 = 0;
                for (h * 64..h * 64 + 64) |c| dot += @as(i32, codes[c]) * @as(i32, aq[g * G + c]);
                const si = 2 * g + h;
                acc[h] = acc[h] + (scale[si] * ws) * (@as(f32, @floatFromInt(dot)) - zp * @as(f32, @floatFromInt(sum[si])));
            }
        }
        y[r] = acc[0] + acc[1];
    }
}

/// gemv for several tokens (each tile decoded once where a batched kernel exists); the
/// same y bit for bit.
pub fn gemm(m: *const XMat, aq: []const [*]const i8, sum: []const [*]const i32, scale: []const [*]const f32, y: []const [*]f32) void {
    const k = kern.active();
    const n = aq.len;
    switch (m.kind) {
        .bp2 => if (k.mm_bp2) |f| return f(&m.asBp2(), n, aq.ptr, sum.ptr, scale.ptr, y.ptr),
        .bp3 => if (k.mm_bp3) |f| return f(&m.asBp3(), n, aq.ptr, sum.ptr, scale.ptr, y.ptr),
        .q4 => if (k.mm_q4) |f| return f(&m.asQ4(), n, aq.ptr, sum.ptr, scale.ptr, y.ptr),
        .q8 => if (k.mm_q8) |f| return f(&m.asQ8(), n, aq.ptr, sum.ptr, scale.ptr, y.ptr),
        .q6, .q8s => if (k.mm_split) |f| return f(m.data, m.scales, m.rows, m.n_groups, m.n_row_tiles, @intFromBool(m.kind == .q8s), n, aq.ptr, sum.ptr, scale.ptr, y.ptr),
        .tcq3 => if (k.mm_tcq3) |f| return f(&m.asTcq(), n, aq.ptr, sum.ptr, scale.ptr, y.ptr),
    }
    for (aq, sum, scale, y) |a, s, sc, o| gemv(m, a, s, sc, o);
}

/// 8 rows' codes (one group each) into a tile of format k (not tcq3: its tiles come from the
/// trellis, gptq_grid.trellisSteps).
pub fn pack(k: Kind, codes: *const [8][G]u8, tile: []u8) void {
    @memset(tile[0..k.tileBytes()], 0);
    if (k == .q6 or k == .q8s) {
        var lo: [8][G]u8 = undefined;
        var hi: [8][G]u8 = undefined;
        for (0..8) |rr| for (0..G) |i| {
            lo[rr][i] = codes[rr][i] & 15;
            hi[rr][i] = codes[rr][i] >> 4;
        };
        pack(.q4, &lo, tile[0..512]);
        pack(if (k == .q6) .bp2 else .q4, &hi, tile[512..k.tileBytes()]);
        return;
    }
    for (0..8) |rr| {
        const half = rr >> 2;
        const lr = rr & 3;
        for (0..16) |step| for (0..8) |b| {
            const c = codes[rr][step * 8 + b];
            const bit: u8 = @as(u8, 1) << @intCast(b);
            switch (k) {
                .bp2 => {
                    const sub = step * 16 + half * 8;
                    if (c & 1 != 0) tile[sub + lr] |= bit;
                    if (c & 2 != 0) tile[sub + 4 + lr] |= bit;
                },
                .bp3 => {
                    const sub = step * 24 + half * 12;
                    if (c & 1 != 0) tile[sub + lr] |= bit;
                    if (c & 2 != 0) tile[sub + 4 + lr] |= bit;
                    if (c & 4 != 0) tile[sub + 8 + lr] |= bit;
                },
                .q4 => tile[step * 32 + rr * 4 + b / 2] |= c << @intCast(4 * (b & 1)),
                .q8 => tile[step * 64 + rr * 8 + b] = c,
                .q6, .q8s, .tcq3 => @panic("xmat.pack: split and trellis kinds are packed above or by gptq_grid"),
            }
        };
    }
}

/// Row rr's codes out of a tile of format k: the inverse of pack. tcq3: the 7-bit states.
pub fn unpack(k: Kind, tile: []const u8, rr: usize, codes: []u8) void {
    if (k == .q6 or k == .q8s) {
        var lo: [G]u8 = undefined;
        var hi: [G]u8 = undefined;
        unpack(.q4, tile[0..512], rr, &lo);
        unpack(if (k == .q6) .bp2 else .q4, tile[512..k.tileBytes()], rr, &hi);
        for (codes[0..G], lo, hi) |*c, l, h| c.* = l | (h << 4);
        return;
    }
    const half = rr >> 2;
    const lr = rr & 3;
    for (0..16) |step| for (0..8) |b| {
        const sh: u3 = @intCast(b);
        codes[step * 8 + b] = switch (k) {
            .bp2 => blk: {
                const sub = tile[step * 16 + half * 8 ..];
                break :blk ((sub[lr] >> sh) & 1) | (((sub[4 + lr] >> sh) & 1) << 1);
            },
            .bp3 => blk: {
                const sub = tile[step * 24 + half * 12 ..];
                break :blk ((sub[lr] >> sh) & 1) | (((sub[4 + lr] >> sh) & 1) << 1) | (((sub[8 + lr] >> sh) & 1) << 2);
            },
            .q4 => (tile[step * 32 + rr * 4 + b / 2] >> @intCast(4 * (b & 1))) & 0xF,
            .q8 => tile[step * 64 + rr * 8 + b],
            .q6, .q8s => @panic("xmat.unpack: split kinds are unpacked above"),
            .tcq3 => tcq.stepState(7, tile[step * 24 ..][0..24], rr * 8 + b),
        };
    };
}

test {
    _ = @import("xmat_test.zig");
}
