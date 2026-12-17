const std = @import("std");
const bp3 = @import("bp3.zig");

pub const group_size: usize = 128;
pub const group_bytes: usize = 64;
pub const row_tile: usize = 8;
pub const tile_bytes: usize = row_tile * group_bytes;

pub const Q4Matrix = extern struct {
    rows: usize,
    cols: usize,
    n_groups: usize,
    n_row_tiles: usize,
    nibbles: [*]u8,
    scales_f16: [*]u16,
    zeros_f16: ?[*]u16,
};

extern "c" fn quarry_f32_to_f16(f: f32) u16;
pub extern "c" fn zinc_quantize_act_g64(x: [*]const f32, cols: usize, aq: [*]i8, sum: [*]i32, scale: [*]f32) void;
extern "c" fn zinc_pin_thread_cpu(cpu_id: c_int) void;
extern "c" fn zinc_now_sec() f64;

pub extern "c" fn zinc_q4_quantize_matrix(w: [*]const f32, rows: usize, cols: usize, asym: bool, nibbles: [*]u8, scales: [*]u16, zeros: ?[*]u16) void;
pub extern "c" fn zinc_gemv_q4_oracle(mat: *const Q4Matrix, aq: [*]const i8, sum_a: [*]const i32, act_scale: [*]const f32, out_y: [*]f32) void;
pub extern "c" fn zinc_gemv_q4_avx512(mat: *const Q4Matrix, aq: [*]const i8, sum_a: [*]const i32, act_scale: [*]const f32, out_y: [*]f32) void;

pub fn numGroups(cols: usize) usize {
    return (cols + group_size - 1) / group_size;
}
pub fn numRowTiles(rows: usize) usize {
    return (rows + row_tile - 1) / row_tile;
}
pub fn dataBytes(rows: usize, cols: usize) usize {
    return numRowTiles(rows) * numGroups(cols) * tile_bytes;
}
pub fn scalesCount(rows: usize, cols: usize) usize {
    return numRowTiles(rows) * numGroups(cols) * row_tile;
}

pub const OwnedQ4 = struct {
    mat: Q4Matrix,
    nibbles: []align(64) u8,
    scales: []align(64) u16,
    zeros: ?[]align(64) u16,
    allocator: std.mem.Allocator,

    pub fn init(alloc: std.mem.Allocator, rows: usize, cols: usize, with_zeros: bool) !OwnedQ4 {
        const ng = numGroups(cols);
        const nrt = numRowTiles(rows);
        const nb = (dataBytes(rows, cols) + 63) & ~@as(usize, 63);
        const sc = (scalesCount(rows, cols) + 31) & ~@as(usize, 31);

        const n = try alloc.alignedAlloc(u8, .@"64", nb);
        errdefer alloc.free(n);
        @memset(n, 0);

        const s = try alloc.alignedAlloc(u16, .@"64", sc);
        errdefer alloc.free(s);
        @memset(s, 0);

        const z = if (with_zeros) blk: {
            const zb = try alloc.alignedAlloc(u16, .@"64", sc);
            @memset(zb, 0);
            break :blk zb;
        } else null;

        return .{
            .mat = .{ .rows = rows, .cols = cols, .n_groups = ng, .n_row_tiles = nrt, .nibbles = n.ptr, .scales_f16 = s.ptr, .zeros_f16 = if (z) |zb| zb.ptr else null },
            .nibbles = n,
            .scales = s,
            .zeros = z,
            .allocator = alloc,
        };
    }

    pub fn deinit(self: *OwnedQ4) void {
        self.allocator.free(self.nibbles);
        self.allocator.free(self.scales);
        if (self.zeros) |z| self.allocator.free(z);
        self.* = undefined;
    }
};

pub fn runBench(alloc: std.mem.Allocator, w: *std.Io.Writer) !void {
    zinc_pin_thread_cpu(0);
    const M = 2048;
    const K = 512;
    const ng = numGroups(K);

    var m = try OwnedQ4.init(alloc, M, K, false);
    defer m.deinit();

    const aq = try alloc.alignedAlloc(i8, .@"64", ng * 128);
    defer alloc.free(aq);
    const sa = try alloc.alignedAlloc(i32, .@"64", 2 * ng);
    defer alloc.free(sa);
    const yr = try alloc.alignedAlloc(f32, .@"64", M);
    defer alloc.free(yr);
    const ya = try alloc.alignedAlloc(f32, .@"64", M);
    defer alloc.free(ya);

    var prng = std.Random.DefaultPrng.init(0x5EED_0004);
    prng.random().bytes(m.nibbles);
    @memset(m.scales, quarry_f32_to_f16(0.125));
    @memset(sa, 0);
    var asc: [K / 64]f32 = undefined;
    for (&asc, 0..) |*v, i| v.* = 0.01 + 0.005 * @as(f32, @floatFromInt(i % 3));
    for (0..K) |i| {
        const v: i8 = @intCast(@as(i32, @intCast(i % 251)) - 125);
        aq[i] = v;
        sa[i / 64] += v;
    }

    zinc_gemv_q4_oracle(&m.mat, aq.ptr, sa.ptr, &asc, yr.ptr);
    zinc_gemv_q4_avx512(&m.mat, aq.ptr, sa.ptr, &asc, ya.ptr);
    if (!std.mem.eql(u8, std.mem.sliceAsBytes(yr), std.mem.sliceAsBytes(ya))) return error.OracleMismatchQ4;

    const macs: f64 = @floatFromInt(M * K);
    const o0 = zinc_now_sec();
    for (0..100) |_| zinc_gemv_q4_oracle(&m.mat, aq.ptr, sa.ptr, &asc, yr.ptr);
    const g_ref = (macs * 100.0) / ((zinc_now_sec() - o0) * 1e9);

    for (0..200) |_| zinc_gemv_q4_avx512(&m.mat, aq.ptr, sa.ptr, &asc, ya.ptr);
    const a0 = zinc_now_sec();
    for (0..5000) |_| zinc_gemv_q4_avx512(&m.mat, aq.ptr, sa.ptr, &asc, ya.ptr);
    const g_avx = (macs * 5000.0) / ((zinc_now_sec() - a0) * 1e9);

    try w.print("gemv_q4 (2048x512 down_proj, core 0, bit-exact):\n", .{});
    try w.print("  c23 oracle:  {d:6.2} G-MAC/s\n", .{g_ref});
    try w.print("  c23 avx512:  {d:6.2} G-MAC/s  ({d:5.1}x)\n", .{ g_avx, g_avx / g_ref });
    try w.flush();
}

test "M3: gemv_q4 AVX-512 bit-exact vs C23 oracle" {
    const alloc = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x4444_5555);
    const rand = prng.random();

    const shapes = [_][2]usize{ .{ 2048, 512 }, .{ 512, 2048 }, .{ 1, 17 }, .{ 33, 129 }, .{ 37, 256 } };
    for (shapes) |sh| {
        const M = sh[0];
        const K = sh[1];
        const ng = numGroups(K);
        const w = try alloc.alloc(f32, M * K);
        defer alloc.free(w);
        const x = try alloc.alloc(f32, K);
        defer alloc.free(x);
        const aq = try alloc.alloc(i8, ng * 128);
        defer alloc.free(aq);
        const sa = try alloc.alloc(i32, 2 * ng);
        defer alloc.free(sa);
        const asc = try alloc.alloc(f32, 2 * ng);
        defer alloc.free(asc);
        const yr = try alloc.alloc(f32, M);
        defer alloc.free(yr);
        const ya = try alloc.alloc(f32, M);
        defer alloc.free(ya);

        for (w) |*v| v.* = rand.float(f32) * 2.0 - 1.0;
        for (x) |*v| v.* = rand.float(f32) * 2.0 - 1.0;
        zinc_quantize_act_g64(x.ptr, K, aq.ptr, sa.ptr, asc.ptr);

        var ms = try OwnedQ4.init(alloc, M, K, false);
        defer ms.deinit();
        zinc_q4_quantize_matrix(w.ptr, M, K, false, ms.mat.nibbles, ms.mat.scales_f16, null);
        zinc_gemv_q4_oracle(&ms.mat, aq.ptr, sa.ptr, asc.ptr, yr.ptr);
        zinc_gemv_q4_avx512(&ms.mat, aq.ptr, sa.ptr, asc.ptr, ya.ptr);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(yr), std.mem.sliceAsBytes(ya));

        var ma = try OwnedQ4.init(alloc, M, K, true);
        defer ma.deinit();
        zinc_q4_quantize_matrix(w.ptr, M, K, true, ma.mat.nibbles, ma.mat.scales_f16, ma.mat.zeros_f16);
        zinc_gemv_q4_oracle(&ma.mat, aq.ptr, sa.ptr, asc.ptr, yr.ptr);
        zinc_gemv_q4_avx512(&ma.mat, aq.ptr, sa.ptr, asc.ptr, ya.ptr);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(yr), std.mem.sliceAsBytes(ya));
    }
    _ = bp3;
}

test "a NaN weight quantizes as code 0, and leaves the rest alone (no float-to-int UB)" {
    const a = std.testing.allocator;
    var w: [8 * 128]f32 = undefined;
    for (&w, 0..) |*x, i| x.* = @sin(@as(f32, @floatFromInt(i)) * 0.37);
    var with_zero = w;
    with_zero[5] = 0;
    var with_nan = w;
    with_nan[5] = std.math.nan(f32);
    for ([_]bool{ false, true }) |asym| {
        var m0 = try OwnedQ4.init(a, 8, 128, asym);
        defer m0.deinit();
        var m1 = try OwnedQ4.init(a, 8, 128, asym);
        defer m1.deinit();
        zinc_q4_quantize_matrix(&with_zero, 8, 128, asym, m0.nibbles.ptr, m0.scales.ptr, if (m0.zeros) |z| z.ptr else null);
        zinc_q4_quantize_matrix(&with_nan, 8, 128, asym, m1.nibbles.ptr, m1.scales.ptr, if (m1.zeros) |z| z.ptr else null);
        try std.testing.expectEqual(@as(u8, 0), m1.nibbles[2] >> 4); // row 0, column 5: the high nibble of byte 2
        m0.nibbles[2] &= 0x0F;
        m1.nibbles[2] &= 0x0F;
        try std.testing.expectEqualSlices(u8, m0.nibbles, m1.nibbles); // nothing else moved
    }
}
