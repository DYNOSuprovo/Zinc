const std = @import("std");

pub const group_size: usize = 128;
pub const group_bytes: usize = 32;
pub const row_tile: usize = 8;
pub const tile_bytes: usize = row_tile * group_bytes;

pub const Bp2Matrix = extern struct {
    rows: usize,
    cols: usize,
    n_groups: usize,
    n_row_tiles: usize,
    ternary: bool,
    planes: [*]u8,
    scales_f16: [*]u16,
    zeros_f16: ?[*]u16,
};

extern "c" fn quarry_bp2_quantize_matrix(w: [*]const f32, rows: usize, cols: usize, ternary: bool, planes: [*]u8, scales: [*]u16, zeros: ?[*]u16) void;
extern "c" fn quarry_quantize_act_i8(x: [*]const f32, cols: usize, aq: [*]i8, sum_a: [*]i32) f32;
extern "c" fn zinc_pin_thread_cpu(cpu_id: c_int) void;
extern "c" fn zinc_now_sec() f64;

pub extern "c" fn quarry_gemv_bp2_oracle(mat: *const Bp2Matrix, aq: [*]const i8, sum_a: [*]const i32, act_scale: f32, out_y: [*]f32) void;
pub extern "c" fn quarry_gemv_bp2_avx512(mat: *const Bp2Matrix, aq: [*]const i8, sum_a: [*]const i32, act_scale: f32, out_y: [*]f32) void;
pub extern "c" fn quarry_gemv_bp2_zen5_asm(mat: *const Bp2Matrix, aq: [*]const i8, sum_a: [*]const i32, act_scale: f32, out_y: [*]f32) void;

pub fn gemvBest(mat: *const Bp2Matrix, aq: [*]const i8, sum_a: [*]const i32, act_scale: f32, out_y: [*]f32) void {
    const cpu = @import("builtin").cpu;
    if (cpu.arch == .x86_64 and @import("builtin").os.tag != .windows and // the asm is SysV-only
        std.Target.x86.featureSetHas(cpu.features, .avx512f) and
        std.Target.x86.featureSetHas(cpu.features, .avx512bw) and
        std.Target.x86.featureSetHas(cpu.features, .avx512vnni) and
        std.Target.x86.featureSetHas(cpu.features, .gfni) and
        std.Target.x86.featureSetHas(cpu.features, .f16c))
    {
        quarry_gemv_bp2_zen5_asm(mat, aq, sum_a, act_scale, out_y);
    } else {
        quarry_gemv_bp2_avx512(mat, aq, sum_a, act_scale, out_y);
    }
}

pub fn numGroups(cols: usize) usize {
    return (cols + group_size - 1) / group_size;
}
pub fn numRowTiles(rows: usize) usize {
    return (rows + row_tile - 1) / row_tile;
}
pub fn planesBytes(rows: usize, cols: usize) usize {
    return numRowTiles(rows) * numGroups(cols) * tile_bytes;
}
pub fn scalesCount(rows: usize, cols: usize) usize {
    return numRowTiles(rows) * numGroups(cols) * row_tile;
}

pub const OwnedBp2 = struct {
    mat: Bp2Matrix,
    planes: []align(64) u8,
    scales: []align(64) u16,
    zeros: ?[]align(64) u16,
    allocator: std.mem.Allocator,

    pub fn init(alloc: std.mem.Allocator, rows: usize, cols: usize, ternary: bool, with_zeros: bool) !OwnedBp2 {
        const ng = numGroups(cols);
        const nrt = numRowTiles(rows);
        const pb = (planesBytes(rows, cols) + 63) & ~@as(usize, 63);
        const sc = (scalesCount(rows, cols) + 31) & ~@as(usize, 31);

        const p = try alloc.alignedAlloc(u8, .@"64", pb);
        errdefer alloc.free(p);
        @memset(p, 0);

        const s = try alloc.alignedAlloc(u16, .@"64", sc);
        errdefer alloc.free(s);
        @memset(s, 0);

        const z = if (with_zeros) blk: {
            const zb = try alloc.alignedAlloc(u16, .@"64", sc);
            @memset(zb, 0);
            break :blk zb;
        } else null;

        return .{
            .mat = .{ .rows = rows, .cols = cols, .n_groups = ng, .n_row_tiles = nrt, .ternary = ternary, .planes = p.ptr, .scales_f16 = s.ptr, .zeros_f16 = if (z) |zb| zb.ptr else null },
            .planes = p,
            .scales = s,
            .zeros = z,
            .allocator = alloc,
        };
    }

    pub fn quantizeFrom(self: *OwnedBp2, w: []const f32) void {
        quarry_bp2_quantize_matrix(w.ptr, self.mat.rows, self.mat.cols, self.mat.ternary, self.planes.ptr, self.scales.ptr, if (self.zeros) |z| z.ptr else null);
    }

    pub fn deinit(self: *OwnedBp2) void {
        // reverse of init order, so an arena or fixed-buffer allocator can reclaim it
        if (self.zeros) |z| self.allocator.free(z);
        self.allocator.free(self.scales);
        self.allocator.free(self.planes);
        self.* = undefined;
    }
};

pub fn runBench(alloc: std.mem.Allocator, w: *std.Io.Writer) !void {
    zinc_pin_thread_cpu(0);
    const M: usize = 2048;
    const K: usize = 512;
    const ng = numGroups(K);

    var m = try OwnedBp2.init(alloc, M, K, true, false);
    defer m.deinit();

    var prng = std.Random.DefaultPrng.init(0xB2B2_0001);
    const rnd = prng.random();
    const wf = try alloc.alloc(f32, M * K);
    defer alloc.free(wf);
    for (wf) |*v| v.* = rnd.float(f32) * 2.0 - 1.0;
    m.quantizeFrom(wf);

    const xf = try alloc.alloc(f32, K);
    defer alloc.free(xf);
    for (xf) |*v| v.* = rnd.float(f32) * 2.0 - 1.0;

    const aq = try alloc.alignedAlloc(i8, .@"64", ng * 128);
    defer alloc.free(aq);
    const sa = try alloc.alignedAlloc(i32, .@"64", ng);
    defer alloc.free(sa);
    const asc = quarry_quantize_act_i8(xf.ptr, K, aq.ptr, sa.ptr);

    const y = try alloc.alignedAlloc(f32, .@"64", M);
    defer alloc.free(y);

    const iters: usize = 600;
    for (0..20) |_| quarry_gemv_bp2_avx512(&m.mat, aq.ptr, sa.ptr, asc, y.ptr);
    const t0 = zinc_now_sec();
    for (0..iters) |_| quarry_gemv_bp2_avx512(&m.mat, aq.ptr, sa.ptr, asc, y.ptr);
    const dt_c = zinc_now_sec() - t0;
    const gmac_c = (@as(f64, @floatFromInt(iters * M * K)) / dt_c) / 1e9;

    for (0..20) |_| gemvBest(&m.mat, aq.ptr, sa.ptr, asc, y.ptr);
    const t1 = zinc_now_sec();
    for (0..iters) |_| gemvBest(&m.mat, aq.ptr, sa.ptr, asc, y.ptr);
    const dt_a = zinc_now_sec() - t1;
    const gmac_a = (@as(f64, @floatFromInt(iters * M * K)) / dt_a) / 1e9;
    try w.print("gemv_bp2 (ternary/2-bitplane, 2048x512, core 0, bit-exact):\n  c23 avx512:  {d:6.2} G-MAC/s\n  zen5 asm:    {d:6.2} G-MAC/s\n", .{ gmac_c, gmac_a });
    try w.flush();
}

test "BP2 bit-exact parity vs C23 oracle (ternary + 4-level, tail rows)" {
    const alloc = std.testing.allocator;
    const shapes = [_][2]usize{ .{ 32, 128 }, .{ 37, 256 }, .{ 64, 512 } };
    var prng = std.Random.DefaultPrng.init(0x2B17_C0DE);
    const rnd = prng.random();

    for ([_]bool{ true, false }) |ternary| {
        for (shapes) |sh| {
            const rows = sh[0];
            const cols = sh[1];
            const ng = numGroups(cols);
            var m = try OwnedBp2.init(alloc, rows, cols, ternary, false);
            defer m.deinit();

            const wf = try alloc.alloc(f32, rows * cols);
            defer alloc.free(wf);
            for (wf) |*v| v.* = (rnd.float(f32) - 0.5) * 4.0;
            m.quantizeFrom(wf);

            const xf = try alloc.alloc(f32, cols);
            defer alloc.free(xf);
            for (xf) |*v| v.* = (rnd.float(f32) - 0.5) * 3.0;

            const aq = try alloc.alignedAlloc(i8, .@"64", ng * 128);
            defer alloc.free(aq);
            const sa = try alloc.alignedAlloc(i32, .@"64", ng);
            defer alloc.free(sa);
            const asc = quarry_quantize_act_i8(xf.ptr, cols, aq.ptr, sa.ptr);

            const y_ref = try alloc.alloc(f32, rows);
            defer alloc.free(y_ref);
            const y_simd = try alloc.alloc(f32, rows);
            defer alloc.free(y_simd);

            const y_asm = try alloc.alloc(f32, rows);
            defer alloc.free(y_asm);

            quarry_gemv_bp2_oracle(&m.mat, aq.ptr, sa.ptr, asc, y_ref.ptr);
            quarry_gemv_bp2_avx512(&m.mat, aq.ptr, sa.ptr, asc, y_simd.ptr);
            gemvBest(&m.mat, aq.ptr, sa.ptr, asc, y_asm.ptr);

            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(y_ref), std.mem.sliceAsBytes(y_simd));
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(y_ref), std.mem.sliceAsBytes(y_asm));
        }
    }
}

test "OwnedBp2 frees in reverse order, so a bump allocator reclaims it" {
    var buf: [1 << 16]u8 align(64) = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&buf);
    var m = try OwnedBp2.init(fba.allocator(), 128, 128, true, true);
    m.deinit();
    try std.testing.expectEqual(@as(usize, 0), fba.end_index);
}
