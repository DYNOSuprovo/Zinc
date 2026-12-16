//! k_tl_gu (docs/36): BP3 gate_up read in place from page-locked host RAM gives the CPU
//! oracle's y bit for bit: quantizer-made and raw extreme-scale matrices, a zero activation
//! group, odd row-tile counts, more items than blocks.
const std = @import("std");
const testing = std.testing;
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;
const Gpu = @import("gpu.zig").Gpu;
const bp3 = @import("../quant/bp3.zig");

extern "c" fn quarry_bp3_quantize_matrix(w: [*]const f32, rows: usize, cols: usize, asym: bool, planes: [*]u8, scales: [*]u16, zeros: ?[*]u16) void;

fn ptr(p: anytype) u64 {
    return @intFromPtr(p);
}

fn case(gpu: *Gpu, f: hal.Func, rows: usize, cols: usize, nexp: usize, raw: bool, blocks: u32, seed: u64) !void {
    const gpa = testing.allocator;
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const ng = cols / 128;
    const pb = rows / 8 * ng * 384;
    const sc = rows / 8 * ng * 8;
    const pa = std.heap.page_size_min;
    const mem = try gpa.alignedAlloc(u8, .fromByteUnits(pa), std.mem.alignForward(usize, nexp * (pb + 2 * sc), pa));
    defer gpa.free(mem);
    const planes = mem[0 .. nexp * pb];
    const scales: []u16 = @alignCast(std.mem.bytesAsSlice(u16, mem[nexp * pb ..][0 .. nexp * 2 * sc]));
    const w = try gpa.alloc(f32, rows * cols);
    defer gpa.free(w);
    for (0..nexp) |e| {
        if (raw) { // any bits, scales from tiny to the f16 maximum
            rnd.bytes(planes[e * pb ..][0..pb]);
            for (scales[e * sc ..][0..sc]) |*s| s.* = switch (rnd.int(u2)) {
                0 => 0x7bff,
                1 => 0x0001,
                else => rnd.int(u16) & 0x7bff,
            };
        } else {
            for (w) |*x| x.* = rnd.floatNorm(f32) * 0.02;
            quarry_bp3_quantize_matrix(w.ptr, rows, cols, false, planes[e * pb ..].ptr, scales[e * sc ..].ptr, null);
        }
    }
    try testing.expect(B.hostRegister(mem));
    defer B.hostUnregister(mem);

    // mapped scratch: aq [cols], sum and scale [2 ng], ids, flags, out [nexp rows]
    var ring = try B.allocHostRing(cols + 16 * ng + 256 + 4 * nexp * rows);
    defer B.freeHostRing(&ring);
    const hb: [*]u8 = @ptrCast(ring.host_ptr.?);
    const aq: [*]i8 = @ptrCast(hb);
    const sum: [*]i32 = @ptrCast(@alignCast(hb + cols));
    const asc: [*]f32 = @ptrCast(@alignCast(hb + cols + 8 * ng));
    const ids: [*]u32 = @ptrCast(@alignCast(hb + cols + 16 * ng));
    const flags: [*]volatile u32 = @ptrCast(@alignCast(hb + cols + 16 * ng + 128));
    const out: [*]f32 = @ptrCast(@alignCast(hb + cols + 16 * ng + 256));
    const x = try gpa.alloc(f32, cols);
    defer gpa.free(x);
    for (x) |*v| v.* = rnd.floatNorm(f32);
    @memset(x[64..128], 0); // an all-zero group: scale 0
    bp3.zinc_quantize_act_g64(x.ptr, cols, aq, sum, asc);
    for (0..nexp) |i| ids[i] = @intCast(nexp - 1 - i);
    flags[0] = 7;
    flags[1] = 0;

    const d = ring.dev_ptr;
    var a_pl = ptr(planes.ptr);
    var a_sc = ptr(scales.ptr);
    var pstride: u64 = pb;
    var sstride: u64 = sc;
    var a_ids = d + cols + 16 * ng;
    var n_e: u32 = @intCast(nexp);
    var n_r: u32 = @intCast(rows);
    var n_g: u32 = @intCast(ng);
    var a_aq = d;
    var a_sum = d + cols;
    var a_asc = d + cols + 8 * ng;
    var a_go = d + cols + 16 * ng + 128;
    var want: u32 = 7;
    var a_out = d + cols + 16 * ng + 256;
    var a_done = a_go + 4;
    var ps = [_]?*anyopaque{ &a_pl, &a_sc, &pstride, &sstride, &a_ids, &n_e, &n_r, &n_g, &a_aq, &a_sum, &a_asc, &a_go, &want, &a_out, &a_done };
    try gpu.launch(f, .{ blocks, 1, 1 }, .{ 256, 1, 1 }, 0, &ps);
    try B.syncStream(gpu.stream);
    try testing.expectEqual(@as(u32, 7), flags[1]);

    const ref = try gpa.alloc(f32, rows);
    defer gpa.free(ref);
    for (0..nexp) |i| {
        const e = ids[i];
        const m: bp3.Bp3Matrix = .{ .rows = rows, .cols = cols, .n_groups = ng, .n_row_tiles = rows / 8, .planes = planes[e * pb ..].ptr, .scales_f16 = scales[e * sc ..].ptr, .zeros_f16 = null };
        bp3.quarry_gemv_bp3_oracle(&m, aq, sum, asc, ref.ptr);
        try testing.expectEqualSlices(u32, @ptrCast(ref), @ptrCast(out[i * rows ..][0..rows]));
    }
}

test "k_tl_gu from page-locked host RAM is the BP3 oracle bit for bit" {
    if (hal.vulkan() or hal.metal) return @import("../testkit.zig").skip("k_tl_gu is CUDA only (no Vulkan twin)", .{});
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    const f = gpu.func("k_tl_gu") catch return error.SkipZigTest;
    try case(gpu, f, 1024, 2048, 3, false, 96, 1); // real gate_up shape
    try case(gpu, f, 40, 256, 2, false, 2, 2); // 5 row tiles: a half item, items > blocks
    try case(gpu, f, 24, 384, 4, true, 3, 3); // raw bits, extreme scales
}
