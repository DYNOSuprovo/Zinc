//! The q6g weight kernels (mvs_q6q8_, mms_q6q8_) against the q8q8 kernels on the same codes and
//! scales: a quantRowQ6G row and the q8 row holding its codes and scales must give the same floats.
const std = @import("std");
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const gz = @import("gpu.zig");
const hal = @import("../gpu/hal.zig");
const spec = @import("mv_spec.zig");

const rows: usize = 301; // not a multiple of the rows a block takes
const nx = 3;

fn checkCase(gpu: *Gpu, comptime C: usize, comptime T: u16, rnd: std.Random) !void {
    const rb6 = gz.q6gRowBytes(C, 64);
    const rb8 = (C + C / 32 + 15) & ~@as(usize, 15);
    const w6 = try testing.allocator.alignedAlloc(u8, .@"16", rows * rb6);
    defer testing.allocator.free(w6);
    const w8 = try testing.allocator.alignedAlloc(u8, .@"16", rows * rb8);
    defer testing.allocator.free(w8);
    const f = try testing.allocator.alloc(f32, C);
    defer testing.allocator.free(f);
    var codes: [C]i8 = undefined;
    for (0..rows) |r| {
        for (f) |*v| v.* = rnd.floatNorm(f32) * 3;
        const row6 = w6[r * rb6 ..][0..rb6];
        gz.quantRowQ6G(f, row6, 64);
        gz.unpackQ6(row6, &codes);
        const row8 = w8[r * rb8 ..][0..rb8];
        for (codes, row8[0..C]) |c, *b| b.* = @bitCast(c);
        @memcpy(row8[C..][0 .. 2 * (C / 64)], row6[C / 4 * 3 ..][0 .. 2 * (C / 64)]);
        @memset(row8[C + 2 * (C / 64) ..], 0);
    }
    const xq = try testing.allocator.alignedAlloc(i8, .@"16", nx * C);
    defer testing.allocator.free(xq);
    const xs = try testing.allocator.alloc(f32, nx * C / 64);
    defer testing.allocator.free(xs);
    for (xq) |*b| b.* = rnd.intRangeAtMost(i8, -127, 127);
    for (xs) |*s| s.* = 0.001 + 0.01 * rnd.float(f32);

    const dw6 = try gpu.allocF32(w6.len / 4);
    const dw8 = try gpu.allocF32(w8.len / 4);
    const dxq = try gpu.allocF32(xq.len / 4);
    const dxs = try gpu.allocF32(xs.len);
    const dy = [4]hal.DevPtr{ try gpu.allocF32(rows), try gpu.allocF32(rows), try gpu.allocF32(nx * rows), try gpu.allocF32(nx * rows) };
    defer {
        for ([_]hal.DevPtr{ dw6, dw8, dxq, dxs }) |p| gpu.freeDev(p);
        for (dy) |p| gpu.freeDev(p);
    }
    try gpu.put(dw6, @as([*]const f32, @ptrCast(w6.ptr))[0 .. w6.len / 4]);
    try gpu.put(dw8, @as([*]const f32, @ptrCast(w8.ptr))[0 .. w8.len / 4]);
    try gpu.put(dxq, @as([*]const f32, @ptrCast(xq.ptr))[0 .. xq.len / 4]);
    try gpu.put(dxs, xs);

    const sv = spec.shape(rows, T);
    const sm = spec.shapeMulti(.q8q8, rows, C, T);
    const mvs8 = std.fmt.comptimePrint("mvs_q8q8_{d}_{d}", .{ C, T });
    const mvs6 = std.fmt.comptimePrint("mvs_q6q8_{d}_{d}", .{ C, T });
    const mms8 = std.fmt.comptimePrint("mms_q8q8_{d}_{d}", .{ C, T });
    const mms6 = std.fmt.comptimePrint("mms_q6q8_{d}_{d}", .{ C, T });
    var a_w6 = dw6;
    var a_w8 = dw8;
    var a_xq = dxq;
    var a_xs = dxs;
    var a_y0 = dy[0];
    var a_y1 = dy[1];
    var a_y2 = dy[2];
    var a_y3 = dy[3];
    var a_rows: u32 = rows;
    var a_n: u32 = nx;
    var p0 = [_]?*anyopaque{ &a_w8, &a_xq, &a_xs, &a_y0, &a_rows };
    try gpu.launch(try gpu.func(mvs8), sv.grid, sv.block, 0, &p0);
    var p1 = [_]?*anyopaque{ &a_w6, &a_xq, &a_xs, &a_y1, &a_rows };
    try gpu.launch(try gpu.func(mvs6), sv.grid, sv.block, 0, &p1);
    var p2 = [_]?*anyopaque{ &a_w8, &a_xq, &a_xs, &a_y2, &a_rows, &a_n };
    try gpu.launch(try gpu.func(mms8), sm.grid, sm.block, 0, &p2);
    var p3 = [_]?*anyopaque{ &a_w6, &a_xq, &a_xs, &a_y3, &a_rows, &a_n };
    try gpu.launch(try gpu.func(mms6), sm.grid, sm.block, 0, &p3);

    const lens = [4]usize{ rows, rows, nx * rows, nx * rows };
    var got: [4][]f32 = undefined;
    for (&got, dy, lens) |*g, p, len| {
        g.* = try testing.allocator.alloc(f32, len);
        try gpu.get(g.*, p);
    }
    defer for (got) |g| testing.allocator.free(g);
    try testing.expect(got[1][rows - 1] != 0);
    try testing.expectEqualSlices(u32, @ptrCast(got[0]), @ptrCast(got[1]));
    try testing.expectEqualSlices(u32, @ptrCast(got[2]), @ptrCast(got[3]));
}

test "q6g kernels equal the q8q8 kernels on the same codes and scales, bit for bit" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.vulkan() or hal.metal) return @import("../testkit.zig").skip("CUDA only (mv_spec.cuh)", .{});
    var prng = std.Random.DefaultPrng.init(0x6b6d);
    const rnd = prng.random();
    // Every (C, T) MVS_Q / MVS_Q6 instantiates, launched through mv_spec's shape / shapeMulti.
    inline for (.{
        .{ 256, 4 },    .{ 256, 8 },    .{ 256, 16 },
        .{ 512, 4 },    .{ 512, 8 },    .{ 512, 16 },
        .{ 512, 32 },   .{ 2048, 8 },   .{ 2048, 16 },
        .{ 2048, 32 },  .{ 2048, 64 },  .{ 2048, 128 },
        .{ 4096, 16 },  .{ 4096, 32 },  .{ 4096, 64 },
        .{ 4096, 128 }, .{ 4096, 256 }, .{ 8192, 32 },
        .{ 8192, 64 },  .{ 8192, 128 }, .{ 8192, 256 },
    }) |case| try checkCase(gpu, case[0], case[1], rnd);
    try testing.expect(!gpu.failed);
}
