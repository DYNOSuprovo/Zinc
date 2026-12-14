//! The fused int8 variants no model-shaped test reaches (k_rank_act_q, k_silu_mul_q) against
//! their two separate launches (the float op, then k_quant_x): same floats, codes and scales.
const std = @import("std");
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const hal = @import("../gpu/hal.zig");

const n = 384; // values, a multiple of 64

test "k_rank_act_q and k_silu_mul_q equal the float op then k_quant_x, bit for bit" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var prng = std.Random.DefaultPrng.init(0xf05ed);
    const rnd = prng.random();
    var x: [n]f32 = undefined;
    var u: [n]f32 = undefined;
    for (&x, &u) |*a, *b| {
        a.* = rnd.floatNorm(f32) * 3;
        b.* = rnd.floatNorm(f32);
    }
    var bufs: [2][3]hal.DevPtr = undefined; // per way: values, codes, scales
    for (&bufs) |*b| b.* = .{ try gpu.allocF32(n), try gpu.allocF32(n / 4), try gpu.allocF32(n / 64) };
    defer for (bufs) |b| for (b) |p| gpu.freeDev(p);
    const du = try gpu.allocF32(n);
    defer gpu.freeDev(du);
    try gpu.put(du, &u);
    const warps = [3]u32{ (n / 64 + 7) / 8, 1, 1 }; // a warp per 64
    const each = [3]u32{ (n + 255) / 256, 1, 1 };
    for ([_]bool{ false, true }) |silu| {
        for (bufs, 0..) |b, way| {
            try gpu.put(b[0], &x);
            var v = b[0];
            var q = b[1];
            var s = b[2];
            var pu = du;
            var cnt: u32 = n;
            var inv_hc: f32 = 0.25;
            if (way == 0) { // fused
                var pr = [_]?*anyopaque{ &v, &q, &s, &cnt, &inv_hc };
                var ps = [_]?*anyopaque{ &v, &pu, &q, &s, &cnt };
                if (silu) try gpu.launch(try gpu.func("k_silu_mul_q"), warps, .{ 256, 1, 1 }, 0, &ps) else try gpu.launch(try gpu.func("k_rank_act_q"), warps, .{ 256, 1, 1 }, 0, &pr);
            } else {
                var pr = [_]?*anyopaque{ &v, &cnt, &inv_hc };
                var ps = [_]?*anyopaque{ &v, &pu, &cnt };
                if (silu) try gpu.launch(try gpu.func("k_silu_mul"), each, .{ 256, 1, 1 }, 0, &ps) else try gpu.launch(try gpu.func("k_rank_act"), each, .{ 256, 1, 1 }, 0, &pr);
                var pq = [_]?*anyopaque{ &v, &q, &s, &cnt };
                try gpu.launch(try gpu.func("k_quant_x"), warps, .{ 256, 1, 1 }, 0, &pq);
            }
        }
        var got: [2][3][]f32 = undefined;
        for (&got, bufs) |*g, b| for (g, b, [_]usize{ n, n / 4, n / 64 }) |*o, p, len| {
            o.* = try testing.allocator.alloc(f32, len);
            try gpu.get(o.*, p);
        };
        defer for (got) |g| for (g) |o| testing.allocator.free(o);
        for (0..3) |i| try testing.expectEqualSlices(u32, @ptrCast(got[1][i]), @ptrCast(got[0][i]));
    }
    try testing.expect(!gpu.failed);
}

test "k_hc_up_mix equals k_rank_act_q, mvs_q8q8_256_16 and k_mix_q, bit for bit" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.metal) return @import("../testkit.zig").skip("CUDA/Vulkan only", .{});
    const H = 2048;
    const rb = 272; // 256 int8, 4 f16 scales, padding
    var prng = std.Random.DefaultPrng.init(0x4c5e);
    const rnd = prng.random();
    const wb = try testing.allocator.alignedAlloc(u8, .@"16", 4 * H * rb);
    defer testing.allocator.free(wb);
    for (0..4 * H) |r| {
        const row = wb[r * rb ..][0..rb];
        for (row[0..256]) |*b| b.* = rnd.int(u8);
        for (0..4) |g| std.mem.writeInt(u16, row[256 + 2 * g ..][0..2], @bitCast(@as(f16, @floatCast(0.0004 + 0.0001 * rnd.float(f32)))), .little);
        @memset(row[264..], 0);
    }
    var rank: [260]f32 = undefined;
    for (&rank) |*v| v.* = rnd.floatNorm(f32) * 20;
    const normed = try testing.allocator.alloc(f32, 4 * H);
    defer testing.allocator.free(normed);
    for (normed) |*v| v.* = rnd.floatNorm(f32);
    const dw = try gpu.allocF32(wb.len / 4);
    const dr = try gpu.allocF32(260);
    const dn = try gpu.allocF32(4 * H);
    const dg = try gpu.allocF32(4 * H);
    defer for ([_]hal.DevPtr{ dw, dr, dn, dg }) |p| gpu.freeDev(p);
    try gpu.put(dw, @as([*]const f32, @ptrCast(wb.ptr))[0 .. wb.len / 4]);
    try gpu.put(dn, normed);
    var outs: [2][3]hal.DevPtr = undefined; // per way: out, codes, scales
    for (&outs) |*b| b.* = .{ try gpu.allocF32(H), try gpu.allocF32(H / 4), try gpu.allocF32(H / 64) };
    defer for (outs) |b| for (b) |p| gpu.freeDev(p);
    const rq = [2]hal.DevPtr{ try gpu.allocF32(256 / 4), try gpu.allocF32(256 / 64) };
    defer for (rq) |p| gpu.freeDev(p);
    var inv_hc: f32 = 0.25;
    var pw = dw;
    var pr = dr;
    var pn = dn;
    var pg = dg;
    { // apart (k_rank_act_q rewrites the rank's floats)
        try gpu.put(dr, &rank);
        var nr: u32 = 256;
        var q = rq[0];
        var s = rq[1];
        var p1 = [_]?*anyopaque{ &pr, &q, &s, &nr, &inv_hc };
        try gpu.launch(try gpu.func("k_rank_act_q"), .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &p1);
        var rows: u32 = 4 * H;
        if (hal.vulkan()) {
            var cols: u32 = 256;
            var p2 = [_]?*anyopaque{ &pw, &q, &s, &pg, &rows, &cols };
            try gpu.launch(try gpu.func("mv_warp_q8q8"), .{ (rows + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, &p2);
        } else {
            var p2 = [_]?*anyopaque{ &pw, &q, &s, &pg, &rows };
            try gpu.launch(try gpu.func("mvs_q8q8_256_16"), .{ 4 * H * 16 / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &p2);
        }
        var o = outs[0][0];
        var oq = outs[0][1];
        var os = outs[0][2];
        var hh: u32 = H;
        var hc: u32 = 4;
        var p3 = [_]?*anyopaque{ &pn, &pg, &o, &oq, &os, &hh, &hc };
        try gpu.launch(try gpu.func("k_mix_q"), .{ (H / 64 + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, &p3);
    }
    { // fused (128-block k_hc_up_mix4 across 2 back-to-back launches to verify counter reset)
        try gpu.ensureHcumCnt(H / 64);
        var o = outs[1][0];
        var oq = outs[1][1];
        var os = outs[1][2];
        var pc = gpu.hcum_cnt;
        var hh: u32 = H;
        for (0..2) |_| {
            try gpu.put(dr, &rank);
            var p = [_]?*anyopaque{ &pw, &pr, &pn, &o, &oq, &os, &pc, &hh, &inv_hc };
            try gpu.launch(try gpu.func("k_hc_up_mix4"), .{ H / 16, 1, 1 }, .{ 256, 1, 1 }, 0, &p);
        }
    }
    var got: [2][3][]f32 = undefined;
    for (&got, outs) |*g, b| for (g, b, [_]usize{ H, H / 4, H / 64 }) |*o, p, len| {
        o.* = try testing.allocator.alloc(f32, len);
        try gpu.get(o.*, p);
    };
    defer for (got) |g| for (g) |o| testing.allocator.free(o);
    if (hal.vulkan()) {
        for (got[0][0], got[1][0]) |a, b| try testing.expectApproxEqAbs(a, b, 1e-5);
        for (got[0][2], got[1][2]) |a, b| try testing.expectApproxEqAbs(a, b, 1e-6);
        const qa: []const i8 = @ptrCast(got[0][1]);
        const qb: []const i8 = @ptrCast(got[1][1]);
        for (qa, qb) |a, b| try testing.expect(@abs(@as(i16, a) - @as(i16, b)) <= 1);
    } else {
        for (0..3) |i| try testing.expectEqualSlices(u32, @ptrCast(got[0][i]), @ptrCast(got[1][i]));
    }
    try testing.expect(!gpu.failed);
}

test "k_hc_up_mix equals k_hc_up_mix_ref bit for bit (seeds, magnitudes); timing" {
    var gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.vulkan() or hal.metal) return @import("../testkit.zig").skip("CUDA only (mv_spec.cuh)", .{});
    const H = 2048;
    const rb = 272; // 256 int8, 4 f16 scales, padding
    const Case = struct { seed: u64, rank_scale: f32, norm_scale: f32, inv_hc: f32 };
    const cases = [_]Case{
        .{ .seed = 0x4c5e, .rank_scale = 20, .norm_scale = 1, .inv_hc = 0.25 },
        .{ .seed = 0x1234, .rank_scale = 0.001, .norm_scale = 0.001, .inv_hc = 0.25 },
        .{ .seed = 0x9999, .rank_scale = 1e4, .norm_scale = 100, .inv_hc = 0.25 },
        .{ .seed = 0x777, .rank_scale = 0, .norm_scale = 3, .inv_hc = 0.25 }, // zero rank: quantizer m == 0
        .{ .seed = 0x4242, .rank_scale = 3, .norm_scale = 0, .inv_hc = 0.25 }, // zero normed: mixed output 0
        .{ .seed = 0x5150, .rank_scale = 2, .norm_scale = 1, .inv_hc = 1.0 },
        .{ .seed = 0x5151, .rank_scale = 2, .norm_scale = 1, .inv_hc = 0.1 },
    };
    const dw = try gpu.allocF32(4 * H * rb / 4);
    const dr = try gpu.allocF32(256);
    const dn = try gpu.allocF32(4 * H);
    defer for ([_]hal.DevPtr{ dw, dr, dn }) |p| gpu.freeDev(p);
    var outs: [2][3]hal.DevPtr = undefined; // per way: out, codes, scales
    for (&outs) |*b| b.* = .{ try gpu.allocF32(H), try gpu.allocF32(H / 4), try gpu.allocF32(H / 64) };
    defer for (outs) |b| for (b) |p| gpu.freeDev(p);
    var got: [2][3][]f32 = undefined;
    for (&got, outs) |*g, b| for (g, b, [_]usize{ H, H / 4, H / 64 }) |*o, p, len| {
        _ = p;
        o.* = try testing.allocator.alloc(f32, len);
    };
    defer for (got) |g| for (g) |o| testing.allocator.free(o);
    const wb = try testing.allocator.alignedAlloc(u8, .@"16", 4 * H * rb);
    defer testing.allocator.free(wb);
    var rank: [256]f32 = undefined;
    const normed = try testing.allocator.alloc(f32, 4 * H);
    defer testing.allocator.free(normed);
    for (cases) |c| {
        var prng = std.Random.DefaultPrng.init(c.seed);
        const rnd = prng.random();
        for (0..4 * H) |r| {
            const row = wb[r * rb ..][0..rb];
            for (row[0..256]) |*b| b.* = rnd.int(u8);
            for (0..4) |g| std.mem.writeInt(u16, row[256 + 2 * g ..][0..2], @bitCast(@as(f16, @floatCast(0.0004 + 0.0001 * rnd.float(f32)))), .little);
            @memset(row[264..], 0);
        }
        for (&rank) |*v| v.* = rnd.floatNorm(f32) * c.rank_scale;
        for (normed) |*v| v.* = rnd.floatNorm(f32) * c.norm_scale;
        try gpu.put(dw, @as([*]const f32, @ptrCast(wb.ptr))[0 .. wb.len / 4]);
        try gpu.put(dr, &rank);
        try gpu.put(dn, normed);
        var pw = dw;
        var pr = dr;
        var pn = dn;
        var hh: u32 = H;
        var inv = c.inv_hc;
        for ([_]u8{ 0, 1 }) |way| {
            var o = outs[way][0];
            var oq = outs[way][1];
            var os = outs[way][2];
            var p = [_]?*anyopaque{ &pw, &pr, &pn, &o, &oq, &os, &hh, &inv };
            const f = if (way == 0) try gpu.func("k_hc_up_mix_ref") else try gpu.func("k_hc_up_mix");
            try gpu.launch(f, .{ H / 64, 1, 1 }, .{ if (way == 0) @as(u32, 1024) else 512, 1, 1 }, 0, &p);
        }
        for (&got, outs) |*g, b| for (g, b) |*o, p| try gpu.get(o.*, p);
        for (0..3) |i| try testing.expectEqualSlices(u32, @ptrCast(got[0][i]), @ptrCast(got[1][i]));
    }
    try testing.expect(!gpu.failed);
    { // timing: 1000 launches each, same buffers (the last case's inputs)
        var pw = dw;
        var pr = dr;
        var pn = dn;
        var hh: u32 = H;
        var inv: f32 = 0.25;
        var mark: [1]f32 = undefined;
        const us = struct {
            fn run(g: *Gpu, f: hal.Func, blk: u32, p: []?*anyopaque, reps: usize, mk: *[1]f32, mp: hal.DevPtr) !f64 {
                try g.launch(f, .{ H / 64, 1, 1 }, .{ blk, 1, 1 }, 0, p);
                try g.get(mk, mp); // waits for the warm-up run
                const t0 = Gpu.now();
                for (0..reps) |_| try g.launch(f, .{ H / 64, 1, 1 }, .{ blk, 1, 1 }, 0, p);
                try g.get(mk, mp);
                return @as(f64, @floatFromInt(Gpu.now() - t0)) / 1e3 / @as(f64, @floatFromInt(reps));
            }
        }.run;
        var o0 = outs[0][0];
        var oq0 = outs[0][1];
        var os0 = outs[0][2];
        var p_ref = [_]?*anyopaque{ &pw, &pr, &pn, &o0, &oq0, &os0, &hh, &inv };
        var o1 = outs[1][0];
        var oq1 = outs[1][1];
        var os1 = outs[1][2];
        var p_new = [_]?*anyopaque{ &pw, &pr, &pn, &o1, &oq1, &os1, &hh, &inv };
        const t_ref = try us(gpu, try gpu.func("k_hc_up_mix_ref"), 1024, &p_ref, 1000, &mark, outs[0][0]);
        const t_new = try us(gpu, try gpu.func("k_hc_up_mix"), 512, &p_new, 1000, &mark, outs[0][0]);
        std.debug.print("k_hc_up_mix timing (H=2048, 1000 launches): ref {d:.2} us, new {d:.2} us\n", .{ t_ref, t_new });
    }
    try testing.expect(!gpu.failed);
}

test "k_mv_silu_q8_512 equals k_silu_mul_q then mvs_q8q8_512_32, bit for bit" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.vulkan() or hal.metal) return @import("../testkit.zig").skip("CUDA only (mv_spec.cuh)", .{});
    const rows = 2048;
    const rb = 528; // 512 int8, 8 f16 scales
    var prng = std.Random.DefaultPrng.init(0x511);
    const rnd = prng.random();
    const wb = try testing.allocator.alignedAlloc(u8, .@"16", rows * rb);
    defer testing.allocator.free(wb);
    for (0..rows) |r| {
        const row = wb[r * rb ..][0..rb];
        for (row[0..512]) |*b| b.* = rnd.int(u8);
        for (0..8) |g| std.mem.writeInt(u16, row[512 + 2 * g ..][0..2], @bitCast(@as(f16, @floatCast(0.0004 + 0.0001 * rnd.float(f32)))), .little);
    }
    var g: [512]f32 = undefined;
    var u: [512]f32 = undefined;
    for (&g, &u) |*a, *b| {
        a.* = rnd.floatNorm(f32) * 3;
        b.* = rnd.floatNorm(f32);
    }
    const dw = try gpu.allocF32(wb.len / 4);
    const dg = try gpu.allocF32(512);
    const du = try gpu.allocF32(512);
    const dq = try gpu.allocF32(512 / 4);
    const ds = try gpu.allocF32(512 / 64);
    const y = [2]hal.DevPtr{ try gpu.allocF32(rows), try gpu.allocF32(rows) };
    defer for ([_]hal.DevPtr{ dw, dg, du, dq, ds, y[0], y[1] }) |p| gpu.freeDev(p);
    try gpu.put(dw, @as([*]const f32, @ptrCast(wb.ptr))[0 .. wb.len / 4]);
    try gpu.put(du, &u);
    var pw = dw;
    var pg = dg;
    var pu = du;
    var pq = dq;
    var ps = ds;
    var nn: u32 = 512;
    var nr: u32 = rows;
    { // apart (k_silu_mul_q rewrites g)
        try gpu.put(dg, &g);
        var p1 = [_]?*anyopaque{ &pg, &pu, &pq, &ps, &nn };
        try gpu.launch(try gpu.func("k_silu_mul_q"), .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &p1);
        var py = y[0];
        var p2 = [_]?*anyopaque{ &pw, &pq, &ps, &py, &nr };
        try gpu.launch(try gpu.func("mvs_q8q8_512_32"), .{ rows * 32 / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &p2);
    }
    { // fused (r1 and r2 both bit-exact)
        try gpu.put(dg, &g);
        var py = y[1];
        var p = [_]?*anyopaque{ &pw, &pg, &pu, &py, &nr };
        try gpu.launch(try gpu.func("k_mv_silu_q8_512_r2"), .{ rows / 16, 1, 1 }, .{ 256, 1, 1 }, 0, &p);
    }
    var got: [2][]f32 = undefined;
    for (&got, y) |*o, p| {
        o.* = try testing.allocator.alloc(f32, rows);
        try gpu.get(o.*, p);
    }
    defer for (got) |o| testing.allocator.free(o);
    try testing.expectEqualSlices(u32, @ptrCast(got[0]), @ptrCast(got[1]));
    try testing.expect(!gpu.failed);
}

test "k_mix_qn equals k_mix then k_quant_x over n tokens, bit for bit" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.metal) return error.SkipZigTest; // (no Metal twin)
    const H = 2048;
    const hc = 4;
    const T = 16;
    var prng = std.Random.DefaultPrng.init(0x313);
    const rnd = prng.random();
    const a = testing.allocator;
    const ng = try a.alloc(f32, 2 * T * hc * H); // normed, then gate
    defer a.free(ng);
    for (ng) |*v| v.* = rnd.floatNorm(f32) * 2;
    const dng = try gpu.allocF32(ng.len);
    defer gpu.freeDev(dng);
    try gpu.put(dng, ng);
    var bufs: [2][3]hal.DevPtr = undefined; // per way: values, codes, scales
    for (&bufs) |*b| b.* = .{ try gpu.allocF32(T * H), try gpu.allocF32(T * H / 4), try gpu.allocF32(T * H / 64) };
    defer for (bufs) |b| for (b) |p| gpu.freeDev(p);
    for ([_]u32{ 2, 3, T }) |nt| {
        for (bufs, 0..) |b, way| {
            var pn = dng;
            var pg = dng + 4 * T * hc * H;
            var o = b[0];
            var q = b[1];
            var s = b[2];
            var hh: u32 = H;
            var hcc: u32 = hc;
            var nn = nt;
            if (way == 0) {
                var p = [_]?*anyopaque{ &pn, &pg, &o, &q, &s, &hh, &hcc, &nn };
                try gpu.launch(try gpu.func("k_mix_qn"), .{ (H * nt / 64 + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, &p);
            } else {
                var p = [_]?*anyopaque{ &pn, &pg, &o, &hh, &hcc, &nn };
                try gpu.launch(try gpu.func("k_mix"), .{ (H * nt + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &p);
                var cnt: u32 = H * nt;
                var pq = [_]?*anyopaque{ &o, &q, &s, &cnt };
                try gpu.launch(try gpu.func("k_quant_x"), .{ (H * nt / 64 + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, &pq);
            }
        }
        var got: [2][3][]f32 = undefined;
        for (&got, bufs) |*g, b| for (g, b, [_]usize{ nt * H, nt * H / 4, nt * H / 64 }) |*o, p, len| {
            o.* = try a.alloc(f32, len);
            try gpu.get(o.*, p);
        };
        defer for (got) |g| for (g) |o| a.free(o);
        for (0..3) |i| try testing.expectEqualSlices(u32, @ptrCast(got[1][i]), @ptrCast(got[0][i]));
    }
    try testing.expect(!gpu.failed);
}
