//! The VRAM expert cache at the real expert shape: cached experts bit for bit the CPU
//! kernels (every format, ties in the int8 rounding), against f64 of the same codes too.
const std = @import("std");
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const xcache = @import("xcache.zig");
const bpx = @import("bpx.zig");
const bp3 = @import("../quant/bp3.zig");
const q4 = @import("../quant/q4.zig");
const silu = @import("math.zig").siluX;

const H = 2048;
const I = 512;
const E = 4;

fn gpuOrSkip() !*Gpu {
    return Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
}

/// Weights as the kernels see them: s (code - zp), row r (cols wide).
fn dequant(comptime is_bp3: bool, m: anytype, r: usize, cols: usize, out: []f64) void {
    var codes: [H]u8 = undefined;
    if (is_bp3) bpx.bp3Row(m, r, codes[0..cols]) else bpx.q4Row(m, r, codes[0..cols]);
    const zp: f64 = if (is_bp3) 3.5 else 7.5;
    for (0..cols) |c| {
        const s: f16 = @bitCast(bpx.scaleAt(m.scales_f16, r, c / 128, cols / 128));
        out[c] = @as(f64, @floatCast(s)) * (@as(f64, @floatFromInt(codes[c])) - zp);
    }
}

fn refExpert(gu: *const bp3.Bp3Matrix, dn: *const q4.Q4Matrix, x: []const f32, y: []f64) void {
    var w: [H]f64 = undefined;
    var g: [2 * I]f64 = undefined;
    for (0..2 * I) |r| {
        dequant(true, gu, r, H, &w);
        var s: f64 = 0;
        for (0..H) |c| s += w[c] * x[c];
        g[r] = s;
    }
    var act: [I]f64 = undefined;
    for (0..I) |i| act[i] = g[i] / (1 + @exp(-g[i])) * g[I + i];
    for (0..H) |r| {
        dequant(false, dn, r, I, w[0..I]);
        var s: f64 = 0;
        for (0..I) |c| s += w[c] * act[c];
        y[r] = s;
    }
}

fn cpuExpert(gu: *const bp3.Bp3Matrix, dn: *const q4.Q4Matrix, x: []const f32, y: []f32) void {
    var aq: [H]i8 align(64) = undefined;
    var sum: [H / bpx.ag]i32 = undefined;
    var sc: [H / bpx.ag]f32 = undefined;
    bpx.quantAct(x, &aq, &sum, &sc);
    var g: [2 * I]f32 = undefined;
    bpx.gemvGateUp(gu, &aq, &sum, &sc, &g);
    var act: [I]f32 = undefined;
    for (&act, g[0..I], g[I..]) |*a, gv, u| a.* = silu(gv) * u;
    var aq2: [I]i8 align(64) = undefined;
    var sum2: [I / bpx.ag]i32 = undefined;
    var s2: [I / bpx.ag]f32 = undefined;
    bpx.quantAct(&act, &aq2, &sum2, &s2);
    bpx.gemvDown(dn, &aq2, &sum2, &s2, y);
}

/// Groups whose int8 rounding meets ties: 127 sets the scale to 1, the rest k + 0.5.
fn ties(xv: []f32, rnd: std.Random) void {
    var g: usize = 0;
    while (g < xv.len) : (g += 128) {
        xv[g] = 127;
        for (xv[g + 1 .. g + 64]) |*v| v.* = @as(f32, @floatFromInt(rnd.intRangeAtMost(i32, -126, 125))) + 0.5;
    }
}

fn relErr(y: []const f32, ref: []const f64) f64 {
    var e: f64 = 0;
    var n: f64 = 0;
    for (y, ref) |a, b| {
        e += (a - b) * (a - b);
        n += b * b;
    }
    return @sqrt(e / n);
}

test "cached experts at the real shape: the slots hold the right experts, error vs CPU and f64" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    gpu.act8 = true;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x7c4);
    const rnd = prng.random();
    const Mat = @import("mat.zig").Mat;
    var gus: [E]bp3.Bp3Matrix = undefined;
    var dns: [E]q4.Q4Matrix = undefined;
    for (0..E) |e| {
        const wg = try a.alloc(f32, 2 * I * H);
        for (wg) |*v| v.* = rnd.floatNorm(f32) * 0.02;
        const wd = try a.alloc(f32, H * I);
        for (wd) |*v| v.* = rnd.floatNorm(f32) * 0.02;
        const gd = try a.alloc(u8, 2 * I / 8 * (H / 128) * bp3.tile_bytes);
        const gs = try a.alloc(u16, 2 * I * (H / 128));
        _ = bpx.quantExpert(null, Mat{ .enc = .f32, .rows = 2 * I, .cols = H, .data = std.mem.sliceAsBytes(wg) }, 0, 2 * I, 3, null, gd, gs);
        const dd = try a.alloc(u8, H / 8 * (I / 128) * q4.tile_bytes);
        const ds = try a.alloc(u16, H * (I / 128));
        _ = bpx.quantExpert(null, Mat{ .enc = .f32, .rows = H, .cols = I, .data = std.mem.sliceAsBytes(wd) }, 0, H, 4, null, dd, ds);
        gus[e] = .{ .rows = 2 * I, .cols = H, .n_groups = H / 128, .n_row_tiles = 2 * I / 8, .planes = gd.ptr, .scales_f16 = gs.ptr, .zeros_f16 = null };
        dns[e] = .{ .rows = H, .cols = I, .n_groups = I / 128, .n_row_tiles = H / 8, .nibbles = dd.ptr, .scales_f16 = ds.ptr, .zeros_f16 = null };
    }
    var xg: [E]bpx.XMat = undefined;
    var xd: [E]bpx.XMat = undefined;
    for (0..E) |e| {
        xg[e] = .ofBp3(gus[e]);
        xd[e] = .ofQ4(dns[e]);
    }
    const bp: bpx.Layer = .{ .gu = &xg, .dn = &xd };
    const slot_bytes = xcache.XCache.slotBytes(H, I);
    const x = (try xcache.XCache.init(gpa, gpu, 1, E, H, I, E * slot_bytes, 8, .{})).?;
    defer x.deinit();
    try testing.expectEqual(@as(usize, E), x.quota);
    // two fills a flush, as decode does: 0 and 1, then 2 and 3
    for (0..E / 2) |t| {
        x.beginToken();
        for (0..2) |k| {
            try x.missed(0, 2 * t + k, bp);
            try x.missed(0, 2 * t + k, bp);
        }
        try x.flushFills();
    }
    const dx = try gpu.allocF32(H);
    defer gpu.freeDev(dx);
    var xv: [H]f32 = undefined;
    var y: [H]f32 = undefined;
    var ref: [H]f64 = undefined;
    var cpu: [H]f32 = undefined;
    for (0..3) |case| {
        const outliers = case == 1;
        for (&xv) |*v| v.* = rnd.floatNorm(f32);
        // hidden states carry a few large channels: one int8 scale per 64 values limits the harm
        if (outliers) for (0..8) |i| {
            xv[i * 251] = 40;
        };
        if (case == 2) ties(&xv, rnd);
        try gpu.put(dx, &xv);
        const q = try x.quantIn(dx);
        const xs = .{ .xq = q[0], .xs = q[1] };
        var eg: f64 = 0;
        var ec: f64 = 0;
        var ed: f64 = 0;
        var mix: [H]f64 = @splat(0);
        const wts = [E]f32{ 0.4, 0.3, 0.2, 0.1 };
        var slots: [E]u32 = undefined;
        for (0..E) |e| {
            slots[e] = x.lookup(0, e).?;
            try x.run(slots[e .. e + 1], &.{1}, xs.xq, xs.xs);
            try gpu.get(&y, x.yg);
            for (&mix, y) |*m, v| m.* += wts[e] * v;
            refExpert(&gus[e], &dns[e], &xv, &ref);
            cpuExpert(&gus[e], &dns[e], &xv, &cpu);
            eg = @max(eg, relErr(&y, &ref));
            ec = @max(ec, relErr(&cpu, &ref));
            for (&ref, cpu) |*r, v| r.* = v;
            ed = @max(ed, relErr(&y, &ref));
            try testing.expectEqualSlices(u32, @ptrCast(&cpu), @ptrCast(&y));
        }
        std.debug.print("expert error vs f64 of the same codes (outliers {}): GPU cache {e:.3}, CPU {e:.3}; GPU vs CPU {e:.3}\n", .{ outliers, eg, ec, ed });
        // a wrong or mixed-up slot is off by ~100%
        try testing.expect(eg < 0.05 and eg <= 1.5 * ec + 1e-3);
        try testing.expect(ed == 0);
        // every hit at once, weighted: the sum of the single runs
        try x.run(&slots, &wts, xs.xq, xs.xs);
        try gpu.get(&y, x.yg);
        try testing.expect(relErr(&y, &mix) < 1e-5);
    }
}

test "routing on the GPU picks the CPU's experts in its order, with its weights" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    const moe = @import("moe.zig");
    const x = (try xcache.XCache.init(gpa, gpu, 1, 256, H, I, 0, 8, .{})).?;
    defer x.deinit();
    const lg = try gpu.allocF32(256);
    defer gpu.freeDev(lg);
    var prng = std.Random.DefaultPrng.init(0x7a7);
    var l: [256]f32 = undefined;
    for (0..40) |round| {
        const ne: usize = if (round % 3 == 0) 64 else 256;
        const k: usize = if (round % 4 == 0) 3 else 8;
        for (l[0..ne]) |*v| v.* = prng.random().floatNorm(f32) * 2;
        // ties: lower index wins
        if (round % 5 == 0) for (l[0..ne], 0..) |*v, i| {
            v.* = @floatFromInt(i % 7);
        };
        var cfg: @import("config.zig").Config = undefined;
        cfg.norm_topk_prob = round % 2 == 0;
        var sel: [8]u32 = undefined;
        var wts: [8]f32 = undefined;
        moe.route(&cfg, l[0..ne], sel[0..k], wts[0..k]);
        try gpu.put(lg, l[0..ne]);
        try x.route(lg, ne, k, cfg.norm_topk_prob);
        var tb: [9]f32 = undefined;
        var gw: [8]f32 = undefined;
        try gpu.get(&tb, x.table);
        try gpu.get(&gw, x.wts);
        const ids: [9]u32 = @bitCast(tb);
        try testing.expectEqual(@as(u32, @intCast(k)), ids[0]);
        try testing.expectEqualSlices(u32, sel[0..k], ids[1..][0..k]);
        try testing.expectEqualSlices(f32, wts[0..k], gw[0..k]);
    }
}

test "two fills into a layer's only slot in one token leave one expert mapped" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    gpu.act8 = true;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var gus: [2]bpx.XMat = undefined;
    var dns: [2]bpx.XMat = undefined;
    for (&gus, &dns) |*g, *d| {
        const gd = try a.alloc(u8, 2 * I / 8 * (H / 128) * bp3.tile_bytes);
        const gs = try a.alloc(u16, 2 * I * (H / 128));
        const dd = try a.alloc(u8, H / 8 * (I / 128) * q4.tile_bytes);
        const ds = try a.alloc(u16, H * (I / 128));
        for ([_][]u8{ gd, dd, std.mem.sliceAsBytes(gs), std.mem.sliceAsBytes(ds) }) |s| @memset(s, 0);
        g.* = .init(.bp3, 2 * I, H, gd.ptr, gs.ptr);
        d.* = .init(.q4, H, I, dd.ptr, ds.ptr);
    }
    const bp: bpx.Layer = .{ .gu = &gus, .dn = &dns };
    const slot_bytes = xcache.XCache.slotBytes(H, I);
    const x = (try xcache.XCache.init(gpa, gpu, 1, 2, H, I, slot_bytes, 8, .{ .policy = .lru2 })).?;
    defer x.deinit();
    try testing.expectEqual(@as(usize, 1), x.quota);
    x.beginToken();
    for (0..2) |e| {
        try x.missed(0, e, bp);
        try x.missed(0, e, bp);
    }
    try x.flushFills();
    // the slot holds expert 1: expert 0 must not hit it
    try testing.expectEqual(@as(?u32, null), x.lookup(0, 0));
    try testing.expectEqual(@as(?u32, 0), x.lookup(0, 1));
}

test "cached experts in every format (BP2, BP3, Q4 gate_up and down) are the CPU's bit for bit" {
    try everyFormat(H, I);
    try everyFormat(640, 384); // terms a row not a power of two: 10 and 6
}

fn everyFormat(comptime hh: usize, comptime ii: usize) !void {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    gpu.act8 = true;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x7c5 + hh);
    const rnd = prng.random();
    const Mat = @import("mat.zig").Mat;
    const X = bpx.XMat;
    const K = bpx.Kind;
    const wg = try a.alloc(f32, 2 * ii * hh);
    for (wg) |*v| v.* = rnd.floatNorm(f32) * 0.02;
    const wd = try a.alloc(f32, hh * ii);
    for (wd) |*v| v.* = rnd.floatNorm(f32) * 0.02;
    const dx = try gpu.allocF32(hh);
    defer gpu.freeDev(dx);
    for ([_][2]K{ .{ .bp2, .bp3 }, .{ .bp3, .q4 }, .{ .q4, .bp2 }, .{ .bp2, .q4 }, .{ .q4, .q4 } }, 0..) |f, round| {
        const gd = try a.alignedAlloc(u8, .@"64", 2 * ii / 8 * (hh / 128) * f[0].tileBytes() + 64);
        const gs = try a.alloc(u16, 2 * ii * (hh / 128));
        _ = bpx.quantExpert(null, Mat{ .enc = .f32, .rows = 2 * ii, .cols = hh, .data = std.mem.sliceAsBytes(wg) }, 0, 2 * ii, f[0].bits(), null, gd, gs);
        const dd = try a.alignedAlloc(u8, .@"64", hh / 8 * (ii / 128) * f[1].tileBytes() + 64);
        const ds = try a.alloc(u16, hh * (ii / 128));
        _ = bpx.quantExpert(null, Mat{ .enc = .f32, .rows = hh, .cols = ii, .data = std.mem.sliceAsBytes(wd) }, 0, hh, f[1].bits(), null, dd, ds);
        const gu = [_]X{.init(f[0], 2 * ii, hh, gd.ptr, gs.ptr)};
        const dn = [_]X{.init(f[1], hh, ii, dd.ptr, ds.ptr)};
        const bp: bpx.Layer = .{ .gu = &gu, .dn = &dn };
        try testing.expect(bpx.cacheable(bp));
        // slots sized for Q4 (any layer of a mixed file) and to the formats exactly
        for ([_][2]u8{ .{ 4, 4 }, .{ f[0].bits(), f[1].bits() } }) |bits| {
            const x = (try xcache.XCache.init(gpa, gpu, 1, 1, hh, ii, 8 << 20, 2, .{ .bits = bits })).?;
            defer x.deinit();
            try x.missed(0, 0, bp);
            try x.missed(0, 0, bp);
            try x.flushFills();
            x.setLayer(bp);
            var xv: [hh]f32 = undefined;
            for (&xv) |*v| v.* = rnd.floatNorm(f32);
            if (round % 2 == 1) ties(&xv, rnd);
            try gpu.put(dx, &xv);
            const q = try x.quantIn(dx);
            try x.run(&.{x.lookup(0, 0).?}, &.{1}, q[0], q[1]);
            var y: [hh]f32 = undefined;
            try gpu.get(&y, x.yg);
            // the CPU: the same formats through xmat
            var aq: [hh]i8 align(64) = undefined;
            var sum: [hh / bpx.ag]i32 = undefined;
            var sc: [hh / bpx.ag]f32 = undefined;
            bpx.quantAct(&xv, &aq, &sum, &sc);
            var g: [2 * ii]f32 = undefined;
            bpx.xmat.gemv(&gu[0], &aq, &sum, &sc, &g);
            var act: [ii]f32 = undefined;
            for (&act, g[0..ii], g[ii..]) |*o, gv, u| o.* = silu(gv) * u;
            var aq2: [ii]i8 align(64) = undefined;
            var sum2: [ii / bpx.ag]i32 = undefined;
            var s2: [ii / bpx.ag]f32 = undefined;
            bpx.quantAct(&act, &aq2, &sum2, &s2);
            var cpu: [hh]f32 = undefined;
            bpx.xmat.gemv(&dn[0], &aq2, &sum2, &s2, &cpu);
            try testing.expectEqualSlices(u32, @ptrCast(&cpu), @ptrCast(&y));
        }
    }
}

test "the hits and the CPU's rows sum on the GPU in routing order, as the CPU sums them" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    const x = (try xcache.XCache.init(gpa, gpu, 1, 1, H, I, 0, 8, .{})).?;
    defer x.deinit();
    var prng = std.Random.DefaultPrng.init(0x5a3);
    const rnd = prng.random();
    const yd = try gpu.allocF32(H);
    defer gpu.freeDev(yd);
    var yk: [8 * H]f32 = undefined;
    var cpu_rows: [8 * H]f32 = undefined;
    for (0..20) |round| {
        const k = 1 + round % 8;
        var codes: [8]u32 = undefined;
        var w: [8]f32 = undefined;
        var nh: u32 = 0;
        var nc: u32 = 0;
        var want: [H]f32 = @splat(0);
        for (0..k) |j| {
            w[j] = rnd.float(f32);
            const row = if (rnd.boolean()) blk: {
                codes[j] = nh;
                nh += 1;
                break :blk yk[(nh - 1) * H ..][0..H];
            } else blk: {
                codes[j] = xcache.XCache.miss_bit | nc;
                nc += 1;
                break :blk cpu_rows[(nc - 1) * H ..][0..H];
            };
            for (row) |*v| v.* = rnd.floatNorm(f32) * std.math.pow(f32, 10, rnd.floatNorm(f32));
            @import("math.zig").axpy(w[j], row, &want);
        }
        var tbl: [9]u32 = @splat(0);
        tbl[0] = nh;
        try gpu.put(x.table, @ptrCast(&tbl));
        try gpu.put(x.yk, yk[0 .. nh * H]);
        try x.sumMixed(codes[0..k], w[0..k], cpu_rows[0 .. nc * H], yd);
        var got: [H]f32 = undefined;
        try gpu.get(&got, yd);
        try testing.expectEqualSlices(u32, @ptrCast(&want), @ptrCast(&got));
    }
}

test "the cache's silu is the CPU's bit for bit, out to the clamps" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    const x = (try xcache.XCache.init(gpa, gpu, 1, 1, H, I, 0, 8, .{})).?;
    defer x.deinit();
    const mh = xcache.max_hits;
    var tbl: [1 + mh]u32 = @splat(0);
    tbl[0] = mh;
    try gpu.put(x.table, @ptrCast(&tbl));
    var prng = std.Random.DefaultPrng.init(0x51e);
    const rnd = prng.random();
    const ng = mh * I / 64;
    var gu: [mh * 2 * I]f32 = undefined;
    var g: [ng]f32 = undefined;
    const edges = [_]f32{ -100, -88, -87.5, -87, -86.9, 88, 88.5, 100, 0, -0.0, 1e-30, -1e-30 };
    for (0..40) |round| {
        // one nonzero gate a group, up 1: the group's scale is |silu(gate)| / 127
        @memset(&gu, 0);
        for (&g, 0..) |*v, j| {
            v.* = if (round == 0) edges[j % edges.len] else rnd.floatNorm(f32) * std.math.pow(f32, 4, rnd.floatNorm(f32));
            const h = j / (I / 64);
            const c = (j % (I / 64)) * 64 + rnd.uintLessThan(usize, 64);
            gu[h * 2 * I + c] = v.*;
            gu[h * 2 * I + I + c] = 1;
        }
        try gpu.put(x.gu, &gu);
        var gp = x.gu;
        var cnt = x.table;
        var aq = x.aq;
        var as = x.as;
        var Iu: u32 = I;
        var p = [_]?*anyopaque{ &gp, &cnt, &aq, &as, &Iu };
        try gpu.launch(x.k[1], .{ (I / 64 + 7) / 8, mh, 1 }, .{ 256, 1, 1 }, 0, &p);
        var got: [ng]f32 = undefined;
        try gpu.get(&got, x.as);
        for (g, got) |v, s| try testing.expectEqual(@as(u32, @bitCast(@abs(silu(v)) / 127)), @as(u32, @bitCast(s)));
    }
}

test "grouped rows (n = 2, 3, 4, 8) match per-row rows bit for bit, resident and cached" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    if (!xcache.groupedOn()) return @import("../testkit.zig").skip("grouped expert kernels are CUDA-only", .{});
    // the env switch reads once into xe_group; the checks below flip it and restore
    const saved_group = xcache.xe_group;
    defer xcache.xe_group = saved_group;
    gpu.act8 = true;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x7c6);
    const rnd = prng.random();
    const Mat = @import("mat.zig").Mat;
    const EE = 8;
    var gus: [EE]bp3.Bp3Matrix = undefined;
    var dns: [EE]q4.Q4Matrix = undefined;
    for (0..EE) |e| {
        const wg = try a.alloc(f32, 2 * I * H);
        for (wg) |*v| v.* = rnd.floatNorm(f32) * 0.02;
        const wd = try a.alloc(f32, H * I);
        for (wd) |*v| v.* = rnd.floatNorm(f32) * 0.02;
        const gd = try a.alloc(u8, 2 * I / 8 * (H / 128) * bp3.tile_bytes);
        const gs = try a.alloc(u16, 2 * I * (H / 128));
        _ = bpx.quantExpert(null, Mat{ .enc = .f32, .rows = 2 * I, .cols = H, .data = std.mem.sliceAsBytes(wg) }, 0, 2 * I, 3, null, gd, gs);
        const dd = try a.alloc(u8, H / 8 * (I / 128) * q4.tile_bytes);
        const ds = try a.alloc(u16, H * (I / 128));
        _ = bpx.quantExpert(null, Mat{ .enc = .f32, .rows = H, .cols = I, .data = std.mem.sliceAsBytes(wd) }, 0, H, 4, null, dd, ds);
        gus[e] = .{ .rows = 2 * I, .cols = H, .n_groups = H / 128, .n_row_tiles = 2 * I / 8, .planes = gd.ptr, .scales_f16 = gs.ptr, .zeros_f16 = null };
        dns[e] = .{ .rows = H, .cols = I, .n_groups = I / 128, .n_row_tiles = H / 8, .nibbles = dd.ptr, .scales_f16 = ds.ptr, .zeros_f16 = null };
    }
    var xg: [EE]bpx.XMat = undefined;
    var xd: [EE]bpx.XMat = undefined;
    for (0..EE) |e| {
        xg[e] = .ofBp3(gus[e]);
        xd[e] = .ofQ4(dns[e]);
    }
    const bp: bpx.Layer = .{ .gu = &xg, .dn = &xd };
    const slot_bytes = xcache.XCache.slotBytes(H, I);
    const x = (try xcache.XCache.init(gpa, gpu, 1, EE, H, I, EE * slot_bytes, 8, .{})).?;
    defer x.deinit();
    x.setLayer(bp);
    for (0..EE / 2) |t| {
        x.beginToken();
        for (0..2) |k| {
            try x.missed(0, 2 * t + k, bp);
            try x.missed(0, 2 * t + k, bp);
        }
        try x.flushFills();
    }
    try x.makeResident(0, bp);
    const mh = xcache.max_hits;
    const nmax = 8;
    var slot_of: [EE]u32 = undefined;
    for (0..EE) |e| slot_of[e] = x.lookup(0, e).?;
    // device rows: inputs and their int8 copies for all rows at once
    const dx = try gpu.allocF32(nmax * H);
    defer gpu.freeDev(dx);
    const xq = try gpu.allocF32(nmax * H / 4);
    defer gpu.freeDev(xq);
    const xs = try gpu.allocF32(nmax * H / 64);
    defer gpu.freeDev(xs);
    const xv = try a.alloc(f32, nmax * H);
    for (xv) |*v| v.* = rnd.floatNorm(f32);
    try gpu.put(dx, xv);
    {
        var px = dx;
        var pq = xq;
        var ps = xs;
        var cols: u32 = @intCast(nmax * H);
        var p = [_]?*anyopaque{ &px, &pq, &ps, &cols };
        try gpu.launch(try gpu.func("k_xe_quant"), .{ @intCast((nmax * H / 64 + 7) / 8), 1, 1 }, .{ 256, 1, 1 }, 0, &p);
    }
    const tbl = try a.alloc(u32, nmax * (1 + mh));
    const tbl_dev = try gpu.allocF32(nmax * (1 + mh));
    defer gpu.freeDev(tbl_dev);
    const ord_dev = try gpu.allocF32(nmax * (1 + mh));
    defer gpu.freeDev(ord_dev);
    const w_dev = try gpu.allocF32(nmax * mh);
    defer gpu.freeDev(w_dev);
    const yk_g = try gpu.allocF32(nmax * mh * H);
    defer gpu.freeDev(yk_g);
    const yk_r = try gpu.allocF32(nmax * mh * H);
    defer gpu.freeDev(yk_r);
    const y_g = try gpu.allocF32(nmax * H);
    defer gpu.freeDev(y_g);
    const y_r = try gpu.allocF32(nmax * H);
    defer gpu.freeDev(y_r);
    const ws: xcache.GroupWs = .{
        .gu = try gpu.allocF32(nmax * mh * 2 * I),
        .aq = try gpu.allocF32(nmax * mh * I / 4),
        .as_ = try gpu.allocF32(nmax * mh * (I / 64)),
        .work = try gpu.allocF32(4 * nmax * mh + 3),
    };
    defer gpu.freeDev(ws.gu);
    defer gpu.freeDev(ws.aq);
    defer gpu.freeDev(ws.as_);
    defer gpu.freeDev(ws.work);
    const yk_host = try a.alloc(f32, nmax * mh * H);
    const yk_ref = try a.alloc(f32, nmax * mh * H);
    const y_host = try a.alloc(f32, nmax * H);
    const y_ref = try a.alloc(f32, nmax * H);
    const wts = try a.alloc(f32, nmax * mh);
    for (wts) |*v| v.* = rnd.float(f32);
    // per n, overlapping (mode 0: every row picks the same experts) and disjoint-ish
    // choices (mode 1: rows partition the experts, varying counts, an empty last row)
    for ([_]usize{ 2, 3, 4, 8 }) |n| {
        for (0..2) |mode| {
            var cnts: [nmax]u32 = undefined;
            var total: u32 = 0;
            for (0..n) |r| {
                const cnt: u32 = if (mode == 0) 3 else if (r == n - 1) 0 else @intCast(1 + r % 2);
                cnts[r] = cnt;
                total += cnt;
                tbl[r * (1 + mh)] = cnt;
                for (0..cnt) |j| {
                    const e: usize = if (mode == 0) j else (r * (1 + j)) % EE;
                    tbl[r * (1 + mh) + 1 + j] = @intCast(e); // resident slot = expert, replaced below for cached
                }
            }
            for (0..2) |kind| { // 0: cached slots, 1: resident (expert numbers)
                const resident = kind == 1;
                for (0..n) |r| for (0..cnts[r]) |j| {
                    const e: usize = if (mode == 0) j else (r * (1 + j)) % EE;
                    tbl[r * (1 + mh) + 1 + j] = if (resident) @intCast(e) else slot_of[e];
                };
                try gpu.put(tbl_dev, std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(tbl[0 .. n * (1 + mh)])));
                const pool = if (resident) x.res[0] else x.pool;
                const stride = if (resident) x.slot_bytes else x.stride;
                try x.hitsGrouped(pool, stride, tbl_dev, n, xq, xs, yk_g, ws, nmax * mh, total);
                for (0..n) |r| try x.hitsRow(pool, tbl_dev + r * (1 + mh) * 4, xq + r * H, xs + r * (H / 64) * 4, yk_r + r * mh * H * 4, cnts[r]);
                try gpu.get(yk_host[0 .. n * mh * H], yk_g);
                try gpu.get(yk_ref[0 .. n * mh * H], yk_r);
                try testing.expectEqualSlices(u32, @ptrCast(yk_ref[0 .. n * mh * H]), @ptrCast(yk_host[0 .. n * mh * H]));
                // the rows' sums over their hits, in routing order (identity orders)
                const ord = try a.alloc(u32, n * (1 + mh));
                for (0..n) |r| {
                    ord[r * (1 + mh)] = cnts[r];
                    for (0..cnts[r]) |j| ord[r * (1 + mh) + 1 + j] = @intCast(j);
                }
                try gpu.put(ord_dev, std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(ord)));
                try gpu.put(w_dev, wts[0 .. n * mh]);
                try x.sumRows(n, ord_dev, w_dev, yk_g, 0, y_g);
                try x.sumRows(n, ord_dev, w_dev, yk_r, 0, y_r);
                try gpu.get(y_host[0 .. n * H], y_g);
                try gpu.get(y_ref[0 .. n * H], y_r);
                try testing.expectEqualSlices(u32, @ptrCast(y_ref[0 .. n * H]), @ptrCast(y_host[0 .. n * H]));
            }
        }
    }
    // routed resident: one routing launch vs per-row route + runRouted, final sums alike
    const lg = try gpu.allocF32(nmax * EE);
    defer gpu.freeDev(lg);
    const lv = try a.alloc(f32, nmax * EE);
    for (lv) |*v| v.* = rnd.floatNorm(f32) * 2;
    try gpu.put(lg, lv);
    for ([_]bool{ true, false }) |norm| {
        for ([_]usize{ 2, 3, 4, 8 }) |n| {
            const k = 3;
            try x.routeN(lg, n, EE, k, norm, tbl_dev, ord_dev, w_dev);
            try x.hitsGrouped(x.res[0], x.slot_bytes, tbl_dev, n, xq, xs, yk_g, ws, nmax * mh, @intCast(n * k));
            try x.sumRows(n, ord_dev, w_dev, yk_g, 0, y_g);
            try gpu.get(y_host[0 .. n * H], y_g);
            var ref_w: [mh]f32 = undefined;
            const got_tbl = try a.alloc(u32, n * (1 + mh));
            const got_w = try a.alloc(f32, n * mh);
            try gpu.get(std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(got_tbl)), tbl_dev);
            try gpu.get(got_w, w_dev);
            for (0..n) |r| {
                try x.route(lg + r * EE * 4, EE, k, norm);
                var tb: [1 + mh]f32 = undefined;
                try gpu.get(&tb, x.table);
                try gpu.get(&ref_w, x.wts);
                const tb_ids: [1 + mh]u32 = @bitCast(tb);
                try testing.expectEqualSlices(u32, tb_ids[0 .. k + 1], got_tbl[r * (1 + mh) ..][0 .. k + 1]);
                try testing.expectEqualSlices(f32, ref_w[0..k], got_w[r * mh ..][0..k]);
                try x.runRouted(0, k, xq + r * H, xs + r * (H / 64) * 4, y_r + r * H * 4);
                const one_ref = try a.alloc(f32, H);
                try gpu.get(one_ref, y_r + r * H * 4);
                try testing.expectEqualSlices(u32, @ptrCast(one_ref), @ptrCast(y_host[r * H ..][0..H]));
            }
        }
    }
    // 1000 launches: the layer's expert stages grouped vs per row (n = 8, cached,
    // overlapping tables from the loop above rebuilt with 3 hits a row)
    {
        const n = 8;
        for (0..n) |r| {
            tbl[r * (1 + mh)] = 3;
            for (0..3) |j| tbl[r * (1 + mh) + 1 + j] = slot_of[j];
        }
        try gpu.put(tbl_dev, std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(tbl[0 .. n * (1 + mh)])));
        const sync = struct {
            fn f(g: *Gpu) void {
                @import("../gpu/hal.zig").Backend.syncStream(g.stream) catch {};
            }
        }.f;
        const t0g = Gpu.now();
        for (0..1000) |_| try x.hitsGrouped(x.pool, x.stride, tbl_dev, n, xq, xs, yk_g, ws, nmax * mh, 24);
        sync(gpu);
        const grouped_ns = Gpu.now() - t0g;
        const t0r = Gpu.now();
        for (0..1000) |_| for (0..n) |r| try x.hitsRow(x.pool, tbl_dev + r * (1 + mh) * 4, xq + r * H, xs + r * (H / 64) * 4, yk_r + r * mh * H * 4, 3);
        sync(gpu);
        const perrow_ns = Gpu.now() - t0r;
        std.debug.print("grouped vs per-row hits (n=8, 1000 iterations): {d} ns/it grouped, {d} ns/it per-row\n", .{ grouped_ns / 1000, perrow_ns / 1000 });
    }
    // the env switch: 0 (or false here) forces the per-row path
    xcache.xe_group = false;
    try testing.expect(!xcache.groupedOn());
    xcache.xe_group = true;
    try testing.expect(xcache.groupedOn());
    try testing.expect(!gpu.failed);
}

test "tcq3 layers stay off the VRAM cache (the CPU runs them)" {
    var d: [384]u8 = @splat(0);
    var s: [8]u16 = @splat(0);
    const gu = [_]bpx.XMat{bpx.XMat.init(.tcq3, 8, 128, &d, &s)};
    const dn = [_]bpx.XMat{bpx.XMat.init(.q4, 8, 128, &d, &s)};
    try testing.expect(!bpx.cacheable(.{ .gu = &gu, .dn = &dn }));
}
