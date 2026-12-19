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

test "cached experts in every format (BP2, BP3, Q4, and on CUDA q6, q8s; gate_up and down) are the CPU's bit for bit" {
    try everyFormat(H, I);
    try everyFormat(640, 384); // terms a row not a power of two: 10 and 6
    try everyFormat(128, 128); // the wide tiny shape: lanes 2, P 16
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
    for ([_][2]K{ .{ .bp2, .bp3 }, .{ .bp3, .q4 }, .{ .q4, .bp2 }, .{ .bp2, .q4 }, .{ .q4, .q4 }, .{ .q6, .q6 }, .{ .q8s, .q8s }, .{ .q6, .q8s }, .{ .q8s, .q4 }, .{ .q4, .q6 } }, 0..) |f, round| {
        const hal = @import("../gpu/hal.zig");
        if (@max(f[0].bits(), f[1].bits()) > 4 and (hal.hip or hal.api == .vulkan)) continue; // q6 and q8s: CUDA only (bpx.cudaOnly)
        const gd = try a.alignedAlloc(u8, .@"64", 2 * ii / 8 * (hh / 128) * f[0].tileBytes() + 64);
        const gs = try a.alloc(u16, 2 * ii * (hh / 128));
        _ = bpx.quantExpertKind(null, Mat{ .enc = .f32, .rows = 2 * ii, .cols = hh, .data = std.mem.sliceAsBytes(wg) }, 0, 2 * ii, f[0], null, null, gd, gs);
        const dd = try a.alignedAlloc(u8, .@"64", hh / 8 * (ii / 128) * f[1].tileBytes() + 64);
        const ds = try a.alloc(u16, hh * (ii / 128));
        _ = bpx.quantExpertKind(null, Mat{ .enc = .f32, .rows = hh, .cols = ii, .data = std.mem.sliceAsBytes(wd) }, 0, hh, f[1], null, null, dd, ds);
        const gu = [_]X{.init(f[0], 2 * ii, hh, gd.ptr, gs.ptr)};
        const dn = [_]X{.init(f[1], hh, ii, dd.ptr, ds.ptr)};
        const bp: bpx.Layer = .{ .gu = &gu, .dn = &dn };
        try testing.expect(bpx.cacheable(bp));
        // slots sized for Q4 (any layer of a mixed file) and to the formats exactly
        for ([_][2]u8{ .{ 8, 8 }, .{ 4, 4 }, .{ f[0].bits(), f[1].bits() } }) |bits| {
            if (f[0].bits() > bits[0] or f[1].bits() > bits[1]) continue; // a Q4-sized slot takes no q6/q8s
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

test "runEach and sumMixed upload from the pinned ring, in one graph segment (audit D2)" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    if (!@import("../gpu/hal.zig").Backend.graphsAvailable()) return error.SkipZigTest;
    const x = (try xcache.XCache.init(gpa, gpu, 1, 1, H, I, 0, 8, .{})).?;
    defer x.deinit();
    try testing.expect(x.putr.host_ptr != null); // the ring took mixbuf/table/wts
    const yd = try gpu.allocF32(H);
    defer gpu.freeDev(yd);
    const dx = try gpu.allocF32(H);
    defer gpu.freeDev(dx);
    var xv: [H]f32 = undefined;
    for (&xv, 0..) |*v, i| v.* = @floatFromInt(@as(i32, @intCast(i % 13)) - 6);
    try gpu.put(dx, &xv);
    const q = try x.quantIn(dx);
    var cpu: [H]f32 = undefined;
    for (&cpu, 0..) |*v, i| v.* = @floatFromInt(@as(i32, @intCast(i % 7)) - 3);
    gpu.graphs_on = true;
    defer gpu.graphs_on = false;
    // each pass a token, as devstep runs them: beginToken re-arms D3's once-a-token
    // fills wait (fillsReady), which cuts a segment at the first pool reader
    x.beginToken();
    gpu.stepBegin();
    try x.runEach(&.{}, q[0], q[1]);
    try x.sumMixed(&.{xcache.XCache.miss_bit | 0}, &.{0.5}, &cpu, yd);
    try gpu.segEnd();
    try gpu.segEnd(); // the pageable path would have cut a segment per put: no replay yet
    const r0 = gpu.rerecords;
    x.beginToken();
    gpu.stepBegin();
    try x.runEach(&.{}, q[0], q[1]);
    // another token's miss count (two CPU rows, the second weighted 0): same graph
    var cpu2: [2 * H]f32 = undefined;
    @memcpy(cpu2[0..H], &cpu);
    @memcpy(cpu2[H..], &cpu);
    try x.sumMixed(&.{ xcache.XCache.miss_bit | 0, xcache.XCache.miss_bit | 1 }, &.{ 0.5, 0 }, &cpu2, yd);
    try gpu.segEnd();
    try testing.expectEqual(r0, gpu.rerecords); // replayed, not re-recorded
    try testing.expect(gpu.replays > 0);
    var got: [H]f32 = undefined;
    try gpu.get(&got, yd);
    for (&got, &cpu) |*g, cv| g.* = g.* - 0.5 * cv;
    for (got) |g| try testing.expectEqual(@as(f32, 0), g);
}

test "routeRows: table/wts are sized at init and never move (plain graphs keep their signatures)" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    const x = (try xcache.XCache.init(gpa, gpu, 1, E, H, I, 0, 2, .{})).?;
    defer x.deinit();
    const table0 = x.table;
    const wts0 = x.wts;
    const lg = try gpu.allocF32(2 * E);
    defer gpu.freeDev(lg);
    try gpu.put(lg, &[_]f32{ 0.5, 1, 2, 3, 0.5, 1, 2, 3 });
    // rows are pre-reserved at init: no reserve needed, and none may move them
    try x.reserveRows(2);
    try testing.expectEqual(table0, x.table);
    try testing.expectEqual(wts0, x.wts);
    try testing.expectError(error.RouteRowsUnreserved, x.reserveRows(xcache.max_route_rows + 1));
    try x.routeRows(lg, E, 2, true, 2);
    // row r's block: count, then the top 2 experts ascending: 2 (2.0), 3 (3.0)
    var tab: [2 * (1 + 2)]u32 = undefined;
    try gpu.get(std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(&tab)), x.table);
    try testing.expectEqualSlices(u32, &.{ 2, 2, 3, 2, 2, 3 }, &tab);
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

test "a fill lands before its first hit kernel reads it, bit for bit (D3)" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    gpu.act8 = true;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0xd3f11);
    const rnd = prng.random();
    var gus: [2]bp3.Bp3Matrix = undefined;
    var dns: [2]q4.Q4Matrix = undefined;
    for (0..2) |e| {
        const wg = try a.alloc(f32, 2 * I * H);
        for (wg) |*v| v.* = rnd.floatNorm(f32) * 0.02;
        const wd = try a.alloc(f32, H * I);
        for (wd) |*v| v.* = rnd.floatNorm(f32) * 0.02;
        const gd = try a.alloc(u8, 2 * I / 8 * (H / 128) * bp3.tile_bytes);
        const gs = try a.alignedAlloc(u16, .@"64", 2 * I * (H / 128));
        _ = bpx.quantExpert(null, .{ .enc = .f32, .rows = 2 * I, .cols = H, .data = std.mem.sliceAsBytes(wg) }, 0, 2 * I, 3, null, gd, gs);
        const dd = try a.alloc(u8, H / 8 * (I / 128) * q4.tile_bytes);
        const ds = try a.alignedAlloc(u16, .@"64", H * (I / 128));
        _ = bpx.quantExpert(null, .{ .enc = .f32, .rows = H, .cols = I, .data = std.mem.sliceAsBytes(wd) }, 0, H, 4, null, dd, ds);
        gus[e] = .{ .rows = 2 * I, .cols = H, .n_groups = H / 128, .n_row_tiles = 2 * I / 8, .planes = gd.ptr, .scales_f16 = gs.ptr, .zeros_f16 = null };
        dns[e] = .{ .rows = H, .cols = I, .n_groups = I / 128, .n_row_tiles = H / 8, .nibbles = dd.ptr, .scales_f16 = ds.ptr, .zeros_f16 = null };
    }
    var xg: [2]bpx.XMat = undefined;
    var xd: [2]bpx.XMat = undefined;
    for (0..2) |e| {
        xg[e] = .ofBp3(gus[e]);
        xd[e] = .ofQ4(dns[e]);
    }
    const bp: bpx.Layer = .{ .gu = &xg, .dn = &xd };
    const slot_bytes = xcache.XCache.slotBytes(H, I);
    const x = (try xcache.XCache.init(gpa, gpu, 1, 2, H, I, 2 * slot_bytes, 8, .{ .policy = .lru2, .fills = 2 })).?;
    defer x.deinit();
    x.beginToken();
    for (0..2) |e| {
        try x.missed(0, e, bp);
        try x.missed(0, e, bp);
    }
    try x.flushFills();
    // the fills must be left in flight on a side stream (D3), unwatched until a pool reader waits
    try testing.expect(x.fstream != null and x.fdone != null); // a compile error on the old main-stream code
    try testing.expect(!x.fills_waited);
    x.setLayer(bp);
    const dx = try gpu.allocF32(H);
    defer gpu.freeDev(dx);
    var xv: [H]f32 = undefined;
    for (&xv) |*v| v.* = rnd.floatNorm(f32);
    try gpu.put(dx, &xv);
    const q = try x.quantIn(dx);
    var y: [H]f32 = undefined;
    for (0..2) |e| {
        try x.run(&.{x.lookup(0, e).?}, &.{1}, q[0], q[1]);
        try gpu.get(&y, x.yg);
        // the CPU oracle on the same bytes: a raced fill reads as garbage and fails here
        var cpu: [H]f32 = undefined;
        cpuExpert(&gus[e], &dns[e], &xv, &cpu);
        try testing.expectEqualSlices(u32, @ptrCast(&cpu), @ptrCast(&y));
    }
    try testing.expect(x.fills_waited); // set only by the wait in hitKernels: without the fill stream there is nothing to wait on
}

test "fills on every other token leave the step's graphs replaying (D3)" {
    const hal = @import("../gpu/hal.zig");
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    if (!hal.Backend.graphsAvailable()) return error.SkipZigTest;
    gpu.act8 = true;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    // two experts of zeros taking one slot in turn; an empty hit table: the kernels launch
    // as a round's do, and nothing reads a slot
    var xg: [2]bpx.XMat = undefined;
    var xd: [2]bpx.XMat = undefined;
    for (&xg, &xd) |*g, *d| {
        const gd = try a.alloc(u8, 2 * I / 8 * (H / 128) * bp3.tile_bytes);
        const gs = try a.alignedAlloc(u16, .@"64", 2 * I * (H / 128));
        const dd = try a.alloc(u8, H / 8 * (I / 128) * q4.tile_bytes);
        const ds = try a.alignedAlloc(u16, .@"64", H * (I / 128));
        for ([_][]u8{ gd, std.mem.sliceAsBytes(gs), dd, std.mem.sliceAsBytes(ds) }) |b| @memset(b, 0);
        g.* = .ofBp3(.{ .rows = 2 * I, .cols = H, .n_groups = H / 128, .n_row_tiles = 2 * I / 8, .planes = gd.ptr, .scales_f16 = gs.ptr, .zeros_f16 = null });
        d.* = .ofQ4(.{ .rows = H, .cols = I, .n_groups = I / 128, .n_row_tiles = H / 8, .nibbles = dd.ptr, .scales_f16 = ds.ptr, .zeros_f16 = null });
    }
    const bp: bpx.Layer = .{ .gu = &xg, .dn = &xd };
    const x = (try xcache.XCache.init(gpa, gpu, 1, 2, H, I, xcache.XCache.slotBytes(H, I), 8, .{ .policy = .lru2, .fills = 1 })).?;
    defer x.deinit();
    x.setLayer(bp);
    var none: [1 + xcache.max_hits]f32 = @splat(0);
    try gpu.put(x.table, &none);
    const dx = try gpu.allocF32(H);
    defer gpu.freeDev(dx);
    var xv: [H]f32 = @splat(0);
    try gpu.put(dx, &xv);
    gpu.graphs_on = true;
    defer gpu.graphs_on = false;
    defer gpu.segAbort();
    for (0..8) |t| {
        gpu.stepBegin();
        x.beginToken();
        const q = try x.quantIn(dx); // opens the segment (a rotated round's rowX does too)
        try x.hitsRow(x.pool, x.table, q[0], q[1], x.yk); // the token's first pool reader, inside it
        try gpu.segEnd();
        if (t % 2 == 1) for (0..2) |_| try x.missed(0, t / 2 % 2, bp); // a fill after odd tokens
        try x.flushFills();
    }
    try hal.Backend.syncStream(gpu.stream);
    try testing.expectEqual(@as(u64, 4), x.s.fills);
    try testing.expectEqual(@as(u64, 0), gpu.rerecords); // a cut only after fills moved the segments
    try testing.expect(gpu.replays > 0 and !gpu.failed);
}

test "grouped rows (n = 2, 3, 4, 8) match per-row rows bit for bit, resident and cached" {
    const hal = @import("../gpu/hal.zig");
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    // the env switch reads once into xe_group: on here whatever ZINC_XE_GROUP says, restored after
    const saved_group = xcache.xe_group;
    defer xcache.xe_group = saved_group;
    xcache.xe_group = true;
    if (!xcache.groupedOn()) return @import("../testkit.zig").skip("grouped expert kernels are CUDA-only", .{});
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
    try x.makeResident(0, bp, .experts);
    const xrot = try @import("xrot.zig").XRot.init(gpa, gpu, H, I) orelse return error.SkipZigTest;
    defer xrot.deinit(gpa);
    defer x.rot = null; // (before x.deinit, which would free it too)
    const mh = xcache.max_hits;
    const nmax = 8;
    var slot_of: [EE]u32 = undefined;
    for (0..EE) |e| slot_of[e] = x.lookup(0, e).?;
    const Rows = struct { xq: hal.DevPtr, xs: hal.DevPtr };
    const rowsBuf = struct {
        fn f(g: *Gpu) !Rows {
            return .{ .xq = try g.allocF32(nmax * H / 4), .xs = try g.allocF32(nmax * H / 64) };
        }
    }.f;
    // the rows' f32 x, their int8 copies (k_xe_quant), and the rotated ones made for all rows
    const dx = try gpu.allocF32(nmax * H);
    defer gpu.freeDev(dx);
    const plain = try rowsBuf(gpu);
    defer gpu.freeDev(plain.xq);
    defer gpu.freeDev(plain.xs);
    const rotd = try rowsBuf(gpu);
    defer gpu.freeDev(rotd.xq);
    defer gpu.freeDev(rotd.xs);
    const xv = try a.alloc(f32, nmax * H);
    for (xv) |*v| v.* = rnd.floatNorm(f32);
    try gpu.put(dx, xv);
    {
        var px = dx;
        var pq = plain.xq;
        var ps = plain.xs;
        var cols: u32 = @intCast(nmax * H);
        var p = [_]?*anyopaque{ &px, &pq, &ps, &cols };
        try gpu.launch(try gpu.func("k_xe_quant"), .{ @intCast((nmax * H / 64 + 7) / 8), 1, 1 }, .{ 256, 1, 1 }, 0, &p);
    }
    const gu_seed: u32 = 0x51ed;
    const dn_seed: u32 = 0xd0e5;
    // rotXGrouped: each row's slice as XRot.x makes it for that row alone
    {
        try x.rotXGrouped(dx, nmax, rotd.xq, rotd.xs, gu_seed);
        const gq = try a.alloc(f32, nmax * H / 4);
        const gsc = try a.alloc(f32, nmax * H / 64);
        try gpu.get(gq, rotd.xq);
        try gpu.get(gsc, rotd.xs);
        const rq = try a.alloc(f32, H / 4);
        const rs = try a.alloc(f32, H / 64);
        for (0..nmax) |r| {
            try xrot.x(dx + r * H * 4, gu_seed);
            try gpu.get(rq, xrot.xq);
            try gpu.get(rs, xrot.xs);
            try testing.expectEqualSlices(u32, @ptrCast(rq), @ptrCast(gq[r * H / 4 ..][0 .. H / 4]));
            try testing.expectEqualSlices(u32, @ptrCast(rs), @ptrCast(gsc[r * H / 64 ..][0 .. H / 64]));
        }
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
    };
    defer gpu.freeDev(ws.gu);
    defer gpu.freeDev(ws.aq);
    defer gpu.freeDev(ws.as_);
    const yk_host = try a.alloc(f32, nmax * mh * H);
    const yk_ref = try a.alloc(f32, nmax * mh * H);
    const y_host = try a.alloc(f32, nmax * H);
    const y_ref = try a.alloc(f32, nmax * H);
    // the slots neither path writes hold the same poison in both: a missed write shows
    const poison: []f32 = @ptrCast(try a.alloc(u32, nmax * mh * H));
    @memset(@as([]u32, @ptrCast(poison)), 0xffffffff);
    const wts = try a.alloc(f32, nmax * mh);
    for (wts) |*v| v.* = rnd.float(f32);
    try gpu.put(w_dev, wts);
    const ord = try a.alloc(u32, nmax * (1 + mh));
    var cnts: [nmax]u32 = undefined;
    var cases: usize = 0;
    // choices per n: 0 disjoint (the rows split the experts), 1 partial overlap (varying
    // counts, an empty row), 2 every row all 8 experts in its own order (k = 8, as the model)
    for ([_]usize{ 2, 3, 4, 8 }) |n| for (0..3) |mode| {
        for (0..n) |r| {
            const per = EE / n;
            const cnt: u32 = switch (mode) {
                0 => @intCast(per),
                1 => if (n > 2 and r == 1) 0 else @intCast(1 + (3 * r) % 5),
                else => EE,
            };
            cnts[r] = cnt;
            tbl[r * (1 + mh)] = cnt;
            ord[r * (1 + mh)] = cnt;
            for (0..cnt) |j| {
                const e: usize = switch (mode) {
                    0 => r * per + j,
                    1 => (r + 3 * j) % EE,
                    else => (EE - 1 - j + r) % EE,
                };
                tbl[r * (1 + mh) + 1 + j] = @intCast(e); // expert numbers; slots below
                ord[r * (1 + mh) + 1 + j] = @intCast(j);
            }
        }
        try gpu.put(ord_dev, std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(ord[0 .. n * (1 + mh)])));
        for (0..3) |kind| { // 0: cached slots, 1: resident (expert numbers), 2: cached, rotated
            const resident = kind == 1;
            const rot = kind == 2;
            const t = try a.dupe(u32, tbl[0 .. n * (1 + mh)]);
            if (!resident) for (0..n) |r| for (t[r * (1 + mh) + 1 ..][0..cnts[r]]) |*s| {
                s.* = slot_of[s.*];
            };
            try gpu.put(tbl_dev, std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(t)));
            try gpu.put(yk_g, poison[0 .. n * mh * H]);
            try gpu.put(yk_r, poison[0 .. n * mh * H]);
            x.rot = if (rot) xrot else null;
            x.rot_seed = dn_seed;
            const pool = if (resident) x.res[0] else x.pool;
            const stride = if (resident) x.slot_bytes else x.stride;
            const in = if (rot) rotd else plain;
            try x.hitsGrouped(pool, stride, tbl_dev, n, mh, in.xq, in.xs, yk_g, ws);
            for (0..n) |r| {
                const q: [2]hal.DevPtr = if (rot) blk: {
                    try xrot.x(dx + r * H * 4, gu_seed);
                    break :blk .{ xrot.xq, xrot.xs };
                } else .{ plain.xq + r * H, plain.xs + r * (H / 64) * 4 };
                try x.hitsRow(pool, tbl_dev + r * (1 + mh) * 4, q[0], q[1], yk_r + r * mh * H * 4);
            }
            x.rot = null;
            try gpu.get(yk_host[0 .. n * mh * H], yk_g);
            try gpu.get(yk_ref[0 .. n * mh * H], yk_r);
            try testing.expectEqualSlices(u32, @ptrCast(yk_ref[0 .. n * mh * H]), @ptrCast(yk_host[0 .. n * mh * H]));
            // each row's hits summed in its routing order
            try x.sumRows(n, ord_dev, w_dev, yk_g, 0, y_g);
            try x.sumRows(n, ord_dev, w_dev, yk_r, 0, y_r);
            try gpu.get(y_host[0 .. n * H], y_g);
            try gpu.get(y_ref[0 .. n * H], y_r);
            try testing.expectEqualSlices(u32, @ptrCast(y_ref[0 .. n * H]), @ptrCast(y_host[0 .. n * H]));
            cases += 1;
        }
    };
    try testing.expectEqual(4 * 3 * 3, cases);
    // routed resident layers: one routing launch for the rows vs route + runRouted per row
    const lg = try gpu.allocF32(nmax * EE);
    defer gpu.freeDev(lg);
    const lv = try a.alloc(f32, nmax * EE);
    for (lv) |*v| v.* = rnd.floatNorm(f32) * 2;
    try gpu.put(lg, lv);
    const one_ref = try a.alloc(f32, H);
    const got_tbl = try a.alloc(u32, nmax * (1 + mh));
    const got_w = try a.alloc(f32, nmax * mh);
    for ([_]usize{ 3, 8 }) |k| for ([_]bool{ true, false }) |norm| for ([_]usize{ 2, 3, 4, 8 }) |n| {
        try x.routeN(lg, n, EE, k, norm, tbl_dev, ord_dev, w_dev);
        try x.hitsGrouped(x.res[0], x.slot_bytes, tbl_dev, n, k, plain.xq, plain.xs, yk_g, ws);
        try x.sumRows(n, ord_dev, w_dev, yk_g, 0, y_g);
        try gpu.get(y_host[0 .. n * H], y_g);
        try gpu.get(std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(got_tbl[0 .. n * (1 + mh)])), tbl_dev);
        try gpu.get(got_w[0 .. n * mh], w_dev);
        for (0..n) |r| {
            try x.route(lg + r * EE * 4, EE, k, norm);
            var tb: [1 + mh]u32 = undefined;
            var ref_w: [mh]f32 = undefined;
            try gpu.get(std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(&tb)), x.table);
            try gpu.get(&ref_w, x.wts);
            try testing.expectEqualSlices(u32, tb[0 .. k + 1], got_tbl[r * (1 + mh) ..][0 .. k + 1]);
            try testing.expectEqualSlices(u32, @ptrCast(ref_w[0..k]), @ptrCast(got_w[r * mh ..][0..k]));
            try x.runRouted(0, plain.xq + r * H, plain.xs + r * (H / 64) * 4, y_r + r * H * 4);
            try gpu.get(one_ref, y_r + r * H * 4);
            try testing.expectEqualSlices(u32, @ptrCast(one_ref), @ptrCast(y_host[r * H ..][0..H]));
        }
    };
    // 1000 layers' launches as rounds issue them, n = 8, k = 8: routed resident (route +
    // runRouted a row vs routeN + hitsGrouped + sumRows) and cached hits (hitsRow a row vs
    // hitsGrouped, each then sumRows; the overlap table of mode 1 above at n = 8)
    {
        const n = 8;
        const k = 8;
        const sync = struct {
            fn f(g: *Gpu) void {
                hal.Backend.syncStream(g.stream) catch {};
            }
        }.f;
        sync(gpu);
        var t0 = Gpu.now();
        for (0..1000) |_| {
            try x.routeN(lg, n, EE, k, true, tbl_dev, ord_dev, w_dev);
            try x.hitsGrouped(x.res[0], x.slot_bytes, tbl_dev, n, k, plain.xq, plain.xs, yk_g, ws);
            try x.sumRows(n, ord_dev, w_dev, yk_g, 0, y_g);
        }
        sync(gpu);
        const rg = Gpu.now() - t0;
        t0 = Gpu.now();
        for (0..1000) |_| for (0..n) |r| {
            try x.route(lg + r * EE * 4, EE, k, true);
            try x.runRouted(0, plain.xq + r * H, plain.xs + r * (H / 64) * 4, y_r + r * H * 4);
        };
        sync(gpu);
        const rr = Gpu.now() - t0;
        for (0..n) |r| {
            tbl[r * (1 + mh)] = 1 + (3 * @as(u32, @intCast(r))) % 5;
            for (0..tbl[r * (1 + mh)]) |j| tbl[r * (1 + mh) + 1 + j] = slot_of[(r + 3 * j) % EE];
        }
        try gpu.put(tbl_dev, std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(tbl[0 .. n * (1 + mh)])));
        sync(gpu);
        t0 = Gpu.now();
        for (0..1000) |_| {
            try x.hitsGrouped(x.pool, x.stride, tbl_dev, n, k, plain.xq, plain.xs, yk_g, ws);
            try x.sumRows(n, ord_dev, w_dev, yk_g, 0, y_g);
        }
        sync(gpu);
        const cg = Gpu.now() - t0;
        t0 = Gpu.now();
        for (0..1000) |_| {
            for (0..n) |r| try x.hitsRow(x.pool, tbl_dev + r * (1 + mh) * 4, plain.xq + r * H, plain.xs + r * (H / 64) * 4, yk_r + r * mh * H * 4);
            try x.sumRows(n, ord_dev, w_dev, yk_r, 0, y_r);
        }
        sync(gpu);
        const cr = Gpu.now() - t0;
        const us = struct {
            fn f(ns: u64) f64 {
                return @as(f64, @floatFromInt(ns)) / 1e6; // 1000 layers: us a layer
            }
        }.f;
        std.debug.print("a layer's experts, n = 8 rows, k = 8 (mean of 1000): routed resident {d:.1} us grouped, {d:.1} us per row; cached {d:.1} us grouped, {d:.1} us per row\n", .{ us(rg), us(rr), us(cg), us(cr) });
    }
    // the env switch: false forces the per-row path
    xcache.xe_group = false;
    try testing.expect(!xcache.groupedOn());
    try testing.expect(!gpu.failed);
}

test "tcq3 layers stay off the VRAM cache (the CPU runs them)" {
    var d: [384]u8 = @splat(0);
    var s: [8]u16 = @splat(0);
    const gu = [_]bpx.XMat{bpx.XMat.init(.tcq3, 8, 128, &d, &s)};
    const dn = [_]bpx.XMat{bpx.XMat.init(.q4, 8, 128, &d, &s)};
    try testing.expect(!bpx.cacheable(.{ .gu = &gu, .dn = &dn }));
}
