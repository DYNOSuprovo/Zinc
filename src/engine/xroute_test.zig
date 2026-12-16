//! Routing and cache lookups on the GPU (xroute.zig): the kernels against the CPU, and
//! decode against the CPU's routing, bit for bit.
const std = @import("std");
const t = std.testing;
const hal = @import("../gpu/hal.zig");
const Gpu = @import("gpu.zig").Gpu;
const xcache = @import("xcache.zig");
const xroute = @import("xroute.zig");
const offload = @import("offload.zig");
const det = @import("determinism_test.zig");

/// The GPU, where it has the routing kernels (CUDA's and HIP's, not Vulkan's).
fn routingGpu() !*Gpu {
    const gpu = Gpu.init(t.allocator, 0) catch return error.SkipZigTest;
    if (!hal.vulkan()) return gpu;
    gpu.deinit();
    return @import("../testkit.zig").skip("GPU routing has no Vulkan kernels (the CPU routes there)", .{});
}

test "GPU routing and lookup: the CPU's experts and weights, ties too; hits in route order with their slots" {
    const gpa = t.allocator;
    const gpu = try routingGpu();
    defer gpu.deinit();
    if (hal.vulkan()) return @import("../testkit.zig").skip("xroute's kernels are CUDA only", .{});
    const H = 128;
    const E = 256;
    const xc = (try xcache.XCache.init(gpa, gpu, 1, E, H, 128, 0, 8, .{})).?;
    defer xc.deinit();
    const r = try xroute.XRoute.init(gpa, gpu, 1, E, H);
    defer r.deinit(gpu);
    const lg = try gpu.allocF32(E);
    defer gpu.freeDev(lg);
    const xin = try gpu.allocF32(H);
    defer gpu.freeDev(xin);
    const y = try gpu.allocF32(H);
    defer gpu.freeDev(y);
    var ring = try hal.Backend.allocHostRing(H * 4); // hx
    defer hal.Backend.freeHostRing(&ring);
    const host: [*]f32 = @ptrCast(@alignCast(ring.host_ptr.?));
    var prng = std.Random.DefaultPrng.init(0x3c5);
    const rnd = prng.random();
    var xv: [H]f32 = undefined;
    for (&xv) |*a| a.* = rnd.floatNorm(f32);
    try gpu.put(xin, &xv);
    // the hits' outputs (hit order) and the CPU's rows of the misses (miss order)
    var yk: [8 * H]f32 = undefined;
    for (&yk) |*v| v.* = rnd.floatNorm(f32);
    try gpu.put(xc.yk, &yk);
    const rows: [*]f32 = @ptrCast(@alignCast(r.rows.host_ptr.?));
    for (rows[0 .. 8 * H]) |*v| v.* = rnd.floatNorm(f32);
    var l: [E]f32 = undefined;
    var map: [E]u32 = undefined;
    var all_hit: usize = 0;
    for (0..60) |round| {
        const k: usize = if (round % 4 == 0) 3 else 8;
        for (&l) |*v| v.* = rnd.floatNorm(f32) * 2;
        if (round % 5 == 0) for (&l, 0..) |*v, i| { // ties: lower index wins
            v.* = @floatFromInt(i % 7);
        };
        const p: f32 = @as(f32, @floatFromInt(round % 3)) / 2; // none, half, every expert cached
        for (&map) |*m| m.* = if (rnd.float(f32) < p) rnd.uintLessThan(u32, 1000) else std.math.maxInt(u32);
        var cfg: @import("config.zig").Config = undefined;
        cfg.norm_topk_prob = round % 2 == 0;
        var sel: [8]u32 = undefined;
        var wts: [8]f32 = undefined;
        @import("moe.zig").route(&cfg, &l, sel[0..k], wts[0..k]);
        try gpu.put(r.map, @ptrCast(&map));
        try gpu.put(lg, &l);
        @memset(host[0..H], 0);
        r.clear();
        try r.lookup(gpu, xc, 0, lg, k, cfg.norm_topk_prob, xin, ring.dev_ptr, H);
        const v = try r.wait(gpu, 0);
        try t.expectEqualSlices(u32, sel[0..k], v.ids);
        try t.expectEqualSlices(u32, @ptrCast(wts[0..k]), @ptrCast(v.wts));
        // the hits in route order, zeros after: what runOn reads
        var want: [9]u32 = @splat(0);
        var ww: [8]f32 = @splat(0);
        var mask: u32 = 0;
        for (sel[0..k], wts[0..k], 0..) |e, w, i| if (map[e] != std.math.maxInt(u32)) {
            want[1 + want[0]] = map[e];
            ww[want[0]] = w;
            want[0] += 1;
            mask |= @as(u32, 1) << @intCast(i);
        };
        try t.expectEqual(mask, v.mask);
        var tb: [9]f32 = undefined;
        var gw: [8]f32 = undefined;
        try gpu.get(&tb, xc.table);
        try gpu.get(&gw, xc.wts);
        try t.expectEqualSlices(u32, &want, @ptrCast(&tb));
        try t.expectEqualSlices(u32, @ptrCast(&ww), @ptrCast(&gw));
        // x comes down only with a miss; y = the k experts in routing order (hits from yk,
        // misses from the CPU's rows after its go), as the CPU sums them
        const miss = want[0] < k;
        all_hit += @intFromBool(!miss);
        for (host[0..H], xv) |a, b| try t.expectEqual(if (miss) b else 0, a);
        if (miss) r.go(0);
        try r.land(gpu, 0, xc.yk, y, H);
        var got: [H]f32 = undefined;
        try gpu.get(&got, y);
        var ys: [H]f32 = @splat(0);
        var nh: usize = 0;
        var nc: usize = 0;
        for (0..k) |o| {
            const row = if (mask >> @intCast(o) & 1 != 0) yk[nh * H ..][0..H] else rows[nc * H ..][0..H];
            if (mask >> @intCast(o) & 1 != 0) nh += 1 else nc += 1;
            @import("math.zig").axpy(wts[o], row, &ys);
        }
        try t.expectEqualSlices(u32, @ptrCast(&ys), @ptrCast(&got));
    }
    try t.expect(all_hit > 5 and r.all_hit == all_hit);
}

test "k_xroute with a route bias matches moe.routeBiased bit for bit, swaps counted" {
    const gpa = t.allocator;
    const gpu = try routingGpu();
    defer gpu.deinit();
    if (hal.vulkan()) return @import("../testkit.zig").skip("xroute's kernels are CUDA only", .{});
    const saved = @import("moe.zig").route_bias_override;
    defer @import("moe.zig").route_bias_override = saved;
    const H = 128;
    const E = 64;
    const xc = (try xcache.XCache.init(gpa, gpu, 1, E, H, 128, 0, 8, .{})).?;
    defer xc.deinit();
    const r = try xroute.XRoute.init(gpa, gpu, 1, E, H);
    defer r.deinit(gpu);
    const lg = try gpu.allocF32(E);
    defer gpu.freeDev(lg);
    const xin = try gpu.allocF32(H);
    defer gpu.freeDev(xin);
    var ring = try hal.Backend.allocHostRing(H * 4);
    defer hal.Backend.freeHostRing(&ring);
    var prng = std.Random.DefaultPrng.init(0x51de);
    const rnd = prng.random();
    var l: [E]f32 = undefined;
    var map: [E]u32 = undefined;
    var resident: [E]bool = undefined;
    var cfg: @import("config.zig").Config = undefined;
    for ([_]f32{ 0, 0.01, 0.1, 0.5, 0.9 }) |eps| {
        @import("moe.zig").route_bias_override = eps;
        for (0..40) |round| {
            const k: usize = if (round % 3 == 0) 3 else 8;
            cfg.norm_topk_prob = round % 2 == 0;
            for (&l) |*v| v.* = rnd.floatNorm(f32) * 2;
            if (round % 5 == 0) for (&l, 0..) |*v, i| {
                v.* = @floatFromInt(i % 7); // ties: lower expert id wins
            };
            const p: f32 = @as(f32, @floatFromInt(round % 4)) / 3;
            for (&map, &resident) |*m, *re| {
                re.* = rnd.float(f32) < p;
                m.* = if (re.*) rnd.uintLessThan(u32, 1000) else std.math.maxInt(u32);
            }
            var sel: [8]u32 = undefined;
            var wts: [8]f32 = undefined;
            const want = @import("moe.zig").routeBiased(&cfg, &l, sel[0..k], wts[0..k], &resident, eps);
            try gpu.put(r.map, @ptrCast(&map));
            try gpu.put(lg, &l);
            r.clear();
            try r.lookup(gpu, xc, 0, lg, k, cfg.norm_topk_prob, xin, ring.dev_ptr, H);
            const v = try r.wait(gpu, 0);
            try t.expectEqualSlices(u32, sel[0..k], v.ids);
            try t.expectEqualSlices(u32, @ptrCast(wts[0..k]), @ptrCast(v.wts));
            var sum: f64 = 0;
            for (v.wts) |w| sum += w;
            if (cfg.norm_topk_prob) try t.expectApproxEqAbs(@as(f64, 1), sum, 1e-5);
            // only swaps within the bound: every swapped-in resident's unnormalized
            // weight is at least (1-eps) of the weakest non-resident it replaced
            try t.expectEqual(@as(u32, @intCast(want)), r.logWord(0, 18));
            var plain: [8]u32 = undefined;
            @import("moe.zig").route(&cfg, &l, plain[0..k], wts[0..k]);
            for (v.ids) |e| if (std.mem.indexOfScalar(u32, plain[0..k], e) == null and resident[e]) {
                var weak: f32 = std.math.inf(f32);
                for (plain[0..k]) |pe| if (!resident[pe]) {
                    weak = @min(weak, l[pe]);
                };
                if (std.math.isFinite(weak)) try t.expect(l[e] - weak >= std.math.log1p(-eps) - 1e-6);
            };
        }
    }
    try t.expect(!gpu.failed);
}

test "decode with a route bias: GPU routing and CPU routing agree bit for bit, eps=0 is today" {
    const gpa = t.allocator;
    const gpu = try routingGpu();
    defer gpu.deinit();
    if (hal.vulkan()) return @import("../testkit.zig").skip("xroute's kernels are CUDA only", .{});
    var w: det.Wide = undefined;
    try w.init();
    defer w.deinit();
    _ = try offload.upload(gpu, &w.model, .{ .reserve = 0 });
    const pool = try @import("pool.zig").Pool.create(gpa, t.io, 4);
    defer pool.destroy();
    const moe = @import("moe.zig");
    const saved = moe.route_bias_override;
    defer moe.route_bias_override = saved;
    for ([_]f32{ 0, 0.05, 0.3 }) |eps| {
        moe.route_bias_override = eps;
        const saved_on = xroute.on;
        xroute.on = false;
        const a = try det.run(&w, gpu, pool, 4, null);
        defer gpa.free(a);
        xroute.on = true;
        const b = try det.run(&w, gpu, pool, 4, null);
        defer gpa.free(b);
        try t.expectEqualSlices(u32, @ptrCast(a), @ptrCast(b));
        xroute.on = saved_on;
    }
    try t.expect(!gpu.failed);
}

/// Decode with the GPU routing and with the CPU's: equal logits and cache counts.
fn same(w: *det.Wide, gpu: *Gpu, pool: anytype, slots: usize) ![2]u64 {
    const gpa = t.allocator;
    var sa: [2]u64 = undefined;
    var sb: [2]u64 = undefined;
    const saved = .{ xroute.on, xroute.pipe }; // the defaults again for the tests after
    defer xroute.on, xroute.pipe = saved;
    xroute.on = false;
    const a = det.run(w, gpu, pool, slots, &sa);
    xroute.on = true;
    const cpu = try a;
    defer gpa.free(cpu);
    try t.expectEqual(@as(u64, 0), det.last_xr[0]);
    const g = try det.run(w, gpu, pool, slots, &sb);
    defer gpa.free(g);
    try t.expectEqualSlices(u32, @ptrCast(cpu), @ptrCast(g));
    try t.expectEqual(sa, sb);
    const n = det.last_xr;
    xroute.pipe = false; // each flag taken at once
    const h = det.run(w, gpu, pool, slots, &sb);
    xroute.pipe = true;
    const one = try h;
    defer gpa.free(one);
    try t.expectEqualSlices(u32, @ptrCast(cpu), @ptrCast(one));
    try t.expectEqual(sa, sb);
    return n;
}

test "decode with the GPU routing is the CPU routing's, bit for bit, the cache filling and evicting" {
    const gpa = t.allocator;
    const gpu = try routingGpu();
    defer gpu.deinit();
    if (hal.vulkan()) return @import("../testkit.zig").skip("xroute's kernels are CUDA only", .{});
    var w: det.Wide = undefined;
    try w.init();
    defer w.deinit();
    _ = try offload.upload(gpu, &w.model, .{ .reserve = 0 });
    const pool = try @import("pool.zig").Pool.create(gpa, t.io, 4);
    defer pool.destroy();
    const on0 = xroute.on;
    var every: u64 = 0;
    for ([_]usize{ 2, 4, 6, 7 }) |slots| {
        const n = try same(&w, gpu, pool, slots);
        try t.expect(n[0] > 0); // it ran
        every += n[1];
    }
    try t.expect(every > 0); // and some layers needed nothing from the CPU
    try t.expectEqual(on0, xroute.on); // same leaves the default (off) to the tests after
    // lru2 evicts mid-token: the CPU routes, though GPU routing is on
    xroute.on = true;
    defer xroute.on = on0;
    det.cache_opts = .{ .policy = .lru2 };
    defer det.cache_opts = .{};
    const g = try det.run(&w, gpu, pool, 4, null);
    gpa.free(g);
    try t.expectEqual(@as(u64, 0), det.last_xr[0]);
    try t.expect(!gpu.failed);
}

test "rotated experts routed on the GPU decode as when routed on the CPU" {
    const gpu = try routingGpu();
    defer gpu.deinit();
    if (hal.vulkan()) return @import("../testkit.zig").skip("xroute's kernels are CUDA only", .{});
    det.rotate_seed = 0x5eed;
    defer det.rotate_seed = null;
    var w: det.Wide = undefined;
    try w.init();
    defer w.deinit();
    _ = try offload.upload(gpu, &w.model, .{ .reserve = 0 });
    const n = try same(&w, gpu, null, 5);
    try t.expect(n[0] > 0);
}

test "with the attention core on the GPU too, GPU routing still decodes as the CPU's" {
    const gpu = try routingGpu();
    defer gpu.deinit();
    if (hal.vulkan()) return @import("../testkit.zig").skip("xroute's kernels are CUDA only", .{});
    const devstep = @import("devstep.zig");
    devstep.gpu_attn = true;
    defer devstep.gpu_attn = false;
    var w: det.Wide = undefined;
    try w.init();
    defer w.deinit();
    _ = try offload.upload(gpu, &w.model, .{ .reserve = 0 });
    const n = try same(&w, gpu, null, 6);
    try t.expect(n[0] > 0 and n[1] > 0);
}

/// Decode with ZINC_GPU_LOOP and with the CPU's routing, n tokens: equal logits and cache
/// counts, misses run from host memory; the host round trips of each, per token.
fn loopSame(w: *det.Wide, gpu: *Gpu, pool: anytype, slots: usize, n: usize) ![2]f64 {
    const gpa = t.allocator;
    var sa: [2]u64 = undefined;
    var sb: [2]u64 = undefined;
    const saved = .{ xroute.on, xroute.loop };
    defer xroute.on, xroute.loop = saved;
    xroute.on = false;
    xroute.loop = false;
    const cpu = try det.runN(w, gpu, pool, slots, &sa, n);
    defer gpa.free(cpu);
    const ta = det.last_trips;
    xroute.loop = true;
    const g = try det.runN(w, gpu, pool, slots, &sb, n);
    defer gpa.free(g);
    try t.expectEqualSlices(u32, @ptrCast(cpu), @ptrCast(g));
    try t.expectEqual(sa, sb); // the same hits and fills: the cache changed as with the CPU
    try t.expect(det.last_xr[0] > 0 and det.last_host_misses > 0); // it ran, misses on the GPU
    const per = [2]f64{ @as(f64, @floatFromInt(ta)) / @as(f64, @floatFromInt(n)), @as(f64, @floatFromInt(det.last_trips)) / @as(f64, @floatFromInt(n)) };
    std.debug.print("{d} slots: host trips a token {d:.2} (CPU routing), {d:.2} (GPU loop); {d} of {d} layers missed, {d} misses on the GPU\n", .{ slots, per[0], per[1], det.last_xr[0] - det.last_xr[1], det.last_xr[0], det.last_host_misses });
    try t.expect(per[1] < per[0]);
    return per;
}

test "GPU loop decode (misses read from host memory) is the CPU routing's, bit for bit, over 64 tokens" {
    const gpu = try routingGpu();
    defer gpu.deinit();
    if (hal.vulkan()) return @import("../testkit.zig").skip("xroute's kernels are CUDA only", .{});
    var w: det.Wide = undefined;
    try w.init();
    defer w.deinit();
    _ = try offload.upload(gpu, &w.model, .{ .reserve = 0 });
    const pool = try @import("pool.zig").Pool.create(t.allocator, t.io, 4);
    defer pool.destroy();
    for ([_]usize{ 1, 2, 4, 6 }) |slots| _ = try loopSame(&w, gpu, pool, slots, 64);
    try t.expect(!gpu.failed);
}

test "GPU loop with rotated experts, and with the attention core on the GPU, decodes as the CPU's" {
    const gpu = try routingGpu();
    defer gpu.deinit();
    if (hal.vulkan()) return @import("../testkit.zig").skip("xroute's kernels are CUDA only", .{});
    {
        det.rotate_seed = 0x5eed;
        defer det.rotate_seed = null;
        var w: det.Wide = undefined;
        try w.init();
        defer w.deinit();
        _ = try offload.upload(gpu, &w.model, .{ .reserve = 0 });
        _ = try loopSame(&w, gpu, null, 3, 64);
    }
    const devstep = @import("devstep.zig");
    devstep.gpu_attn = true;
    defer devstep.gpu_attn = false;
    var w: det.Wide = undefined;
    try w.init();
    defer w.deinit();
    _ = try offload.upload(gpu, &w.model, .{ .reserve = 0 });
    _ = try loopSame(&w, gpu, null, 2, 64);
    try t.expect(!gpu.failed);
}

test "a cache of resident layers only (an MTP head's) makes no GPU routing" {
    const gpa = t.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.vulkan()) return @import("../testkit.zig").skip("xroute's kernels are CUDA only", .{});
    var w: det.Wide = undefined;
    try w.init();
    defer w.deinit();
    _ = try offload.upload(gpu, &w.model, .{ .reserve = 0 });
    det.resident_mask = 0b101;
    defer det.resident_mask = 0;
    const n = try same(&w, gpu, null, 0);
    try t.expectEqual(@as(u64, 0), n[0]);
    try t.expect(!det.last_xr_made); // nothing allocated mid-step (the head's fused step)
}
