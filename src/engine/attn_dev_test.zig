//! The GPU attention mirror over NVFP4 KV and FP8 index keys, and what it does without room.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;
const offload = @import("offload.zig");
const model_zig = @import("model.zig");
const tiny = @import("testdata.zig");
const attn_dev = @import("attn_dev.zig");
const attn = @import("attn.zig");
const indexer = @import("indexer.zig");
const math = @import("math.zig");
const nvfp4 = @import("../kv/nvfp4.zig");
const int8kv = @import("../kv/int8kv.zig");
const fp8 = @import("../kv/fp8.zig");
const Rows = @import("../kv/pages.zig").Rows;
const Config = @import("config.zig").Config;

test "ZINC_IDX_FP8 is opt-in: unset follows idx_fp8, =0 forces f32, =1 forces FP8" {
    const setenv = @import("../sys/pc.zig").setenv;
    const ue = struct {
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const unsetenv = ue.unsetenv;
    const was = attn_dev.idx_fp8;
    defer attn_dev.idx_fp8 = was;
    defer _ = unsetenv("ZINC_IDX_FP8");
    _ = unsetenv("ZINC_IDX_FP8");
    attn_dev.idx_fp8 = false;
    try testing.expect(!attn_dev.idxFp8AtInit()); // default off (dominic's Vulkan default held back)
    attn_dev.idx_fp8 = true;
    try testing.expect(attn_dev.idxFp8AtInit());
    _ = setenv("ZINC_IDX_FP8", "0", 1);
    try testing.expect(!attn_dev.idxFp8AtInit()); // =0 wins over the plan word
    _ = setenv("ZINC_IDX_FP8", "1", 1);
    attn_dev.idx_fp8 = false;
    try testing.expect(attn_dev.idxFp8AtInit());
}

fn gpuOrSkip() !*Gpu {
    return Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
}

/// n_rows rows of n floats through kernel name (a block a row) into rb bytes each.
fn encodeOnGpu(gpu: *Gpu, name: [*:0]const u8, x: []const f32, n: usize, rb: usize, out: []u8) !void {
    const f = try gpu.func(name);
    const src = try gpu.allocF32(x.len);
    defer gpu.freeDev(src);
    const dst = try B.alloc(out.len);
    defer B.free(dst);
    try gpu.put(src, x);
    var s = src;
    var d = dst;
    var nn: u32 = @intCast(n);
    var ps = [_]?*anyopaque{ &s, &d, &nn };
    try B.launch(f, .{ @intCast(out.len / rb), 1, 1 }, .{ 128, 1, 1 }, 0, gpu.stream, &ps);
    try B.download(out, dst, gpu.stream);
    try B.syncStream(gpu.stream);
}

test "GPU int8 encoder writes the CPU's bytes" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    if (hal.vulkan() or hal.metal) return error.SkipZigTest; // CUDA-only kernels
    var prng = std.Random.DefaultPrng.init(0x18);
    const r = prng.random();
    inline for (.{ 256, 32 }) |n| {
        const rows = 48;
        const rb = comptime int8kv.rowBytes(n);
        const x = try gpa.alloc(f32, rows * n);
        defer gpa.free(x);
        for (0..rows) |i| {
            const sc = std.math.pow(f32, 10, r.float(f32) * 6 - 3);
            for (x[i * n ..][0..n]) |*v| v.* = r.floatNorm(f32) * sc;
        }
        @memset(x[0..n], 0);
        x[n] = 127; // scale 2
        x[n + 1] = 1;
        x[n + 2] = 3;
        x[n + 3] = 5;
        x[2 * n + 3] = std.math.inf(f32);
        x[2 * n + 5] = std.math.nan(f32);
        x[3 * n + 7] = -1e30;
        const got = try gpa.alloc(u8, rows * rb);
        defer gpa.free(got);
        try encodeOnGpu(gpu, "k_i8_rows", x, n, rb, got);
        var want: [rb]u8 = undefined;
        for (0..rows) |i| {
            int8kv.encodeRow(x[i * n ..][0..n], &want);
            try testing.expectEqualSlices(u8, &want, got[i * rb ..][0..rb]);
        }
    }
    try testing.expect(!gpu.failed);
}

test "GPU NVFP4 and FP8 encoders write the CPU's bytes: ties, zero rows, underflow, inf, NaN" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var prng = std.Random.DefaultPrng.init(0xe4);
    const r = prng.random();
    inline for (.{ 256, 32, 128 }, .{ false, false, true }) |n, key| {
        const rows = 48;
        const rb = comptime if (key) fp8.rowBytes(n) else nvfp4.rowBytes(n);
        const x = try gpa.alloc(f32, rows * n);
        defer gpa.free(x);
        for (0..rows) |i| {
            const sc = std.math.pow(f32, 10, r.float(f32) * 6 - 3);
            for (x[i * n ..][0..n]) |*v| v.* = r.floatNorm(f32) * sc;
        }
        @memset(x[0..n], 0); // a zero row
        const mids = [_]f32{ 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 6 }; // ds = 1: E2M1 ties
        x[n] = 2688; // g = 1
        for (0..16) |i| x[n + 16 + i] = if (i % 2 == 0) mids[i / 2] else -mids[i / 2];
        x[2 * n] = 1e4;
        for (16..32) |i| x[2 * n + i] = 1e-6; // its block scale underflows
        x[3 * n + 3] = std.math.inf(f32);
        x[3 * n + 5] = std.math.nan(f32);
        x[3 * n + 7] = -std.math.inf(f32);
        const got = try gpa.alloc(u8, rows * rb);
        defer gpa.free(got);
        try encodeOnGpu(gpu, if (key) "k_attn_key8" else "k_nv4_rows", x, n, rb, got);
        var want: [rb]u8 = undefined;
        for (0..rows) |i| {
            if (key) fp8.encodeRow(x[i * n ..][0..n], &want) else nvfp4.encodeRow(x[i * n ..][0..n], &want);
            try testing.expectEqualSlices(u8, &want, got[i * rb ..][0..rb]);
        }
    }
}

const Tiny = struct {
    ckpt: model_zig.Checkpoint,
    model: model_zig.Model,
    gpu: *Gpu,
    dev: *model_zig.devstep.Dev,

    fn init(t: *Tiny) !void {
        const gpa = testing.allocator;
        t.gpu = try gpuOrSkip();
        errdefer t.gpu.deinit();
        t.ckpt = model_zig.Checkpoint.init(gpa);
        errdefer t.ckpt.deinit();
        try t.ckpt.addSafetensors(tiny.model);
        t.model = try model_zig.Model.init(gpa, &t.ckpt, tiny.config);
        errdefer t.model.deinit();
        _ = try offload.upload(t.gpu, &t.model, .{ .reserve = 0 });
        t.dev = try model_zig.devstep.Dev.init(gpa, t.gpu, &t.model);
    }

    fn deinit(t: *Tiny) void {
        t.dev.deinit();
        t.model.deinit();
        t.ckpt.deinit();
        t.gpu.deinit();
    }

    /// n steps of the golden tokens (repeated) on a fresh state; logits into out.
    fn run(t: *Tiny, codec: @import("state.zig").KvCodec, gpu_attn: bool, out: []f32) !model_zig.State {
        var st = try model_zig.State.init(testing.allocator, &t.model);
        errdefer st.deinit();
        st.kv_codec = codec;
        st.gpu = t.gpu;
        model_zig.devstep.gpu_attn = gpu_attn;
        try t.dev.push(&st);
        st.dev = t.dev;
        var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, tiny.golden, .{});
        defer parsed.deinit();
        const toks = parsed.value.object.get("tokens").?.array.items;
        const V = t.model.cfg.vocab_size;
        for (0..out.len / V) |i| @memcpy(out[i * V ..][0..V], (try t.model.step(&st, @intCast(toks[i % toks.len].integer), true)).?);
        return st;
    }
};

test "decode with int8 KV on the GPU matches the CPU int8 step on the tiny model" {
    if (hal.vulkan() or hal.metal) return error.SkipZigTest; // CUDA-only mirror
    const gpa = testing.allocator;
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    defer model_zig.devstep.gpu_attn = false;
    const V = t.model.cfg.vocab_size;
    const n = 86;
    const want = try gpa.alloc(f32, n * V);
    defer gpa.free(want);
    const got = try gpa.alloc(f32, n * V);
    defer gpa.free(got);
    var cpu = try t.run(.int8, false, want);
    defer cpu.deinit();
    var gst = try t.run(.int8, true, got);
    defer gst.deinit();
    // CUDA with a GPU: the mirror must be there (missing PTX was hidden as a skip)
    try testing.expect(t.dev.ad != null and t.dev.ad.?.cap > 0 and t.dev.ad.?.i8);
    const worst = worstRel(want, got);
    std.debug.print("tiny decode, int8 KV, GPU attention vs CPU: worst logit error {e:.2}\n", .{worst});
    try testing.expect(worst < 5e-4);
    var first = true;
    var diff: usize = 0;
    var total: usize = 0;
    for (cpu.layers, gst.layers) |*la, *lb| {
        const x = &(la.attn orelse continue);
        const y = &lb.attn.?;
        try testing.expectEqual(@as(usize, n), y.k8.len);
        try testing.expectEqual(@as(usize, 0), y.k.len);
        for ([_]*const Rows{ &x.k8, &x.v8 }, [_]*const Rows{ &y.k8, &y.v8 }) |p, q| for (0..n) |i| {
            if (first) try testing.expectEqualSlices(u8, p.row(i), q.row(i));
            for (p.row(i), q.row(i)) |u, v| diff += @intFromBool(u != v);
            total += p.row_bytes;
        };
        first = false;
    }
    std.debug.print("  int8 bytes that differ (later layers, rounding upstream): {d} of {d}\n", .{ diff, total });
    try testing.expect(diff * 20 < total);
    try testing.expect(!t.gpu.failed);
}

fn worstRel(a: []const f32, b: []const f32) f32 {
    var w: f32 = 0;
    for (a, b) |x, y| w = @max(w, @abs(x - y) / (1 + @abs(x)));
    return w;
}

test "decode with NVFP4 KV on the GPU matches the CPU NVFP4 step on the tiny model" {
    const gpa = testing.allocator;
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    defer model_zig.devstep.gpu_attn = false;
    defer attn_dev.idx_fp8 = false;
    const V = t.model.cfg.vocab_size;
    const n = 86; // past the budget of 8 groups
    const want = try gpa.alloc(f32, n * V);
    defer gpa.free(want);
    const got = try gpa.alloc(f32, n * V);
    defer gpa.free(got);
    var cpu = try t.run(.nvfp4, false, want);
    defer cpu.deinit();
    var gst = try t.run(.nvfp4, true, got);
    defer gst.deinit();
    try testing.expect(t.dev.ad != null and t.dev.ad.?.cap > 0 and t.dev.ad.?.nv4); // it ran on the GPU
    const worst = worstRel(want, got);
    std.debug.print("tiny decode, NVFP4 KV, GPU attention vs CPU: worst logit error {e:.2}\n", .{worst});
    try testing.expect(worst < 1e-4);
    // the codes the GPU wrote are the CPU's: every byte in the first layer, most after
    var first = true;
    var diff: usize = 0;
    var total: usize = 0;
    for (cpu.layers, gst.layers) |*la, *lb| {
        const x = &(la.attn orelse continue);
        const y = &lb.attn.?;
        try testing.expectEqual(@as(usize, n), y.k4.len);
        try testing.expectEqual(@as(usize, 0), y.k.len);
        for ([_]*const Rows{ &x.k4, &x.v4 }, [_]*const Rows{ &y.k4, &y.v4 }) |p, q| for (0..n) |i| {
            if (first) try testing.expectEqualSlices(u8, p.row(i), q.row(i));
            for (p.row(i), q.row(i)) |u, v| diff += @intFromBool(u != v);
            total += p.row_bytes;
        };
        first = false;
    }
    std.debug.print("  NVFP4 bytes that differ (later layers, rounding upstream): {d} of {d}\n", .{ diff, total });
    try testing.expect(diff * 20 < total); // row scales move by an ulp: their bytes most

    // FP8 index keys: the mirror's keys are fp8.encodeRow of the host's, built or written
    attn_dev.idx_fp8 = true;
    t.dev.ad.?.deinit();
    t.dev.ad = null;
    var f8 = try t.run(.nvfp4, true, got);
    defer f8.deinit();
    const a = t.dev.ad.?;
    try testing.expect(a.f8 and a.nv4 and a.cap > 0);
    const D = t.model.cfg.idx_head_dim;
    for (0..2) |pass| { // as prep wrote them, then rebuilt from the host
        if (pass == 1) {
            a.stale = true;
            try testing.expect(a.ready(&f8));
        }
        for (f8.layers, a.layers) |*ls, l| if (l) |x| {
            const g = &ls.attn.?.groups;
            try testing.expect(g.len > 8);
            const dev = try gpa.alloc(u8, g.len * fp8.rowBytes(D));
            defer gpa.free(dev);
            try B.download(dev, x.g, t.gpu.stream);
            try B.syncStream(t.gpu.stream);
            var row: [64]u8 = undefined;
            for (0..g.len) |i| {
                fp8.encodeRow(@alignCast(std.mem.bytesAsSlice(f32, g.row(i))), row[0..fp8.rowBytes(D)]);
                try testing.expectEqualSlices(u8, row[0..fp8.rowBytes(D)], dev[i * fp8.rowBytes(D) ..][0..fp8.rowBytes(D)]);
            }
        };
    }
    std.debug.print("  with FP8 index keys: worst logit error {e:.2} vs the CPU (f32 keys)\n", .{worstRel(want, got)});
    try testing.expect(!t.gpu.failed);
}

test "GPU attention without room: index keys alone, some layers on the CPU, or all, the same logits" {
    const gpa = testing.allocator;
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    defer model_zig.devstep.gpu_attn = false;
    defer attn_dev.budget = null;
    const V = t.model.cfg.vocab_size;
    const n = 40;
    const want = try gpa.alloc(f32, n * V);
    defer gpa.free(want);
    const got = try gpa.alloc(f32, n * V);
    defer gpa.free(got);
    var cpu = try t.run(.bf16, false, want);
    defer cpu.deinit();
    // room for one layer of the first mirror (1056 tokens: the 1024 of room, aligned)
    const m = attn_dev.Dims.of(&t.model.cfg);
    attn_dev.budget = m.shape(false, false).bytes(1, 1056) + 64;
    // keys-only layers first: both layers' keys, so no room is left for a whole one
    @import("attn_fit.zig").prefer_keys = true;
    defer @import("attn_fit.zig").prefer_keys = false;
    const p0 = attn_dev.picks;
    var ko = try t.run(.bf16, true, got);
    defer ko.deinit();
    var cnt = layerCount(t.dev.ad.?);
    try testing.expect(cnt[0] + cnt[1] == 2 and cnt[1] >= 1 and attn_dev.picks > p0);
    try testing.expect(worstRel(want, got) < 1e-4);
    // without them (ZINC_IDX_KEYS=0): one whole layer, the other on the CPU
    attn_dev.keys_mode = false;
    defer attn_dev.keys_mode = true;
    t.dev.ad.?.dropMirror();
    var one = try t.run(.bf16, true, got);
    defer one.deinit();
    cnt = layerCount(t.dev.ad.?);
    try testing.expect(cnt[0] == 1 and cnt[1] == 0);
    try testing.expect(worstRel(want, got) < 1e-4);
    // none fits: the CPU core for every layer
    attn_dev.budget = 0;
    t.dev.ad.?.dropMirror();
    var none = try t.run(.bf16, true, got);
    defer none.deinit();
    try testing.expect(t.dev.ad.?.off and t.dev.ad.?.cap == 0);
    try testing.expect(worstRel(want, got) < 1e-4);
    try testing.expect(!t.gpu.failed);
}

test "a mirror's own cap (an MTP head's) holds where max_cap allows none, the same logits" {
    const gpa = testing.allocator;
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    defer model_zig.devstep.gpu_attn = false;
    defer attn_dev.max_cap = std.math.maxInt(usize);
    const V = t.model.cfg.vocab_size;
    const n = 40;
    const want = try gpa.alloc(f32, n * V);
    defer gpa.free(want);
    const got = try gpa.alloc(f32, n * V);
    defer gpa.free(got);
    var cpu = try t.run(.bf16, false, want);
    defer cpu.deinit();
    attn_dev.max_cap = 0; // the main mirror's plan: none
    t.dev.ad_cap = 4096;
    var own = try t.run(.bf16, true, got);
    defer own.deinit();
    const a = t.dev.ad.?;
    try testing.expect(!a.off and a.cap >= n and a.full());
    try testing.expect(worstRel(want, got) < 1e-4);
    // without it: the CPU core (max_cap 0 builds nothing)
    a.own_cap = null;
    a.dropMirror();
    var none = try t.run(.bf16, true, got);
    defer none.deinit();
    try testing.expect(a.cap == 0 and worstRel(want, got) < 1e-4);
}

var planner_calls: usize = 0;
fn testPlanner(min: u64, want: u64) u64 {
    _ = min;
    planner_calls += 1;
    return want;
}

test "long context's mirror grant: taken through the planner past long_from, back when short, released" {
    const gpa = testing.allocator;
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    defer model_zig.devstep.gpu_attn = false;
    const xpf = @import("xpf.zig");
    const saved = .{ attn_dev.long_from, attn_dev.long_keys, attn_dev.long_on, attn_dev.plan_grant, attn_dev.max_cap, attn_dev.min_room, xpf.planner };
    defer {
        attn_dev.long_from = saved[0];
        attn_dev.long_keys = saved[1];
        attn_dev.long_on = saved[2];
        attn_dev.plan_grant = saved[3];
        attn_dev.max_cap = saved[4];
        attn_dev.min_room = saved[5];
        xpf.planner = saved[6];
    }
    attn_dev.long_from = 16;
    attn_dev.long_on = true; // the opt-in the plan sets with ZINC_LONG_KEYS=1
    attn_dev.plan_grant = 0; // the plan itself reserved none
    attn_dev.min_room = 8;
    attn_dev.max_cap = 24; // the short plan: room for 24 tokens
    const m = attn_dev.Dims.of(&t.model.cfg);
    attn_dev.long_keys = m.shape(false, false).bytes(2, 256); // the long grant: whole layers to 256
    xpf.planner = testPlanner;
    const V = t.model.cfg.vocab_size;
    const n = 40;
    const want = try gpa.alloc(f32, n * V);
    defer gpa.free(want);
    const got = try gpa.alloc(f32, n * V);
    defer gpa.free(got);
    var cpu = try t.run(.bf16, false, want);
    defer cpu.deinit();
    const takes = attn_dev.AttnDev.long_takes;
    const calls = planner_calls;
    var long = try t.run(.bf16, true, got);
    defer long.deinit();
    const a = t.dev.ad.?;
    try testing.expect(attn_dev.AttnDev.long_takes == takes + 1 and planner_calls > calls);
    try testing.expect(a.long_held == attn_dev.long_keys and a.full());
    try testing.expect(worstRel(want, got) < 1e-4); // the same logits across the transition
    // a short conversation: the grant goes back, a short mirror again
    var short = try t.run(.bf16, true, got[0 .. 8 * V]);
    defer short.deinit();
    try testing.expect(a.long_held == 0 and a.cap <= 64);
    try testing.expect(worstRel(want[0 .. 8 * V], got[0 .. 8 * V]) < 1e-4);
    // a long one retired: released at once
    var again = try t.run(.bf16, true, got);
    defer again.deinit();
    try testing.expect(a.long_held > 0);
    a.releaseLong();
    try testing.expect(a.long_held == 0 and a.bytes() == 0);
    try testing.expect(!t.gpu.failed);
}

/// Whole layers and keys-only layers of a mirror.
fn layerCount(a: *const attn_dev.AttnDev) [2]usize {
    var n: [2]usize = .{ 0, 0 };
    for (0..a.layers.len) |li| {
        n[0] += @intFromBool(a.has(li));
        n[1] += @intFromBool(a.keysOn(li));
    }
    return n;
}

/// Gaussian queries and keys; with ties, a quarter of the keys repeat an earlier one.
fn keysAndQueries(r: std.Random, keys: []f32, iq: []f32, D: usize, ties: bool) void {
    for (iq) |*v| v.* = r.floatNorm(f32);
    for (keys) |*v| v.* = r.floatNorm(f32);
    if (ties) for (1..keys.len / D) |g| if (r.uintLessThan(u8, 4) == 0) {
        @memcpy(keys[g * D ..][0..D], keys[r.uintLessThan(usize, g) * D ..][0..D]);
    };
}

test "FP8 index keys: GPU selection is the CPU's over the decoded keys; overlap with f32 keys" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    defer attn_dev.idx_fp8 = false;
    attn_dev.idx_fp8 = true;
    var prng = std.Random.DefaultPrng.init(0xf8);
    const r = prng.random();
    const ih = 4;
    const D = 128;
    const kb = 512;
    const m: attn_dev.Dims = .{ .nh = 2, .nkv = 1, .hd = 32, .rot = 8, .ih = ih, .D = D, .gsz = 4, .kb = kb, .eps = 1e-6 };
    for ([_]usize{ 1531, 6000, 25000 }) |ng| for ([_]bool{ true, false }) |ties| {
        const a = try attn_dev.AttnDev.init(gpa, gpu, m, 1);
        defer a.deinit();
        try testing.expect(a.f8);
        try a.reserve((ng + 7) * 4);
        const keys = try gpa.alloc(f32, ng * D);
        defer gpa.free(keys);
        const dq = try gpa.alloc(f32, ng * D);
        defer gpa.free(dq);
        const codes = try gpa.alloc(u8, ng * fp8.rowBytes(D));
        defer gpa.free(codes);
        var iq: [ih * D]f32 = undefined;
        keysAndQueries(r, keys, &iq, D, ties);
        for (0..ng) |g| {
            const row = codes[g * fp8.rowBytes(D) ..][0..fp8.rowBytes(D)];
            fp8.encodeRow(keys[g * D ..][0..D], row);
            fp8.decodeRow(row, dq[g * D ..][0..D]);
        }
        const dk = try B.alloc(codes.len);
        defer B.free(dk);
        try B.upload(dk, codes, gpu.stream);
        const diq = try gpu.allocF32(iq.len);
        defer gpu.freeDev(diq);
        try gpu.put(diq, &iq);
        a.setMeta(ng * 4 + 1);
        try gpu.put(a.meta, a.host_meta);
        try a.select(dk, diq);
        const gs = try gpa.alloc(f32, ng);
        defer gpa.free(gs);
        try gpu.get(gs, a.scores);
        var gsel: [kb]f32 = undefined;
        try gpu.get(&gsel, a.sel);
        const s8 = try gpa.alloc(f32, ng);
        defer gpa.free(s8);
        const s32 = try gpa.alloc(f32, ng);
        defer gpa.free(s32);
        indexer.scoreGroups(null, &iq, indexer.Keys.flat(&dq.ptr, D, ng), ih, D, s8);
        indexer.scoreGroups(null, &iq, indexer.Keys.flat(&keys.ptr, D, ng), ih, D, s32);
        try testing.expectEqualSlices(u32, @ptrCast(s8), @ptrCast(gs));
        var w8: [kb]u32 = undefined;
        var w32: [kb]u32 = undefined;
        math.selectTopK(s8, &w8);
        math.selectTopK(s32, &w32);
        try testing.expectEqualSlices(u32, &w8, @ptrCast(&gsel));
        // both ascending: count the shared groups
        var i: usize = 0;
        var j: usize = 0;
        var same: usize = 0;
        while (i < kb and j < kb) {
            if (w8[i] == w32[j]) same += 1;
            if (w8[i] <= w32[j]) i += 1 else j += 1;
        }
        std.debug.print("fp8 index keys, top {d} of {d} groups{s}: {d:.1}% the f32 keys' choice\n", .{ kb, ng, if (ties) " (ties)" else "", 100 * @as(f64, @floatFromInt(same)) / kb });
        try testing.expect(same * 100 >= kb * 85);
    };
    try testing.expect(!gpu.failed);
}

test "NVFP4 attend at the real shapes is the CPU's within rounding" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    const m: attn_dev.Dims = .{ .nh = 16, .nkv = 2, .hd = 256, .rot = 64, .ih = 4, .D = 128, .gsz = 4, .kb = 512, .eps = 1e-6 };
    var c: Config = undefined;
    c.num_heads = m.nh;
    c.num_kv_heads = m.nkv;
    c.head_dim = m.hd;
    c.idx_group = m.gsz;
    var prng = std.Random.DefaultPrng.init(0x4a7);
    const r = prng.random();
    const n_tok = 2103; // the open group has 3
    const ng = n_tok / m.gsz;
    const qd = m.nh * m.hd;
    const rw = m.nkv * m.rb();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const ar = arena.allocator();
    const kv = try ar.alloc(u8, 2 * n_tok * rw); // K rows, then V rows
    var x: [256]f32 = undefined;
    for (0..2 * n_tok * m.nkv) |i| {
        for (&x) |*v| v.* = r.floatNorm(f32) * (1 + @as(f32, @floatFromInt(i % 7)));
        nvfp4.encodeRow(&x, kv[i * m.rb() ..][0..m.rb()]);
    }
    const sel = try ar.alloc(u32, m.kb);
    var k: usize = 0;
    for (0..ng) |g| if (k < m.kb and r.uintLessThan(usize, ng - g) < m.kb - k) {
        sel[k] = @intCast(g);
        k += 1;
    };
    try testing.expectEqual(m.kb, k);
    const q = try ar.alloc(f32, qd);
    for (q) |*v| v.* = r.floatNorm(f32);
    const proj = try ar.alloc(f32, 2 * qd);
    for (proj) |*v| v.* = r.floatNorm(f32);

    const a = try attn_dev.AttnDev.init(gpa, gpu, m, 1);
    defer a.deinit();
    a.nv4 = true;
    const dk = try B.alloc(n_tok * rw);
    defer B.free(dk);
    const dv = try B.alloc(n_tok * rw);
    defer B.free(dv);
    try B.upload(dk, kv[0 .. n_tok * rw], gpu.stream);
    try B.upload(dv, kv[n_tok * rw ..], gpu.stream);
    try gpu.put(a.sel, @ptrCast(sel));
    try gpu.put(a.q, q);
    a.setMeta(n_tok);
    try gpu.put(a.meta, a.host_meta);
    const dp = try gpu.allocF32(proj.len);
    defer gpu.freeDev(dp);
    try gpu.put(dp, proj);
    const dout = try gpu.allocF32(qd);
    defer gpu.freeDev(dout);
    try a.attend(dk, dv, dp, dout);
    const out = try ar.alloc(f32, qd);
    try gpu.get(out, dout);

    var kr: Rows = .init(rw);
    defer kr.deinit(gpa);
    var vr: Rows = .init(rw);
    defer vr.deinit(gpa);
    for (0..n_tok) |i| {
        @memcpy(try kr.put(gpa, i), kv[i * rw ..][0..rw]);
        @memcpy(try vr.put(gpa, i), kv[(n_tok + i) * rw ..][0..rw]);
    }
    const ts = ng * m.gsz;
    const n_vis = m.kb * m.gsz + n_tok - ts;
    const w = try ar.alloc(f32, m.nh * n_vis);
    const want = try ar.alloc(f32, qd);
    attn.attend(attn.Paged(u8, .nvfp4), .of(&kr, &vr, m.nkv, m.hd), &c, null, sel, n_tok, ts, q, w, n_vis, want);
    for (0..m.nh) |h| for (0..m.hd) |i| {
        want[h * m.hd + i] *= math.sigmoid(proj[h * 2 * m.hd + m.hd + i]);
    };
    for (want, out) |p, o| try testing.expectApproxEqAbs(p, o, 1e-4 * (1 + @abs(p)));
    try testing.expect(!gpu.failed);
}

test "int8 attend at the real shapes is the CPU's within rounding (CUDA)" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    if (hal.vulkan() or hal.metal) return error.SkipZigTest;
    const m: attn_dev.Dims = .{ .nh = 16, .nkv = 2, .hd = 256, .rot = 64, .ih = 4, .D = 128, .gsz = 4, .kb = 512, .eps = 1e-6 };
    var c: Config = undefined;
    c.num_heads = m.nh;
    c.num_kv_heads = m.nkv;
    c.head_dim = m.hd;
    c.idx_group = m.gsz;
    var prng = std.Random.DefaultPrng.init(0x17);
    const r = prng.random();
    const n_tok = 2103;
    const ng = n_tok / m.gsz;
    const qd = m.nh * m.hd;
    const rw = m.nkv * m.rbI8();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const ar = arena.allocator();
    const kv = try ar.alloc(u8, 2 * n_tok * rw);
    var x: [256]f32 = undefined;
    for (0..2 * n_tok * m.nkv) |i| {
        for (&x) |*v| v.* = r.floatNorm(f32) * (1 + @as(f32, @floatFromInt(i % 7)));
        int8kv.encodeRow(&x, kv[i * m.rbI8() ..][0..m.rbI8()]);
    }
    const sel = try ar.alloc(u32, m.kb);
    var k: usize = 0;
    for (0..ng) |g| if (k < m.kb and r.uintLessThan(usize, ng - g) < m.kb - k) {
        sel[k] = @intCast(g);
        k += 1;
    };
    try testing.expectEqual(m.kb, k);
    const q = try ar.alloc(f32, qd);
    for (q) |*v| v.* = r.floatNorm(f32);
    const proj = try ar.alloc(f32, 2 * qd);
    for (proj) |*v| v.* = r.floatNorm(f32);
    const a = try attn_dev.AttnDev.init(gpa, gpu, m, 1);
    defer a.deinit();
    a.i8 = true;
    const dk = try B.alloc(n_tok * rw);
    defer B.free(dk);
    const dv = try B.alloc(n_tok * rw);
    defer B.free(dv);
    try B.upload(dk, kv[0 .. n_tok * rw], gpu.stream);
    try B.upload(dv, kv[n_tok * rw ..], gpu.stream);
    try gpu.put(a.sel, @ptrCast(sel));
    try gpu.put(a.q, q);
    a.setMeta(n_tok);
    try gpu.put(a.meta, a.host_meta);
    const dp = try gpu.allocF32(proj.len);
    defer gpu.freeDev(dp);
    try gpu.put(dp, proj);
    const dout = try gpu.allocF32(qd);
    defer gpu.freeDev(dout);
    try a.attend(dk, dv, dp, dout);
    const out = try ar.alloc(f32, qd);
    try gpu.get(out, dout);
    var kr: Rows = .init(rw);
    defer kr.deinit(gpa);
    var vr: Rows = .init(rw);
    defer vr.deinit(gpa);
    for (0..n_tok) |i| {
        @memcpy(try kr.put(gpa, i), kv[i * rw ..][0..rw]);
        @memcpy(try vr.put(gpa, i), kv[(n_tok + i) * rw ..][0..rw]);
    }
    const ts = ng * m.gsz;
    const n_vis = m.kb * m.gsz + n_tok - ts;
    const w = try ar.alloc(f32, m.nh * n_vis);
    const want = try ar.alloc(f32, qd);
    attn.attend(attn.Paged(u8, .int8), .of(&kr, &vr, m.nkv, m.hd), &c, null, sel, n_tok, ts, q, w, n_vis, want);
    for (0..m.nh) |h| for (0..m.hd) |i| {
        want[h * m.hd + i] *= math.sigmoid(proj[h * 2 * m.hd + m.hd + i]);
    };
    for (want, out) |p, o| try testing.expectApproxEqAbs(p, o, 1e-4 * (1 + @abs(p)));
    try testing.expect(!gpu.failed);
}

test "batched round rows (layerRows) are bit-identical to per-row layerAt, short and past the sparse threshold" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    if (hal.metal or hal.vulkan() or hal.hip) return error.SkipZigTest; // CUDA only (attn_dev.rowsBatched)
    const f32ToBf16 = @import("../pack/safetensors.zig").f32ToBf16;
    const m: attn_dev.Dims = .{ .nh = 8, .nkv = 2, .hd = 256, .rot = 64, .ih = 4, .D = 128, .gsz = 4, .kb = 64, .eps = 1e-6 };
    const qd = m.nh * m.hd;
    const kvd = m.nkv * m.hd;
    const D = m.D;
    const r2 = m.rot / 2;
    const mw = 4 + 2 * m.rot;
    const pw = 2 * qd + 2 * kvd + (m.ih + 1) * D;
    const sw = kvd + 2 * D; // Dims.stageWords, one layer
    var prng = std.Random.DefaultPrng.init(0xbe17);
    const r = prng.random();
    // under budget; crossing the budget mid-round (255: ng passes kb at the last row);
    // past it (sparse top-k every row), aligned and with an open group; then every
    // NVFP4/FP8 combination (the prep_rows flags paths), past the threshold
    const cases = [_]struct { p0: usize, n: usize, nv4: bool, f8: bool }{
        .{ .p0 = 3, .n = 2, .nv4 = false, .f8 = false },
        .{ .p0 = 6, .n = 3, .nv4 = false, .f8 = false },
        .{ .p0 = 255, .n = 5, .nv4 = false, .f8 = false },
        .{ .p0 = 400, .n = 8, .nv4 = false, .f8 = false },
        .{ .p0 = 401, .n = 8, .nv4 = true, .f8 = true },
        .{ .p0 = 401, .n = 8, .nv4 = true, .f8 = false },
        .{ .p0 = 400, .n = 8, .nv4 = false, .f8 = true },
    };
    for (cases) |cs| {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const ar = arena.allocator();
        const p0 = cs.p0;
        const n = cs.n;
        const cap = p0 + n + 8 * m.gsz;
        const ng0 = p0 / m.gsz;
        const ngf = (p0 + n) / m.gsz;
        const norms = try ar.alloc(f32, 2 * m.hd + 2 * D);
        for (norms) |*v| v.* = 1 + 0.2 * r.floatNorm(f32);
        var kv0: []u16 = &.{};
        var kv4: []u8 = &.{}; // encoded K rows, then V rows (nv4 cases)
        if (cs.nv4) {
            kv4 = try ar.alloc(u8, 2 * p0 * m.nkv * m.rb());
            var xf: [256]f32 = undefined;
            for (0..2 * p0 * m.nkv) |i| {
                for (&xf) |*v| v.* = r.floatNorm(f32);
                nvfp4.encodeRow(&xf, kv4[i * m.rb() ..][0..m.rb()]);
            }
        } else {
            kv0 = try ar.alloc(u16, 2 * p0 * kvd); // K rows, then V rows
            for (kv0) |*v| v.* = f32ToBf16(r.floatNorm(f32));
        }
        const kvrow = if (cs.nv4) m.nkv * m.rb() else kvd * 2; // bytes a token's K (or V) row
        const keys0 = try ar.alloc(f32, @max(1, ng0) * D);
        for (keys0) |*v| v.* = r.floatNorm(f32);
        const codes8 = blk: {
            if (!cs.f8) break :blk @as([]u8, &.{});
            const codes = try ar.alloc(u8, ng0 * fp8.rowBytes(D));
            for (0..ng0) |g| fp8.encodeRow(keys0[g * D ..][0..D], codes[g * fp8.rowBytes(D) ..][0..fp8.rowBytes(D)]);
            break :blk codes;
        };
        const tail0 = try ar.alloc(f32, D);
        for (tail0) |*v| v.* = r.floatNorm(f32);
        const proj = try ar.alloc(f32, n * pw);
        for (proj) |*v| v.* = r.floatNorm(f32);

        const a = try attn_dev.AttnDev.init(gpa, gpu, m, 1);
        defer a.deinit();
        a.nv4 = cs.nv4;
        a.f8 = cs.f8;
        try a.reserve(cap);
        const x: attn_dev.Layer = .{
            .k = try B.alloc(cap * kvd * 2),
            .v = try B.alloc(cap * kvd * 2),
            .g = try gpu.allocF32(cap / m.gsz * D),
            .tail = try gpu.allocF32(D),
            .norms = try gpu.allocF32(norms.len),
        };
        a.layers[0] = x; // freed with a
        try a.roundBufs(n);
        try testing.expect(try a.ensureRows(n));
        for (0..n) |t| {
            const rm = a.host_metas[t * mw ..][0..mw];
            @memset(rm, 0);
            @as([*]u32, @ptrCast(rm.ptr))[0] = @intCast(p0 + t + 1);
            for (rm[4..]) |*v| v.* = @cos(r.float(f32) * 6);
            _ = r2;
        }
        try gpu.put(a.metas, a.host_metas[0 .. n * mw]);
        try gpu.put(x.norms, norms);

        const dproj = try gpu.allocF32(proj.len);
        defer gpu.freeDev(dproj);
        const dout = try gpu.allocF32(n * qd);
        defer gpu.freeDev(dout);
        // every pass captured: out, the in-place proj, staged rows, new KV, groups, tail, sel
        const out_p = [3][]f32{ try ar.alloc(f32, n * qd), try ar.alloc(f32, n * qd), try ar.alloc(f32, n * qd) };
        const proj_p = [3][]f32{ try ar.alloc(f32, n * pw), try ar.alloc(f32, n * pw), try ar.alloc(f32, n * pw) };
        const stage_p = [3][]f32{ try ar.alloc(f32, n * sw), try ar.alloc(f32, n * sw), try ar.alloc(f32, n * sw) };
        const kv_p = [3][]u8{ try ar.alloc(u8, 2 * n * kvrow), try ar.alloc(u8, 2 * n * kvrow), try ar.alloc(u8, 2 * n * kvrow) };
        const grow = if (cs.f8) fp8.rowBytes(D) else D * 4;
        const grp_p = [3][]u8{ try ar.alloc(u8, ngf * grow), try ar.alloc(u8, ngf * grow), try ar.alloc(u8, ngf * grow) };
        const tail_p = [3][]f32{ try ar.alloc(f32, D), try ar.alloc(f32, D), try ar.alloc(f32, D) };
        const sel_p = [3][]f32{ try ar.alloc(f32, n * m.kb), try ar.alloc(f32, n * m.kb), try ar.alloc(f32, n * m.kb) };
        const sel_one = try ar.alloc(f32, m.kb);

        // layerRows; the per-row loop the switch (ZINC_ATTN_ROWS=0) and every other backend
        // take; and layerRows with no room for its buffers (a failed allocation): the
        // per-row loop inside it
        const Mode = enum { batched, per_row, no_room };
        for ([_]Mode{ .batched, .per_row, .no_room }, 0..) |mode, pass| {
            // the round's starting mirror state, as before the round
            if (p0 > 0) {
                if (cs.nv4) {
                    try B.upload(x.k, kv4[0 .. p0 * kvrow], gpu.stream);
                    try B.upload(x.v, kv4[p0 * kvrow ..], gpu.stream);
                } else {
                    try B.upload(x.k, std.mem.sliceAsBytes(kv0[0 .. p0 * kvd]), gpu.stream);
                    try B.upload(x.v, std.mem.sliceAsBytes(kv0[p0 * kvd ..]), gpu.stream);
                }
            }
            if (ng0 > 0) {
                if (cs.f8) try B.upload(x.g, codes8, gpu.stream) else try gpu.put(x.g, keys0[0 .. ng0 * D]);
            }
            try gpu.put(x.tail, tail0);
            try gpu.put(dproj, proj);
            switch (mode) {
                .batched => {
                    try a.layerRows(0, n, dproj, dout);
                    try gpu.get(sel_p[pass], a.rsel);
                },
                .per_row => for (0..n) |t| {
                    try a.layerAt(0, t, dproj + t * pw * 4, dout + t * qd * 4);
                    try gpu.get(sel_one, a.sel);
                    @memcpy(sel_p[pass][t * m.kb ..][0..m.kb], sel_one);
                },
                .no_room => { // layerRows' own fallback: no batched-row buffers
                    const bc = a.bcap;
                    a.bcap = 0;
                    errdefer a.bcap = bc;
                    try a.layerRows(0, n, dproj, dout);
                    a.bcap = bc;
                    // layerAt ran inside layerRows: only the last row's selection is still there
                    try gpu.get(sel_one, a.sel);
                    @memcpy(sel_p[pass][(n - 1) * m.kb ..][0..m.kb], sel_one);
                },
            }
            try gpu.get(out_p[pass], dout);
            try gpu.get(proj_p[pass], dproj);
            try gpu.get(stage_p[pass], a.stages);
            try B.download(kv_p[pass][0 .. n * kvrow], x.k + p0 * kvrow, gpu.stream);
            try B.download(kv_p[pass][n * kvrow ..], x.v + p0 * kvrow, gpu.stream);
            if (ngf > 0) try B.download(grp_p[pass], x.g, gpu.stream);
            try gpu.get(tail_p[pass], x.tail);
        }
        std.debug.print("layerRows vs layerAt from {d} tokens, {d} rows (nv4: {}, f8: {}): batched, per-row and the no-room fallback bit-identical (out, proj, stages, KV, groups, tail, sel)\n", .{ p0, n, cs.nv4, cs.f8 });
        try testing.expectEqualSlices(u32, @ptrCast(out_p[0]), @ptrCast(out_p[1]));
        try testing.expectEqualSlices(u32, @ptrCast(out_p[0]), @ptrCast(out_p[2]));
        try testing.expectEqualSlices(u32, @ptrCast(proj_p[0]), @ptrCast(proj_p[1]));
        try testing.expectEqualSlices(u32, @ptrCast(proj_p[0]), @ptrCast(proj_p[2]));
        try testing.expectEqualSlices(u32, @ptrCast(stage_p[0]), @ptrCast(stage_p[1]));
        try testing.expectEqualSlices(u32, @ptrCast(stage_p[0]), @ptrCast(stage_p[2]));
        try testing.expectEqualSlices(u8, kv_p[0], kv_p[1]);
        try testing.expectEqualSlices(u8, kv_p[0], kv_p[2]);
        try testing.expectEqualSlices(u8, grp_p[0], grp_p[1]);
        try testing.expectEqualSlices(u8, grp_p[0], grp_p[2]);
        try testing.expectEqualSlices(u32, @ptrCast(tail_p[0]), @ptrCast(tail_p[1]));
        try testing.expectEqualSlices(u32, @ptrCast(tail_p[0]), @ptrCast(tail_p[2]));
        try testing.expectEqualSlices(u32, @ptrCast(sel_p[0]), @ptrCast(sel_p[1]));
        // the fallback's last row is the per-row pass's last row
        try testing.expectEqualSlices(u32, @ptrCast(sel_p[0][(n - 1) * m.kb ..]), @ptrCast(sel_p[2][(n - 1) * m.kb ..]));
    }
    try testing.expect(!gpu.failed);
}

test "ZINC_ATTN_BENCH=1: GPU attention a layer at 100K tokens, BF16 vs NVFP4 KV, f32 vs FP8 keys" {
    if (libc.getenv("ZINC_ATTN_BENCH") == null) return error.SkipZigTest;
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    defer attn_dev.idx_fp8 = false;
    const m: attn_dev.Dims = .{ .nh = 16, .nkv = 2, .hd = 256, .rot = 64, .ih = 4, .D = 128, .gsz = 4, .kb = 512, .eps = 1e-6 };
    const n = 100_000;
    const ng = n / m.gsz;
    var prng = std.Random.DefaultPrng.init(0xb4);
    const r = prng.random();
    const keys = try gpa.alloc(f32, ng * m.D);
    defer gpa.free(keys);
    const kvd = m.nkv * m.hd;
    const proj = try gpa.alloc(f32, 2 * m.nh * m.hd + 2 * kvd + (m.ih + 1) * m.D);
    defer gpa.free(proj);
    keysAndQueries(r, keys, proj, m.D, false);
    const codes = try gpa.alloc(u8, ng * fp8.rowBytes(m.D));
    defer gpa.free(codes);
    for (0..ng) |g| fp8.encodeRow(keys[g * m.D ..][0..m.D], codes[g * fp8.rowBytes(m.D) ..][0..fp8.rowBytes(m.D)]);
    // K stands in for V
    const bb = try gpa.alloc(u8, n * kvd * 2);
    defer gpa.free(bb);
    for (std.mem.bytesAsSlice(u16, bb)) |*v| v.* = @import("../pack/safetensors.zig").f32ToBf16(r.floatNorm(f32));
    const nb = try gpa.alloc(u8, n * m.nkv * m.rb());
    defer gpa.free(nb);
    var x: [256]f32 = undefined;
    for (0..n * m.nkv) |i| {
        for (&x) |*v| v.* = r.floatNorm(f32);
        nvfp4.encodeRow(&x, nb[i * m.rb() ..][0..m.rb()]);
    }
    const dkv = B.alloc(bb.len) catch return error.SkipZigTest;
    defer B.free(dkv);
    const dnv = try B.alloc(nb.len);
    defer B.free(dnv);
    const dg = try B.alloc(keys.len * 4);
    defer B.free(dg);
    const dg8 = try B.alloc(codes.len);
    defer B.free(dg8);
    for ([_]hal.DevPtr{ dkv, dnv, dg, dg8 }, [_][]const u8{ bb, nb, std.mem.sliceAsBytes(keys), codes }) |d, h| try B.upload(d, h, gpu.stream);
    const dp = try gpu.allocF32(proj.len);
    defer gpu.freeDev(dp);
    try gpu.put(dp, proj);
    const out = try gpu.allocF32(m.nh * m.hd);
    defer gpu.freeDev(out);
    const iq = dp + 4 * (2 * m.nh * m.hd + 2 * kvd);
    var sel: [2]f64 = @splat(1e9); // f32, fp8 keys (f32 twice: the clocks ramp up)
    var att: [2]f64 = @splat(1e9); // BF16, NVFP4 KV
    for ([_]usize{ 0, 1, 0 }) |f8| {
        attn_dev.idx_fp8 = f8 == 1;
        const a = try attn_dev.AttnDev.init(gpa, gpu, m, 1);
        defer a.deinit();
        try a.reserve(n + 8 * m.gsz);
        try gpu.put(a.q, proj[0 .. m.nh * m.hd]);
        a.setMeta(n);
        try gpu.put(a.meta, a.host_meta);
        const reps = 200;
        var one: [1]f32 = undefined;
        for (0..3) |part| {
            var best: f64 = 1e9;
            for (0..3) |_| {
                a.nv4 = part == 2;
                const t0 = Gpu.now();
                for (0..reps) |_| {
                    if (part == 0) try a.select(if (f8 == 1) dg8 else dg, iq) else try a.attend(if (part == 2) dnv else dkv, if (part == 2) dnv else dkv, dp, out);
                }
                try gpu.get(&one, out);
                best = @min(best, @as(f64, @floatFromInt(Gpu.now() - t0)) / 1e6 / reps);
            }
            if (part == 0) sel[f8] = @min(sel[f8], best) else att[part - 1] = @min(att[part - 1], best);
        }
    }
    std.debug.print("attention a layer, {d}K tokens: select {d:.3} ms (f32 keys, {d:.1} MB) / {d:.3} ms (fp8 keys, {d:.1} MB); attend {d:.3} ms (BF16 KV, {d} MB) / {d:.3} ms (NVFP4 KV, {d} MB)\n", .{ n / 1000, sel[0], @as(f64, @floatFromInt(keys.len * 4)) / 1e6, sel[1], @as(f64, @floatFromInt(codes.len)) / 1e6, att[0], 2 * bb.len / 1000000, att[1], 2 * nb.len / 1000000 });
}

test "the long grant is asked per mirror: not by one without keys-only layers, nor past its limit" {
    const saved = .{ attn_dev.long_from, attn_dev.long_keys, attn_dev.long_on, attn_dev.plan_grant };
    defer {
        attn_dev.long_from = saved[0];
        attn_dev.long_keys = saved[1];
        attn_dev.long_on = saved[2];
        attn_dev.plan_grant = saved[3];
    }
    attn_dev.long_from = 100;
    attn_dev.long_keys = 1000;
    attn_dev.long_on = true;
    attn_dev.plan_grant = 0;
    var a: attn_dev.AttnDev = undefined;
    a.long_held = 0;
    a.keys_ok = true;
    a.limit = 5000;
    try testing.expect(a.needLong(200) and !a.needLong(50));
    attn_dev.long_on = false; // the default (opt-in until measured)
    try testing.expect(!a.needLong(200));
    attn_dev.long_on = true;
    a.keys_ok = false; // batch_dev's and an MTP head's mirrors
    try testing.expect(!a.needLong(200));
    a.keys_ok = true;
    a.limit = 999; // a limit under the grant
    try testing.expect(!a.needLong(200));
}

test "an MTP head's mirror takes no second long grant (keys_ok off, nothing releases it)" {
    const gpa = testing.allocator;
    var t: Tiny = undefined;
    try t.init();
    defer t.deinit();
    defer model_zig.devstep.gpu_attn = false;
    const saved = .{ attn_dev.long_from, attn_dev.long_keys, attn_dev.long_on, attn_dev.plan_grant, attn_dev.max_cap, attn_dev.min_room };
    defer {
        attn_dev.long_from = saved[0];
        attn_dev.long_keys = saved[1];
        attn_dev.long_on = saved[2];
        attn_dev.plan_grant = saved[3];
        attn_dev.max_cap = saved[4];
        attn_dev.min_room = saved[5];
    }
    attn_dev.long_from = 16;
    attn_dev.long_on = true;
    attn_dev.plan_grant = 0;
    attn_dev.min_room = 8;
    attn_dev.max_cap = 4096; // the head's own plan (mtp_cap): a whole mirror, no room to grow
    const m = attn_dev.Dims.of(&t.model.cfg);
    attn_dev.long_keys = m.shape(false, false).bytes(2, 256);
    t.dev.ad_no_keys = true; // as mtp.useGpu sets it
    const V = t.model.cfg.vocab_size;
    const got = try gpa.alloc(f32, 40 * V);
    defer gpa.free(got);
    const takes = attn_dev.AttnDev.long_takes;
    var long = try t.run(.bf16, true, got); // 40 tokens: past long_from
    defer long.deinit();
    const a = t.dev.ad.?;
    try testing.expect(!a.keys_ok and a.long_held == 0);
    try testing.expect(attn_dev.AttnDev.long_takes == takes); // no second grant from the expert cache
    try testing.expect(!t.gpu.failed);
}

// The GQA FlashDecoding attend (4f577cae) must equal the old per-head attend:
// same per-head max/sum/acc reductions, bit for bit. a.attend picks GQA when
// rep/hd allow it; a.gqa = @splat(null) forces the old path for the reference.
// layerRange's batched kernels (8c5aca4f) vs the per-token layerAt loop: identical
// outputs bit for bit. The batched prep fans blocks over tokens on the shared tail;
// a round crossing a group boundary races the tail accumulation unless the tail
// block (b == nh+nkv+ih) is the only one that touches it and returns early otherwise.
test "layerRange equals layerAt token by token across a group boundary" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    if (hal.vulkan() or hal.metal) return error.SkipZigTest; // CUDA-only kernels
    const m: attn_dev.Dims = .{ .nh = 16, .nkv = 2, .hd = 256, .rot = 64, .ih = 4, .D = 128, .gsz = 4, .kb = 512, .eps = 1e-6 };
    var prng = std.Random.DefaultPrng.init(0x1a7e);
    const r = prng.random();
    const a = try attn_dev.AttnDev.init(gpa, gpu, m, 1);
    defer a.deinit();
    try testing.expect(a.batch_k[0] != null);
    // one layer mirror by hand (norms = 1, empty KV rows, zero tail)
    const cap: usize = 4096; // >= pos+n below: the mirror invariant (cap >= n_tok)
    a.cap = cap;
    const nsc: usize = cap / @as(usize, m.gsz);
    const nsc_bytes: usize = nsc * 4;
    a.scores = try B.allocFor(.scratch, nsc_bytes); // bytes: hal allocFor
    defer B.free(a.scores);
    a.layers[0] = .{ .on = true };
    const x = &a.layers[0].?;
    x.k = try B.allocFor(.mirror, cap * m.nkv * m.hd * 2);
    x.v = try B.allocFor(.mirror, cap * m.nkv * m.hd * 2);
    x.g = try B.allocFor(.mirror, (cap / m.gsz) * m.D * 4);
    x.tail = try B.allocFor(.mirror, m.D * 4);
    x.norms = try B.allocFor(.mirror, (2 * m.hd + 2 * m.D) * 4);
    defer {
        B.free(x.k);
        B.free(x.v);
        B.free(x.g);
        B.free(x.tail);
        B.free(x.norms);
    }
    const ones = try gpa.alloc(f32, 2 * m.hd + 2 * m.D);
    defer gpa.free(ones);
    @memset(ones, 1);
    try gpu.put(x.norms, ones);
    const zeros = try gpa.alloc(f32, m.D);
    defer gpa.free(zeros);
    @memset(zeros, 0);
    try gpu.put(x.tail, zeros);
    // host state for rope (beginRound reads st.pos/ropeAt only)
    const cs = @import("config.zig");
    _ = cs;
    const inv_freq = try gpa.alloc(f32, m.rot / 2);
    defer gpa.free(inv_freq);
    for (inv_freq, 0..) |*v, i| v.* = @floatFromInt(i + 1);
    const State = @import("state.zig").State;
    var st: State = undefined;
    @memset(std.mem.asBytes(&st), 0);
    st.inv_freq = inv_freq;
    const p0: usize = 2097; // tail_n = 1 (2097 % 4); round of 4 crosses the group at 2100
    st.pos = p0;
    try a.beginRound(&st, &.{4});
    const pw = 2 * m.nh * m.hd + 2 * m.nkv * m.hd + (m.ih + 1) * m.D;
    const proj = try gpa.alloc(f32, 4 * pw);
    defer gpa.free(proj);
    for (proj) |*v| v.* = r.floatNorm(f32);
    const dproj = try gpu.allocF32(proj.len);
    defer gpu.freeDev(dproj);
    try gpu.put(dproj, proj);
    const out = try gpa.alloc(f32, 4 * m.nh * m.hd);
    defer gpa.free(out);
    const dout = try gpu.allocF32(out.len);
    defer gpu.freeDev(dout);
    // reference: layerAt per token
    for (0..4) |i| try a.layerAt(0, i, dproj + i * pw * 4, dout + i * m.nh * m.hd * 4);
    try gpu.get(out, dout);
    const tail_ref = try gpa.alloc(f32, m.D);
    defer gpa.free(tail_ref);
    try gpu.get(tail_ref, x.tail);
    // reset the tail and the (in-place-normed) proj, then the batched path
    try gpu.put(x.tail, zeros);
    try gpu.put(dproj, proj);
    try a.layerRange(0, 0, 4, dproj, dout);
    const got = try gpa.alloc(f32, out.len);
    defer gpa.free(got);
    try gpu.get(got, dout);
    for (out, got) |w, g| try testing.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(g)));
    const tail_got = try gpa.alloc(f32, m.D);
    defer gpa.free(tail_got);
    try gpu.get(tail_got, x.tail);
    for (tail_ref, tail_got) |w, g| try testing.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(g)));
    try testing.expect(!gpu.failed);
}

test "GQA attend equals the per-head attend bit for bit (bf16, nvfp4, int8)" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    if (hal.vulkan() or hal.metal) return error.SkipZigTest;
    // real-model shape: rep 8, hd 256 (nv4/i8 take QH=4, bf16 QH=2)
    const m: attn_dev.Dims = .{ .nh = 16, .nkv = 2, .hd = 256, .rot = 64, .ih = 4, .D = 128, .gsz = 4, .kb = 512, .eps = 1e-6 };
    var prng = std.Random.DefaultPrng.init(0x6a7a);
    const r = prng.random();
    const n_tok = 2103;
    const ng = n_tok / m.gsz;
    const qd = m.nh * m.hd;
    const proj = try gpa.alloc(f32, 2 * qd);
    defer gpa.free(proj);
    for (proj) |*v| v.* = r.floatNorm(f32);
    const q = try gpa.alloc(f32, qd);
    defer gpa.free(q);
    for (q) |*v| v.* = r.floatNorm(f32);
    const sel = try gpa.alloc(u32, m.kb);
    defer gpa.free(sel);
    var kk: usize = 0;
    for (0..ng) |g| if (kk < m.kb and r.uintLessThan(usize, ng - g) < m.kb - kk) {
        sel[kk] = @intCast(g);
        kk += 1;
    };
    try testing.expectEqual(m.kb, kk);
    inline for ([_]@import("state.zig").KvCodec{ .bf16, .nvfp4, .int8 }) |fmt| {
        const rb = switch (fmt) {
            .bf16 => m.hd * 2,
            .nvfp4 => nvfp4.rowBytes(m.hd),
            .int8 => int8kv.rowBytes(m.hd),
        };
        const rw = m.nkv * rb;
        const a = try attn_dev.AttnDev.init(gpa, gpu, m, 1);
        defer a.deinit();
        switch (fmt) {
            .bf16 => {},
            .nvfp4 => a.nv4 = true,
            .int8 => a.i8 = true,
        }
        try testing.expect(a.gqa[
            switch (fmt) {
                .bf16 => 0,
                .nvfp4 => 1,
                .int8 => 2,
            }
        ] != null);
        const kv = try gpa.alloc(u8, 2 * n_tok * rw);
        defer gpa.free(kv);
        switch (fmt) {
            .bf16 => {
                const w = @as([*]u16, @ptrCast(@alignCast(kv.ptr)))[0 .. 2 * n_tok * rw / 2];
                for (w) |*v| v.* = @import("../pack/safetensors.zig").f32ToBf16(r.floatNorm(f32));
            },
            .nvfp4 => {
                var x: [256]f32 = undefined;
                for (0..2 * n_tok * m.nkv) |i| {
                    for (&x) |*v| v.* = r.floatNorm(f32) * (1 + @as(f32, @floatFromInt(i % 7)));
                    nvfp4.encodeRow(&x, kv[i * rb ..][0..rb]);
                }
            },
            .int8 => {
                var x: [256]f32 = undefined;
                for (0..2 * n_tok * m.nkv) |i| {
                    for (&x) |*v| v.* = r.floatNorm(f32) * (1 + @as(f32, @floatFromInt(i % 7)));
                    int8kv.encodeRow(&x, kv[i * rb ..][0..rb]);
                }
            },
        }
        const dk = try B.alloc(n_tok * rw);
        defer B.free(dk);
        const dv = try B.alloc(n_tok * rw);
        defer B.free(dv);
        try B.upload(dk, kv[0 .. n_tok * rw], gpu.stream);
        try B.upload(dv, kv[n_tok * rw ..], gpu.stream);
        try gpu.put(a.sel, @ptrCast(sel));
        try gpu.put(a.q, q);
        a.setMeta(n_tok);
        try gpu.put(a.meta, a.host_meta);
        const dp = try gpu.allocF32(proj.len);
        defer gpu.freeDev(dp);
        try gpu.put(dp, proj);
        const dout = try gpu.allocF32(qd);
        defer gpu.freeDev(dout);
        const out = try gpa.alloc(f32, qd);
        defer gpa.free(out);
        const got = try gpa.alloc(f32, qd);
        defer gpa.free(got);
        // reference: the per-head attend (no GQA kernels)
        const save_gqa = a.gqa;
        a.gqa = @splat(null);
        try a.attend(dk, dv, dp, dout);
        try gpu.get(out, dout);
        // GQA attend
        a.gqa = save_gqa;
        try a.attend(dk, dv, dp, dout);
        try gpu.get(got, dout);
        for (out, got) |w, g| try testing.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(g)));
    }
    try testing.expect(!gpu.failed);
}

/// Every row the mirror holds for st is the host's, byte for byte (FP8 keys: the host's, encoded).
fn expectMirror(t: *Tiny, a: *attn_dev.AttnDev, st: *model_zig.State) !void {
    const gpa = testing.allocator;
    try testing.expectEqual(st.pos, a.pos);
    for (st.layers, a.layers) |*ls, l| if (l) |x| {
        const as = &ls.attn.?;
        try testing.expect(x.on);
        const kv = if (a.nv4) [2]*Rows{ &as.k4, &as.v4 } else [2]*Rows{ &as.k, &as.v };
        for (kv, [_]hal.DevPtr{ x.k, x.v }) |r, p| {
            try testing.expectEqual(st.pos, r.len);
            const dev = try gpa.alloc(u8, r.len * r.row_bytes);
            defer gpa.free(dev);
            try B.download(dev, p, t.gpu.stream);
            try B.syncStream(t.gpu.stream);
            for (0..r.len) |i| try testing.expectEqualSlices(u8, r.row(i), dev[i * r.row_bytes ..][0..r.row_bytes]);
        }
        const g = &as.groups;
        const D = t.model.cfg.idx_head_dim;
        const rb = if (a.f8) fp8.rowBytes(D) else g.row_bytes;
        const dev = try gpa.alloc(u8, g.len * rb);
        defer gpa.free(dev);
        if (g.len > 0) try B.download(dev, x.g, t.gpu.stream);
        const tail = try gpa.alloc(f32, as.tail.len);
        defer gpa.free(tail);
        try B.download(std.mem.sliceAsBytes(tail), x.tail, t.gpu.stream);
        try B.syncStream(t.gpu.stream);
        var row: [64]u8 = undefined;
        for (0..g.len) |i| {
            if (a.f8) fp8.encodeRow(@alignCast(std.mem.bytesAsSlice(f32, g.row(i))), row[0..rb]);
            try testing.expectEqualSlices(u8, if (a.f8) row[0..rb] else g.row(i), dev[i * rb ..][0..rb]);
        }
        try testing.expectEqualSlices(f32, as.tail, tail);
    };
}

test "a kept mirror sends only the rows the host changed since, and holds the host's bytes" {
    const gpa = testing.allocator;
    defer model_zig.devstep.gpu_attn = false;
    defer attn_dev.idx_fp8 = false;
    for ([_]struct { @import("state.zig").KvCodec, bool }{ .{ .bf16, false }, .{ .nvfp4, true } }) |k| {
        var t: Tiny = undefined;
        try t.init();
        defer t.deinit();
        attn_dev.idx_fp8 = k[1];
        const V = t.model.cfg.vocab_size;
        const out = try gpa.alloc(f32, 40 * V);
        defer gpa.free(out);
        var st = try t.run(k[0], true, out);
        defer st.deinit();
        const a = t.dev.ad.?;
        const gsz = t.model.cfg.idx_group;
        // a new request on the same conversation: the first build was at token 0, so every row goes up
        a.hostMoved();
        try testing.expect(a.ready(&st));
        try testing.expectEqual(@as(usize, 40), a.sent);
        try expectMirror(&t, a, &st);
        a.hostMoved(); // nothing changed: at most the open group's tokens
        try testing.expect(a.ready(&st) and a.sent < gsz);

        // the host goes on alone (a follow-up's prompt): its rows only
        try t.dev.pull(&st);
        st.dev = null;
        model_zig.devstep.gpu_attn = false;
        var snap = try @import("snapshot.zig").Snapshot.init(gpa, &st);
        defer snap.deinit();
        try snap.save(&st);
        for (0..15) |i| _ = try t.model.step(&st, @intCast(3 + i), true);
        a.hostMoved();
        try testing.expect(a.ready(&st) and a.sent >= 15 and a.sent < 15 + gsz);
        try expectMirror(&t, a, &st);
        // cut back to the snapshot, then other tokens
        try snap.restore(&st);
        for (0..3) |i| _ = try t.model.step(&st, @intCast(90 - i), true);
        a.hostMoved();
        try testing.expect(a.ready(&st) and a.sent >= 3 and a.sent < 3 + gsz);
        try expectMirror(&t, a, &st);

        // after an error nothing the mirror holds is trusted, however many requests start since
        a.stale = true;
        a.hostMoved();
        a.hostMoved();
        try testing.expect(a.ready(&st));
        try testing.expectEqual(st.pos, a.sent);
        // another conversation, and back: whole each time
        var other = try model_zig.State.init(gpa, &t.model);
        defer other.deinit();
        other.kv_codec = k[0];
        for (0..20) |i| _ = try t.model.step(&other, @intCast(7 + i), true);
        a.hostMoved();
        try testing.expect(a.ready(&other));
        try testing.expectEqual(@as(usize, 20), a.sent);
        try expectMirror(&t, a, &other);
        a.hostMoved();
        try testing.expect(a.ready(&st));
        try testing.expectEqual(st.pos, a.sent);
        // given up for its VRAM
        attn_dev.idle = a;
        try testing.expect(attn_dev.dropIdle() and attn_dev.idle == null and a.cap == 0 and !attn_dev.dropIdle());
        a.hostMoved();
        try testing.expect(a.ready(&st));
        try testing.expectEqual(st.pos, a.sent);
        try expectMirror(&t, a, &st);
        try testing.expect(!t.gpu.failed);
    }
}
