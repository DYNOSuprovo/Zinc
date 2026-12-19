//! ZINC_TRUNK_MIX: each class of a mixed trunk gets its bits in the plan, the upload and the
//! dispatch; the presets are mixes.
const std = @import("std");
const testing = std.testing;
const Mat = @import("mat.zig").Mat;
const gz = @import("gpu.zig");
const Gpu = gz.Gpu;
const hal = @import("../gpu/hal.zig");
const descr = @import("descr.zig");
const prec = @import("gpu_prec.zig");
const offload = @import("offload.zig");
const model_zig = @import("model.zig");
const tiny = @import("testdata.zig");
const dt = @import("determinism_test.zig");

test "q6q: ZINC_TRUNK_MIX parses classes and groups, the later entry wins, and bad strings fail" {
    const P = prec;
    const t = try P.parseMix("attn=6,gdn=4,gdn_rest=6,lm_head=6");
    try testing.expectEqual(@as(u8, 6), t[@backingInt(P.Class.attn)]);
    try testing.expectEqual(@as(u8, 4), t[@backingInt(P.Class.gdn_ab)]);
    try testing.expectEqual(@as(u8, 6), t[@backingInt(P.Class.gdn_z)]);
    try testing.expectEqual(@as(u8, 8), t[@backingInt(P.Class.shared)]);
    try testing.expectEqual(@as(u8, 8), t[@backingInt(P.Class.router)]);
    for ([_][]const u8{ "attn", "attn=5", "attn=", "nope=4", "attn=4,", "=4" }) |bad| try testing.expectError(error.BadMix, P.parseMix(bad));
    const keep = P.mix;
    defer {
        P.mix = keep;
    }
    P.mix = null;
    const none = P.mixTag();
    P.mix = t;
    const a = P.mixTag();
    P.mix = try P.parseMix("attn=4");
    try testing.expect(none == 0 and a != 0 and P.mixTag() != a);
}

/// The tiny model: few of its matrices can pack (hidden 48).
const Fixture = struct {
    ckpt: model_zig.Checkpoint,
    model: model_zig.Model,

    fn init(f: *Fixture) !void {
        f.ckpt = model_zig.Checkpoint.init(testing.allocator);
        try f.ckpt.addSafetensors(tiny.model);
        f.model = try model_zig.Model.init(testing.allocator, &f.ckpt, tiny.config);
    }
    fn deinit(f: *Fixture) void {
        f.model.deinit();
        f.ckpt.deinit();
    }
};

fn rowBytes(m: Mat, bits: u8) u64 {
    return m.rows * switch (bits) {
        4 => gz.q4gRowBytes(m.cols, 64),
        6 => gz.q6gRowBytes(m.cols, 64),
        else => Gpu.q8RowBytes(m.cols),
    };
}

test "q6q: the 6-bit trunk is off unless ZINC_TRUNK_Q6=1 asks for it" {
    if (std.c.getenv("ZINC_TRUNK_Q6") != null) return error.SkipZigTest;
    const saved = hal.api;
    defer hal.api = saved;
    hal.api = .cuda; // where it was once the default
    try testing.expect(!Gpu.trunkQ6Usable());
}

test "q6q: the presets are mixes: ZINC_TRUNK_Q6 = all 6, ZINC_TRUNK_Q4 = all 4 but the sensitive ones" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    var list: std.ArrayList(Mat) = .empty;
    defer list.deinit(testing.allocator);
    try offload.collect(testing.allocator, &list, &f.model, false);
    const saved = .{ prec.mix, prec.trunk_q4, prec.trunk_q6 };
    defer {
        prec.mix, prec.trunk_q4, prec.trunk_q6 = saved;
    }
    prec.mix = null;
    prec.trunk_q6 = true;
    var seen6: usize = 0;
    for (list.items) |m| {
        const b = prec.packBits(&f.model, m);
        try testing.expectEqual(if (Gpu.q8Ok(m) and prec.classOf(&f.model, m) != null and prec.classOf(&f.model, m) != .router) @as(u8, 6) else 8, b);
        if (b == 6) seen6 += 1;
    }
    try testing.expect(seen6 > 0);
    prec.trunk_q6 = false;
    prec.trunk_q4 = true;
    for (list.items) |m| {
        const c = prec.classOf(&f.model, m) orelse continue;
        const sens = c == .hyper_down or c == .hyper_up or c == .hyper_inj or c == .gdn_ab or m.data.ptr == f.model.mixer.up.data.ptr;
        const want: u8 = if (!Gpu.q8Ok(m) or c == .router or sens) 8 else 4;
        try testing.expectEqual(want, prec.packBits(&f.model, m));
    }
    // the same as the explicit mixes
    prec.trunk_q4 = false;
    prec.mix = try prec.parseMix("lm_head=4,mixer=4,hyper=4,gdn=4,attn=4,shared=4,ple=4,router=4");
    for (list.items) |m| {
        const c = prec.classOf(&f.model, m) orelse continue;
        const sens = c == .hyper_down or c == .hyper_up or c == .hyper_inj or c == .gdn_ab or m.data.ptr == f.model.mixer.up.data.ptr;
        try testing.expectEqual(@as(u8, if (!Gpu.q8Ok(m) or c == .router or sens) 8 else 4), prec.packBits(&f.model, m));
    }
}

test "q6q: a mixed trunk gives each class its bits in the plan and the upload" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.metal or hal.hip) return @import("../testkit.zig").skip("CUDA and Vulkan only (q4/q6 kernels)", .{});
    gpu.act8 = true;
    var f: dt.Wide = undefined;
    try f.init();
    defer f.deinit();
    const saved = .{ prec.mix, prec.trunk_q4, prec.trunk_q6, prec.q6_test_any, prec.auto_exact };
    defer {
        prec.mix, prec.trunk_q4, prec.trunk_q6, prec.q6_test_any, prec.auto_exact = saved;
    }
    prec.q6_test_any = true; // (the model has no descriptor; hidden 128 has whole 64-groups)
    prec.auto_exact = "none"; // every class is packed here (the default keeps gdn_ab and the mixer bf16)
    prec.mix = try prec.parseMix("attn=8,shared=8,gdn=6,lm_head=6,ple=4,mixer=4");
    prec.trunk_q4 = true;
    prec.trunk_q6 = true;
    const model = &f.model;
    const l = &model.layers[0];
    try testing.expectEqual(if (Gpu.q8Ok(model.lm_head)) @as(u8, 6) else 8, prec.packBits(model, model.lm_head));
    try testing.expectEqual(@as(u8, 8), prec.packBits(model, l.moe.sh_gate));
    try testing.expectEqual(@as(u8, 8), prec.packBits(model, l.moe.router));
    try testing.expectEqual(@as(u8, 8), prec.packBits(model, model.mixer.up)); // sensitive: never 4-bit
    try testing.expectEqual(if (Gpu.q8Ok(model.mixer.down)) @as(u8, 4) else 8, prec.packBits(model, model.mixer.down));
    if (l.gdn) |g| try testing.expectEqual(if (Gpu.q8Ok(g.qkv)) @as(u8, 6) else 8, prec.packBits(model, g.qkv));
    if (l.attn) |at| try testing.expectEqual(@as(u8, 8), prec.packBits(model, at.q));

    var list: std.ArrayList(Mat) = .empty;
    defer list.deinit(testing.allocator);
    try offload.collect(testing.allocator, &list, model, false);
    // the plan: every class's int8 bytes are the sum of its matrices at their own bits
    var want: [prec.n_classes]u64 = @splat(0);
    var want4: u64 = 0;
    var want6: u64 = 0;
    for (list.items) |m| {
        const c = prec.classOf(model, m) orelse continue;
        const b: u8 = switch (prec.packFor(model, m)) {
            .q4 => 4,
            .q6 => 6,
            .q8 => 8,
        };
        want[@backingInt(c)] += if (Gpu.q8Ok(m)) rowBytes(m, b) else m.data.len;
        if (Gpu.q8Ok(m) and b == 4) want4 += rowBytes(m, 4);
        if (Gpu.q8Ok(m) and b == 6) want6 += rowBytes(m, 6);
    }
    try testing.expect(want4 > 0 and want6 > 0);
    for (offload.classSizes(model), want) |z, w| try testing.expectEqual(w, z.q8);
    // the upload: each matrix lands in the layout the plan counted, byte totals match
    const s = try offload.upload(gpu, model, .{ .q8 = true, .q6 = true, .q4 = true, .reserve = 0 });
    try testing.expectEqual(want4, s.q4_bytes);
    try testing.expectEqual(want6, s.q6_bytes);
    for (list.items) |m| {
        if (gpu.find(m) == null or prec.classOf(model, m) == null) continue;
        const pf = prec.packFor(model, m);
        try testing.expectEqual(pf == .q4, gpu.residentQ4(m));
        try testing.expectEqual(pf == .q6, gpu.residentQ6(m));
    }
}

test "q6q: a layer run over q4, q6 and int8 matrices of one width gives each one's own result" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.metal or hal.hip) return @import("../testkit.zig").skip("CUDA and Vulkan only (q4/q6 kernels)", .{});
    gpu.act8 = true;
    gpu.spec.model = &descr.qwen4_35b_a3b;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x6669);
    const rnd = prng.random();
    const bf = @import("../pack/safetensors.zig");
    const cols = 512;
    const rows = 64;
    var ms: [3]Mat = undefined;
    var wf: [3][]f32 = undefined;
    for (&ms, &wf, 0..) |*m, *w, k| { // codes c * 2^-3, so each format holds its weights exactly
        const raw = try a.alloc(u16, rows * cols);
        w.* = try a.alloc(f32, rows * cols);
        const span: u32 = if (k == 0) 16 else if (k == 1) 64 else 255;
        for (0..rows * cols / 64) |g| for (0..64) |i| {
            const c: i32 = if (i == 0) -@as(i32, @intCast(span / 2)) else @as(i32, @intCast(rnd.uintLessThan(u32, span))) - @as(i32, @intCast(span / 2));
            w.*[g * 64 + i] = @as(f32, @floatFromInt(c)) * 0.125;
            raw[g * 64 + i] = bf.f32ToBf16(w.*[g * 64 + i]);
        };
        m.* = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
    }
    try gpu.uploadQ4(ms[0]);
    try gpu.uploadQ6(ms[1]);
    try gpu.uploadQ8(ms[2]);
    try testing.expect(gpu.residentQ4(ms[0]) and gpu.residentQ6(ms[1]) and !gpu.residentQ4(ms[2]) and !gpu.residentQ6(ms[2]));
    for ([_]usize{ 1, 70 }) |n| {
        const xh = try a.alloc(f32, n * cols);
        for (0..n * cols / 64) |g| for (0..64) |i| {
            xh[g * 64 + i] = if (i == 3) 127 else @floatFromInt(@as(i32, @intCast(rnd.uintLessThan(u32, 255))) - 127);
        };
        const dx = try gpu.allocF32(n * cols);
        defer gpu.freeDev(dx);
        const dy = try gpu.allocF32(3 * n * rows);
        defer gpu.freeDev(dy);
        try gpu.put(dx, xh);
        if (n == 1) {
            try gpu.quantX(dx, cols);
            try gpu.mvDevMany(&ms, dx, dy);
        } else {
            var ys: [3]hal.DevPtr = undefined;
            for (&ys, 0..) |*y, k| y.* = dy + @as(hal.DevPtr, k * n * rows * 4);
            try gpu.mmDevEach(&ms, n, dx, &ys);
        }
        const got = try a.alloc(f32, 3 * n * rows);
        try gpu.get(got, dy);
        for (0..3) |k| for (0..n) |t| for (0..rows) |r| {
            var s: f64 = 0;
            for (0..cols) |c| s += @as(f64, wf[k][r * cols + c]) * xh[t * cols + c];
            try testing.expectEqual(@as(f32, @floatCast(s)), got[k * n * rows + t * rows + r]);
        };
    }
}

test "q6q: ZINC_TRUNK_Q4_KEEP does not apply under a mix" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    const setenv = @import("../sys/pc.zig").setenv;
    const unsetenv = struct {
        extern "c" fn unsetenv(n: [*:0]const u8) c_int;
    }.unsetenv;
    const saved = .{ prec.mix, prec.trunk_q4 };
    defer {
        prec.mix, prec.trunk_q4 = saved;
        _ = unsetenv("ZINC_TRUNK_Q4_KEEP");
    }
    _ = setenv("ZINC_TRUNK_Q4_KEEP", "lm_head", 1);
    const lm = f.model.lm_head;
    prec.mix = null;
    prec.trunk_q4 = true;
    try testing.expect(prec.q4Excluded(&f.model, lm));
    try testing.expectEqual(@as(u8, 8), prec.packBits(&f.model, lm));
    prec.mix = try prec.parseMix("lm_head=4");
    try testing.expect(!prec.q4Excluded(&f.model, lm));
    try testing.expectEqual(if (Gpu.q8Ok(lm)) @as(u8, 4) else 8, prec.packBits(&f.model, lm));
}
