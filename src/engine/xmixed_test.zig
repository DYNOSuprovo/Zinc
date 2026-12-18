//! Per-layer expert formats end to end on the tiny model widened to whole 128-weight groups.
const std = @import("std");
const testing = std.testing;
const qwen4 = @import("model.zig");
const bpx = @import("bpx.zig");
const tiny = @import("testdata.zig");
const widen = @import("determinism_test.zig").widen;
const kl = @import("kld.zig").kl;
const xerr = @import("xerr.zig");
const gl = @import("gptq_layer.zig");

const T = 24;

const Fix = struct {
    arena: std.heap.ArenaAllocator,
    ckpt: qwen4.Checkpoint,
    model: qwen4.Model,

    fn init(f: *Fix) !void {
        const gpa = testing.allocator;
        f.arena = .init(gpa);
        const a = f.arena.allocator();
        var cfg = try std.mem.replaceOwned(u8, a, tiny.config, "\"hidden_size\": 48", "\"hidden_size\": 128");
        cfg = try std.mem.replaceOwned(u8, a, cfg, "\"moe_intermediate_size\": 20", "\"moe_intermediate_size\": 128");
        f.ckpt = qwen4.Checkpoint.init(gpa);
        try f.ckpt.addSafetensors(try widen(a));
        f.model = try qwen4.Model.init(gpa, &f.ckpt, cfg);
    }
    fn deinit(f: *Fix) void {
        f.model.deinit();
        f.ckpt.deinit();
        f.arena.deinit();
    }
    /// A file of `plan` (rotated with `seed`), attached.
    fn file(f: *Fix, plan: *const bpx.Plan, seed: ?u64) ![]u8 {
        var l = bpx.Layout.forModel(&f.model);
        l.plan = plan.*;
        const bytes = try f.arena.allocator().alignedAlloc(u8, .@"64", l.fileBytes());
        @memset(bytes, 0);
        var sink: bpx.MemSink = .{ .bytes = bytes };
        _ = try bpx.fillPlan(testing.allocator, null, &f.model, null, seed, plan, false, &sink, null);
        try bpx.attach(&f.model, bytes);
        return bytes;
    }
    /// Logits of T tokens, one at a time or as one batch.
    fn logits(f: *Fix, batched: bool, bf16: bool) ![]f32 {
        const V = f.model.cfg.vocab_size;
        var st = try qwen4.State.init(testing.allocator, &f.model);
        defer st.deinit();
        st.bf16_experts = bf16;
        var ids: [T]u32 = undefined;
        var prng = std.Random.DefaultPrng.init(0x31d);
        for (&ids) |*t| t.* = prng.random().uintLessThan(u32, @intCast(V));
        const out = try f.arena.allocator().alloc(f32, T * V);
        if (batched) {
            try f.model.decodeBatch(&st, &ids, out);
        } else for (ids, 0..) |t, i| try f.model.decodeBatch(&st, &.{t}, out[i * V ..][0..V]);
        for (out) |v| try testing.expect(std.math.isFinite(v));
        return out;
    }
    fn meanKl(f: *Fix, p: []const f32, q: []const f32) f64 {
        const V = f.model.cfg.vocab_size;
        var s: f64 = 0;
        for (0..T) |i| s += kl(p[i * V ..][0..V], q[i * V ..][0..V]);
        return s / T;
    }
};

test "the GPTQ walk measures every format's held-out error and writes a mixed plan" {
    const gpa = testing.allocator;
    var f: Fix = undefined;
    try f.init();
    defer f.deinit();
    const a = f.arena.allocator();
    const L = f.model.layers.len;
    const truth = try f.logits(false, true);
    var prng = std.Random.DefaultPrng.init(77);
    const ids = try a.alloc(u32, 512);
    for (ids) |*t| t.* = prng.random().uintLessThan(u32, @intCast(f.model.cfg.vocab_size));
    var st = try qwen4.State.init(gpa, &f.model);
    defer st.deinit();
    st.bf16_experts = true;
    var l = bpx.Layout.forModel(&f.model);
    for (0..L) |li| {
        l.plan.gu[li] = if (li % 2 == 0) .bp2 else .q4;
        l.plan.dn[li] = if (li % 2 == 0) .q8 else .bp3;
    }
    for ([_]?u64{ null, @import("rot.zig").default_seed }) |seed| {
        var t: xerr.Table = .{ .layers = L, .experts = 8, .hidden = 128, .inter = 128, .rotated = seed != null, .samples = 8, .rows = try a.alloc(xerr.Row, L) };
        const bytes = try a.alignedAlloc(u8, .@"64", l.fileBytes());
        @memset(bytes, 0);
        var sink: bpx.MemSink = .{ .bytes = bytes };
        _ = try gl.fill(gpa, null, &f.model, &st, ids, .{ .window = 256, .chunk = 100, .min_tokens = 4, .rot_seed = seed, .errors = &t, .err_samples = 8 }, .{ .bpx = l }, &sink, null);
        for (t.rows) |r| {
            try testing.expect(r.held_tokens > 0);
            for (0..bpx.Kind.all.len - 1) |k| {
                try testing.expect(r.gate_up[k] > r.gate_up[k + 1] and r.down[k] > r.down[k + 1]);
                try testing.expect(r.gate_up_rtn[k] > r.gate_up_rtn[k + 1]);
            }
            // the split formats: q4 > q6 > q8s (more levels, less error), for GPTQ and plain rounding
            for ([_][]const f64{ &r.gate_up, &r.down, &r.gate_up_rtn, &r.down_rtn }) |col| {
                try testing.expect(col[xerr.index(.q4)] > col[xerr.index(.q6)] and col[xerr.index(.q6)] > col[xerr.index(.q8s)]);
            }
            // tcq3 (last column) prices below bp3 at the same bytes, the trellis edge
            try testing.expect(r.gate_up[xerr.index(.tcq3)] < r.gate_up[xerr.index(.bp3)]);
        }
        try bpx.attach(&f.model, bytes);
        try testing.expectEqual(bpx.Kind.bp2, f.model.layers[0].moe.bp.?.gu[0].kind);
        try testing.expect(f.meanKl(truth, try f.logits(true, false)) < 0.2);
        // the table survives JSON
        var w: std.Io.Writer.Allocating = .init(a);
        try std.json.Stringify.value(t, .{}, &w.writer);
        const back = try xerr.parse(a, w.written());
        try testing.expectEqual(t.rows[1].down[2], back.rows[1].down[2]);
    }
}

test "a mixed-format experts file loads, decodes and prefills; legacy plans keep the old bytes" {
    var f: Fix = undefined;
    try f.init();
    defer f.deinit();
    const L = f.model.layers.len;
    var plan: bpx.Plan = .{};
    const gk = [_]bpx.Kind{ .bp2, .bp3, .q4, .q8, .bp2 };
    const dk = [_]bpx.Kind{ .q8, .q4, .bp3, .bp2, .q4 };
    for (0..L) |li| {
        plan.gu[li] = gk[li % 5];
        plan.dn[li] = dk[li % 5];
    }
    const truth = try f.logits(false, true);
    for ([_]?u64{ null, @import("rot.zig").default_seed }) |seed| {
        const bytes = try f.file(&plan, seed);
        const h = std.mem.bytesToValue(bpx.Header, bytes[0..@sizeOf(bpx.Header)]);
        try testing.expectEqual(@as(u32, 2), h.version);
        for (f.model.layers, 0..) |layer, li| {
            try testing.expectEqual(plan.gu[li], layer.moe.bp.?.gu[3].kind);
            try testing.expectEqual(plan.dn[li], layer.moe.bp.?.dn[3].kind);
        }
        const one = try f.logits(false, false);
        const all = try f.logits(true, false);
        // decode (gemv, split rows) and prefill (batched kernels; bit-exact, xmat_test) agree
        // up to the trunk's rounding, which can flip a near-tied discrete choice (~1e-4)
        try testing.expect(f.meanKl(one, all) < 1e-3);
        try testing.expect(f.meanKl(truth, one) < 0.2);
    }
    // more bits everywhere: closer to the original experts
    _ = try f.file(&.uniform(.bp2, .bp3), null);
    const kl_lo = f.meanKl(truth, try f.logits(false, false));
    _ = try f.file(&.uniform(.q8, .q8), null);
    const kl_hi = f.meanKl(truth, try f.logits(false, false));
    std.debug.print("wide tiny KL vs BF16 experts: bp2/bp3 {e:.3}, q8/q8 {e:.3}\n", .{ kl_lo, kl_hi });
    try testing.expect(kl_hi < kl_lo / 4);
    // a legacy plan through fillPlan is the old file, version 1
    const new = try f.file(&.{}, null);
    const old = try f.arena.allocator().alignedAlloc(u8, .@"64", new.len);
    @memset(old, 0);
    var sink: bpx.MemSink = .{ .bytes = old };
    _ = try bpx.fill(testing.allocator, null, &f.model, null, false, &sink, null);
    try testing.expectEqualSlices(u8, old, new);
    try testing.expectEqual(@as(u32, 1), std.mem.bytesToValue(bpx.Header, new[0..@sizeOf(bpx.Header)]).version);
}

test "bitplane chunks: the loader refuses the file until the header, then it is one run's bytes" {
    const gpa = testing.allocator;
    var f: Fix = undefined;
    try f.init();
    defer f.deinit();
    const a = f.arena.allocator();
    const L = f.model.layers.len;
    const seed: u64 = @import("rot.zig").default_seed;
    var prng = std.Random.DefaultPrng.init(78);
    const ids = try a.alloc(u32, 512);
    for (ids) |*t| t.* = prng.random().uintLessThan(u32, @intCast(f.model.cfg.vocab_size));
    var st = try qwen4.State.init(gpa, &f.model);
    defer st.deinit();
    st.bf16_experts = true;
    const l = bpx.Layout.forModel(&f.model);
    const one = try a.alignedAlloc(u8, .@"64", l.fileBytes());
    @memset(one, 0);
    var s1: bpx.MemSink = .{ .bytes = one };
    _ = try gl.fill(gpa, null, &f.model, &st, ids, .{ .window = 256, .chunk = 100, .rot_seed = seed }, .{ .bpx = l }, &s1, null);
    const two = try a.alignedAlloc(u8, .@"64", l.fileBytes());
    @memset(two, 0);
    var s2: bpx.MemSink = .{ .bytes = two };
    _ = try gl.fill(gpa, null, &f.model, &st, ids, .{ .window = 256, .chunk = 100, .rot_seed = seed, .layers = .{ 0, 2 } }, .{ .bpx = l }, &s2, null);
    try testing.expectError(error.BadExpertsFile, bpx.attach(&f.model, two)); // layers 2+ are still zero
    _ = try gl.fill(gpa, null, &f.model, &st, ids, .{ .window = 256, .chunk = 100, .rot_seed = seed, .layers = .{ 2, L } }, .{ .bpx = l }, &s2, null);
    // every layer is in: the header is still the caller's to write (its record lists every layer)
    const hs = @sizeOf(bpx.Header);
    try testing.expect(std.mem.allEqual(u8, two[0..hs], 0));
    try testing.expectError(error.BadExpertsFile, bpx.attach(&f.model, two));
    var hb: [gl.header_max]u8 = undefined;
    @memcpy(two[0..hs], gl.header(.{ .rot_seed = seed }, .{ .bpx = l }, @import("xfile.zig").fingerprint(&f.model), &hb));
    try testing.expectEqualSlices(u8, one, two);
    try bpx.attach(&f.model, two);
}

test "per-expert plan: v4 round-trip, mixed GPTQ file with tcq3 experts, hot experts priced by traffic" {
    const gpa = testing.allocator;
    var f: Fix = undefined;
    try f.init();
    defer f.deinit();
    const a = f.arena.allocator();
    const L = f.model.layers.len;
    const E = f.model.cfg.num_experts;
    const truth = try f.logits(false, true);
    var plan: bpx.Plan = .{};
    const gu_e = try a.alloc(bpx.Kind, L * E);
    const dn_e = try a.alloc(bpx.Kind, L * E);
    const gu_cycle = [_]bpx.Kind{ .bp3, .bp2, .tcq3, .q4 };
    const dn_cycle = [_]bpx.Kind{ .q4, .bp3, .q8, .bp2 };
    for (0..L) |li| {
        for (0..E) |e| {
            gu_e[li * E + e] = gu_cycle[e % 4];
            dn_e[li * E + e] = dn_cycle[e % 4];
        }
    }
    plan.gu_e = gu_e;
    plan.dn_e = dn_e;
    for (0..L) |li| {
        plan.gu[li] = gu_cycle[0];
        plan.dn[li] = dn_cycle[0];
    }
    var prng = std.Random.DefaultPrng.init(0x51);
    const ids = try a.alloc(u32, 512);
    for (ids) |*t| t.* = prng.random().uintLessThan(u32, @intCast(f.model.cfg.vocab_size));
    var st = try qwen4.State.init(gpa, &f.model);
    defer st.deinit();
    st.bf16_experts = true;
    var lay = bpx.Layout.forModel(&f.model);
    lay.plan = plan;
    const bytes = try a.alignedAlloc(u8, .@"64", lay.fileBytes());
    @memset(bytes, 0);
    var sink: bpx.MemSink = .{ .bytes = bytes };
    _ = try gl.fill(gpa, null, &f.model, &st, ids, .{ .window = 256, .chunk = 100, .min_tokens = 4, .rot_seed = @import("rot.zig").default_seed }, .{ .bpx = lay }, &sink, null);
    // fill writes header + kind table itself (item 3)
    const h = std.mem.bytesToValue(bpx.Header, bytes[0..@sizeOf(bpx.Header)]);
    try testing.expectEqual(@as(u32, 4), h.version);
    try bpx.attach(&f.model, bytes);
    for (f.model.layers, 0..) |layer, li| {
        for (0..E) |e| {
            try testing.expectEqual(gu_e[li * E + e], layer.moe.bp.?.gu[e].kind);
            try testing.expectEqual(dn_e[li * E + e], layer.moe.bp.?.dn[e].kind);
        }
        try testing.expect(!bpx.cacheable(layer.moe.bp.?));
        try testing.expect(layer.moe.bp.?.cacheable_ != null and layer.moe.bp.?.cacheable_.? == false);
    }
    const one = try f.logits(false, false);
    const all = try f.logits(true, false);
    try testing.expect(f.meanKl(one, all) < 1e-3);
    try testing.expect(f.meanKl(truth, one) < 0.35);
    var t: xerr.Table = .{ .layers = L, .experts = E, .hidden = 128, .inter = 128, .rotated = true, .samples = 2, .per_expert = try a.alloc(xerr.PerExpert, L * E), .rows = try a.alloc(xerr.Row, L) };
    var dead_sink: bpx.MemSink = .{ .bytes = &.{} };
    _ = try gl.fill(gpa, null, &f.model, &st, ids, .{ .window = 256, .chunk = 100, .min_tokens = 4, .rot_seed = @import("rot.zig").default_seed, .errors = &t, .err_samples = 2, .write = false }, .{ .bpx = lay }, &dead_sink, null);
    var n_measured: usize = 0;
    var total_count: usize = 0;
    for (t.per_expert.?) |pe| {
        total_count += pe.count;
        if (pe.measured) n_measured += 1;
    }
    try testing.expect(total_count > 0 and n_measured > 0);
    const pred = try @import("xalloc.zig").predictor(a, &t, null, null);
    const uni: bpx.Plan = .uniform(.tcq3, .q4);
    const mixed_kl = pred.totalE(&plan, L, E);
    const uni_kl = pred.totalE(&uni, L, E);
    try testing.expect(mixed_kl != uni_kl);
    const base: bpx.Plan = .uniform(.bp3, .q4);
    const e_total = pred.totalE(&base, L, E);
    const e_layer = pred.total(&base);
    try testing.expect(@abs(e_total - e_layer) < 0.05 * @abs(e_layer));
}

test "q6 and q8s experts: GPTQ writes v2 and v4 files that attach, decode and are close to the BF16 experts" {
    const gpa = testing.allocator;
    var f: Fix = undefined;
    try f.init();
    defer f.deinit();
    const a = f.arena.allocator();
    const L = f.model.layers.len;
    const E = f.model.cfg.num_experts;
    const truth = try f.logits(false, true);
    var prng = std.Random.DefaultPrng.init(0x468);
    const ids = try a.alloc(u32, 512);
    for (ids) |*t| t.* = prng.random().uintLessThan(u32, @intCast(f.model.cfg.vocab_size));
    var st = try qwen4.State.init(gpa, &f.model);
    defer st.deinit();
    st.bf16_experts = true;
    const seed = @import("rot.zig").default_seed;
    // per layer (version 2): q6 and q8s alternate, gate_up and down swapped
    var lay = bpx.Layout.forModel(&f.model);
    for (0..L) |li| {
        lay.plan.gu[li] = if (li % 2 == 0) .q6 else .q8s;
        lay.plan.dn[li] = if (li % 2 == 0) .q8s else .q6;
    }
    var kls: [2]f64 = undefined;
    for ([_]bool{ false, true }) |per_expert| {
        if (per_expert) {
            const gu_e = try a.alloc(bpx.Kind, L * E);
            const dn_e = try a.alloc(bpx.Kind, L * E);
            for (0..L) |li| for (0..E) |e| {
                gu_e[li * E + e] = if (e % 2 == 0) lay.plan.gu[li] else .q4;
                dn_e[li * E + e] = if (e % 2 == 0) lay.plan.dn[li] else .q6;
            };
            lay.plan.gu_e = gu_e;
            lay.plan.dn_e = dn_e;
        }
        const bytes = try a.alignedAlloc(u8, .@"64", lay.fileBytes());
        @memset(bytes, 0);
        var sink: bpx.MemSink = .{ .bytes = bytes };
        _ = try gl.fill(gpa, null, &f.model, &st, ids, .{ .window = 256, .chunk = 100, .min_tokens = 4, .rot_seed = seed }, .{ .bpx = lay }, &sink, null);
        const h = std.mem.bytesToValue(bpx.Header, bytes[0..@sizeOf(bpx.Header)]);
        try testing.expectEqual(@as(u32, if (per_expert) 4 else 2), h.version);
        if (!per_expert) for (0..L) |li| {
            try testing.expectEqual(lay.plan.gu[li].code(), h.kinds[li][0]);
            try testing.expectEqual(lay.plan.dn[li].code(), h.kinds[li][1]);
            try testing.expect(h.kinds[li][0] == 6 or h.kinds[li][0] == 0x88);
        };
        try bpx.attach(&f.model, bytes);
        for (f.model.layers, 0..) |layer, li| for (0..E) |e| {
            try testing.expectEqual(lay.guKind(li, e), layer.moe.bp.?.gu[e].kind);
            try testing.expectEqual(lay.dnKind(li, e), layer.moe.bp.?.dn[e].kind);
        };
        const one = try f.logits(false, false);
        const all = try f.logits(true, false);
        try testing.expect(f.meanKl(one, all) < 1e-3);
        kls[@intFromBool(per_expert)] = f.meanKl(truth, one);
        try testing.expect(kls[@intFromBool(per_expert)] < 0.2);
    }
    // 6 and 8 bits everywhere beat 3 and 4 bits by a margin
    _ = try f.file(&.uniform(.bp3, .q4), seed);
    const kl_lo = f.meanKl(truth, try f.logits(false, false));
    try testing.expect(kls[0] < kl_lo / 2);
}
