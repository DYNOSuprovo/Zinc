//! Adaptive VRAM on the widened tiny model: grow and shrink mid-generation.
const std = @import("std");
const t = std.testing;
const hal = @import("../gpu/hal.zig");
const Gpu = @import("gpu.zig").Gpu;
const qwen4 = @import("model.zig");
const offload = @import("offload.zig");
const xcache = @import("xcache.zig");
const xadapt = @import("xadapt.zig");
const placement = @import("placement.zig");
const Wide = @import("determinism_test.zig").Wide;

/// Tests' policy: the budget is a code, layers << 16 | slots.
fn codes(_: placement.Sizes, b: u64, _: placement.Want) placement.Split {
    return .{ .layers = @intCast(b >> 16), .slots = @intCast(b & 0xffff) };
}

fn code(layers: u64, slots: u64) u64 {
    return layers << 16 | slots;
}

const n_tok = 96;
const Step = struct { at: usize, b: u64 };

const Run = struct {
    logits: []f32,
    toks: [n_tok]u32,
    held: [n_tok]u64,
    shrink_us: u64,

    fn deinit(r: Run) void {
        t.allocator.free(r.logits);
    }
};

/// Greedy decode from an 8-token prompt with a 2-slot cache; each step's budget code from
/// `sched` (taken after that step's fills, so it shows from the next step on).
fn gen(w: *Wide, gpu: *Gpu, sched: []const Step) !Run {
    const gpa = t.allocator;
    const m = &w.model;
    const c = &m.cfg;
    const V = c.vocab_size;
    var st = try qwen4.State.init(gpa, m);
    defer st.deinit();
    st.gpu = gpu;
    const d = try qwen4.devstep.Dev.init(gpa, gpu, m);
    defer d.deinit();
    if (d.xc) |x| x.deinit();
    const sb = xcache.XCache.slotBytes(c.hidden_size, c.moe_inter);
    d.xc = (try xcache.XCache.init(gpa, gpu, m.layers.len, c.num_experts, c.hidden_size, c.moe_inter, 2 * m.layers.len * sb, c.top_k, .{})).?;
    try t.expectEqual(@as(usize, 2), d.xc.?.quota);
    try d.push(&st);
    st.dev = d;
    const a = try xadapt.Adapt.create(gpa, d.xc.?, m, 0, .{});
    defer a.destroy();
    var r: Run = .{ .logits = try gpa.alloc(f32, n_tok * V), .toks = undefined, .held = undefined, .shrink_us = 0 };
    errdefer r.deinit();
    var prng = std.Random.DefaultPrng.init(0xada);
    var tok: u32 = 1;
    for (0..n_tok) |i| {
        for (sched) |s| if (s.at == i) a.setBudget(s.b);
        if (i < 8) tok = prng.random().uintLessThan(u32, 320);
        const l = (try m.step(&st, tok, true)).?;
        @memcpy(r.logits[i * V ..][0..V], l);
        tok = @intCast(std.mem.indexOfMax(f32, l));
        r.toks[i] = tok;
        r.held[i] = d.xc.?.heldBytes();
    }
    r.shrink_us = a.st.max_shrink_us;
    try t.expect(!gpu.failed);
    return r;
}

test "adaptive VRAM: grow and shrink mid-generation keep the tokens; same schedule, same logits" {
    const gpu = Gpu.init(t.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.Backend.vmmGranularity() == 0) return error.SkipZigTest;
    var w: Wide = undefined;
    try w.init();
    defer w.deinit();
    _ = try offload.upload(gpu, &w.model, .{ .reserve = 0 });
    xadapt.policy = codes;
    defer xadapt.policy = placement.split;
    // a 2 MB slab a rank of slots: every slot change maps or unmaps slabs
    xcache.slot_stride = 419328;
    xcache.slab_bytes = 2 << 20;
    defer xcache.slot_stride = null;
    defer xcache.slab_bytes = 64 << 20;
    xadapt.fill_step = 8; // a tiny layer is filled in one step
    defer xadapt.fill_step = 4;
    const base = try gen(&w, gpu, &.{});
    defer base.deinit();
    // grow the cache, make 2 layers resident, drop them and most slots, grow again
    const sched = [_]Step{ .{ .at = 20, .b = code(0, 8) }, .{ .at = 40, .b = code(2, 8) }, .{ .at = 60, .b = code(0, 1) }, .{ .at = 80, .b = code(1, 3) } };
    const a = try gen(&w, gpu, &sched);
    defer a.deinit();
    const b = try gen(&w, gpu, &sched);
    defer b.deinit();
    const V = w.model.cfg.vocab_size;
    // the same until the first resize lands (after step 20)
    try t.expectEqualSlices(f32, base.logits[0 .. 21 * V], a.logits[0 .. 21 * V]);
    // the same schedule twice: bit for bit
    try t.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(a.logits)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(b.logits)));
    // and with the CPU routing (the GPU's map follows every resize: xroute.zig)
    @import("xroute.zig").on = false;
    const cr = gen(&w, gpu, &sched);
    @import("xroute.zig").on = true;
    const cpu = try cr;
    defer cpu.deinit();
    try t.expectEqualSlices(u32, @ptrCast(a.logits), @ptrCast(cpu.logits));
    // what VRAM held followed the schedule (two resident layers take the padded slots'
    // room back: 221 KB a layer against 8 slots of 410 KB)
    try t.expect(a.held[30] > a.held[10] and a.held[50] < a.held[30] and a.held[70] < a.held[50] and a.held[90] > a.held[70]);
    var diff: usize = 0;
    for (base.toks, a.toks) |x, y| diff += @intFromBool(x != y);
    var worst: f32 = 0;
    for (base.logits, a.logits) |x, y| worst = @max(worst, @abs(x - y));
    std.debug.print("adaptive VRAM: {d} of {d} greedy tokens differ from the fixed cache; worst logit diff {e:.2}; held {d}..{d} KB; shrink {d} us\n", .{ diff, n_tok, worst, a.held[70] >> 10, a.held[50] >> 10, a.shrink_us });
    try t.expectEqual(@as(usize, 0), diff);
}

test "adaptive VRAM: a refused allocation shrinks on the step thread and retries" {
    const gpa = t.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.Backend.vmmGranularity() == 0) return error.SkipZigTest;
    var w: Wide = undefined;
    try w.init();
    defer w.deinit();
    const m = &w.model;
    const c = &m.cfg;
    xadapt.policy = codes;
    defer xadapt.policy = placement.split;
    xcache.slot_stride = 419328;
    xcache.slab_bytes = 2 << 20;
    defer xcache.slot_stride = null;
    defer xcache.slab_bytes = 64 << 20;
    const x = (try xcache.XCache.init(gpa, gpu, m.layers.len, c.num_experts, c.hidden_size, c.moe_inter, 0, c.top_k, .{})).?;
    defer x.deinit();
    const a = try xadapt.Adapt.create(gpa, x, m, 0, .{});
    defer a.destroy();
    a.setBudget(code(1, 8));
    while (a.work(true)) {}
    try t.expect(x.quota == 8 and a.nres == 1 and x.region.bytes() >= 4 * 8 * 419328);
    const held = x.heldBytes();
    // another thread's refusal is not ours to fix
    xadapt.active = a;
    defer xadapt.active = null;
    try t.expect(!xadapt.oomHook(1 << 20));
    // the step thread's: the budget drops by the size + 64 MB, all of it here
    a.step_tid.store(std.Thread.getCurrentId(), .monotonic);
    try t.expect(xadapt.oomHook(1 << 20));
    try t.expect(x.heldBytes() < held and x.quota == 0 and a.nres == 0 and x.region.mapped == 0);
    try t.expectEqual(@as(u64, 1), a.st.oom);
    try t.expect(a.refused.load(.monotonic)); // the governor restarts its calm
    // hal.Backend.alloc asks the hook once, then gives up if the retry fails too
    const H = struct {
        var calls: u32 = 0;
        fn f(_: usize) bool {
            calls += 1;
            return true;
        }
    };
    hal.oom_hook = H.f;
    defer hal.oom_hook = null;
    try t.expectError(error.GpuOom, hal.Backend.alloc(1 << 50));
    try t.expectEqual(@as(u32, 1), H.calls);
    // growth leaves the attention mirror's planned room
    const old = placement.current;
    defer placement.current = old;
    placement.current = .{ .attn_bytes = 100 << 20 };
    try t.expectEqual(@as(u64, (100 << 20) + placement.mtp_pending), a.reserve());
}

/// Every slot the cache holds, and every expert of a resident layer, as uploaded bytes
/// against the host's conversion of that expert.
fn expectIntact(x: *xcache.XCache, m: *const qwen4.Model) !void {
    const gpa = t.allocator;
    const want = try gpa.alloc(u8, x.slot_bytes);
    defer gpa.free(want);
    const got = try gpa.alloc(u8, x.slot_bytes);
    defer gpa.free(got);
    var n: usize = 0;
    for (0..x.layers) |li| {
        const bp = m.layers[li].moe.bp.?;
        for (0..x.experts) |e| {
            const at: u64 = if (x.resident(li)) x.res[li] + e * x.slot_bytes else blk: {
                const sl = x.s.slot_of[li * x.experts + e];
                if (sl < 0) continue;
                break :blk x.pool + x.phys[@intCast(sl)] * x.stride;
            };
            x.stage(&bp.gu[e], &bp.dn[e], want);
            try hal.Backend.download(got, at, x.gpu.stream);
            try hal.Backend.syncStream(x.gpu.stream);
            try t.expectEqualSlices(u8, want, got);
            n += 1;
        }
    }
    try t.expect(n > 0);
}

test "adaptive VRAM: entries moved out of a dropped slab and filled layers hold the exact bytes" {
    const gpa = t.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.Backend.vmmGranularity() == 0) return error.SkipZigTest;
    var w: Wide = undefined;
    try w.init();
    defer w.deinit();
    const m = &w.model;
    const c = &m.cfg;
    xadapt.policy = codes;
    defer xadapt.policy = placement.split;
    xcache.slot_stride = 419328;
    xcache.slab_bytes = 2 << 20;
    defer xcache.slot_stride = null;
    defer xcache.slab_bytes = 64 << 20;
    const x = (try xcache.XCache.init(gpa, gpu, m.layers.len, c.num_experts, c.hidden_size, c.moe_inter, 0, c.top_k, .{})).?;
    defer x.deinit();
    try x.setQuota(0, 8); // every expert fits
    // fill every slot through the policy: misses, then the fills after each token
    var prng = std.Random.DefaultPrng.init(3);
    for (0..200) |_| {
        x.beginToken();
        for (0..m.layers.len) |li| for (0..3) |_| {
            const e = prng.random().uintLessThan(usize, c.num_experts);
            if (x.lookup(li, e) == null) try x.missed(li, e, m.layers[li].moe.bp.?);
        };
        try x.flushFills();
    }
    try expectIntact(x, m);
    // down to 3 a layer: kept entries in the dropped slabs move down before the unmap
    const mapped = x.region.mapped;
    try x.setQuota(0, 3);
    try t.expect(x.region.mapped < mapped);
    try expectIntact(x, m);
    // a layer made resident through the adapter, a few experts a step
    const a = try xadapt.Adapt.create(gpa, x, m, 0, .{});
    defer a.destroy();
    a.setBudget(code(2, 3));
    while (a.work(false)) {}
    try t.expect(x.resident(0) and x.resident(1));
    try expectIntact(x, m);
}

test "adaptive VRAM: a failed copy in setQuotas leaves slots and phys agreeing" {
    const gpa = t.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.Backend.vmmGranularity() == 0) return error.SkipZigTest;
    var w: Wide = undefined;
    try w.init();
    defer w.deinit();
    const m = &w.model;
    const c = &m.cfg;
    xcache.slot_stride = 419328;
    xcache.slab_bytes = 2 << 20;
    defer xcache.slot_stride = null;
    defer xcache.slab_bytes = 64 << 20;
    const x = (try xcache.XCache.init(gpa, gpu, m.layers.len, c.num_experts, c.hidden_size, c.moe_inter, 0, c.top_k, .{})).?;
    defer x.deinit();
    try x.setQuota(0, 8);
    var prng = std.Random.DefaultPrng.init(3);
    for (0..200) |_| {
        x.beginToken();
        for (0..m.layers.len) |li| for (0..3) |_| {
            const e = prng.random().uintLessThan(usize, c.num_experts);
            if (x.lookup(li, e) == null) try x.missed(li, e, m.layers[li].moe.bp.?);
        };
        try x.flushFills();
    }
    try expectIntact(x, m);
    const mapped = x.region.mapped;
    xcache.fail_copy = 0;
    defer xcache.fail_copy = null;
    try t.expectError(error.GpuTransferFailed, x.setQuota(0, 3));
    try t.expectEqual(x.s.total(), x.phys.len);
    try expectIntact(x, m);
    xcache.fail_copy = null;
    try x.setQuota(0, 3);
    try t.expect(x.region.mapped < mapped);
    try expectIntact(x, m);
}
