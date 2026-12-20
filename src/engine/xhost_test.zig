//! The experts' page-lock (xhost.zig) under the VRAM expert cache: fills that copy straight
//! from the locked RAM give the staged fills' logits bit for bit, and the idle unpin
//! (Dev.dropXpf) leaves nothing locked, or the release would free no RAM. The next
//! streamed prefill takes the lock again, also one refused while the experts moved.
const std = @import("std");
const testing = std.testing;
const mz = @import("model.zig");
const Gpu = @import("gpu.zig").Gpu;
const hal = @import("../gpu/hal.zig");
const offload = @import("offload.zig");
const xcache = @import("xcache.zig");
const xhost = @import("xhost.zig");
const bpx = @import("bpx.zig");
const xpf = @import("xpf.zig");
const warm = @import("warm.zig");
const pfx = @import("pf_xcache.zig");
const Wide = @import("determinism_test.zig").Wide;

const toks = [_]u32{ 3, 141, 59, 26, 5, 35, 89, 79, 17, 250, 99, 4, 61, 7, 42, 8 };

test "page-locked experts: fills are the staged ones bit for bit, and the idle unpin frees the lock" {
    var w: Wide = undefined;
    try w.init();
    defer w.deinit();
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.vulkan() or hal.hip or hal.metal) return error.SkipZigTest; // (registerExperts: CUDA only)
    const m = &w.model;
    const c = &m.cfg;
    const V = c.vocab_size;
    const L = m.layers.len;
    _ = try offload.upload(gpu, m, .{ .reserve = 0 });
    const dev = try mz.devstep.Dev.init(gpa, gpu, m);
    defer dev.deinit();
    const bps = try gpa.alloc(?bpx.Layer, L);
    defer gpa.free(bps);
    for (bps, m.layers) |*b, *l| b.* = l.moe.bp;
    const sb = xcache.XCache.slotBytes(c.hidden_size, c.moe_inter);
    const want = try gpa.alloc(f32, 3 * toks.len * V);
    defer gpa.free(want);
    for (0..3) |pass| {
        if (dev.xc) |x| x.deinit();
        dev.xc = null;
        try testing.expectEqual(@as(usize, 0), xhost.count());
        const x = (try xcache.XCache.init(gpa, gpu, L, c.num_experts, c.hidden_size, c.moe_inter, 2 * L * sb, c.top_k, .{})).?;
        dev.xc = x;
        if (pass == 1) {
            x.registerExperts(bps);
            try testing.expect(x.hreg != null);
        }
        if (pass == 2) { // zn serve: the experts still go into RAM when the cache is made
            _ = warm.moving.fetchAdd(1, .acq_rel);
            defer _ = warm.moving.fetchSub(1, .acq_rel);
            x.registerExperts(bps);
            try testing.expect(x.hreg == null);
        }
        var st = try mz.State.init(gpa, m);
        defer st.deinit();
        st.gpu = gpu;
        st.trunk = dev;
        _ = try m.prefill(&st, &toks, false, null);
        try dev.push(&st);
        st.dev = dev;
        var at: u64 = 0; // fills before the unpin
        for (toks, 0..) |t, i| {
            if (i == toks.len / 2) {
                at = x.s.fills;
                try testing.expect(at > 0);
                dev.dropXpf(); // what the idle release calls first
                try testing.expectEqual(@as(usize, 0), xhost.count());
            }
            const r = (try dev.step(m, &st, t, true, null)).?;
            @memcpy(want[(pass * toks.len + i) * V ..][0..V], r[0..V]);
        }
        try testing.expect(x.s.fills > at); // and fills went on, staged again
        try dev.pull(&st);
        // a prefill that streams experts: the cache has its lock back, if it had one
        xpf.Opts.override = .{ .min_tokens = 4 };
        defer xpf.Opts.override = null;
        pfx.override = false;
        defer pfx.override = null;
        var s2 = try mz.State.init(gpa, m);
        defer s2.deinit();
        s2.gpu = gpu;
        s2.trunk = dev;
        s2.prefill_chunk = 4096;
        _ = try m.prefill(&s2, &toks, false, null);
        try testing.expectEqual(pass > 0, x.hreg != null);
        dev.dropXpf();
        try testing.expectEqual(@as(usize, 0), xhost.count());
    }
    const bits: []const u32 = @ptrCast(want);
    const n = toks.len * V;
    try testing.expectEqualSlices(u32, bits[0..n], bits[n..][0..n]);
    try testing.expectEqualSlices(u32, bits[0..n], bits[2 * n ..]);
    try testing.expect(!gpu.failed);
}
