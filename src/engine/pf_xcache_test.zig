//! A short chunk's prefill through the VRAM expert cache (B4): with every expert
//! resident (and then two slots a layer), the logits are the device prefill's with the
//! cache off, bit for bit, and hits > 0 proves the path ran. (The GPU trunk's own
//! rounding vs the CPU prefill is ~7e-3 here, so pass 0's oracle is the trunk itself.)
const std = @import("std");
const testing = std.testing;
const mz = @import("model.zig");
const Gpu = @import("gpu.zig").Gpu;
const offload = @import("offload.zig");
const xcache = @import("xcache.zig");
const bpx = @import("bpx.zig");
const Wide = @import("determinism_test.zig").Wide;
const pfx = @import("pf_xcache.zig");

const toks = [_]u32{ 3, 141, 59, 26, 5, 35, 89, 79, 17, 250, 99, 4, 61, 7 };

test "short prefill on the VRAM expert cache: same logits bit for bit, hits counted" {
    var w: Wide = undefined;
    try w.init();
    defer w.deinit();
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    const m = &w.model;
    const c = &m.cfg;
    const V = c.vocab_size;
    const L = m.layers.len;
    _ = try offload.upload(gpu, m, .{ .reserve = 0 });
    const dev = try mz.devstep.Dev.init(gpa, gpu, m);
    defer dev.deinit();
    const sb = xcache.XCache.slotBytes(c.hidden_size, c.moe_inter);
    const want = try gpa.alloc(f32, 2 * toks.len * V);
    defer gpa.free(want);
    const got = want[toks.len * V ..];
    const hits0 = pfx.hits;
    for (0..4) |pass| {
        if (dev.xc) |x| x.deinit();
        dev.xc = null;
        pfx.override = pass != 3;
        if (pass > 0) dev.xc = (try xcache.XCache.init(gpa, gpu, L, c.num_experts, c.hidden_size, c.moe_inter, if (pass == 2) 2 * L * sb else 0, c.top_k, .{})).?;
        if (pass == 1) for (m.layers, 0..) |*l, li| if (bpx.cacheable(l.moe.bp.?)) try dev.xc.?.makeResident(li, l.moe.bp.?, .experts);
        if (pass == 2) { // fill two slots a layer through the decode path
            var st = try mz.State.init(gpa, m);
            defer st.deinit();
            st.gpu = gpu;
            st.trunk = dev;
            _ = try m.prefill(&st, &toks, false, null);
            try dev.push(&st);
            st.dev = dev;
            _ = try dev.step(m, &st, 42, true, null);
            try dev.pull(&st);
        }
        for (0..2) |k| {
            var st = try mz.State.init(gpa, m);
            defer st.deinit();
            st.gpu = gpu;
            st.trunk = dev;
            st.prefill_chunk = 4096;
            if (k == 0) {
                if (pass == 0) st.trunk = null;
                pfx.override = false;
                const r = (try m.prefill(&st, &toks, true, null)).?;
                @memcpy(want[toks.len * V - V ..][0..V], r[0..V]);
                pfx.override = pass != 3;
            } else {
                const h0 = pfx.hits;
                const r = (try m.prefill(&st, &toks, true, null)).?;
                @memcpy(got[toks.len * V - V ..][0..V], r[0..V]);
                const served = pfx.hits - h0;
                if (pass == 1 or pass == 2) try testing.expect(served > 0) else try testing.expectEqual(@as(u64, 0), served);
            }
        }
        const wa: []const u32 = @ptrCast(want[toks.len * V - V ..][0..V]);
        const ga: []const u32 = @ptrCast(got[toks.len * V - V ..][0..V]);
        if (pass > 0) try testing.expectEqualSlices(u32, wa, ga);
    }
    try testing.expect(pfx.hits > hits0);
    try testing.expect(!gpu.failed);
}
