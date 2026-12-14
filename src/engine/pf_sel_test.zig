//! pf_sel.zig: the GPU's prefill groups are indexer.selectChunk's, bit for bit.
const std = @import("std");
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const Config = @import("config.zig").Config;
const indexer = @import("indexer.zig");
const Rows = @import("../kv/pages.zig").Rows;
const pf_sel = @import("pf_sel.zig");
const PfSel = pf_sel.PfSel;

/// A config with one attention layer of the given indexer shape.
fn cfg(ih: usize, D: usize, kb: usize) Config {
    var c: Config = undefined;
    c.layer_kinds = &.{.indexed_attention};
    c.idx_heads = ih;
    c.idx_head_dim = D;
    c.idx_group = 4;
    c.idx_budget = 4 * kb;
    return c;
}

test "GPU prefill selection is selectChunk's: real and tiny shapes, ties, sub-batches, two calls" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var prng = std.Random.DefaultPrng.init(0x5e1);
    const r = prng.random();
    const Case = struct { ih: usize, D: usize, kb: usize, p0: usize, n: usize };
    for ([_]Case{
        .{ .ih = 4, .D = 128, .kb = 512, .p0 = 1900, .n = 300 }, // crosses the budget
        .{ .ih = 4, .D = 128, .kb = 512, .p0 = 70001, .n = 200 }, // past one top-k block
        .{ .ih = 3, .D = 16, .kb = 2, .p0 = 5, .n = 133 }, // the tiny model's shape
    }) |cs| {
        const c = cfg(cs.ih, cs.D, cs.kb);
        const total = cs.p0 + cs.n;
        const ng = total / 4;
        const stride = (cs.ih + 1) * cs.D;
        var keys: Rows = .init(cs.D * 4);
        defer keys.deinit(gpa);
        const k = try gpa.alloc(f32, ng * cs.D);
        defer gpa.free(k);
        for (k) |*v| v.* = r.floatNorm(f32);
        for (1..ng) |g| if (r.uintLessThan(u8, 4) == 0) { // ties
            @memcpy(k[g * cs.D ..][0..cs.D], k[r.uintLessThan(usize, g) * cs.D ..][0..cs.D]);
        };
        const iq = try gpa.alloc(f32, cs.n * stride);
        defer gpa.free(iq);
        for (iq) |*v| v.* = r.floatNorm(f32);
        const want = try gpa.alloc(u32, cs.n * cs.kb);
        defer gpa.free(want);
        try indexer.selectChunk(null, gpa, iq, stride, indexer.Keys.flat(&k.ptr, cs.D, ng), cs.ih, cs.D, cs.p0, cs.n, 4, cs.kb, want);
        const got = try gpa.alloc(u32, cs.n * cs.kb);
        defer gpa.free(got);
        const sb = pf_sel.s_bytes;
        defer pf_sel.s_bytes = sb;
        pf_sel.s_bytes = 64 * 4 * (total / 4 + 64); // sub-batches of 64 tokens
        var slot: ?*PfSel = null;
        defer if (slot) |x| x.deinit();
        const x = (try PfSel.take(&slot, gpa, gpu, &c, &keys, total, cs.n)) orelse return error.SkipZigTest;
        // the first half's keys go up with the first call, the rest with the second
        const h = cs.n / 2;
        const g0 = (cs.p0 + h) / 4;
        for (0..g0) |g| @memcpy(try keys.put(gpa, g), std.mem.sliceAsBytes(k[g * cs.D ..][0..cs.D]));
        try x.select(0, &keys, cs.p0, cs.n, iq, 0, h);
        for (g0..ng) |g| @memcpy(try keys.put(gpa, g), std.mem.sliceAsBytes(k[g * cs.D ..][0..cs.D]));
        try x.select(0, &keys, cs.p0, cs.n, iq, h, cs.n - h);
        @memset(got, 0);
        try x.get(got, 0, cs.n);
        for (0..cs.n) |t| {
            const m = @min((cs.p0 + t + 1) / 4, cs.kb);
            try testing.expectEqualSlices(u32, want[t * cs.kb ..][0..m], got[t * cs.kb ..][0..m]);
        }
    }
    try testing.expect(!gpu.failed);
}
