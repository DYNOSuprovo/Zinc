//! Needles at length on the tiny model's attention: a context of n synthetic tokens (KV rows
//! and index keys written directly) with one group that must win the indexer and the
//! softmax; a token at position n must select it and read its value back. CPU core (BF16 at
//! 128K/512K, NVFP4 at 1.1M positions), the GPU's decode selection and prefill's.
const std = @import("std");
const testing = std.testing;
const mz = @import("model.zig");
const tiny = @import("testdata.zig");
const attn = @import("attn.zig");
const math = @import("math.zig");
const nvfp4 = @import("../kv/nvfp4.zig");
const f32ToBf16 = @import("../pack/safetensors.zig").f32ToBf16;

/// x such that rotate(rmsNorm(x, w), cos, sin) is a positive multiple of y (rot dims rotate).
fn invert(y: []const f32, w: []const f32, rot: usize, cos: []const f32, sin: []const f32, x: []f32) void {
    @memcpy(x, y);
    var ns: [64]f32 = undefined;
    for (ns[0 .. rot / 2], sin[0 .. rot / 2]) |*d, v| d.* = -v;
    math.rotate(x[0..rot], cos[0 .. rot / 2], ns[0 .. rot / 2]);
    for (x, w) |*v, ww| v.* /= ww;
}

const Needle = struct { n: usize, g: usize, nv4: bool };

fn run(gpa: std.mem.Allocator, model: *mz.Model, nd: Needle, r: std.Random) !void {
    const c = &model.cfg;
    var st = try mz.State.init(gpa, model);
    defer st.deinit();
    st.kv_codec = if (nd.nv4) .nvfp4 else .bf16;
    var li: usize = 0;
    while (c.layer_kinds[li] != .indexed_attention) li += 1;
    const a = &model.layers[li].attn.?;
    const as = &st.layers[li].attn.?;
    const hd = c.head_dim;
    const kvd = c.num_kv_heads * hd;
    const D = c.idx_head_dim;
    // directions: the index key's and the attention key's
    var u: [64]f32 = undefined;
    var v: [256]f32 = undefined;
    for (u[0..D]) |*x| x.* = r.floatNorm(f32);
    for (v[0..hd]) |*x| x.* = r.floatNorm(f32);
    normalize(u[0..D]);
    normalize(v[0..hd]);
    // the context: zero K/V but the needle's (K along v, V all ones), random index keys
    var kr: [512]f32 = undefined;
    var vr: [512]f32 = undefined;
    const rb = nvfp4.rowBytes(hd);
    var enc: [2][2][1024]u8 = undefined; // [needle?][K, V] rows in the state's codec
    const row_b = if (nd.nv4) c.num_kv_heads * rb else 2 * kvd;
    for (0..2) |in| {
        for (0..c.num_kv_heads) |h| for (0..hd) |i| {
            kr[h * hd + i] = if (in == 1) 30 * v[i] else 0;
            vr[h * hd + i] = if (in == 1) 1 else 0;
        };
        for ([_][]const f32{ kr[0..kvd], vr[0..kvd] }, 0..) |x, j| {
            const o = enc[in][j][0..row_b];
            if (nd.nv4) {
                for (0..c.num_kv_heads) |h| nvfp4.encodeRow(x[h * hd ..][0..hd], o[h * rb ..][0..rb]);
            } else for (std.mem.bytesAsSlice(u16, o), x) |*d, y| {
                d.* = f32ToBf16(y);
            }
        }
    }
    const kv = if (nd.nv4) [2]*@TypeOf(as.k){ &as.k4, &as.v4 } else [2]*@TypeOf(as.k){ &as.k, &as.v };
    for (0..nd.n) |t| {
        const in: usize = @intFromBool(t / c.idx_group == nd.g);
        for (kv, 0..) |rows, j| @memcpy(try rows.put(gpa, t), enc[in][j][0..row_b]);
    }
    var key: [64]f32 = undefined;
    for (0..nd.n / c.idx_group) |g| {
        for (key[0..D], 0..) |*x, i| x.* = if (g == nd.g) 20 * u[i] else r.floatNorm(f32);
        @memcpy(try as.groups.put(gpa, g), std.mem.sliceAsBytes(key[0..D]));
    }
    // the token at position n: queries along the needle's directions, gates open
    st.pos = nd.n;
    st.ropeAt(st.pos3(st.pos), st.cos, st.sin);
    const qd = c.num_heads * hd;
    const qg = try gpa.alloc(f32, 2 * qd);
    defer gpa.free(qg);
    for (0..c.num_heads) |h| {
        invert(v[0..hd], a.q_norm1p, c.rotary_dim, st.cos, st.sin, qg[h * 2 * hd ..][0..hd]);
        @memset(qg[h * 2 * hd + hd ..][0..hd], 10);
    }
    const iq = try gpa.alloc(f32, (c.idx_heads + 1) * D);
    defer gpa.free(iq);
    @memset(iq, 0);
    for (0..c.idx_heads) |h| invert(u[0..D], a.idx_q1p, c.rotary_dim, st.cos, st.sin, iq[h * D ..][0..D]);
    var kk: [512]f32 = @splat(0);
    const vv: [512]f32 = @splat(0);
    const out = try gpa.alloc(f32, qd);
    defer gpa.free(out);
    try attn.core(c, &st, a, as, li, qg, kk[0..kvd], vv[0..kvd], iq, out);
    const kb = c.idx_budget / c.idx_group;
    const sel = st.idx_sel[0..kb];
    try testing.expect(std.mem.indexOfScalar(u32, sel, @intCast(nd.g)) != null);
    const want = 1.0 / (1.0 + @exp(@as(f32, -10)));
    for (out) |x| try testing.expectApproxEqAbs(want, x, 1e-3);
    try gpuSelect(gpa, c, li, as, iq, nd, sel);
    std.debug.print("needle at {d} tokens ({s}): group {d} picked and read back\n", .{ nd.n, if (nd.nv4) "nvfp4" else "bf16", nd.g });
}

fn normalize(x: []f32) void {
    var s: f32 = 0;
    for (x) |y| s += y * y;
    for (x) |*y| y.* /= @sqrt(s);
}

/// The same groups from the GPU: decode's kernels (attn_dev.select) and prefill's (pf_sel).
fn gpuSelect(gpa: std.mem.Allocator, c: *const @import("config.zig").Config, li: usize, as: *const attn.AttnState, iq: []const f32, nd: Needle, want: []const u32) !void {
    const Gpu = @import("gpu.zig").Gpu;
    const gpu = Gpu.init(gpa, 0) catch return;
    defer gpu.deinit();
    const attn_dev = @import("attn_dev.zig");
    const ad = try attn_dev.AttnDev.init(gpa, gpu, attn_dev.Dims.of(c), 1);
    defer ad.deinit();
    try ad.reserve(nd.n + 64);
    const D = c.idx_head_dim;
    const ng = as.groups.len;
    const dk = try gpu.allocF32(ng * D);
    defer gpu.freeDev(dk);
    const flat = try gpa.alloc(f32, ng * D);
    defer gpa.free(flat);
    for (0..ng) |g| @memcpy(std.mem.sliceAsBytes(flat[g * D ..][0..D]), as.groups.row(g));
    try gpu.put(dk, flat);
    const dq = try gpu.allocF32(c.idx_heads * D);
    defer gpu.freeDev(dq);
    try gpu.put(dq, iq[0 .. c.idx_heads * D]);
    ad.setMeta(nd.n + 1);
    try gpu.put(ad.meta, ad.host_meta);
    try ad.select(dk, dq);
    var got: [64]u32 = undefined;
    try gpu.get(@ptrCast(got[0..want.len]), ad.sel);
    try testing.expectEqualSlices(u32, want, got[0..want.len]);
    // prefill: the token at n as the last of a 4-token chunk (its own index query)
    var slot: ?*@import("pf_sel.zig").PfSel = null;
    defer if (slot) |x| x.deinit();
    const x = (try @import("pf_sel.zig").PfSel.take(&slot, gpa, gpu, c, as, nd.n + 1, 4)) orelse return;
    const id = (c.idx_heads + 1) * D;
    const iq4 = try gpa.alloc(f32, 4 * id);
    defer gpa.free(iq4);
    for (0..4) |t| @memcpy(iq4[t * id ..][0..id], iq);
    try x.select(li, &as.groups, nd.n - 3, 4, iq4, 0, 4);
    var ps: [4 * 64]u32 = undefined;
    try x.get(ps[0 .. 4 * want.len], 0, 4);
    try testing.expectEqualSlices(u32, want, ps[3 * want.len ..][0..want.len]);
}

test "needles at 128K and 512K (BF16) and past 1M positions (NVFP4): selected and read back" {
    const gpa = testing.allocator;
    var ckpt = mz.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try mz.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    var prng = std.Random.DefaultPrng.init(0x4ee);
    const r = prng.random();
    for ([_]Needle{
        .{ .n = 128 << 10, .g = 1234, .nv4 = false }, // deep: near the start
        .{ .n = 512 << 10, .g = (400 << 10) / 4, .nv4 = false },
        .{ .n = 1_100_000, .g = 250_001, .nv4 = true }, // positions past 2^20
    }) |nd| try run(gpa, &model, nd, r);
}
