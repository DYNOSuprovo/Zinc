//! The MTP head as a trainable function of a window: fusion (trained), the layer (frozen,
//! optional LoRA on attention and the shared expert) and the output mixer, with backward.
const std = @import("std");
const engine = @import("../engine/model.zig");
const Mat = @import("../engine/mat.zig").Mat;
const Hyper = @import("../engine/hyper.zig").Hyper;
const nn = @import("nn.zig");
const gemm = @import("gemm.zig");
const attn = @import("attn.zig");
const moe = @import("moe.zig");
const Ctx = nn.Ctx;
const Lin = nn.Lin;

/// The adapted matrices, in parameter order.
pub const lora_names = [_][]const u8{ "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj" };

pub const Net = struct {
    gpa: std.mem.Allocator,
    cfg: engine.Config,
    embed: Mat,
    lm_head: Mat,
    mixer: *const Hyper,
    attn_hc: *const Hyper,
    mlp_hc: *const Hyper,
    at: attn.Attn,
    mo: moe.Moe,
    inv_freq: []const f32,
    fc_e: Lin,
    fc_h: Lin,
    en: []f32, // 1 + pre_fc_norm_embedding
    hn: []f32, // 1 + pre_fc_norm_hidden
    gen: []f32,
    ghn: []f32,
    rank: usize,
    theta: []f32, // every trained value, back to back
    grad: []f32,

    /// The trained copy of `mtp`'s fusion (and rank-`rank` adapters, B = 0) over its frozen layer.
    pub fn init(gpa: std.mem.Allocator, mtp: *const engine.Mtp, rank: usize, seed: u64) !Net {
        const d = &mtp.decoder;
        const c = d.cfg;
        const H = c.hidden_size;
        const W = H * c.hc_count;
        const l = &d.layers[0];
        const a = &l.attn.?;
        const m = &l.moe;
        const mats = [_]Mat{ a.q, a.k, a.v, a.o, m.sh_gate, m.sh_up, m.sh_down };
        var total = 2 * H * H + H + W;
        if (rank > 0) for (mats) |w| {
            total += rank * (w.rows + w.cols);
        };
        const theta = try gpa.alloc(f32, total);
        errdefer gpa.free(theta);
        const grad = try gpa.alloc(f32, total);
        @memset(grad, 0);
        var at: usize = 0;
        const take = struct {
            fn f(t: []f32, g: []f32, o: *usize, n: usize) [2][]f32 {
                defer o.* += n;
                return .{ t[o.*..][0..n], g[o.*..][0..n] };
            }
        }.f;
        const fe = take(theta, grad, &at, H * H);
        const fh = take(theta, grad, &at, H * H);
        const en = take(theta, grad, &at, H);
        const hn = take(theta, grad, &at, W);
        for (0..H) |r| {
            mtp.fc_embedding.row(r, fe[0][r * H ..][0..H]);
            mtp.fc_hidden.row(r, fh[0][r * H ..][0..H]);
        }
        @memcpy(en[0], mtp.embedding_norm);
        @memcpy(hn[0], mtp.hidden_norm);
        var ls: [7]Lin = undefined;
        var prng = std.Random.DefaultPrng.init(seed);
        for (&ls, mats) |*li, w| {
            li.* = .{ .w = w };
            if (rank == 0) continue;
            const A = take(theta, grad, &at, rank * w.cols);
            const B = take(theta, grad, &at, w.rows * rank);
            const s = 1.0 / @sqrt(@as(f32, @floatFromInt(w.cols)));
            for (A[0]) |*v| v.* = prng.random().floatNorm(f32) * s;
            @memset(B[0], 0);
            li.* = .{ .w = w, .r = rank, .a = A[0], .ga = A[1], .b = B[0], .gb = B[1] };
        }
        std.debug.assert(at == total);
        return .{
            .gpa = gpa,
            .cfg = c,
            .embed = d.embed,
            .lm_head = d.lm_head,
            .mixer = &d.mixer,
            .attn_hc = &l.attn_hc,
            .mlp_hc = &l.mlp_hc,
            .at = .{ .q = ls[0], .k = ls[1], .v = ls[2], .o = ls[3], .q_norm = a.q_norm1p, .k_norm = a.k_norm1p },
            .mo = .{ .router = m.router, .gate_up = m.gate_up, .down = m.down, .sg = ls[4], .su = ls[5], .sd = ls[6], .scale = m.sh_scale },
            .inv_freq = d.inv_freq,
            .fc_e = .{ .w = gemm.fm(H, H, fe[0]), .gw = fe[1] },
            .fc_h = .{ .w = gemm.fm(H, H, fh[0]), .gw = fh[1] },
            .en = en[0],
            .hn = hn[0],
            .gen = en[1],
            .ghn = hn[1],
            .rank = rank,
            .theta = theta,
            .grad = grad,
        };
    }

    pub fn deinit(n: *Net) void {
        n.gpa.free(n.theta);
        n.gpa.free(n.grad);
    }

    /// The adapters, in lora_names order.
    pub fn lins(n: *const Net) [7]*const Lin {
        return .{ &n.at.q, &n.at.k, &n.at.v, &n.at.o, &n.mo.sg, &n.mo.su, &n.mo.sd };
    }

    fn dims(n: *const Net) attn.Dims {
        const c = &n.cfg;
        return .{ .H = c.hidden_size, .nh = c.num_heads, .nkv = c.num_kv_heads, .hd = c.head_dim, .rot = c.rotary_dim, .eps = c.rms_norm_eps };
    }

    pub const Fwd = struct {
        hid: []const f32,
        e: []f32,
        en_out: []f32,
        inv_e: []f32,
        hn_out: []f32,
        inv_h: []f32,
        s: [3][]f32, // streams into the attention block, the MoE block, the mixer
        hk: [3]nn.HcCache,
        y: [2][]f32, // attention and MoE outputs
        ak: attn.Cache,
        mk: moe.Cache,
    };

    /// xf[n][H] (what lm_head reads) for main streams hid[n][W] and next tokens tok1[n].
    pub fn forward(net: *const Net, c: Ctx, n: usize, hid: []const f32, tok1: []const u32, xf: []f32) !Fwd {
        const cf = &net.cfg;
        const H = cf.hidden_size;
        const hc = cf.hc_count;
        const W = H * hc;
        const eps = cf.rms_norm_eps;
        if (n > cf.idx_budget or n > 4096) return error.WindowTooLong; // past it the indexer selects
        var f: Fwd = undefined;
        f.hid = hid;
        f.e = try c.alloc(n * H);
        for (tok1, 0..) |t, i| net.embed.row(t, f.e[i * H ..][0..H]);
        f.en_out = try c.alloc(n * H);
        f.inv_e = try c.alloc(n);
        nn.rmsFwd(f.e, net.en, H, eps, f.en_out, f.inv_e);
        const ye = try c.alloc(n * H);
        _ = try net.fc_e.fwd(c, n, f.en_out, ye);
        f.hn_out = try c.alloc(n * W);
        f.inv_h = try c.alloc(n);
        nn.rmsFwd(hid[0 .. n * W], net.hn, W, eps, f.hn_out, f.inv_h);
        f.s[0] = try c.alloc(n * W);
        _ = try net.fc_h.fwd(c, n * hc, f.hn_out, f.s[0]);
        for (0..n) |i| for (0..hc) |q| gemm.axpy(1, ye[i * H ..][0..H], f.s[0][(i * hc + q) * H ..][0..H]);

        const x = try c.alloc(n * H);
        f.hk[0] = try nn.hcFwd(c, net.attn_hc, H, hc, eps, n, f.s[0], x);
        f.y[0] = try c.alloc(n * H);
        f.ak = try attn.fwd(c, net.dims(), &net.at, net.inv_freq, n, x, f.y[0]);
        f.s[1] = try c.a.dupe(f32, f.s[0]);
        nn.inject(H, hc, n, f.s[1], f.y[0], f.hk[0].inj);

        const x2 = try c.alloc(n * H);
        f.hk[1] = try nn.hcFwd(c, net.mlp_hc, H, hc, eps, n, f.s[1], x2);
        f.y[1] = try c.alloc(n * H);
        f.mk = try moe.fwd(c, cf, &net.mo, n, x2, f.y[1]);
        f.s[2] = try c.a.dupe(f32, f.s[1]);
        nn.inject(H, hc, n, f.s[2], f.y[1], f.hk[1].inj);

        f.hk[2] = try nn.hcFwd(c, net.mixer, H, hc, eps, n, f.s[2], xf);
        return f;
    }

    /// Adds the trained values' gradients for dxf (dL/dxf) to net.grad.
    pub fn backward(net: *const Net, c: Ctx, n: usize, f: *Fwd, dxf: []const f32) !void {
        const cf = &net.cfg;
        const H = cf.hidden_size;
        const hc = cf.hc_count;
        const W = H * hc;
        const ds = try c.zeros(n * W);
        try nn.hcBwd(c, net.mixer, H, hc, n, f.s[2], f.hk[2], dxf, null, ds);

        const dy = try c.alloc(n * H);
        const dinj = try c.alloc(n * hc);
        const dx = try c.alloc(n * H);
        nn.injectBwd(H, hc, n, f.y[1], f.hk[1].inj, ds, dy, dinj);
        @memset(dx, 0);
        try moe.bwd(c, cf, &net.mo, n, &f.mk, dy, dx);
        try nn.hcBwd(c, net.mlp_hc, H, hc, n, f.s[1], f.hk[1], dx, dinj, ds);

        nn.injectBwd(H, hc, n, f.y[0], f.hk[0].inj, ds, dy, dinj);
        @memset(dx, 0);
        try attn.bwd(c, net.dims(), &net.at, n, &f.ak, dy, dx);
        try nn.hcBwd(c, net.attn_hc, H, hc, n, f.s[0], f.hk[0], dx, dinj, ds);

        // ds is now dL/d(fused streams)
        const dye = try c.zeros(n * H);
        for (0..n) |i| for (0..hc) |q| gemm.axpy(1, ds[(i * hc + q) * H ..][0..H], dye[i * H ..][0..H]);
        const dhn = try c.zeros(n * W);
        try net.fc_h.bwd(c, n * hc, f.hn_out, &.{}, ds, dhn);
        nn.rmsBwd(f.hid[0 .. n * W], net.hn, W, f.inv_h, dhn, null, net.ghn);
        const den = try c.zeros(n * H);
        try net.fc_e.bwd(c, n, f.en_out, &.{}, dye, den);
        nn.rmsBwd(f.e, net.en, H, f.inv_e, den, null, net.gen);
    }
};
