//! The head's gated attention over a window, dense and causal (every index group is
//! selected while the window fits the indexer budget), with its backward.
const std = @import("std");
const nn = @import("nn.zig");
const Ctx = nn.Ctx;
const Lin = nn.Lin;
const sigmoid = @import("../engine/math.zig").sigmoid;

pub const Dims = struct { H: usize, nh: usize, nkv: usize, hd: usize, rot: usize, eps: f32 };

pub const Attn = struct {
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    q_norm: []const f32,
    k_norm: []const f32,
};

pub const Cache = struct {
    x: []const f32,
    qg: []f32,
    kr: []f32,
    q: []f32,
    k: []f32,
    v: []f32,
    qinv: []f32,
    kinv: []f32,
    p: []f32, // [nh][n][n]
    o_pre: []f32,
    out: []f32,
    ax: [4][]f32,
    cos: []f32, // [n][rot/2]
    sin: []f32,
};

fn rotate(x: []f32, cos: []const f32, sin: []const f32, inverse: bool) void {
    const half = cos.len;
    for (0..half) |i| {
        const a = x[i];
        const b = x[i + half];
        const s = if (inverse) -sin[i] else sin[i];
        x[i] = a * cos[i] - b * s;
        x[i + half] = b * cos[i] + a * s;
    }
}

pub fn fwd(c: Ctx, d: Dims, at: *const Attn, inv_freq: []const f32, n: usize, x: []const f32, y: []f32) !Cache {
    const qd = d.nh * d.hd;
    const kvd = d.nkv * d.hd;
    const half = d.rot / 2;
    var k: Cache = undefined;
    k.x = x;
    k.cos = try c.alloc(n * half);
    k.sin = try c.alloc(n * half);
    for (0..n) |i| for (inv_freq, 0..) |f, j| {
        const ang = @as(f32, @floatFromInt(i)) * f;
        k.cos[i * half + j] = @cos(ang);
        k.sin[i * half + j] = @sin(ang);
    };
    k.qg = try c.alloc(n * 2 * qd);
    k.kr = try c.alloc(n * kvd);
    k.v = try c.alloc(n * kvd);
    k.ax[0] = try at.q.fwd(c, n, x, k.qg);
    k.ax[1] = try at.k.fwd(c, n, x, k.kr);
    k.ax[2] = try at.v.fwd(c, n, x, k.v);
    k.q = try c.alloc(n * qd);
    k.k = try c.alloc(n * kvd);
    k.qinv = try c.alloc(n * d.nh);
    k.kinv = try c.alloc(n * d.nkv);
    for (0..n) |i| {
        const cs = k.cos[i * half ..][0..half];
        const sn = k.sin[i * half ..][0..half];
        for (0..d.nh) |h| {
            const qh = k.q[i * qd + h * d.hd ..][0..d.hd];
            nn.rmsFwd(k.qg[i * 2 * qd + h * 2 * d.hd ..][0..d.hd], at.q_norm, d.hd, d.eps, qh, k.qinv[i * d.nh + h ..][0..1]);
            rotate(qh[0..d.rot], cs, sn, false);
        }
        for (0..d.nkv) |h| {
            const kh = k.k[i * kvd + h * d.hd ..][0..d.hd];
            nn.rmsFwd(k.kr[i * kvd + h * d.hd ..][0..d.hd], at.k_norm, d.hd, d.eps, kh, k.kinv[i * d.nkv + h ..][0..1]);
            rotate(kh[0..d.rot], cs, sn, false);
        }
    }
    k.p = try c.alloc(d.nh * n * n);
    k.o_pre = try c.zeros(n * qd);
    k.out = try c.alloc(n * qd);
    var job: Job = .{ .d = d, .n = n, .k = &k, .do_pre = &.{}, .dq = &.{}, .dk = &.{}, .dv = &.{} };
    run(c, &job, Job.fwd);
    for (0..n) |i| for (0..d.nh) |h| for (0..d.hd) |j| {
        const o = i * qd + h * d.hd + j;
        k.out[o] = k.o_pre[o] * sigmoid(k.qg[i * 2 * qd + h * 2 * d.hd + d.hd + j]);
    };
    k.ax[3] = try at.o.fwd(c, n, k.out, y);
    return k;
}

fn run(c: Ctx, job: *Job, f: *const fn (*anyopaque, usize) void) void {
    if (c.pool) |p| p.run(job.d.nkv, job, f) else for (0..job.d.nkv) |t| f(job, t);
}

/// One KV head's query heads: forward softmax and outputs, or their backward.
const Job = struct {
    d: Dims,
    n: usize,
    k: *Cache,
    do_pre: []const f32,
    dq: []f32,
    dk: []f32,
    dv: []f32,

    fn fwd(ctx: *anyopaque, kh: usize) void {
        const j: *Job = @ptrCast(@alignCast(ctx));
        const d = j.d;
        const n = j.n;
        const qd = d.nh * d.hd;
        const kvd = d.nkv * d.hd;
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(d.hd)));
        const rep = d.nh / d.nkv;
        for (kh * rep..(kh + 1) * rep) |h| for (0..n) |i| {
            const p = j.k.p[(h * n + i) * n ..][0..n];
            const q = j.k.q[i * qd + h * d.hd ..][0..d.hd];
            var m: f32 = -std.math.inf(f32);
            for (0..i + 1) |u| {
                p[u] = dot(q, j.k.k[u * kvd + kh * d.hd ..][0..d.hd]) * scale;
                m = @max(m, p[u]);
            }
            var s: f32 = 0;
            for (p[0 .. i + 1]) |*v| {
                v.* = @exp(v.* - m);
                s += v.*;
            }
            const o = j.k.o_pre[i * qd + h * d.hd ..][0..d.hd];
            for (0..i + 1) |u| {
                p[u] /= s;
                axpy(p[u], j.k.v[u * kvd + kh * d.hd ..][0..d.hd], o);
            }
            @memset(p[i + 1 ..], 0);
        };
    }

    fn bwd(ctx: *anyopaque, kh: usize) void {
        const j: *Job = @ptrCast(@alignCast(ctx));
        const d = j.d;
        const n = j.n;
        const qd = d.nh * d.hd;
        const kvd = d.nkv * d.hd;
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(d.hd)));
        const rep = d.nh / d.nkv;
        var dp_buf: [4096]f32 = undefined;
        const dp = dp_buf[0..n];
        for (kh * rep..(kh + 1) * rep) |h| for (0..n) |i| {
            const p = j.k.p[(h * n + i) * n ..][0..n];
            const g = j.do_pre[i * qd + h * d.hd ..][0..d.hd];
            var sum: f32 = 0;
            for (0..i + 1) |u| {
                dp[u] = dot(g, j.k.v[u * kvd + kh * d.hd ..][0..d.hd]);
                sum += p[u] * dp[u];
                axpy(p[u], g, j.dv[u * kvd + kh * d.hd ..][0..d.hd]);
            }
            const q = j.k.q[i * qd + h * d.hd ..][0..d.hd];
            const dq = j.dq[i * qd + h * d.hd ..][0..d.hd];
            for (0..i + 1) |u| {
                const ds = p[u] * (dp[u] - sum) * scale;
                axpy(ds, j.k.k[u * kvd + kh * d.hd ..][0..d.hd], dq);
                axpy(ds, q, j.dk[u * kvd + kh * d.hd ..][0..d.hd]);
            }
        };
    }
};

fn dot(a: []const f32, b: []const f32) f32 {
    var s: f32 = 0;
    for (a, b) |x, y| s += x * y;
    return s;
}

fn axpy(g: f32, x: []const f32, y: []f32) void {
    for (x, y) |a, *b| b.* += g * a;
}

/// dx += for fwd given dy; the adapters' gradients.
pub fn bwd(c: Ctx, d: Dims, at: *const Attn, n: usize, k: *Cache, dy: []const f32, dx: []f32) !void {
    if (n > 4096) return error.WindowTooLong; // the stack buffer below
    const qd = d.nh * d.hd;
    const kvd = d.nkv * d.hd;
    const half = d.rot / 2;
    const dout = try c.zeros(n * qd);
    try at.o.bwd(c, n, k.out, k.ax[3], dy, dout);
    const dqg = try c.zeros(n * 2 * qd);
    const do_pre = try c.alloc(n * qd);
    for (0..n) |i| for (0..d.nh) |h| for (0..d.hd) |j| {
        const o = i * qd + h * d.hd + j;
        const gi = i * 2 * qd + h * 2 * d.hd + d.hd + j;
        const s = sigmoid(k.qg[gi]);
        do_pre[o] = dout[o] * s;
        dqg[gi] = dout[o] * k.o_pre[o] * s * (1 - s);
    };
    var job: Job = .{ .d = d, .n = n, .k = k, .do_pre = do_pre, .dq = try c.zeros(n * qd), .dk = try c.zeros(n * kvd), .dv = try c.zeros(n * kvd) };
    run(c, &job, Job.bwd);
    const dkr = try c.zeros(n * kvd);
    for (0..n) |i| {
        const cs = k.cos[i * half ..][0..half];
        const sn = k.sin[i * half ..][0..half];
        for (0..d.nh) |h| {
            const g = job.dq[i * qd + h * d.hd ..][0..d.hd];
            rotate(g[0..d.rot], cs, sn, true);
            const o = i * 2 * qd + h * 2 * d.hd;
            nn.rmsBwd(k.qg[o..][0..d.hd], at.q_norm, d.hd, k.qinv[i * d.nh + h ..][0..1], g, dqg[o..][0..d.hd], null);
        }
        for (0..d.nkv) |h| {
            const g = job.dk[i * kvd + h * d.hd ..][0..d.hd];
            rotate(g[0..d.rot], cs, sn, true);
            const o = i * kvd + h * d.hd;
            nn.rmsBwd(k.kr[o..][0..d.hd], at.k_norm, d.hd, k.kinv[i * d.nkv + h ..][0..1], g, dkr[o..][0..d.hd], null);
        }
    }
    try at.q.bwd(c, n, k.x, k.ax[0], dqg, dx);
    try at.k.bwd(c, n, k.x, k.ax[1], dkr, dx);
    try at.v.bwd(c, n, k.x, k.ax[2], job.dv, dx);
}
