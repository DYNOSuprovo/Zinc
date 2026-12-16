//! Format prototypes (docs/30) on synthetic expert-like matrices at the real shapes: held-out
//! relative output error ||(W - Q) X^T||^2 / ||W X^T||^2 of GPTQ (uniform, LUT levels, zero
//! points, g64, 4-bit) and of the trellis (TCQ), the spread over rotation seeds, and the share
//! of the error a rank-8 correction could take. Weights: Student-t(5) with row and column
//! scales, outlier columns and a low-rank part; inputs: uneven channels, a few massive ones,
//! correlated through a rank-8 mix. down's inputs are silu(gate) * up of these.
//! ZINC_XQ_EXPERTS=N (4), ZINC_XQ_SEED=S (1), ZINC_XQ_MIX=X (input mix std, 0.15),
//! ZINC_XQ_MASSIVE=X (scale of the massive channels, 20), ZINC_XQ_FIT=N (fit tokens, 256),
//! ZINC_XQ_SF=X (trellis scale factor, 1.15).
const std = @import("std");
const libc = @import("sys/pc.zig").c;
const la = @import("engine/linalg.zig");
const gptq = @import("engine/gptq.zig");
const gl = @import("engine/gptq_layer.zig");
const gg = @import("engine/gptq_grid.zig");
const rot = @import("engine/rot.zig");
const tcq = @import("quant/tcq.zig");
const Pool = @import("engine/pool.zig").Pool;
const Format = @import("engine/qmat.zig").Format;

const H = 2048;
const I = 512;
var n_fit: usize = 256;
var mix_std: f32 = 0.15;
var massive: f32 = 20;
var sfac: f32 = 1.15;
const n_ho = 512;
const n_avg = 2048;

fn studentT(r: std.Random) f32 {
    var chi: f32 = 0;
    for (0..5) |_| chi += std.math.pow(f32, r.floatNorm(f32), 2);
    return r.floatNorm(f32) / @sqrt(chi / 5) * @sqrt(@as(f32, 3.0 / 5.0));
}

/// What experts of one layer share: input column scales and channel structure.
const LayerShape = struct {
    col: [H]f32,
    chan: [H]f32,
    mix: [H * 8]f32,
    fn init(r: std.Random) LayerShape {
        var s: LayerShape = undefined;
        for (&s.col, &s.chan, 0..) |*c, *ch, j| {
            c.* = @exp(0.4 * r.floatNorm(f32)) * @as(f32, if (j % 97 == 13) 3 else 1);
            ch.* = @exp(0.6 * r.floatNorm(f32)) * (if (j % 211 == 5) massive else 1);
        }
        for (&s.mix) |*m| m.* = mix_std * r.floatNorm(f32);
        return s;
    }
};

fn weights(r: std.Random, rows: usize, d: usize, col: []const f32, w: []f32) void {
    var u: [16 * 2048]f32 = undefined;
    var v: [16 * 2048]f32 = undefined;
    for (u[0 .. 16 * rows]) |*x| x.* = r.floatNorm(f32);
    for (v[0 .. 16 * d]) |*x| x.* = r.floatNorm(f32);
    for (0..rows) |i| {
        const rs = 0.02 * @exp(0.25 * r.floatNorm(f32));
        for (0..d) |j| {
            var lr: f32 = 0;
            for (0..16) |k| lr += u[i * 16 + k] * v[j * 16 + k];
            w[i * d + j] = rs * col[j] * (0.95 * studentT(r) + 0.33 * lr / 4);
        }
    }
}

fn inputs(r: std.Random, n: usize, s: *const LayerShape, x: []f32) void {
    for (0..n) |t| {
        var h: [8]f32 = undefined;
        for (&h) |*v| v.* = r.floatNorm(f32);
        for (0..H) |j| {
            var m: f32 = 0;
            for (0..8) |k| m += s.mix[j * 8 + k] * h[k];
            x[t * H + j] = s.chan[j] * (r.floatNorm(f32) + m);
        }
    }
}

/// down's inputs silu(x Wg^T) * (x Wu^T) for gate_up w [2I x H].
fn acts(gpa: std.mem.Allocator, x: []const f32, n: usize, w: []const f32, h: []f32) !void {
    const wt = try gpa.alloc(f32, H * 2 * I);
    defer gpa.free(wt);
    for (0..2 * I) |i| for (0..H) |j| {
        wt[j * 2 * I + i] = w[i * H + j];
    };
    const y = try gpa.alloc(f32, n * 2 * I);
    defer gpa.free(y);
    @memset(y, 0);
    la.gemm(n, 2 * I, H, 1, x.ptr, H, wt.ptr, 2 * I, y.ptr, 2 * I);
    for (0..n) |t| for (0..I) |i| {
        const g = y[t * 2 * I + i];
        h[t * I + i] = g / (1 + @exp(-g)) * y[t * 2 * I + I + i];
    };
}

const lm8 = gg.lm8;
const lm16 = gg.lm16;
const uni8 = [_]f32{ -7, -5, -3, -1, 1, 3, 5, 7 };
const uni16 = [_]f32{ -15, -13, -11, -9, -7, -5, -3, -1, 1, 3, 5, 7, 9, 11, 13, 15 };

const V = enum { rtn, gptq, grid_check, ldlq_rtn, lut, asym, g64, tcqs7, tcqs8, tcq8, gptq4, norot, seed2, seed3, seed4, rtn_norot };
const nv = std.enums.values(V).len;
const labels = [nv][]const u8{ "imatrix RTN", "GPTQ (today)", "grid GPTQ (check)", "block LDLQ, RTN in group", "GPTQ + LUT levels", "GPTQ + zero points", "GPTQ g64", "TCQ steps L=7", "TCQ steps L=8", "TCQ L=8, block LDLQ", "GPTQ +1 bit", "GPTQ, no rotation", "GPTQ, seed 2", "GPTQ, seed 3", "GPTQ, seed 4", "imatrix RTN, no rotation" };
const bpw = [2][nv]f64{
    .{ 3.125, 3.125, 3.125, 3.125, 3.125, 3.25, 3.25, 3.125, 3.125, 3.125, 4.125, 3.125, 3.125, 3.125, 3.125, 3.125 },
    .{ 4.125, 4.125, 4.125, 4.125, 4.125, 4.25, 4.25, 3.125, 3.125, 3.125, 5.125, 4.125, 4.125, 4.125, 4.125, 4.125 },
};

const Res = struct {
    held: [2][nv][2]f64 = @splat(@splat(.{ 0, 0 })), // [proj][variant][energy, err]
    rank8: [2]f64 = .{ 0, 0 }, // share of in-sample output error in its top 8 directions
    secs: [2][nv]f64 = @splat(@splat(0)), // quantizing time, one thread
};

const Ctx = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    shape: *const LayerShape,
    cb7: *const tcq.Codebook,
    cb8: *const tcq.Codebook,
    avg_x: []const f32, // population inputs, unrotated
    seed: u64,
    res: []Res,
    failed: ?anyerror = null,
    fn work(p: *anyopaque, i: usize) void {
        const c: *Ctx = @ptrCast(@alignCast(p));
        c.one(i, &c.res[i]) catch |e| {
            c.failed = e;
        };
    }

    fn one(c: *Ctx, ei: usize, res: *Res) !void {
        const gpa = c.gpa;
        var prng = std.Random.DefaultPrng.init(c.seed * 1000 + ei);
        const r = prng.random();
        const w_gu = try gpa.alloc(f32, 2 * I * H);
        defer gpa.free(w_gu);
        weights(r, 2 * I, H, &c.shape.col, w_gu);
        const x = try gpa.alloc(f32, (n_fit + n_ho) * H);
        defer gpa.free(x);
        inputs(r, n_fit + n_ho, c.shape, x);
        var ones: [H]f32 = @splat(1);
        const w_dn = try gpa.alloc(f32, H * I);
        defer gpa.free(w_dn);
        weights(r, H, I, ones[0..I], w_dn);
        const h = try gpa.alloc(f32, (n_fit + n_ho) * I);
        defer gpa.free(h);
        try acts(gpa, x, n_fit + n_ho, w_gu, h);
        const h_avg = try gpa.alloc(f32, n_avg * I);
        defer gpa.free(h_avg);
        try acts(gpa, c.avg_x, n_avg, w_gu, h_avg); // down's prior: this expert on population inputs
        _ = &ones;
        for (0..2) |k| {
            const rows: usize = if (k == 0) 2 * I else H;
            const d: usize = if (k == 0) H else I;
            try c.proj(k, rows, d, if (k == 0) w_gu else w_dn, if (k == 0) x else h, if (k == 0) c.avg_x else h_avg, res);
        }
    }

    fn proj(c: *Ctx, k: usize, rows: usize, d: usize, w0: []const f32, x0: []const f32, avg0: []const f32, res: *Res) !void {
        const gpa = c.gpa;
        const bits: u8 = if (k == 0) 3 else 4;
        const lv: []const f32 = if (k == 0) &lm8 else &lm16;
        const un: []const f32 = if (k == 0) &uni8 else &uni16;
        const w = try gpa.alloc(f32, rows * d);
        defer gpa.free(w);
        const x = try gpa.alloc(f32, (n_fit + n_ho) * d);
        defer gpa.free(x);
        const avgx = try gpa.alloc(f32, n_avg * d);
        defer gpa.free(avgx);
        const e = try gpa.alloc(f32, rows * d);
        defer gpa.free(e);
        const t = try gpa.alloc(f32, rows * 128);
        defer gpa.free(t);
        const codes = try gpa.alloc(u8, rows * d);
        defer gpa.free(codes);
        const scales = try gpa.alloc(f16, rows * d / 64);
        defer gpa.free(scales);
        const hm = try gpa.alloc(f32, d * d);
        defer gpa.free(hm);
        const xt = try gpa.alloc(f32, d * @max(n_fit, n_ho));
        defer gpa.free(xt);
        const xho = try gpa.alloc(f32, d * n_ho);
        defer gpa.free(xho);
        const vjj2 = try gpa.alloc(f32, d);
        defer gpa.free(vjj2);
        const sc = try gpa.alloc(f32, 128 * d);
        defer gpa.free(sc);
        const ybuf = try gpa.alloc(f32, 64 * n_ho);
        defer gpa.free(ybuf);
        const diag = try gpa.alloc(f32, d);
        defer gpa.free(diag);
        for (0..nv) |vi| {
            const v: V = @fromBackingInt(@intCast(vi));
            if (v == .grid_check or v == .ldlq_rtn) if (k == 1) continue;
            // rotation: a seed per variant family (norot: none)
            @memcpy(w, w0[0 .. rows * d]);
            @memcpy(x, x0[0 .. (n_fit + n_ho) * d]);
            @memcpy(avgx, avg0[0 .. n_avg * d]);
            const seed: ?u32 = switch (v) {
                .norot, .rtn_norot => null,
                .seed2 => 2,
                .seed3 => 3,
                .seed4 => 4,
                else => 1,
            };
            if (seed) |s| {
                const signs = try gpa.alloc(f32, d);
                defer gpa.free(signs);
                rot.fillSigns(s *% 0x9e3779b9 +% @as(u32, @intCast(k)), signs);
                rot.rotateRows(signs, w);
                rot.rotateRows(signs, x);
                rot.rotateRows(signs, avgx);
            }
            const avg = try gl.avgRows(gpa, null, avgx, d);
            defer gpa.free(avg);
            gl.buildH(x[0 .. n_fit * d], n_fit, d, avg, 64, xt, hm);
            for (0..d) |j| diag[j] = hm[j * d + j];
            for (0..n_ho) |tk| for (0..d) |j| {
                xho[j * n_ho + tk] = x[(n_fit + tk) * d + j];
            };
            try gptq.prepare(hm, d, 0.01, sc, vjj2);
            const t0 = std.Io.Timestamp.now(c.io, .awake);
            const f3: Format = .{ .bits = bits, .levels = @as(u8, 1) << @intCast(bits), .group = 128 };
            switch (v) {
                .rtn, .rtn_norot => {
                    var mean: f64 = 0;
                    for (diag) |dv| mean += dv;
                    mean /= @floatFromInt(d);
                    for (diag) |*dv| dv.* = @max(dv.* / @as(f32, @floatCast(mean)), 1e-3);
                    gptq.rtn(f3, rows, d, w, diag, e, codes, scales);
                },
                .gptq, .norot, .seed2, .seed3, .seed4 => _ = gptq.solve(f3, rows, d, w, hm, vjj2, e, t, codes, scales),
                .g64 => _ = gptq.solve(.{ .bits = bits, .levels = f3.levels, .group = 64 }, rows, d, w, hm, vjj2, e, t, codes, scales),
                .gptq4 => _ = gptq.solve(.{ .bits = bits + 1, .levels = f3.levels * 2, .group = 128 }, rows, d, w, hm, vjj2, e, t, codes, scales),
                .grid_check => _ = gg.grid(.{ .levels = un }, rows, d, w, hm, vjj2, e, t),
                .ldlq_rtn => _ = gg.grid(.{ .levels = un, .intra = false }, rows, d, w, hm, vjj2, e, t),
                .lut => _ = gg.grid(.{ .levels = lv }, rows, d, w, hm, vjj2, e, t),
                .asym => _ = gg.grid(.{ .levels = un, .asym = true }, rows, d, w, hm, vjj2, e, t),
                .tcqs7 => _ = gg.trellisSteps(c.cb7, sfac, rows, d, w, hm, vjj2, e, t, scales, null),
                .tcqs8 => _ = gg.trellisSteps(c.cb8, sfac, rows, d, w, hm, vjj2, e, t, scales, null),
                .tcq8 => _ = gg.trellis(c.cb8, 2, rows, d, w, hm, vjj2, e, t, codes, scales),
            }
            res.secs[k][vi] = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(c.io, .awake)).nanoseconds)) / 1e9;
            const q = gptq.outErr(rows, d, w, e, xho, n_ho, ybuf);
            res.held[k][vi] = q;
            if (v == .gptq) res.rank8[k] = try rank8(gpa, rows, d, e, x[0 .. n_fit * d]);
        }
    }
};

/// Share of ||E X^T||^2 (fit tokens) in its top 8 left singular directions.
fn rank8(gpa: std.mem.Allocator, rows: usize, d: usize, e: []const f32, x: []const f32) !f64 {
    const xt = try gpa.alloc(f32, d * n_fit);
    defer gpa.free(xt);
    for (0..n_fit) |t| for (0..d) |j| {
        xt[j * n_fit + t] = x[t * d + j];
    };
    const m = try gpa.alloc(f32, rows * n_fit);
    defer gpa.free(m);
    @memset(m, 0);
    la.gemm(rows, n_fit, d, 1, e.ptr, d, xt.ptr, n_fit, m.ptr, n_fit);
    var total: f64 = 0;
    for (m) |v| total += v * v;
    // subspace iteration on M^T M (n x n) with 8 vectors
    const q = try gpa.alloc(f32, n_fit * 8);
    defer gpa.free(q);
    const z = try gpa.alloc(f32, rows * 8);
    defer gpa.free(z);
    var prng = std.Random.DefaultPrng.init(3);
    for (q) |*v| v.* = prng.random().floatNorm(f32);
    var top: f64 = 0;
    for (0..40) |_| {
        @memset(z, 0);
        la.gemm(rows, 8, n_fit, 1, m.ptr, n_fit, q.ptr, 8, z.ptr, 8); // Z = M Q
        top = 0;
        for (z) |v| top += v * v; // ||M Q||^2 with Q orthonormal (after the first pass)
        @memset(q, 0);
        for (0..rows) |i| for (0..n_fit) |t| for (0..8) |c| {
            q[t * 8 + c] += m[i * n_fit + t] * z[i * 8 + c]; // Q = M^T Z
        };
        // Gram-Schmidt on Q's columns
        for (0..8) |c| {
            for (0..c) |p| {
                var dt: f64 = 0;
                for (0..n_fit) |t| dt += q[t * 8 + c] * q[t * 8 + p];
                for (0..n_fit) |t| q[t * 8 + c] -= @floatCast(dt * q[t * 8 + p]);
            }
            var nn: f64 = 0;
            for (0..n_fit) |t| nn += q[t * 8 + c] * q[t * 8 + c];
            const inv: f32 = @floatCast(1 / @sqrt(nn));
            for (0..n_fit) |t| q[t * 8 + c] *= inv;
        }
    }
    return top / total;
}

pub fn main(init: std.process.Init) !void {
    const gpa = std.heap.c_allocator;
    const io = init.io;
    const env = struct {
        fn int(name: [*:0]const u8, def: usize) usize {
            const v = libc.getenv(name) orelse return def;
            return std.fmt.parseInt(usize, std.mem.span(v), 10) catch def;
        }
    };
    const ne = env.int("ZINC_XQ_EXPERTS", 4);
    n_fit = env.int("ZINC_XQ_FIT", 256);
    if (libc.getenv("ZINC_XQ_MIX")) |v| mix_std = std.fmt.parseFloat(f32, std.mem.span(v)) catch mix_std;
    if (libc.getenv("ZINC_XQ_SF")) |v| sfac = std.fmt.parseFloat(f32, std.mem.span(v)) catch sfac;
    if (libc.getenv("ZINC_XQ_MASSIVE")) |v| massive = std.fmt.parseFloat(f32, std.mem.span(v)) catch massive;
    const seed = env.int("ZINC_XQ_SEED", 1);
    const threads = @max(1, @min(ne, (std.Thread.getCpuCount() catch 2) / 2));
    const pool = try Pool.create(gpa, io, threads);
    defer pool.destroy();
    var prng = std.Random.DefaultPrng.init(seed);
    const shape = try gpa.create(LayerShape);
    defer gpa.destroy(shape);
    shape.* = LayerShape.init(prng.random());
    const avg_x = try gpa.alloc(f32, n_avg * H);
    defer gpa.free(avg_x);
    inputs(prng.random(), n_avg, shape, avg_x);
    const t0 = std.Io.Timestamp.now(io, .awake);
    const cb7 = tcq.Codebook.train(7, 256, 8);
    const cb8 = tcq.Codebook.train(8, 256, 8);
    const res = try gpa.alloc(Res, ne);
    defer gpa.free(res);
    @memset(res, .{});
    var ctx: Ctx = .{ .gpa = gpa, .io = io, .shape = shape, .cb7 = &cb7, .cb8 = &cb8, .avg_x = avg_x, .seed = seed, .res = res };
    pool.run(ne, &ctx, Ctx.work);
    if (ctx.failed) |e| return e;
    const secs = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e9;
    std.debug.print("{d} synthetic experts, {d} fit / {d} held-out tokens, seed {d}, mix {d}, massive {d}, {d:.0} s\n", .{ ne, n_fit, n_ho, seed, mix_std, massive, secs });
    std.debug.print("held-out relative output error (vs GPTQ today), seconds a matrix on one thread (with H prep)\n                            gate_up (3-bit class)               down (4-bit class)\n", .{});
    for (0..nv) |vi| {
        std.debug.print("{s:<28}", .{labels[vi]});
        for (0..2) |k| {
            var en: f64 = 0;
            var er: f64 = 0;
            var eb: f64 = 0;
            for (res) |r| {
                en += r.held[k][vi][0];
                er += r.held[k][vi][1];
                eb += r.held[k][1][1];
            }
            if (en == 0) {
                std.debug.print("{s:>28}", .{"-"});
                continue;
            }
            const rel = (er / eb - 1) * 100;
            var ts: f64 = 0;
            for (res) |r| ts += r.secs[k][vi] / @as(f64, @floatFromInt(ne));
            std.debug.print("   {d:.3} bpw {e:.3} ({s}{d:.1}%) {d:>5.2}s", .{ bpw[k][vi], er / en, if (rel >= 0) "+" else "-", @abs(rel), ts });
        }
        std.debug.print("\n", .{});
    }
    var r8: [2]f64 = .{ 0, 0 };
    for (res) |r| for (0..2) |k| {
        r8[k] += r.rank8[k] / @as(f64, @floatFromInt(ne));
    };
    std.debug.print("share of GPTQ's output error in its top 8 directions (fit tokens, upper bound): gate_up {d:.1}%, down {d:.1}%\n", .{ r8[0] * 100, r8[1] * 100 });
}
