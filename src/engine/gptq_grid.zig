//! GPTQ variants for the format prototypes (docs/30), on gptq.prepare's C and vjj2:
//! `grid`: any sorted scalar levels (non-uniform LUT levels), optionally with a fitted
//! per-group offset (asymmetric), with or without the in-group error feedback;
//! `trellis`: block LDLQ for TCQ (tcq.zig): feedback between groups, Viterbi inside one,
//! then fixed-point passes that fold the group's own feedback into the targets.
const std = @import("std");
const la = @import("linalg.zig");
const tcq = @import("../quant/tcq.zig");
const gptq = @import("gptq.zig");
const gl = @import("gptq_layer.zig");

const G = 128;

pub const Grid = struct {
    levels: []const f32, // sorted, unit scale
    asym: bool = false,
    intra: bool = true, // in-group feedback (false: block LDLQ with nearest rounding)
};

fn nearest(lv: []const f32, v: f32) f32 {
    var k: usize = 0;
    while (k + 1 < lv.len and v > 0.5 * (lv[k] + lv[k + 1])) k += 1;
    return lv[k];
}

const Fit = struct { s: f32, m: f32 };

/// Weighted fit of q = s * level + m to x (m = 0 unless asym).
fn fitGroup(g: Grid, x: []const f32, wt: []const f32) Fit {
    var amax: f32 = 0;
    var mean: f64 = 0;
    var wsum: f64 = 0;
    for (x, wt) |v, w| {
        amax = @max(amax, @abs(v));
        mean += w * v;
        wsum += w;
    }
    if (amax == 0) return .{ .s = 0, .m = 0 };
    const top = @max(@abs(g.levels[0]), @abs(g.levels[g.levels.len - 1]));
    var best: Fit = .{ .s = amax / top, .m = 0 };
    var be = std.math.inf(f64);
    for ([_]f32{ 1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5 }) |clip| {
        var f: Fit = .{ .s = clip * amax / top, .m = if (g.asym) @floatCast(mean / wsum) else 0 };
        if (g.asym) f.s = clip * amax / top * 0.9;
        for (0..4) |_| {
            // given levels, least squares for s (and m)
            var a: [5]f64 = @splat(0); // sum w L^2, w L, w, w x L, w x
            for (x, wt) |v, w| {
                const l = nearest(g.levels, (v - f.m) / f.s);
                a[0] += w * l * l;
                a[1] += w * l;
                a[2] += w;
                a[3] += w * v * l;
                a[4] += w * v;
            }
            if (g.asym) {
                const det = a[0] * a[2] - a[1] * a[1];
                if (det <= 0) break;
                const s: f32 = @floatCast((a[3] * a[2] - a[1] * a[4]) / det);
                if (!(s > 0)) break;
                f = .{ .s = s, .m = @floatCast((a[0] * a[4] - a[1] * a[3]) / det) };
            } else {
                if (a[0] <= 0 or a[3] <= 0) break;
                f.s = @floatCast(a[3] / a[0]);
            }
        }
        f.s = @as(f16, @floatCast(f.s));
        f.m = @as(f16, @floatCast(f.m));
        if (f.s == 0) continue;
        var e: f64 = 0;
        for (x, wt) |v, w| {
            const r = v - (f.s * nearest(g.levels, (v - f.m) / f.s) + f.m);
            e += w * r * r;
        }
        if (e < be) {
            be = e;
            best = f;
        }
    }
    return best;
}

/// GPTQ on a scalar grid: w [rows x d], C / vjj2 from gptq.prepare; e = w - q, t scratch
/// [rows x G]. Returns sum_j vjj2_j (t_j - q_j)^2 (= e^T H e when intra).
pub fn grid(g: Grid, rows: usize, d: usize, w: []const f32, c: []const f32, vjj2: []const f32, e: []f32, t: []f32) f64 {
    var err: f64 = 0;
    var b0: usize = 0;
    while (b0 < d) : (b0 += G) {
        for (0..rows) |r| @memcpy(t[r * G ..][0..G], w[r * d + b0 ..][0..G]);
        if (b0 > 0) la.gemm(rows, G, b0, 1, e.ptr, d, c.ptr + b0, d, t.ptr, G);
        for (0..rows) |r| {
            const tr = t[r * G ..][0..G];
            const f = fitGroup(g, tr, vjj2[b0..][0..G]);
            for (0..G) |j| {
                const q = if (f.s == 0) 0 else f.s * nearest(g.levels, (tr[j] - f.m) / f.s) + f.m;
                const ej = w[r * d + b0 + j] - q;
                e[r * d + b0 + j] = ej;
                err += vjj2[b0 + j] * (tr[j] - q) * (tr[j] - q);
                if (g.intra) {
                    const cr = c[(b0 + j) * d + b0 ..];
                    for (j + 1..G) |k| tr[k] += cr[k] * ej;
                }
            }
        }
    }
    return err;
}

/// sum_j vjj2_j (x_j + sum_{k<j} C_kj e_k - q_j)^2 for one row's group, e = w - q.
fn exact(c: []const f32, d: usize, b0: usize, x: []const f32, w: []const f32, q: []const f32, vjj2: []const f32) f64 {
    var t: [G]f32 = undefined;
    @memcpy(&t, x[0..G]);
    var err: f64 = 0;
    for (0..G) |j| {
        err += vjj2[b0 + j] * (t[j] - q[j]) * (t[j] - q[j]);
        const ej = w[j] - q[j];
        const cr = c[(b0 + j) * d + b0 ..];
        for (j + 1..G) |k| t[k] += cr[k] * ej;
    }
    return err;
}

/// Block LDLQ with the trellis; `passes` fixed-point passes (0: Viterbi on the targets once).
/// states [rows x d] and scales [rows x d/G] get the result. Returns as `grid`.
pub fn trellis(cb: *const tcq.Codebook, passes: usize, rows: usize, d: usize, w: []const f32, c: []const f32, vjj2: []const f32, e: []f32, t: []f32, states: []u8, scales: []f16) f64 {
    var err: f64 = 0;
    var b0: usize = 0;
    while (b0 < d) : (b0 += G) {
        for (0..rows) |r| @memcpy(t[r * G ..][0..G], w[r * d + b0 ..][0..G]);
        if (b0 > 0) la.gemm(rows, G, b0, 1, e.ptr, d, c.ptr + b0, d, t.ptr, G);
        const wt = vjj2[b0..][0..G];
        for (0..rows) |r| {
            const x = t[r * G ..][0..G];
            const wr = w[r * d + b0 ..][0..G];
            var xp: [G]f32 = x.*;
            var st: [G]u8 = undefined;
            var q: [G]f32 = undefined;
            var best = std.math.inf(f64);
            for (0..passes + 1) |_| {
                const f = cb.group(&xp, wt, &st);
                for (&q, st) |*v, k| v.* = f.s * cb.v[k];
                const ex = exact(c, d, b0, x, wr, &q, vjj2);
                if (ex < best) {
                    best = ex;
                    @memcpy(states[r * d + b0 ..][0..G], &st);
                    scales[r * (d / G) + b0 / G] = @floatCast(f.s);
                    for (0..G) |j| e[r * d + b0 + j] = wr[j] - q[j];
                }
                // fold the group's own feedback (with these errors) into the targets
                @memcpy(&xp, x);
                for (0..G) |j| {
                    const ej = wr[j] - q[j];
                    const cr = c[(b0 + j) * d + b0 ..];
                    for (j + 1..G) |k| xp[k] += cr[k] * ej;
                }
            }
            err += best;
        }
    }
    return err;
}

/// Gaussian Lloyd-Max levels (the LUT candidates for 3 and 4 bits).
pub const lm8 = [_]f32{ -2.1520, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1520 };
pub const lm16 = [_]f32{ -2.7326, -2.0690, -1.6181, -1.2562, -0.9423, -0.6568, -0.3881, -0.1284, 0.1284, 0.3881, 0.6568, 0.9423, 1.2562, 1.6181, 2.0690, 2.7326 };

pub const Alt = enum { lut, tcq };
/// Trellis scale: weighted rms of the targets over the codebook's, times this (bench-xq sweep).
pub var tcq_sf: f32 = 1.15;

/// quantW for the prototypes (H built and damped as quantW does): `lut` is GPTQ on
/// Lloyd-Max levels of `bits`, `tcq` the step-layout 3-bit trellis (scale factor `tcq_sf`). e = w - q.
pub fn quantAlt(gpa: std.mem.Allocator, alt: Alt, cb: *const tcq.Codebook, bits: u8, rows: usize, d: usize, w: []const f32, x: []const f32, n: usize, avg: ?[]const f32, o: gl.Options, e: []f32) !void {
    if (d % G != 0 or (alt == .tcq and rows % 8 != 0)) return error.UnsupportedShape;
    const h = try gpa.alloc(f32, d * d);
    defer gpa.free(h);
    const xt = try gpa.alloc(f32, d * @max(n, 1));
    defer gpa.free(xt);
    const sc = try gpa.alloc(f32, 128 * d + d + rows * G);
    defer gpa.free(sc);
    const v = sc[128 * d ..][0..d];
    const t = sc[128 * d + d ..];
    const scales = try gpa.alloc(f16, rows * d / G);
    defer gpa.free(scales);
    var damp = o.damp;
    for (0..4) |_| {
        gl.buildH(x, n, d, avg, o.prior, xt, h);
        if (gptq.prepare(h, d, damp, sc[0 .. 128 * d], v)) {
            switch (alt) {
                .lut => _ = grid(.{ .levels = if (bits == 3) &lm8 else &lm16 }, rows, d, w, h, v, e, t),
                .tcq => _ = trellisSteps(cb, tcq_sf, rows, d, w, h, v, e, t, scales, null),
            }
            return;
        } else |_| damp *= 10;
    }
    return error.NotPositiveDefinite;
}

/// tcq3 for the experts file: trellisSteps (codebook tcq.cb7, scale factor tcq_sf) on H built
/// and damped as quantW does, or on diag(H) if H stays indefinite; any token count (H's prior
/// stands in for missing tokens). Tiles and f16 scales in the kernels' layout (sc: 8 a row tile
/// and group). e = w - q. Returns in-sample [||W X^T||^2, ||E X^T||^2] as quantW.
pub fn quantTcq3(gpa: std.mem.Allocator, rows: usize, d: usize, w: []const f32, x: []const f32, n: usize, avg: ?[]const f32, o: gl.Options, e: []f32, tiles: []u8, sc: []u16) ![2]f64 {
    if (d % G != 0 or rows % 8 != 0) return error.UnsupportedShape;
    const cb = tcq.Codebook.of7(&tcq.cb7);
    const ng = d / G;
    const h = try gpa.alloc(f32, d * d);
    defer gpa.free(h);
    const xt = try gpa.alloc(f32, d * @max(n, 1));
    defer gpa.free(xt);
    const s = try gpa.alloc(f32, 128 * d + d + rows * G);
    defer gpa.free(s);
    const v = s[128 * d ..][0..d];
    const t = s[128 * d + d ..];
    const scales = try gpa.alloc(f16, rows * ng);
    defer gpa.free(scales);
    var damp = o.damp;
    var done = false;
    for (0..5) |a| {
        gl.buildH(x, n, d, avg, o.prior, xt, h);
        if (a == 4) for (0..d) |i| for (0..d) |j| {
            if (i != j) h[i * d + j] = 0;
        };
        if (gptq.prepare(h, d, damp, s[0 .. 128 * d], v)) {
            _ = trellisSteps(&cb, tcq_sf, rows, d, w, h, v, e, t, scales, tiles);
            done = true;
            break;
        } else |_| {
            if (a < 3) damp *= 10;
        }
    }
    if (!done) return error.NotPositiveDefinite;
    for (0..rows) |r| for (0..ng) |g| {
        sc[((r / 8) * ng + g) * 8 + r % 8] = @bitCast(scales[r * ng + g]);
    };
    const ybuf = try gpa.alloc(f32, 64 * @max(n, 1));
    defer gpa.free(ybuf);
    return gptq.outErr(rows, d, w, e, xt, n, ybuf);
}

/// GPTQ for the step-layout trellis (tcq.viterbiStep): per group, each row's scale from its
/// targets (weighted rms, times `sf`), then 8 columns at a time: Viterbi over 8 rows x 8
/// columns with in-row feedback, then the block's errors fed to the group's later columns.
/// rows % 8 == 0. Returns as `grid`. With `tiles`, each step's states go into tile
/// (rows / 8 x d / 128 tiles of 384 bytes, step s at byte 24 s: the tcq3 kernels' layout).
pub fn trellisSteps(cb: *const tcq.Codebook, sf: f32, rows: usize, d: usize, w: []const f32, c: []const f32, vjj2: []const f32, e: []f32, t: []f32, scales: []f16, tiles: ?[]u8) f64 {
    var crms: f64 = 0;
    for (cb.v[0..cb.states()]) |v| crms += v * v;
    const cunit: f32 = @floatCast(@sqrt(crms / @as(f64, @floatFromInt(cb.states()))));
    var err: f64 = 0;
    var b0: usize = 0;
    while (b0 < d) : (b0 += G) {
        for (0..rows) |r| @memcpy(t[r * G ..][0..G], w[r * d + b0 ..][0..G]);
        if (b0 > 0) la.gemm(rows, G, b0, 1, e.ptr, d, c.ptr + b0, d, t.ptr, G);
        for (0..rows) |r| {
            var num: f64 = 0;
            var den: f64 = 0;
            for (t[r * G ..][0..G], vjj2[b0..][0..G]) |v, k| {
                num += k * v * v;
                den += k;
            }
            const s: f16 = @floatCast(sf * @as(f32, @floatCast(@sqrt(num / @max(den, 1e-30)))) / cunit);
            scales[r * (d / G) + b0 / G] = s;
        }
        var s0: usize = 0;
        while (s0 < G) : (s0 += 8) {
            const col = b0 + s0;
            var wt: [8]f32 = undefined;
            var cc: [8][8]f32 = undefined;
            for (0..8) |j| {
                wt[j] = vjj2[col + j];
                for (0..8) |k| cc[j][k] = if (k > j) c[(col + j) * d + col + k] else 0;
            }
            var r0: usize = 0;
            while (r0 < rows) : (r0 += 8) {
                var x: [tcq.step_len]f32 = undefined;
                var wv: [tcq.step_len]f32 = undefined;
                var sc: [8]f32 = undefined;
                for (0..8) |r| {
                    sc[r] = scales[(r0 + r) * (d / G) + b0 / G];
                    for (0..8) |j| {
                        x[r * 8 + j] = t[(r0 + r) * G + s0 + j];
                        wv[r * 8 + j] = w[(r0 + r) * d + col + j];
                    }
                }
                var st: [tcq.step_len]u8 = undefined;
                _ = tcq.viterbiStep(cb, &x, &wv, &sc, &wt, &cc, null, &st);
                err += tcq.viterbiStep(cb, &x, &wv, &sc, &wt, &cc, @intCast(st[tcq.step_len - 1] >> 3), &st);
                if (tiles) |tl| tcq.packStep(cb.lbits, &st, tl[((r0 / 8) * (d / G) + b0 / G) * tcq.tile_bytes + (s0 / 8) * 24 ..][0..24]);
                for (0..8) |r| for (0..8) |j| {
                    e[(r0 + r) * d + col + j] = wv[r * 8 + j] - sc[r] * cb.v[st[r * 8 + j]];
                };
            }
            // the block's errors into the group's later columns
            if (s0 + 8 < G) for (0..rows) |r| for (0..8) |j| {
                const ej = e[r * d + col + j];
                const cr = c[(col + j) * d ..];
                for (s0 + 8..G) |k| t[r * G + k] += cr[b0 + k] * ej;
            };
        }
    }
    return err;
}

test {
    _ = @import("gptq_grid_test.zig");
}
