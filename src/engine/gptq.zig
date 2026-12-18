//! GPTQ for one matrix W [rows x cols] with input second moment H [cols x cols].
//! Natural column order; one block per scale group. Formulation: with P the reversal,
//! chol(P H P) = M gives H = V V^T, V = P M P upper, so the output error
//! e^T H e = sum_j V_jj^2 (t_j - q_j)^2 where t_j = w_j + sum_{k<j} C_kj e_k,
//! C_kj = V_kj / V_jj and e = w - q. Column j is rounded to t_j: GPTQ's update without
//! inverting H. Each group's scales are fitted (quantize.rowCodes, weights V_jj^2) on t
//! with the errors of earlier groups applied, as GPTQ fits on the updated weights.
const std = @import("std");
const la = @import("linalg.zig");
const quantize = @import("quantize.zig");
const qmat = @import("qmat.zig");
const Format = qmat.Format;

/// H = X^T X (lower triangle) for X [n x d]; xt gets X^T [d x n].
pub fn gram(x: []const f32, n: usize, d: usize, xt: []f32, h: []f32) void {
    @memset(h[0 .. d * d], 0);
    gramAdd(x, n, d, xt, h, 1);
}

/// h += alpha * X^T X (lower triangle) for X [n x d]; xt gets X^T [d x n]. Flushing in
/// 256-row pieces accumulates in gemm's k-blocks, so chunked sums are bit-identical to
/// one gram over all rows.
pub fn gramAdd(x: []const f32, n: usize, d: usize, xt: []f32, h: []f32, alpha: f32) void {
    for (0..n) |t| for (0..d) |i| {
        xt[i * n + t] = x[t * d + i];
    };
    if (n > 0) la.gemmLower(d, n, alpha, xt.ptr, n, x.ptr, d, h.ptr, d);
}

/// outErr from H = X^T X (lower) instead of X: [||W X^T||^2, ||E X^T||^2] as traces,
/// within ulps of outErr. hsym is d*d scratch.
pub fn outErrH(rows: usize, d: usize, w: []const f32, e: []const f32, h: []const f32, hsym: []f32, buf: []f32) [2]f64 {
    @memcpy(hsym[0 .. d * d], h[0 .. d * d]);
    la.symmetrize(hsym[0 .. d * d], d);
    var res: [2]f64 = .{ 0, 0 };
    var r0: usize = 0;
    while (r0 < rows) : (r0 += 64) {
        const m = @min(64, rows - r0);
        for ([_][]const f32{ w, e }, 0..) |src, k| {
            const y = buf[0 .. m * d];
            @memset(y, 0);
            la.gemm(m, d, d, 1, src.ptr + r0 * d, d, hsym.ptr, d, y.ptr, d);
            for (0..m * d) |i| res[k] += @as(f64, y[i]) * @as(f64, src[r0 * d + i]);
        }
    }
    return res;
}

/// Turn H (lower triangle; consumed) into C (strict upper) and vjj2 = V_jj^2, after adding
/// damp * mean(diag) to the diagonal. scratch: 128 * d floats.
pub fn prepare(h: []f32, d: usize, damp: f32, scratch: []f32, vjj2: []f32) !void {
    var mean: f64 = 0;
    for (0..d) |i| mean += h[i * d + i];
    mean /= @floatFromInt(d);
    const lam: f32 = if (mean > 0) @floatCast(damp * mean) else 1;
    for (0..d) |i| h[i * d + i] += lam;
    la.symmetrize(h, d);
    std.mem.reverse(f32, h[0 .. d * d]);
    try la.cholesky(h[0 .. d * d], d, scratch);
    std.mem.reverse(f32, h[0 .. d * d]); // V, upper
    for (0..d) |j| {
        const v = h[j * d + j];
        vjj2[j] = v * v;
        scratch[j] = 1 / v;
    }
    for (0..d) |k| for (h[k * d + k + 1 .. (k + 1) * d], scratch[k + 1 .. d]) |*x, inv| {
        x.* *= inv;
    };
}

/// Code nearest v / d, as quantize.groupVec computes it.
inline fn codeOf(v: f32, inv: f32, lm1: f32) u8 {
    return @intFromFloat(std.math.clamp(@round((v * inv + lm1) * 0.5), 0, lm1));
}

/// Quantize w [rows x d] with C, vjj2 from `prepare`. codes [rows][fmt.paddedCols(d)]
/// (padding gets the middle code, as quantize does), scales [rows][groups]. e gets w - q
/// [rows x d]; t is rows * fmt.group scratch. Returns sum_j vjj2_j (t_j - q_j)^2 = e^T H e.
pub fn solve(fmt: Format, rows: usize, d: usize, w: []const f32, c: []const f32, vjj2: []const f32, e: []f32, t: []f32, codes: []u8, scales: []f16) f64 {
    const G: usize = fmt.group;
    const pc = fmt.paddedCols(d);
    const ng = pc / G;
    const mid: u8 = @intCast((fmt.levels - 1) / 2);
    var err: f64 = 0;
    var b0: usize = 0;
    var g: usize = 0;
    while (b0 < d) : ({
        b0 += G;
        g += 1;
    }) {
        const wd = @min(G, d - b0);
        for (0..rows) |r| @memcpy(t[r * G ..][0..wd], w[r * d + b0 ..][0..wd]);
        if (b0 > 0) la.gemm(rows, wd, b0, 1, e.ptr, d, c.ptr + b0, d, t.ptr, G);
        for (0..rows) |r| {
            var tmp: [256]u8 = undefined;
            var sc: [1]f16 = undefined;
            _ = quantize.rowCodes(fmt, .{ .imp = vjj2[b0..][0..wd] }, t[r * G ..][0..wd], tmp[0..G], &sc);
            scales[r * ng + g] = sc[0];
            @memset(codes[r * pc + b0 ..][0..G], mid);
        }
        // 16 rows at a time, transposed: each column's rounding and its updates are vectors
        var r0: usize = 0;
        while (r0 < rows) : (r0 += RB) err += columns(fmt, RB0(rows - r0), d, b0, wd, w[r0 * d ..], c, vjj2, e[r0 * d ..], t[r0 * G ..], codes[r0 * pc ..], scales[r0 * ng + g ..], ng);
    }
    return err;
}

const RB = 16;
const VR = @Vector(RB, f32);

fn RB0(n: usize) usize {
    return @min(RB, n);
}

/// Group columns [b0, b0 + wd) of nr <= 16 rows: round each column against its scale, then
/// carry the error into the group's later columns (t rows hold the updated weights).
fn columns(fmt: Format, nr: usize, d: usize, b0: usize, wd: usize, w: []const f32, c: []const f32, vjj2: []const f32, e: []f32, t: []const f32, codes: []u8, scales: []const f16, ng: usize) f64 {
    const G: usize = fmt.group;
    const pc = fmt.paddedCols(d);
    const lm1: VR = @splat(@floatFromInt(fmt.levels - 1));
    const half: VR = @splat(0.5);
    const zero: VR = @splat(0);
    var tt: [256][RB]f32 align(64) = undefined; // [column][row]
    var wv: [256][RB]f32 align(64) = undefined;
    var ev: [256][RB]f32 align(64) = undefined;
    var dfa: [RB]f32 = @splat(0);
    for (0..nr) |r| {
        dfa[r] = scales[r * ng];
        for (0..wd) |j| {
            tt[j][r] = t[r * G + j];
            wv[j][r] = w[r * d + b0 + j];
        }
    }
    for (nr..RB) |r| for (0..wd) |j| {
        tt[j][r] = 0;
        wv[j][r] = 0;
    };
    const df: VR = dfa;
    const inv = @select(f32, df != zero, @as(VR, @splat(1)) / df, zero);
    const midv: VR = @splat(@floatFromInt((fmt.levels - 1) / 2));
    var err: f32 = 0;
    for (0..wd) |j| {
        const tj: VR = tt[j];
        const cf = @min(@max(@round((tj * inv + lm1) * half), zero), lm1);
        const cq = @select(f32, df != zero, cf, midv);
        const q = df * (cq + cq - lm1);
        const ej: VR = @as(VR, wv[j]) - q;
        ev[j] = ej;
        const diff = tj - q;
        err += vjj2[b0 + j] * @reduce(.Add, diff * diff);
        tt[j] = cq; // the codes, for the write-back
        const cr = c[(b0 + j) * d + b0 ..];
        for (j + 1..wd) |k| tt[k] = @as(VR, tt[k]) + @as(VR, @splat(cr[k])) * ej;
    }
    for (0..nr) |r| for (0..wd) |j| {
        codes[r * pc + b0 + j] = @intFromFloat(tt[j][r]);
        e[r * d + b0 + j] = ev[j][r];
    };
    return err;
}

/// Output energy and error on samples: ||W X^T||^2 and ||E X^T||^2, xt [d x n].
pub fn outErr(rows: usize, d: usize, w: []const f32, e: []const f32, xt: []const f32, n: usize, buf: []f32) [2]f64 {
    var res: [2]f64 = .{ 0, 0 };
    if (n == 0) return res;
    var r0: usize = 0;
    while (r0 < rows) : (r0 += 64) {
        const m = @min(64, rows - r0);
        for ([_][]const f32{ w, e }, 0..) |src, k| {
            const y = buf[0 .. m * n];
            @memset(y, 0);
            la.gemm(m, n, d, 1, src.ptr + r0 * d, d, xt.ptr, n, y.ptr, n);
            for (y) |v| res[k] += v * v;
        }
    }
    return res;
}

/// Round to nearest with fitted scales weighted by imp (the imatrix quantizer); e = w - q.
pub fn rtn(fmt: Format, rows: usize, d: usize, w: []const f32, imp: ?[]const f32, e: []f32, codes: []u8, scales: []f16) void {
    const pc = fmt.paddedCols(d);
    const ng = pc / fmt.group;
    for (0..rows) |r| {
        const cr = codes[r * pc ..][0..pc];
        _ = quantize.rowCodes(fmt, .{ .imp = imp }, w[r * d ..][0..d], cr, scales[r * ng ..][0..ng]);
        for (0..d) |j| e[r * d + j] = w[r * d + j] - @as(f32, scales[r * ng + j / fmt.group]) * quantize.qval(cr[j], fmt.levels);
    }
}

test {
    _ = @import("gptq_test.zig");
}
