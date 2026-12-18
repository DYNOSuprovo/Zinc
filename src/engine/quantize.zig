//! Round-to-nearest with a fitted scale: for each clip in a small set, alternate code
//! assignment and the closed-form least-squares scale, keep the lowest error. With
//! importance (mean square of each input column), errors are weighted by it, so the fit
//! minimizes the error of the output rather than of the weights.
const std = @import("std");
const qmat = @import("qmat.zig");
const Format = qmat.Format;

pub const Options = struct {
    clips: []const f32 = &.{ 1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5 },
    refit_iters: u8 = 4,
    /// Per-column importance for the row being quantized (null: all equal).
    imp: ?[]const f32 = null,
};

/// Plain absmax rounding, as a baseline to measure against.
pub const rtn: Options = .{ .clips = &.{1.0}, .refit_iters = 0 };

/// Quantize `w` (one row) into `out` (fmt.rowBytes(w.len) bytes). Returns the squared error
/// (importance-weighted when opts.imp is set).
pub fn row(fmt: Format, opts: Options, w: []const f32, out: []u8) f64 {
    std.debug.assert(out.len == fmt.rowBytes(w.len));
    var codes: [256]u8 = undefined;
    var p: usize = 0;
    var col: usize = 0;
    var err: f64 = 0;
    while (col < w.len) : (col += fmt.group) {
        const n = @min(fmt.group, w.len - col);
        const imp = if (opts.imp) |m| m[col..][0..n] else null;
        const fit = group(fmt, opts, w[col..][0..n], imp, codes[0..fmt.group]);
        std.mem.writeInt(u16, out[p..][0..2], @bitCast(fit.d), .little);
        p += 2;
        for (0..fmt.group / qmat.block) |b| {
            qmat.packBlock(fmt.bits, codes[b * qmat.block ..][0..qmat.block], out[p..]);
            p += fmt.blockBytes();
        }
        err += fit.err;
    }
    return err;
}

const Fit = struct { d: f16, err: f64 };

/// q = 2c - (levels - 1), nearest to v / d.
pub fn code(v: f32, d: f32, levels: u16) u8 {
    const lm1: f32 = @floatFromInt(levels - 1);
    const c = @round((v / d + lm1) / 2.0);
    return @intFromFloat(std.math.clamp(c, 0.0, lm1));
}

pub fn qval(c: u8, levels: u16) f32 {
    return 2.0 * @as(f32, @floatFromInt(c)) - @as(f32, @floatFromInt(levels - 1));
}

fn group(fmt: Format, opts: Options, w: []const f32, imp: ?[]const f32, codes: []u8) Fit {
    if (w.len % 16 == 0) return groupVec(fmt, opts, w, imp, codes);
    const L = fmt.levels;
    @memset(codes, @intCast((L - 1) / 2));
    var amax: f32 = 0;
    for (w) |v| amax = @max(amax, @abs(v));
    if (amax == 0) return .{ .d = 0, .err = 0 };

    var best: Fit = .{ .d = 0, .err = std.math.inf(f64) };
    for (opts.clips) |clip| {
        var d = clip * amax / @as(f32, @floatFromInt(L - 1));
        for (0..opts.refit_iters) |_| {
            var num: f64 = 0;
            var den: f64 = 0;
            for (w, 0..) |v, j| {
                const q = qval(code(v, d, L), L);
                const k: f32 = if (imp) |m| m[j] else 1;
                num += k * v * q;
                den += k * q * q;
            }
            if (den == 0 or num <= 0) break;
            d = @floatCast(num / den);
        }
        const d16: f16 = @floatCast(d);
        const df: f32 = d16;
        if (df == 0) continue;
        var e: f64 = 0;
        for (w, 0..) |v, j| {
            const r = v - df * qval(code(v, df, L), L);
            e += (if (imp) |m| m[j] else 1) * r * r;
        }
        if (e < best.err) best = .{ .d = d16, .err = e };
    }
    const df: f32 = best.d;
    if (df == 0) { // scale underflowed f16: everything rounds to the middle code
        var e: f64 = 0;
        for (w, 0..) |v, j| e += (if (imp) |m| m[j] else 1) * v * v;
        return .{ .d = 0, .err = e };
    }
    for (w, codes[0..w.len]) |v, *c| c.* = code(v, df, L);
    return best;
}

/// Quantize `w` into codes (one per weight, padded to whole groups) and one scale per
/// group, w ~= d (2c - (levels - 1)). Returns the squared error (weighted if opts.imp).
pub fn rowCodes(fmt: Format, opts: Options, w: []const f32, codes: []u8, d: []f16) f64 {
    var err: f64 = 0;
    var g: usize = 0;
    var col: usize = 0;
    while (col < w.len) : ({
        col += fmt.group;
        g += 1;
    }) {
        const n = @min(fmt.group, w.len - col);
        const imp = if (opts.imp) |m| m[col..][0..n] else null;
        const fit = group(fmt, opts, w[col..][0..n], imp, codes[col..][0..fmt.group]);
        d[g] = fit.d;
        err += fit.err;
    }
    return err;
}

const V = @Vector(16, f32);

/// `group` 16 weights at a time (the same search; sums in a different order).
fn groupVec(fmt: Format, opts: Options, w: []const f32, imp: ?[]const f32, codes: []u8) Fit {
    const L = fmt.levels;
    const lm1: f32 = @floatFromInt(L - 1);
    const vl: V = @splat(lm1);
    const half: V = @splat(0.5);
    const zero: V = @splat(0);
    const n = w.len;
    @memset(codes, @intCast((L - 1) / 2));
    var vmax: V = zero;
    var i: usize = 0;
    while (i < n) : (i += 16) vmax = @max(vmax, @abs(@as(V, w[i..][0..16].*)));
    const amax = @reduce(.Max, vmax);
    if (amax == 0) return .{ .d = 0, .err = 0 };
    const Q = struct {
        // q = 2c - (L-1), c = round((v/d + L-1) / 2) clamped to the levels
        inline fn q(v: V, inv: V, l: V, h: V, z: V) V {
            const c = @min(@max(@round((v * inv + l) * h), z), l);
            return c + c - l;
        }
    };
    var best: Fit = .{ .d = 0, .err = std.math.inf(f64) };
    for (opts.clips) |clip| {
        var d = clip * amax / lm1;
        for (0..opts.refit_iters) |_| {
            const inv: V = @splat(1.0 / d);
            var num: V = zero;
            var den: V = zero;
            i = 0;
            while (i < n) : (i += 16) {
                const v: V = w[i..][0..16].*;
                const q = Q.q(v, inv, vl, half, zero);
                const k: V = if (imp) |m| m[i..][0..16].* else @splat(1);
                num += k * v * q;
                den += k * q * q;
            }
            const nf: f64 = @reduce(.Add, num);
            const df_: f64 = @reduce(.Add, den);
            if (df_ == 0 or nf <= 0) break;
            d = @floatCast(nf / df_);
        }
        const d16: f16 = @floatCast(d);
        const df: f32 = d16;
        if (df == 0) continue;
        const inv: V = @splat(1.0 / df);
        const dv: V = @splat(df);
        var e: V = zero;
        i = 0;
        while (i < n) : (i += 16) {
            const v: V = w[i..][0..16].*;
            const r = v - dv * Q.q(v, inv, vl, half, zero);
            const k: V = if (imp) |m| m[i..][0..16].* else @splat(1);
            e += k * r * r;
        }
        const ef: f64 = @reduce(.Add, e);
        if (ef < best.err) best = .{ .d = d16, .err = ef };
    }
    const df: f32 = best.d;
    if (df == 0) {
        var e: f64 = 0;
        for (w, 0..) |v, j| e += (if (imp) |m| m[j] else 1) * v * v;
        return .{ .d = 0, .err = e };
    }
    const inv: V = @splat(1.0 / df);
    i = 0;
    while (i < n) : (i += 16) {
        const v: V = w[i..][0..16].*;
        const c = @min(@max(@round((v * inv + vl) * half), zero), vl);
        const cu: @Vector(16, u8) = @intFromFloat(c);
        codes[i..][0..16].* = cu;
    }
    return best;
}
