//! The q4g and q6g row quantizers: per group a signed f16 scale and codes in -8..7 (q4) or
//! -32..31 (q6), the scale searched to minimise the squared error (gpu.q4gRowBytes / q6gRowBytes
//! layouts; the kernels take code * scale as is). `hi` is the largest code: 7 or 31.
const std = @import("std");

const V = 8;
const Vf = @Vector(V, f32);

/// (sum w*q, sum q*q) of the codes round(w * inv) clamped to -hi-1..hi.
fn stats(ws: []const f32, inv: f32, hi: f32) [2]f32 {
    var swq: Vf = @splat(0);
    var sqq: Vf = @splat(0);
    const iv: Vf = @splat(inv);
    const lo: Vf = @splat(-hi - 1);
    const hv: Vf = @splat(hi);
    var i: usize = 0;
    while (i < ws.len) : (i += V) {
        const w: Vf = ws[i..][0..V].*;
        const q = @min(@max(@round(w * iv), lo), hv);
        swq += w * q;
        sqq += q * q;
    }
    return .{ @reduce(.Add, swq), @reduce(.Add, sqq) };
}

/// Squared error of scale `d` (an f16 value) with its codes in lo..hi, written to `q` when given.
fn errOf(ws: []const f32, d: f32, lo: f32, hi: f32, q: ?[]i8) f32 {
    const inv: f32 = if (d != 0) 1.0 / d else 0;
    var e: Vf = @splat(0);
    const iv: Vf = @splat(inv);
    const dv: Vf = @splat(d);
    const lov: Vf = @splat(lo);
    const hv: Vf = @splat(hi);
    var i: usize = 0;
    while (i < ws.len) : (i += V) {
        const w: Vf = ws[i..][0..V].*;
        const c = @min(@max(@round(w * iv), lov), hv);
        const r = w - c * dv;
        e += r * r;
        if (q) |o| {
            const ca: [V]f32 = c;
            for (0..V) |k| o[i + k] = @intFromFloat(ca[k]);
        }
    }
    return @reduce(.Add, e);
}

fn f16r(d: f32) f32 {
    const h: f16 = @floatCast(d);
    return h;
}

const ts = [_]f32{ 8, 7.5, 7, 6.5, 6, 5.5, 5, 4.5 }; // in eighths of the code range

/// The scale and codes of one group; returns the f16 scale. codes are in -hi-1..hi (-hi..hi when
/// the old max/hi scale is the best found, so the result is never worse than it).
fn group(ws: []const f32, q: []i8, hi: f32) f16 {
    var m: f32 = 0;
    for (ws) |v| {
        if (@abs(v) > @abs(m)) m = v;
    }
    if (m == 0) {
        @memset(q, 0);
        return 0;
    }
    const base = f16r(@abs(m) / hi);
    var best_d = base;
    var best_e = errOf(ws, base, -hi, hi, null);
    // coarse: the largest element lands on code -t or +t; keep the two best by LS error
    var cand: [2]f32 = .{ 0, 0 };
    var ce: [2]f32 = .{ std.math.inf(f32), std.math.inf(f32) };
    var w2: f32 = 0;
    for (ws) |v| w2 += v * v;
    for ([_]f32{ -1, 1 }) |o| for (ts) |t| {
        const inv = o * t * (hi + 1) / 8 / m;
        const s = stats(ws, inv, hi);
        if (s[1] == 0) continue;
        const e = w2 - s[0] * s[0] / s[1];
        const d = s[0] / s[1];
        if (e < ce[0]) {
            ce[1] = ce[0];
            cand[1] = cand[0];
            ce[0] = e;
            cand[0] = d;
        } else if (e < ce[1]) {
            ce[1] = e;
            cand[1] = d;
        }
    };
    for (cand) |c0| {
        if (c0 == 0) continue;
        var d = c0;
        for (0..4) |_| { // codes for d, then the least-squares scale for those codes
            const s = stats(ws, 1.0 / d, hi);
            if (s[1] == 0) break;
            const nd = s[0] / s[1];
            if (nd == d) break;
            d = nd;
        }
        const dh = f16r(d);
        if (dh == 0) continue;
        const e = errOf(ws, dh, -hi - 1, hi, null);
        if (e < best_e) {
            best_e = e;
            best_d = dh;
        }
    }
    _ = errOf(ws, best_d, if (best_d == base) -hi else -hi - 1, hi, q);
    return @floatCast(best_d);
}

pub fn quantRow(w: []const f32, out: []u8, gs: usize, rb: usize) void {
    const cols = w.len;
    std.debug.assert(cols % gs == 0 and gs % V == 0 and gs <= 256);
    std.debug.assert(out.len >= rb);
    const scales_at = cols / 2;
    var q: [256]i8 = undefined;
    var g: usize = 0;
    while (g * gs < cols) : (g += 1) {
        const sc = group(w[g * gs ..][0..gs], q[0..gs], 7);
        var j: usize = 0;
        while (j < gs) : (j += 8) {
            const off = (g * gs + j) / 2;
            for (0..4) |k| {
                const n0: u8 = @intCast(@as(i32, q[j + k]) + 8);
                const n1: u8 = @intCast(@as(i32, q[j + k + 4]) + 8);
                out[off + k] = n0 | (n1 << 4);
            }
        }
        std.mem.writeInt(u16, out[scales_at + 2 * g ..][0..2], @bitCast(sc), .little);
    }
    @memset(out[scales_at + 2 * (cols / gs) .. rb], 0);
}

/// quantRow for q6g rows (rb = gpu.q6gRowBytes): 6-bit two's complement codes, four to 3 bytes.
pub fn quantRow6(w: []const f32, out: []u8, gs: usize, rb: usize) void {
    const cols = w.len;
    std.debug.assert(cols % gs == 0 and gs % V == 0 and gs <= 256);
    std.debug.assert(out.len >= rb);
    const scales_at = cols / 4 * 3;
    var q: [256]i8 = undefined;
    var g: usize = 0;
    while (g * gs < cols) : (g += 1) {
        const sc = group(w[g * gs ..][0..gs], q[0..gs], 31);
        var j: usize = 0;
        while (j < gs) : (j += 4) {
            var v: u32 = 0;
            for (0..4) |k| v |= @as(u32, @as(u6, @bitCast(@as(i6, @intCast(q[j + k]))))) << @intCast(6 * k);
            const off = (g * gs + j) / 4 * 3;
            out[off] = @truncate(v);
            out[off + 1] = @truncate(v >> 8);
            out[off + 2] = @truncate(v >> 16);
        }
        std.mem.writeInt(u16, out[scales_at + 2 * g ..][0..2], @bitCast(sc), .little);
    }
    @memset(out[scales_at + 2 * (cols / gs) .. rb], 0);
}
