//! Long-context cost model (docs/35): bytes of each context component and the decode and
//! prefill attention terms at n tokens. Pure arithmetic; `zn bench long` measures the rates.
const std = @import("std");
const nvfp4 = @import("../kv/nvfp4.zig");
const fp8 = @import("../kv/fp8.zig");

pub const Shape = struct {
    layers: usize = 10, // attention layers
    nh: usize = 16,
    nkv: usize = 2,
    hd: usize = 256,
    ih: usize = 4,
    D: usize = 128,
    gsz: usize = 4,
    kb: usize = 512, // budget in groups

    pub fn groups(s: Shape, n: usize) usize {
        return n / s.gsz;
    }
};

pub const qwen4: Shape = .{};

/// Bytes at n tokens, all attention layers.
pub const Mem = struct {
    kv_bf16: u64, // host KV, BF16
    kv_nv4: u64, // host KV, NVFP4
    keys_f32: u64, // index keys (host: f32)
    keys_f8: u64, // index keys in FP8 (a mirror's option)
    mirror: u64, // full GPU mirror: BF16 K/V + f32 keys
    mirror_nv4: u64, // NVFP4 K/V + FP8 keys
    pf_kv: u64, // prefill's device K/V (BF16, the whole context)
};

pub fn mem(s: Shape, n: usize) Mem {
    const L: u64 = s.layers;
    const N: u64 = n;
    const ng: u64 = s.groups(n);
    const bf = 2 * s.nkv * s.hd * 2;
    const nv = 2 * s.nkv * nvfp4.rowBytes(s.hd);
    const k32 = 4 * s.D;
    const k8 = fp8.rowBytes(s.D);
    return .{
        .kv_bf16 = L * N * bf,
        .kv_nv4 = L * N * nv,
        .keys_f32 = L * ng * k32,
        .keys_f8 = L * ng * k8,
        .mirror = L * (N * bf + ng * k32),
        .mirror_nv4 = L * (N * nv + ng * k8),
        .pf_kv = L * N * bf,
    };
}

/// Where a decode token's attention runs.
pub const Where = enum {
    mirror, // all of it on the GPU
    keys, // index keys on the GPU (scan, top-k), attend on the CPU: a round trip a layer
    cpu,
};

/// Measured rates (zn bench long; RTX 3070 Ti, Ryzen 9700X, desktop loaded).
pub const Rates = struct {
    gpu_key_gbs: f64 = 400, // scan read rate, VRAM (f32 keys, score2)
    gpu_key8_gbs: f64 = 80, // FP8 keys (decoding bound)
    cpu_key_gbs: f64 = 30, // scan read rate, RAM, the pool
    gpu_topk_ns: f64 = 0.3, // a group (two levels)
    cpu_topk_ns: f64 = 1.2,
    gpu_attend_ms: f64 = 0.03, // a layer, budget-bound: no n term
    cpu_attend_ms: f64 = 0.3,
    trip_ms: f64 = 0.06, // keys: iq up, sel down, a sync
    rest_ms: f64 = 19, // the rest of a token (52 tok/s at short context)
};

pub const Split = struct {
    scan: f64,
    select: f64,
    attend: f64,
    rest: f64,
    pub fn total(x: Split) f64 {
        return x.scan + x.select + x.attend + x.rest;
    }
};

/// Decode ms a token at n tokens; f8: the GPU's keys in FP8.
pub fn decode(s: Shape, r: Rates, n: usize, w: Where, f8: bool) Split {
    const ng: f64 = @floatFromInt(s.groups(n));
    const L: f64 = @floatFromInt(s.layers);
    const sparse = s.groups(n) > s.kb;
    const k8 = f8 and w != .cpu;
    const kbytes: f64 = @floatFromInt(if (k8) fp8.rowBytes(s.D) else 4 * s.D);
    const gbs = if (w == .cpu) r.cpu_key_gbs else if (k8) r.gpu_key8_gbs else r.gpu_key_gbs;
    const scan = if (sparse) L * ng * kbytes / (gbs * 1e6) else 0;
    const tk = if (w == .cpu) r.cpu_topk_ns else r.gpu_topk_ns;
    const sel = if (sparse) L * ng * tk / 1e6 else 0;
    const att = L * (if (w == .mirror) r.gpu_attend_ms else r.cpu_attend_ms + if (w == .keys) r.trip_ms else 0);
    return .{ .scan = scan, .select = sel, .attend = att, .rest = r.rest_ms };
}

const t = std.testing;

test "bytes at 1M tokens: the components as docs/35 lists them" {
    const m = mem(qwen4, 1 << 20);
    const gib: u64 = 1 << 30;
    try t.expectEqual(@as(u64, 20 * gib), m.kv_bf16); // 20 KiB a token
    try t.expectEqual(@as(u64, 10 * (1 << 20) * 592), m.kv_nv4); // 5.78 GiB
    try t.expectEqual(@as(u64, 10 * (1 << 18) * 512), m.keys_f32); // 1.25 GiB
    try t.expectEqual(@as(u64, 10 * (1 << 18) * 132), m.keys_f8); // 0.32 GiB
    try t.expect(m.mirror > m.kv_bf16 and m.mirror_nv4 < m.mirror / 3);
}

test "decode: the scan grows with n, the attend does not; keys on the GPU beat the CPU" {
    const r: Rates = .{};
    const a = decode(qwen4, r, 1 << 17, .cpu, false);
    const b = decode(qwen4, r, 1 << 20, .cpu, false);
    try t.expectApproxEqRel(8 * a.scan, b.scan, 1e-3);
    try t.expectEqual(a.attend, b.attend);
    const k = decode(qwen4, r, 1 << 20, .keys, false);
    try t.expect(k.total() < b.total());
    try t.expect(decode(qwen4, r, 1 << 20, .keys, true).scan > 0);
    try t.expectEqual(@as(f64, 0), decode(qwen4, r, 2048, .cpu, false).scan); // under budget
}
