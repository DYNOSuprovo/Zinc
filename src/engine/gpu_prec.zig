//! The precision each per-token matrix gets in VRAM when the trunk goes up as int8.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const Model = @import("model.zig").Model;
const Mat = @import("mat.zig").Mat;
const Hyper = @import("hyper.zig").Hyper;
const gpu_mod = @import("gpu.zig");
const Gpu = gpu_mod.Gpu;
const descr = @import("descr.zig");
const mv_spec = @import("mv_spec.zig");

/// router stays last (offload.n_classes).
pub const Class = enum { lm_head, mixer, hyper_down, hyper_up, hyper_inj, gdn_ab, gdn_qkv, gdn_z, gdn_out, attn, shared, ple, router };

/// q8: int8, a scale per 64, int8 activations. fine: int8, a scale per 2^fineGl(), float
/// activations. bf16: as stored.
pub const Prec = enum { q8, fine, bf16 };

/// Defaults of ZINC_GPU_EXACT and ZINC_GPU_FINE ("none" for neither). The model amplifies
/// errors in the GDN gates and the hyper-connections (real-model KL, 2026-12-07): the GDN a/b
/// gates and the HC mixer stay bf16 (they go up raw, so no trunk packing applies to them). The
/// hyper-connection down/up/inject matrices (335M of the 346M bf16 parameters) are int8: 2026-12-19,
/// +5.8% MTP speed, KL +0.0013, 128K needle recall unchanged. ZINC_GPU_EXACT=hyper,gdn_ab,mixer
/// restores them to bf16.
pub const default_exact = "gdn_ab,mixer";
pub const default_fine = "none";
/// When VRAM allows (gpu_opt.setup decides): all hyper and GDN matrices and the mixer bf16, a
/// superset of default_exact (it adds the GDN qkv/z/out); with the int8 trunk this brought the
/// KL vs bf16 from ~0.027 to ~0.0015 on the real model for +1.25 GiB.
pub const roomy_exact = "hyper,gdn,mixer";
pub var auto_exact: []const u8 = default_exact;

pub fn of(model: *const Model, m: Mat) Prec {
    const c = classOf(model, m) orelse return .q8;
    if (c == .router) return .bf16; // decides which experts run (docs/01 D7)
    if (inList(env("ZINC_GPU_EXACT", auto_exact), c)) return .bf16;
    if (inList(env("ZINC_GPU_FINE", default_fine), c)) return .fine;
    return .q8;
}

/// The classes `of` serves in bf16 / per-32 int8: the env's lists, else `default` / the default.
pub fn exactList(default: []const u8) []const u8 {
    return env("ZINC_GPU_EXACT", default);
}
pub fn fineList() []const u8 {
    return env("ZINC_GPU_FINE", default_fine);
}

/// log2 of the fine group: ZINC_GPU_FINE_GROUP=16|32|64, default 32.
pub fn fineGl() u8 {
    const v = std.mem.span(libc.getenv("ZINC_GPU_FINE_GROUP") orelse return 5);
    return if (std.mem.eql(u8, v, "16")) 4 else if (std.mem.eql(u8, v, "64")) 6 else 5;
}

fn env(name: [*:0]const u8, default: []const u8) []const u8 {
    return if (libc.getenv(name)) |v| std.mem.span(v) else default;
}

/// `list` names classes, or the groups hyper, gdn and gdn_rest (qkv, z, out).
pub fn inList(list: []const u8, c: Class) bool {
    const t = @tagName(c);
    var it = std.mem.splitScalar(u8, list, ',');
    while (it.next()) |x| {
        if (std.mem.eql(u8, x, t)) return true;
        if (std.mem.eql(u8, x, "hyper") and std.mem.startsWith(u8, t, "hyper_")) return true;
        if (std.mem.eql(u8, x, "gdn") and std.mem.startsWith(u8, t, "gdn_")) return true;
        if (std.mem.eql(u8, x, "gdn_rest") and (c == .gdn_qkv or c == .gdn_z or c == .gdn_out)) return true;
    }
    return false;
}

pub fn classOf(model: *const Model, m: Mat) ?Class {
    const p = m.data.ptr;
    if (p == model.lm_head.data.ptr) return .lm_head;
    if (p == model.mixer.down.data.ptr or p == model.mixer.up.data.ptr) return .mixer;
    for (model.layers) |*l| {
        for ([_]*const Hyper{ &l.attn_hc, &l.mlp_hc }) |h| {
            if (p == h.down.data.ptr) return .hyper_down;
            if (p == h.up.data.ptr) return .hyper_up;
            if (h.inject) |j| if (p == j.data.ptr) return .hyper_inj;
        }
        if (l.gdn) |g| {
            if (p == g.a.data.ptr or p == g.b.data.ptr) return .gdn_ab;
            if (p == g.qkv.data.ptr) return .gdn_qkv;
            if (p == g.z.data.ptr) return .gdn_z;
            if (p == g.out.data.ptr) return .gdn_out;
        }
        if (l.attn) |a| for ([_]Mat{ a.q, a.k, a.v, a.o, a.idx }) |x| if (p == x.data.ptr) return .attn;
        const mo = l.moe;
        if (p == mo.router.data.ptr or p == mo.sh_scale.data.ptr) return .router;
        for ([_]Mat{ mo.sh_gate, mo.sh_up, mo.sh_down }) |x| if (p == x.data.ptr) return .shared;
        if (l.ple) |q| if (p == q.key.data.ptr or p == q.value.data.ptr) return .ple;
    }
    return null;
}

/// ZINC_TRUNK_Q6=1 / ZINC_TRUNK_Q4=1 and usable: set once by gpu_opt.setup, before the plan.
/// With `mix` they say which packings occur (trunk_q4: some class is 4-bit, trunk_q6: some 6-bit).
pub var trunk_q6 = false;
pub var trunk_q4 = false;

/// What decides the GPU trunk's numbers, for the saved-state key: the packed-trunk flags, the
/// mix, the Q4_KEEP classes, the quantizer's version and the precision env switches. (auto_exact,
/// set from free VRAM, is left out: a key that moved with other programs' VRAM would drop states.)
pub fn tag() u64 {
    var h = std.hash.Wyhash.init(0x7a1c);
    h.update(&.{ @intFromBool(trunk_q4), @intFromBool(trunk_q6), @intFromBool(trunkQ4HypOn()), fineGl(), quant_version });
    h.update(std.mem.asBytes(&mixTag()));
    for ([_][*:0]const u8{ "ZINC_GPU_WEIGHTS", "ZINC_GPU_EXACT", "ZINC_GPU_FINE", "ZINC_GPU_ACT8", "ZINC_TRUNK_Q4_KEEP" }) |n| {
        h.update(std.mem.span(libc.getenv(n) orelse "\x00unset"));
        h.update("\x00");
    }
    return h.final();
}

/// Bump when the q4g/q6g quantizers change: saved states made from rows of the old rounding differ.
/// 1: max/7 and max/31 rounding (before the scale search); 2: the scale search (q4_quant.zig).
pub const quant_version: u8 = 2;

pub const n_classes = std.enums.values(Class).len;
pub const class_names = "lm_head, mixer, hyper_down, hyper_up, hyper_inj, gdn_ab, gdn_qkv, gdn_z, gdn_out, attn, shared, ple";

/// ZINC_TRUNK_MIX, parsed by gpu_opt.setup: bits (4, 6 or 8) per class, set once before the plan.
/// Null: the ZINC_TRUNK_Q4 / ZINC_TRUNK_Q6 presets decide (packBits).
pub var mix: ?[n_classes]u8 = null;

/// "attn=8,gdn=6,lm_head=6": bits per class or group (inList names), a later entry over an
/// earlier; classes not named stay 8.
pub fn parseMix(s: []const u8) error{BadMix}![n_classes]u8 {
    var t: [n_classes]u8 = @splat(8);
    var it = std.mem.splitScalar(u8, s, ',');
    while (it.next()) |e| {
        const eq = std.mem.indexOfScalar(u8, e, '=') orelse return error.BadMix;
        const bits: u8 = if (std.mem.eql(u8, e[eq + 1 ..], "4")) 4 else if (std.mem.eql(u8, e[eq + 1 ..], "6")) 6 else if (std.mem.eql(u8, e[eq + 1 ..], "8")) 8 else return error.BadMix;
        var any = false;
        for (std.enums.values(Class)) |c| if (inList(e[0..eq], c)) {
            t[@backingInt(c)] = bits;
            any = true;
        };
        if (!any) return error.BadMix;
    }
    return t;
}

/// The mix for the saved-state key (0 without one): a different mix is a different trunk.
pub fn mixTag() u64 {
    const t = mix orelse return 0;
    return std.hash.Wyhash.hash(0x6d1c, &t);
}

/// Hyper-connections, GDN gates and mixer.up: never 4-bit (they amplify errors), 6-bit or int8.
fn sensitive(model: *const Model, m: Mat, c: Class) bool {
    return c == .hyper_down or c == .hyper_up or c == .hyper_inj or c == .gdn_ab or m.data.ptr == model.mixer.up.data.ptr;
}

/// The one rule: bits per weight (4, 6 or 8 = int8) `m` is stored with in a packed trunk, by
/// class. The plan, the upload, the sizes and the kernel dispatch all follow it (packFor).
/// Without a mix: ZINC_TRUNK_Q4 packs all 4-bit but the sensitive ones (int8, or 6 with
/// ZINC_TRUNK_Q4_HYP=1) and the ZINC_TRUNK_Q4_KEEP classes (int8); ZINC_TRUNK_Q6 packs all 6-bit.
pub fn packBits(model: *const Model, m: Mat) u8 {
    if (!Gpu.q8Ok(m)) return 8;
    const c = classOf(model, m) orelse return 8;
    if (c == .router) return 8;
    var b: u8 = 8;
    if (mix) |t| {
        b = t[@backingInt(c)];
        if (b == 4 and sensitive(model, m, c)) b = 8;
    } else if (trunk_q4) {
        b = if (inList(env("ZINC_TRUNK_Q4_KEEP", ""), c)) 8 else if (sensitive(model, m, c)) (if (trunkQ4HypOn()) @as(u8, 6) else 8) else 4;
    } else if (trunk_q6) b = 6;
    return b;
}

/// The packing `m` goes up with: its bits, if its model has the kernels (q4Role, q6Role).
pub fn packFor(model: *const Model, m: Mat) Pack {
    return switch (packBits(model, m)) {
        4 => if (q4Role(model, m)) .q4 else .q8,
        6 => if (q6Role(model, m)) .q6 else .q8,
        else => .q8,
    };
}

/// Whether `m`, were it stored as int8 per 64, could go up as q6 (Gpu.uploadQ6Many): its
/// model has the specialized kernels (so every one-row matvec on it has an mvs_q6q8 kernel for
/// its width) and no fused kernel reads it as int8 (q6Excluded). Whether it does is packBits'.
pub fn q6Role(model: *const Model, m: Mat) bool {
    if (!Gpu.q8Ok(m)) return false;
    if (!q6_test_any and (mv_spec.choices(.q6q8, m.cols).len == 0 or descr.match(&model.cfg) == null)) return false;
    return !q6Excluded(model, m);
}

/// Whether `m`, were it stored as int8 per 64, could go up as 4-bit q4g64 (Gpu.uploadQ4Many).
/// Excludes precision-sensitive hyper-connections, GDN gates, routers, and fused int8 matrices.
pub fn q4Role(model: *const Model, m: Mat) bool {
    if (!Gpu.q8Ok(m)) return false;
    if (!q6_test_any and (mv_spec.choices(.q4q8, m.cols).len == 0 or descr.match(&model.cfg) == null)) return false;
    return !q4Excluded(model, m);
}

/// Tests: the tiny model has no descriptor and no model widths; q6Role skips those two checks.
pub var q6_test_any = false;

/// Whether ZINC_TRUNK_Q4=1 also packs hyper/gdn_ab/mixer.up as q6 (opt-in via ZINC_TRUNK_Q4_HYP=1;
/// default off keeps hyper/GDN gates at q8 to preserve 32K multi-hop recall).
pub fn trunkQ4HypOn() bool {
    return if (libc.getenv("ZINC_TRUNK_Q4_HYP")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
}

/// Matrices excluded from 6-bit trunk: routers (bf16) and those outside the plan's classes.
pub fn q6Excluded(model: *const Model, m: Mat) bool {
    const c = classOf(model, m) orelse return true;
    return c == .router;
}

/// Matrices excluded from 4-bit trunk: precision-sensitive hyper-connections, gdn_ab, and routers,
/// and without a mix the classes named in ZINC_TRUNK_Q4_KEEP (inList names; default none).
pub fn q4Excluded(model: *const Model, m: Mat) bool {
    if (q6Excluded(model, m)) return true;
    const c = classOf(model, m) orelse return true;
    if (mix == null and inList(env("ZINC_TRUNK_Q4_KEEP", ""), c)) return true; // sweeps: these classes stay int8 (a mix says it itself)
    return sensitive(model, m, c);
}

/// VRAM bytes of `m` as int8 per 64, fine int8 and bf16. With trunk_q6/q4, `q8` is its packed
/// size where it goes up packed (offload.kindOf), so the plan sees the VRAM that frees.
pub const Sizes = struct { q8: u64 = 0, fine: u64 = 0, bf16: u64 = 0 };

pub fn sizes(m: Mat) Sizes {
    return sizesFor(m, false);
}

pub fn sizesFor(m: Mat, q6: bool) Sizes {
    return sizesForPack(m, if (q6) .q6 else .q8);
}

pub const Pack = enum { q8, q6, q4 };

pub fn sizesForPack(m: Mat, pack: Pack) Sizes {
    if (!Gpu.q8Ok(m)) return .{ .q8 = m.data.len, .fine = m.data.len, .bf16 = m.data.len };
    const rb = switch (pack) {
        .q8 => Gpu.q8RowBytes(m.cols),
        .q6 => gpu_mod.q6gRowBytes(m.cols, 64),
        .q4 => gpu_mod.q4gRowBytes(m.cols, 64),
    };
    return .{ .q8 = m.rows * rb, .fine = m.rows * Gpu.q8gRowBytes(m.cols, fineGl()), .bf16 = m.rows * m.cols * 2 };
}

test "class lists: names, groups and none" {
    try std.testing.expect(inList("gdn", .gdn_ab) and inList("gdn_rest", .gdn_z) and !inList("gdn_rest", .gdn_ab));
    try std.testing.expect(inList("attn,hyper", .hyper_inj) and !inList("none", .hyper_up) and !inList("", .attn));
    try std.testing.expect(inList(default_exact, .gdn_ab) and inList(default_exact, .mixer) and !inList(default_exact, .hyper_inj) and !inList(default_exact, .hyper_down) and !inList(default_exact, .gdn_qkv) and !inList(default_exact, .attn) and inList(roomy_exact, .gdn_out) and !inList(default_fine, .hyper_down));
}
