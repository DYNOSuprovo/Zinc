//! Where the weights and caches go, decided once from free VRAM, free RAM and the model's
//! sizes. VRAM, in order: the int8 trunk, the GPU attention mirror for 16K tokens, the
//! trunk's upgrade (bf16 > tiered > int8; real-model KL vs bf16 ~0.001 / 0.0167 / 0.027),
//! the MTP head's matrices and mirror (asked for: they take mirror tokens), the mirror for
//! the rest of the working context, the head's experts, then the experts: the cache up
//! to cache_first slots a layer, past that whole layers resident. RAM: the experts' copy, the session slots, the PLE cache.
//! --ctx is a cap, not a reservation: everything is sized for min(ctx, working).
const std = @import("std");

pub const Tier = enum { int8, tiered, bf16 };
const MiB = 1 << 20;
const GiB = 1 << 30;

/// VRAM kept free for the desktop and scratch (above offload's 512 MB upload reserve).
pub const headroom: u64 = 700 * MiB;
/// RAM kept free for the rest of the system.
pub const ram_margin: u64 = 4 * GiB;
/// Free RAM the experts' copy leaves. Smaller than ram_margin: file-mapped experts in use
/// take the same RAM as page cache, and the copy drops the file's cached pages as it goes.
pub const copy_margin: u64 = 2 * GiB;
/// Fewer expert-cache slots a layer than this serve too little to pay (3-4 measured no
/// speedup with the old LRU, docs/21; `zn bench xcache` puts 8 at ~20% of expert uses).
pub const min_slots = 8;
/// Slots a layer the cache fills before whole layers go resident: a layer's last experts
/// serve little (docs/09: the busiest 25% take 81% of a document's choices), while a
/// resident layer also skips its CPU handoff.
pub const cache_first = 96;

/// Whole resident layers for `slots` expert slots of VRAM (the rest is the cache).
pub fn residentFor(slots: u64, layers: usize, experts: usize, first: usize) usize {
    if (slots >= layers * experts) return layers;
    const cf = @min(first, experts - 1);
    if (slots <= cf * layers) return 0;
    return @intCast(@min(layers, (slots - cf * layers) / (experts - cf)));
}
/// Context the attention mirror gets before the trunk goes above int8.
pub const mirror_first = 16384;
/// Context the plan sizes for when --ctx is larger: longer conversations put mirror layers
/// on the CPU (attn_fit) and their KV grows in pages as it goes.
pub const working = 32768;

pub const Sizes = struct {
    trunk: [3]u64, // VRAM by Tier
    mirror_tok: u64, // attention mirror bytes a token, all attention layers
    mirror_align: usize = 8, // the mirror's capacity rounds up to this many tokens
    mtp_dense: u64, // the MTP head's int8 matrices
    mtp_tok: u64, // its one-layer mirror a token
    mtp_experts: u64 = 0, // its routed experts as one resident layer (mtp_x.zig)
    slot: u64, // an expert in the VRAM cache
    layers: usize,
    experts: usize,
    experts_file: u64,
    conv_tok: u64, // a conversation's RAM a token (KV)
    conv_fixed: u64, // and its recurrent state (twice)
};

/// Qwen4-35B-A3B from real-model runs: trunk 4.31 GiB bf16 / 3.46 tiered / 2.21 int8;
/// 10 attention layers of 2 KV heads x 256 (BF16) plus index keys (128 dims a 4-token
/// group, assumed); 40 layers x 256 experts of 1,359,872 B in VRAM (BP3/Q4 tiles); 12.97 GiB of
/// bitplane experts; ~60 MiB of GDN state.
pub const qwen4: Sizes = .{
    .trunk = .{ 2263 * MiB, 3543 * MiB, 4413 * MiB },
    .mirror_tok = 10 * (2048 + 128),
    .mirror_align = 32,
    .mtp_dense = 70 * MiB + 66 * MiB, // + the 32K draft vocabulary's lm_head rows
    .mtp_tok = 2048 + 128,
    .mtp_experts = 256 * 1_622_016,
    .slot = 1_359_872,
    .layers = 40,
    .experts = 256,
    .experts_file = 13281 * MiB,
    .conv_tok = 10 * 2048,
    .conv_fixed = 120 * MiB,
};

pub const Want = struct {
    ctx: usize = 1 << 20,
    sessions: usize = 1,
    mtp: bool = false,
    dflash: u64 = 0, // the DFlash2 drafter's int8 VRAM (gen --dflash; 0: none)
    dflash_bf16: u64 = 0, // the same drafter in BF16 (0: unavailable or disabled)
    gpu_attn: bool = true,
    trunk: enum { auto, bf16, q8 } = .auto, // ZINC_GPU_WEIGHTS
    xcache_mb: ?u64 = null, // ZINC_XCACHE_MB pins it
    xres_layers: ?usize = null, // ZINC_XRES_LAYERS pins it
    experts_ram: ?bool = null, // ZINC_EXPERTS_RAM
    ple: u64 = 0, // what the PLE cache would hold (0: none)
    need: ?usize = null, // the context this run can reach (gen): the mirror past it goes to experts

    pub fn fromEnv(w: Want) Want {
        var o = w;
        if (env("ZINC_GPU_WEIGHTS")) |v| o.trunk = if (std.mem.eql(u8, v, "bf16")) .bf16 else if (std.mem.eql(u8, v, "q8")) .q8 else .auto;
        if (env("ZINC_XCACHE_MB")) |v| o.xcache_mb = std.fmt.parseInt(u64, v, 10) catch 0;
        if (env("ZINC_XRES_LAYERS")) |v| o.xres_layers = std.fmt.parseInt(usize, v, 10) catch 0;
        if (env("ZINC_EXPERTS_RAM")) |v| o.experts_ram = !std.mem.eql(u8, v, "0");
        if (env("ZINC_GPU_ATTN")) |v| o.gpu_attn = !std.mem.eql(u8, v, "0");
        return o;
    }
};

fn env(name: [*:0]const u8) ?[]const u8 {
    return if (std.c.getenv(name)) |v| std.mem.span(v) else null;
}

pub const Plan = struct {
    vram: ?u64 = null, // free at planning; null: no GPU
    ram: ?u64 = null, // null: unknown
    tier: Tier = .int8,
    trunk_bytes: u64 = 0,
    trunk_fits: bool = true,
    attn_cap: usize = 0, // tokens the mirror may hold
    attn_bytes: u64 = 0,
    attn_full: bool = false, // covers the working context
    ctx: usize = 0, // the cap (--ctx)
    mtp_bytes: u64 = 0, // the head's matrices and mirror, and its experts if mtp_x
    mtp_x: bool = false, // the head's experts in VRAM (drafts never wait on the CPU)
    dflash_bytes: u64 = 0, // the DFlash2 drafter's (0: none, or no room)
    dflash_bf16: bool = false, // its weights in BF16 (else int8)
    dflash_bf16_kept_int8: bool = false, // BF16 fit, but would have left no experts in VRAM
    mtp_cap: usize = 0, // tokens the head's mirror holds (its own, not attn_cap)
    xres_layers: usize = 0, // layers with every expert in VRAM (no CPU experts)
    xres_bytes: u64 = 0,
    xcache_mb: u64 = 0,
    xcache_slots: usize = 0, // a layer
    xcache_pinned: bool = false,
    experts_ram: bool = false,
    session_bytes: u64 = 0,
    ple_bytes: u64 = 0,
    experts_tier: u64 = 0, // not all in RAM: bytes of the hottest experts kept (xtier.zig)
    experts_bytes: u64 = 0, // the experts file
};

/// The mirror's capacity once it holds `n` tokens (attn_dev's growth rule).
pub fn mirrorCap(n: usize, al: usize) usize {
    return std.mem.alignForward(usize, n + @max(1024, n / 4), al);
}

pub fn plan(z: Sizes, free_vram: ?u64, free_ram: ?u64, w: Want) Plan {
    var p: Plan = .{ .vram = free_vram, .ram = free_ram, .ctx = w.ctx };
    if (free_vram) |v| vram(&p, z, v, w);
    if (free_ram) |r| ram(&p, z, r, w);
    return p;
}

fn vram(p: *Plan, z: Sizes, v: u64, w: Want) void {
    // the mirror for the first 16K tokens comes before the trunk's upgrade (CPU attention
    // at 8K measured 37 tok/s against 50 on the GPU), the rest of the context after it
    const mirror = w.gpu_attn and z.mirror_tok > 0;
    const ctx = @min(w.ctx, working);
    const first: u64 = if (mirror) mirrorCap(@min(ctx, mirror_first), z.mirror_align) * z.mirror_tok else 0;
    const fits = struct {
        fn f(trunk: u64, more: u64, free: u64) bool {
            return trunk + headroom + more <= free;
        }
    }.f;
    p.tier = switch (w.trunk) {
        .bf16 => .bf16,
        .q8 => if (fits(z.trunk[1], first, v)) .tiered else .int8,
        .auto => .int8,
    };
    p.trunk_bytes = z.trunk[@backingInt(p.tier)];
    p.trunk_fits = p.trunk_bytes + headroom <= v;
    var left = v -| (p.trunk_bytes + headroom);
    // the MTP head's matrices and mirror before the main mirror, even short of 16K tokens:
    // drafting on the host measured 9.12 ms a draft on 8 GB (half a plain step)
    const mtp_m: u64 = z.mtp_dense + mirrorCap(ctx, z.mirror_align) * z.mtp_tok;
    if (w.mtp and mtp_m <= left) {
        p.mtp_bytes = mtp_m;
        p.mtp_cap = mirrorCap(ctx, z.mirror_align);
        left -= mtp_m;
    }
    if (mirror) {
        const full = mirrorCap(@min(ctx, w.need orelse ctx), z.mirror_align);
        p.attn_cap = @min(full, std.mem.alignBackward(usize, @intCast(left / z.mirror_tok), z.mirror_align));
        p.attn_full = p.attn_cap == full;
        p.attn_bytes = p.attn_cap * z.mirror_tok;
        left -= p.attn_bytes;
    }
    if (p.mtp_bytes > 0 and z.mtp_experts > 0 and z.mtp_experts <= left) {
        p.mtp_bytes += z.mtp_experts;
        p.mtp_x = true;
        left -= z.mtp_experts;
    }
    if (w.dflash_bf16 > 0 and w.dflash_bf16 <= left) {
        // BF16 only spends what is left after the trunk, mirror and MTP head; if it
        // would leave no experts in VRAM (cache slot or resident layer) where int8 keeps
        // some, int8 wins.
        const bf = split(z, left - w.dflash_bf16, w);
        const int8 = if (w.dflash > 0 and w.dflash <= left) split(z, left - w.dflash, w) else null;
        if (int8) |i| {
            if ((i.slots > 0 or i.layers > 0) and bf.slots == 0 and bf.layers == 0) p.dflash_bf16_kept_int8 = true;
        }
        if (!p.dflash_bf16_kept_int8) {
            p.dflash_bytes = w.dflash_bf16;
            p.dflash_bf16 = true;
            left -= w.dflash_bf16;
        }
    }
    if (p.dflash_bytes == 0 and w.dflash > 0 and w.dflash <= left) {
        p.dflash_bytes = w.dflash;
        left -= w.dflash;
    }
    const e = split(z, left, w);
    p.xres_layers = e.layers;
    p.xres_bytes = e.layers * z.slot * z.experts;
    p.xcache_mb = e.cache_mb;
    p.xcache_slots = e.slots;
    p.xcache_pinned = w.xcache_mb != null;
}

/// What `split` gets out of `v` bytes of VRAM after the plan's fixed parts (the admin cap).
pub fn adaptRoom(p: Plan, v: u64) u64 {
    return v -| (p.trunk_bytes + headroom + p.attn_bytes + p.mtp_bytes + p.dflash_bytes);
}

pub const Split = struct { layers: usize = 0, cache_mb: u64 = 0, slots: usize = 0 };

/// `left` bytes between resident layers and the cache's slots (the startup plan, and
/// xadapt.zig as VRAM comes and goes): the cache first (the busiest experts of every
/// layer), whole layers past cache_first.
pub fn split(z: Sizes, left_: u64, w: Want) Split {
    var left = left_;
    var r: Split = .{};
    const per = z.slot * z.experts;
    var auto_res = if (per == 0 or w.xcache_mb != null) 0 else @min(left / per, residentFor(left / @max(1, z.slot), z.layers, z.experts, cache_first));
    // the cache goes in 256 MB steps: a layer back to it while that leaves it under cache_first a layer
    while (auto_res > 0 and auto_res < z.layers) : (auto_res -= 1) {
        const rest = z.layers - auto_res;
        const mb = @min(left - auto_res * per, z.slot * rest * z.experts) / MiB / 256 * 256;
        if (mb * MiB / z.slot / rest >= @min(cache_first, z.experts - 1)) break;
    }
    r.layers = @min(z.layers, w.xres_layers orelse auto_res);
    left -|= r.layers * per;
    if (w.xcache_mb) |mb| {
        r.cache_mb = mb;
    } else {
        const rest = z.layers - r.layers;
        const mb = @min(left, z.slot * rest * z.experts) / MiB / 256 * 256;
        const slots = if (z.slot == 0 or rest == 0) 0 else mb * MiB / z.slot / rest;
        r.cache_mb = if (slots >= min_slots) mb else 0;
        // too little for a cache: whole layers, if one fits
        if (r.cache_mb == 0 and r.layers == 0 and w.xres_layers == null and per > 0) r.layers = @min(z.layers, left / per);
    }
    if (z.slot > 0 and z.layers > r.layers) r.slots = @intCast(@min(z.experts, r.cache_mb * MiB / z.slot / (z.layers - r.layers)));
    return r;
}

fn ram(p: *Plan, z: Sizes, r: u64, w: Want) void {
    p.experts_ram = w.experts_ram orelse (z.experts_file > 0 and z.experts_file + copy_margin <= r + ram_slack);
    const one = @min(w.ctx, working) * z.conv_tok + z.conv_fixed;
    p.experts_bytes = z.experts_file;
    if (!p.experts_ram and w.experts_ram == null) p.experts_tier = @import("xtier_plan.zig").tierBytes(z.experts_file, r, one);
    const left = r -| ram_margin -| (if (p.experts_ram) z.experts_file else p.experts_tier);
    // half the spare RAM, at least one working conversation, at most n of --ctx
    const most = (w.ctx * z.conv_tok + z.conv_fixed) * @max(1, w.sessions);
    p.session_bytes = std.math.clamp(left / 2, one, @max(one, most));
    p.ple_bytes = @min(w.ple, left -| p.session_bytes);
}

/// The one startup line.
pub fn format(p: Plan, out: *std.Io.Writer) !void {
    try out.writeAll("zn: plan:");
    if (p.vram) |v| {
        try out.print(" VRAM {d:.1} GiB free: trunk {t} {d:.2} GiB{s}", .{ gib(v), p.tier, gib(p.trunk_bytes), if (p.trunk_fits) "" else " (does not all fit)" });
        if (p.attn_cap == 0) try out.writeAll(", attention on the CPU") else try out.print(", attention mirror {d}K tokens {d:.2} GiB{s}", .{ p.attn_cap / 1024, gib(p.attn_bytes), if (p.attn_full) "" else " (short of the working context)" });
        if (p.attn_cap > 0 and p.ctx > p.attn_cap) try out.print(" (longer: fewer layers on the GPU, then the CPU, up to {d}K)", .{p.ctx / 1024});
        if (p.mtp_bytes > 0) try out.print(", MTP {d:.2} GiB{s}", .{ gib(p.mtp_bytes), if (p.mtp_x) " (its experts too)" else "" });
        if (p.dflash_bytes > 0) {
            try out.print(", DFlash2 drafter {d:.2} GiB ({s})", .{ gib(p.dflash_bytes), if (p.dflash_bf16) "BF16" else "int8" });
            if (p.dflash_bf16_kept_int8) try out.writeAll(" (BF16 would leave no experts in VRAM)");
        }
        if (p.xres_layers > 0) try out.print(", experts of {d} layer{s} resident {d:.2} GiB", .{ p.xres_layers, if (p.xres_layers == 1) "" else "s", gib(p.xres_bytes) });
        if (p.xcache_mb == 0) try out.writeAll(", no expert cache") else try out.print(", expert cache {d} MB ({d} a layer){s}", .{ p.xcache_mb, p.xcache_slots, if (p.xcache_pinned) " pinned" else "" });
        try out.writeAll(";");
    }
    if (p.ram) |r| {
        try out.print(" RAM {d:.1} GiB free: experts {s}", .{ gib(r), if (p.experts_ram) "in RAM" else "file-mapped" });
        if (p.experts_tier > 0) try @import("xtier_plan.zig").formatTier(p.experts_tier, p.experts_bytes, out);
        try out.print(", sessions {d:.2} GiB", .{gib(p.session_bytes)});
        if (p.ple_bytes > 0) try out.print(", PLE cache {d:.2} GiB", .{gib(p.ple_bytes)});
    }
    try out.writeAll("\n");
}

fn gib(b: u64) f64 {
    return @as(f64, @floatFromInt(b)) / GiB;
}

// Live state: the startup plan and what the engine's hooks read.
pub var current: ?Plan = null;
/// Startup knobs set by serve/gen before loading.
pub var want: Want = .{};
/// Free RAM before the experts were attached (load.zig records it).
pub var ram_free: ?u64 = null;
/// Swap the experts' copy may push cold pages of other programs to: min(SwapFree,
/// MemTotal/8) (load.zig). The copy itself can be swapped under extreme pressure.
pub var ram_slack: u64 = 0;
/// Bytes of the attached experts file (load.zig).
pub var experts_file: u64 = 0;
/// The MTP head's (or DFlash2 drafter's) VRAM until it is uploaded (the cache must leave it room).
pub var mtp_pending: u64 = 0;
/// VRAM the MTP head waits for to take its experts back (xadapt's reserve: the cache shrinks).
pub var mtp_want: std.atomic.Value(u64) = .init(0);

/// "12G", "512M", "4096" (MiB) to bytes.
pub fn parseSize(s: []const u8) ?u64 {
    if (s.len == 0) return null;
    const unit: f64 = switch (s[s.len - 1]) {
        'G', 'g' => GiB,
        'M', 'm' => MiB,
        else => 0,
    };
    const num = if (unit == 0) s else s[0 .. s.len - 1];
    const f = std.fmt.parseFloat(f64, num) catch return null;
    const bytes = f * (if (unit == 0) MiB else unit);
    // (written so that NaN fails too; the whole range of u64 fits, not just 2^50 of the unit)
    if (!(f >= 0 and bytes < 0x1p64)) return null;
    return @intFromFloat(bytes);
}

const t = std.testing;

// The two machines' free figures are assumptions: the owner's 8 GB 3070 Ti less ~3.5 GB of
// desktop and the CUDA context; the collaborator's 16 GB 4070 Ti Super less ~1.2 GiB.
const owner_vram = 4400 * MiB;
const collab_vram = 14848 * MiB;

test "owner: int8 trunk, the whole mirror, a small expert cache; experts copied" {
    const p = plan(qwen4, owner_vram, 20 * GiB, .{ .sessions = 3 });
    // tiered (3.46 GiB) leaves no room for 16K tokens of mirror: int8 keeps attention on the GPU
    try t.expectEqual(Tier.int8, p.tier);
    try t.expect(p.attn_full);
    // asked for q8, with a context of 4K: tiered fits beside its mirror
    const s = plan(qwen4, owner_vram, null, .{ .ctx = 4096, .trunk = .q8 });
    try t.expect(s.tier == .tiered and s.attn_full);
    try t.expect(p.xcache_mb == 512 and p.xcache_slots == 9 and p.xres_layers == 0);
    try t.expect(p.experts_ram);
    const one = 32768 * qwen4.conv_tok + qwen4.conv_fixed;
    try t.expect(p.session_bytes > one and p.session_bytes < 3 * one); // half the spare RAM
    // a busy day: 12 GiB free and no swap, the experts stay file-mapped
    try t.expect(!plan(qwen4, owner_vram, 12 * GiB, .{}).experts_ram);
}

test "experts copy: 12 GiB free on a 30 GiB box with swap still copies" {
    defer ram_slack = 0;
    ram_slack = @min(30 * GiB, 30 * GiB / 8); // SwapFree, MemTotal/8
    try t.expect(plan(qwen4, owner_vram, 12 * GiB, .{}).experts_ram);
    try t.expect(!plan(qwen4, owner_vram, 10 * GiB, .{}).experts_ram);
    ram_slack = 0;
    try t.expect(plan(qwen4, owner_vram, 15 * GiB, .{}).experts_ram); // 12.97 + 2 GiB
}

test "collaborator: int8 trunk, full mirror, MTP, ~25 layers resident and a cache" {
    const p = plan(qwen4, collab_vram, 55 * GiB, .{ .ctx = 32768, .sessions = 3, .mtp = true, .ple = 19 * GiB });
    try t.expectEqual(Tier.int8, p.tier);
    try t.expect(p.attn_full and p.mtp_bytes > 0 and p.mtp_x); // the head's experts too
    // 8 GB (owner): the full mirror first leaves no room for them
    const o = plan(qwen4, owner_vram, null, .{ .ctx = 32768, .mtp = true });
    try t.expect(!o.mtp_x);
    // ... but its matrices and mirror are on the GPU (not drafting on the host), the
    // main mirror still whole
    try t.expect(o.mtp_bytes > 0 and o.attn_full);
    // the runner's 8 GB card (5.7 GiB free, the bf16 trunk): the head first, the mirror
    // after it (here still past 16K tokens), the trunk stays bf16
    const r = plan(qwen4, 5700 * MiB, null, .{ .ctx = 32768, .mtp = true });
    try t.expect(r.mtp_bytes > 0 and r.attn_cap >= mirror_first); // (main's int8 default: the trunk is int8 here)
    // less: the head before the mirror's 16K, the trunk not lowered for it
    const s = plan(qwen4, 3400 * MiB, null, .{ .ctx = 32768, .mtp = true }); // (int8 trunk on main: a smaller card)
    try t.expect(s.tier == .int8 and s.mtp_bytes > 0 and s.attn_cap > 8192 and s.attn_cap < mirror_first);
    try t.expect(s.mtp_cap == mirrorCap(32768, qwen4.mirror_align)); // its mirror: the working context
    try t.expectEqual(s.tier, plan(qwen4, 3400 * MiB, null, .{ .ctx = 32768 }).tier);
    // past cache_first slots a layer, whole layers (332 MiB of BP3/Q4 tiles) go resident
    try t.expect(p.xres_layers >= 23 and p.xres_layers <= 27 and p.xcache_slots + 8 >= cache_first); // (256 MB steps)
    const used = p.trunk_bytes + headroom + p.attn_bytes + p.mtp_bytes + p.xres_bytes + p.xcache_mb * MiB;
    try t.expect(used <= collab_vram);
    // with resident layers off, the cache takes it: several GB (the old 3072 MB cap gave 49)
    const q = plan(qwen4, collab_vram, null, .{ .mtp = true, .xres_layers = 0 });
    try t.expect(q.xcache_mb >= 8 * 1024 and q.xcache_mb % 256 == 0);
    try t.expect(q.xcache_slots > 128 and q.xcache_slots < 256);
    try t.expect(p.experts_ram and p.session_bytes == 3 * (32768 * qwen4.conv_tok + qwen4.conv_fixed));
    try t.expectEqual(@as(u64, 19 * GiB), p.ple_bytes);
}

test "overrides: forced trunk, pinned cache, CPU attention, no GPU" {
    const f = plan(qwen4, owner_vram, null, .{ .trunk = .bf16, .xcache_mb = 512, .gpu_attn = false });
    try t.expect(f.tier == .bf16 and !f.trunk_fits and f.attn_cap == 0 and f.xcache_mb == 512 and f.xcache_pinned);
    try t.expectEqual(Tier.tiered, plan(qwen4, collab_vram, null, .{ .trunk = .q8 }).tier);
    try t.expectEqual(Tier.int8, plan(qwen4, 3 * GiB, null, .{}).tier);
    const c = plan(qwen4, null, 50 * GiB, .{});
    try t.expect(c.vram == null and c.experts_ram);
    // resident layers and the cache never take the trunk's or the mirror's room
    const big = plan(qwen4, 24 * GiB, null, .{ .ctx = 1 << 18 });
    try t.expect(big.tier == .int8 and big.attn_full and big.xres_layers == 40);
    const mid = plan(qwen4, 16 * GiB, null, .{});
    try t.expect(mid.xres_layers > 20 and mid.xres_layers < 40 and mid.xcache_slots >= cache_first);
    try t.expectEqual(@as(usize, 40), plan(qwen4, 48 * GiB, null, .{}).xres_layers);
    try t.expectEqual(@as(usize, 0), plan(qwen4, owner_vram, null, .{}).xres_layers); // the cache first
    try t.expectEqual(@as(usize, 0), f.xres_layers); // a pinned cache: none unless asked
}

test "a 1M cap plans what a 32K one does, within free RAM" {
    for ([_]?u64{ owner_vram, collab_vram, null }) |v| for ([_]u64{ 20 * GiB, 55 * GiB }) |r| {
        const a = plan(qwen4, v, r, .{ .ctx = 32768, .sessions = 3, .mtp = true });
        const b = plan(qwen4, v, r, .{ .sessions = 3, .mtp = true });
        try t.expectEqual(@as(usize, 1 << 20), b.ctx);
        try t.expect(a.tier == b.tier and a.attn_cap == b.attn_cap and a.attn_full == b.attn_full);
        try t.expect(a.mtp_bytes == b.mtp_bytes and a.xres_layers == b.xres_layers and a.xcache_mb == b.xcache_mb);
        try t.expect(b.session_bytes >= a.session_bytes and b.session_bytes <= r);
    };
    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try format(plan(qwen4, owner_vram, null, .{}), &w);
    try t.expect(std.mem.indexOf(u8, w.buffered(), "then the CPU, up to 1024K") != null);
}

test "a run that needs 4K tokens: the same int8 trunk, the mirror's room to the cache" {
    const a = plan(qwen4, owner_vram, null, .{});
    const b = plan(qwen4, owner_vram, null, .{ .need = 4096 });
    try t.expect(b.tier == a.tier and b.attn_full and b.attn_cap < a.attn_cap);
    try t.expect(a.xcache_mb == 512 and b.xcache_mb == 1280);
}

test "too little VRAM for 8 slots a layer: a resident layer instead, as before" {
    const p = plan(qwen4, 4250 * MiB, null, .{});
    try t.expect(p.xcache_mb == 0 and p.xres_layers == 1);
}

test "resident layers only past cache_first slots a layer" {
    try t.expectEqual(@as(usize, 0), residentFor(40 * 96, 40, 256, 96));
    try t.expectEqual(@as(usize, 1), residentFor(40 * 96 + 160, 40, 256, 96));
    try t.expectEqual(@as(usize, 40), residentFor(40 * 256, 40, 256, 96));
    try t.expectEqual(@as(usize, 39), residentFor(40 * 256 - 1, 40, 256, 96));
}

test "mirror capacity follows attn_dev's growth; sizes parse" {
    try t.expectEqual(@as(usize, 32768 + 8192), mirrorCap(32768, 32));
    try t.expectEqual(@as(usize, 1032), mirrorCap(1, 8));
    try t.expectEqual(@as(?u64, 12 * GiB), parseSize("12G"));
    try t.expectEqual(@as(?u64, 512 * MiB), parseSize("512M"));
    try t.expectEqual(@as(?u64, 4096 * MiB), parseSize("4096"));
    try t.expectEqual(@as(?u64, null), parseSize("x"));
}

test "parseSize refuses what does not fit in u64 bytes (and NaN) instead of converting it" {
    try t.expectEqual(@as(?u64, null), parseSize("nan"));
    try t.expectEqual(@as(?u64, null), parseSize("-1G"));
    try t.expectEqual(@as(?u64, null), parseSize("inf"));
    try t.expectEqual(@as(?u64, null), parseSize("20000000000G")); // 2e10 GiB = 2.1e19 bytes
    try t.expectEqual(@as(?u64, null), parseSize("20000000000000")); // 2e13 MiB
    try t.expectEqual(@as(?u64, null), parseSize("17179869184G")); // 2^34 GiB = 2^64 bytes
    try t.expectEqual(@as(?u64, ((1 << 34) - 1) * GiB), parseSize("17179869183G"));
}

test "DFlash2 drafter: BF16 where both fit, int8 where only it fits; int8 alone plans as before" {
    const q8 = 420 * MiB;
    const bf = 790 * MiB;
    // int8 only (ZINC_DFLASH_BF16=0): main's plan for this ask
    const o = plan(qwen4, collab_vram, null, .{ .ctx = 32768, .dflash = q8 });
    try t.expect(o.tier == .int8 and o.attn_cap == 40960 and o.mtp_bytes == 0 and o.dflash_bytes == q8 and !o.dflash_bf16);
    try t.expect(o.xres_layers == 26 and o.xcache_mb == 1792 and o.xcache_slots == 98);
    // both fit: BF16, its bytes exactly, the experts give up what it takes past int8
    const b = plan(qwen4, collab_vram, null, .{ .ctx = 32768, .dflash = q8, .dflash_bf16 = bf });
    try t.expect(b.dflash_bf16 and !b.dflash_bf16_kept_int8 and b.dflash_bytes == bf);
    try t.expect(b.tier == o.tier and b.attn_cap == o.attn_cap and b.mtp_bytes == o.mtp_bytes);
    try t.expect(b.xres_layers == 24 and b.xcache_mb == 2048 and b.xcache_slots == 98);
    // with MTP too: the head and the mirror keep their bytes, BF16 only spends what is left
    const m8 = plan(qwen4, collab_vram, null, .{ .ctx = 32768, .mtp = true, .dflash = q8 });
    const mb = plan(qwen4, collab_vram, null, .{ .ctx = 32768, .mtp = true, .dflash = q8, .dflash_bf16 = bf });
    try t.expect(mb.dflash_bf16 and mb.mtp_bytes == m8.mtp_bytes and mb.mtp_x == m8.mtp_x and mb.attn_cap == m8.attn_cap and mb.tier == m8.tier);
    // only int8 fits
    const s = plan(qwen4, owner_vram, null, .{ .ctx = 32768, .dflash = q8, .dflash_bf16 = bf });
    try t.expect(!s.dflash_bf16 and !s.dflash_bf16_kept_int8 and s.dflash_bytes == q8);
    // BF16 fits, but would take the cache's last slots (or the one resident layer): int8
    const k = plan(qwen4, 4900 * MiB, null, .{ .ctx = 32768, .dflash = q8, .dflash_bf16 = bf });
    try t.expect(!k.dflash_bf16 and k.dflash_bf16_kept_int8 and k.dflash_bytes == q8 and k.xcache_slots == 9);
    const l = plan(qwen4, 4700 * MiB, null, .{ .ctx = 32768, .dflash = q8, .dflash_bf16 = bf });
    try t.expect(!l.dflash_bf16 and l.dflash_bf16_kept_int8 and l.xres_layers == 1);
    // forced BF16 (no int8 on offer) takes it anyway, and none if it does not fit
    try t.expect(plan(qwen4, 4900 * MiB, null, .{ .ctx = 32768, .dflash_bf16 = bf }).dflash_bf16);
    try t.expectEqual(@as(u64, 0), plan(qwen4, owner_vram, null, .{ .ctx = 32768, .dflash_bf16 = bf }).dflash_bytes);
    for ([_]Plan{ o, b, k }, [_][]const u8{ "DFlash2 drafter 0.41 GiB (int8)", "DFlash2 drafter 0.77 GiB (BF16)", "(int8) (BF16 would leave no experts in VRAM)" }) |p, line| {
        var buf: [512]u8 = undefined;
        var w: std.Io.Writer = .fixed(&buf);
        try format(p, &w);
        try t.expect(std.mem.indexOf(u8, w.buffered(), line) != null);
    }
}

test "the line names every decision" {
    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try format(plan(qwen4, collab_vram, 55 * GiB, .{ .mtp = true }), &w);
    const s = w.buffered();
    for ([_][]const u8{ "trunk int8", "attention mirror 40K", "MTP", "layers resident", "expert cache", "experts in RAM", "sessions" }) |k| try t.expect(std.mem.indexOf(u8, s, k) != null);
}

/// Said at startup, in /health and /zinc/stats when the experts are only file-mapped.
pub const not_resident = "zn: WARNING: experts not resident (not locked, no cgroup floor, no RAM copy): the first token after idle will be slow (seconds); `zn doctor` shows the options";
