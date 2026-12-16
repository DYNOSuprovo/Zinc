//! Three-tier expert placement on a 16 GB box (docs/38): VRAM cache (hottest), RAM tier
//! (next hottest, xtier.zig), SSD (cold tail, prefetched a layer ahead). No requantization:
//! every tier holds the same 3.5-bit bytes, so placement cannot change an output.
//! Pure planning + route-trace replay here; the moving parts are placement.zig (VRAM),
//! ram_budget.zig/xtier.zig (RAM) and prefetch.zig (SSD).
const std = @import("std");
const placement = @import("placement.zig");
const xtier_plan = @import("xtier_plan.zig");
const ram_budget = @import("ram_budget.zig");
const Trace = @import("route_trace.zig").Trace;
const none = @import("route_trace.zig").none;

pub const GiB = 1 << 30;
pub const MiB = 1 << 20;

/// The tiers for the real model's sizes on one machine.
pub const Machine = struct {
    gpu_mb: u64, // VRAM expert cache + resident layers, as the plan splits it
    gpu_slots: usize, // cache slots a layer (a resident layer serves all its experts)
    gpu_res_layers: usize,
    ram_bytes: u64, // resident RAM tier (0: the page cache is the RAM tier)
    file_bytes: u64,
};

/// `budget` (--ram N, resolved) wins over free-RAM sizing; either may be null (unknown).
pub fn machine(free_vram: ?u64, free_ram: ?u64, budget: ?u64) Machine {
    const z = placement.qwen4;
    const p = placement.plan(z, free_vram, free_ram, .{});
    var ram: u64 = p.experts_tier;
    if (p.experts_ram) ram = z.experts_file;
    if (budget) |n| {
        if (ram_budget.split(z, n, 1 << 20, .{})) |b| {
            ram = b.experts;
        } else |_| {}
    }
    return .{
        .gpu_mb = p.xcache_mb + (p.xres_bytes >> 20),
        .gpu_slots = p.xcache_slots,
        .gpu_res_layers = p.xres_layers,
        .ram_bytes = ram,
        .file_bytes = z.experts_file,
    };
}

/// One conversation of KV (placement's working context), for the free-RAM sizing.
pub fn oneConv(z: placement.Sizes) u64 {
    return @min(@as(u64, placement.working), 1 << 62) * z.conv_tok + z.conv_fixed;
}

pub const Cfg = struct {
    gpu_slots: usize = 0, // per layer; a resident layer is gpu_slots == experts
    ram_bytes: u64 = 0,
    expert_bytes: u64 = 0, // 0: file / (layers*experts)
    recall16: f64 = 0.72, // measured top-16 predictor recall (docs/26): modelled here
    seed: u64 = 1,
    warmup_steps: u32 = 64, // counted, all tiers cold (no saved frequencies)
    rebalance_every: u32 = 128, // steps between tier re-picks (counts halved, as xtier)
};

pub const Stats = struct {
    steps: u64 = 0,
    uses: u64 = 0,
    gpu: u64 = 0,
    ram: u64 = 0,
    ssd: u64 = 0,
    ssd_hidden: u64 = 0, // SSD reads the layer-ahead prefetch finished in time
    promotions: u64 = 0, // RAM-tier entries gained at a rebalance
    demotions: u64 = 0,

    pub fn pct(n: u64, d: u64) f64 {
        return if (d == 0) 0 else 100 * @as(f64, @floatFromInt(n)) / @as(f64, @floatFromInt(d));
    }
    /// Expert uses a token that waited on the SSD.
    pub fn blockingPerToken(s: Stats) f64 {
        if (s.steps == 0) return 0;
        return @as(f64, @floatFromInt(s.ssd - s.ssd_hidden)) / @as(f64, @floatFromInt(s.steps));
    }
};

const Acc = struct { li: u16, e: u16, step: u32 };

/// Replay a decode trace through the three tiers. GPU first (hottest per layer), then the
/// RAM tier (next hottest within its byte budget, disjoint from the GPU set), then the SSD.
/// A rebalance re-picks both hot sets from decayed counts. An SSD use is "hidden" with
/// probability recall16 (the predictor's top-16 recall, seeded) -- modelled, not measured:
/// the trace carries the choices, not the predictions.
pub fn replay(gpa: std.mem.Allocator, t: *const Trace, cfg: Cfg) !Stats {
    // flatten decode accesses with their step numbers
    var acc: std.ArrayList(Acc) = .empty;
    defer acc.deinit(gpa);
    var step: u32 = 0;
    var prev: i32 = std.math.maxInt(i32);
    for (t.recs) |r| {
        if (r.prefill) continue;
        if (@as(i32, r.li) <= prev) step += 1;
        prev = r.li;
        for (0..@as(usize, r.rows) * t.k) |j| {
            const e = t.ex[r.at + j];
            if (e == none or e >= t.experts or r.li >= t.layers) continue;
            try acc.append(gpa, .{ .li = r.li, .e = e, .step = step });
        }
    }
    if (acc.items.len == 0) return .{};
    const L = t.layers;
    const E = t.experts;
    const xbytes: u64 = if (cfg.expert_bytes > 0) cfg.expert_bytes else @max(1, (@as(u64, 13281) * MiB) / @max(1, L * E));
    const counts = try gpa.alloc(u32, L * E);
    defer gpa.free(counts);
    @memset(counts, 0);
    const gpu_set = try gpa.alloc(bool, L * E);
    defer gpa.free(gpu_set);
    @memset(gpu_set, false);
    const ram_set = try gpa.alloc(bool, L * E);
    defer gpa.free(ram_set);
    @memset(ram_set, false);
    const order = try gpa.alloc(u32, L * E);
    defer gpa.free(order);

    var prng = std.Random.DefaultPrng.init(cfg.seed);
    const rnd = prng.random();
    var st: Stats = .{};
    var cur_step: u32 = acc.items[0].step;
    var group_hidden = false; // this (step, layer) group's prediction was in time
    var group_li: i32 = -1;
    var i: usize = 0;
    while (i < acc.items.len) : (i += 1) {
        const a = acc.items[i];
        if (a.step != cur_step) {
            st.steps += 1;
            cur_step = a.step;
            group_li = -1;
            if (cfg.rebalance_every > 0 and cur_step % cfg.rebalance_every == 0 and cur_step >= cfg.warmup_steps) {
                for (counts) |*c| c.* /= 2;
                try pick(gpa, counts, order, L, E, cfg.gpu_slots, cfg.ram_bytes, xbytes, gpu_set, ram_set, &st);
            }
        }
        if (@as(i32, a.li) != group_li) {
            group_li = a.li;
            group_hidden = rnd.float(f64) < cfg.recall16;
        }
        st.uses += 1;
        counts[@as(usize, a.li) * E + a.e] += 1;
        const k = @as(usize, a.li) * E + a.e;
        if (gpu_set[k]) {
            st.gpu += 1;
        } else if (ram_set[k]) {
            st.ram += 1;
        } else {
            st.ssd += 1;
            if (group_hidden) st.ssd_hidden += 1;
        }
    }
    st.steps += 1;
    return st;
}

fn pick(
    gpa: std.mem.Allocator,
    counts: []const u32,
    order: []u32,
    L: usize,
    E: usize,
    gpu_slots: usize,
    ram_bytes: u64,
    xbytes: u64,
    gpu_set: []bool,
    ram_set: []bool,
    st: *Stats,
) !void {
    _ = gpa;
    for (order, 0..) |*o, j| o.* = @intCast(j);
    std.mem.sort(u32, order, counts, struct {
        fn f(c: []const u32, a: u32, b: u32) bool {
            return c[a] > c[b] or (c[a] == c[b] and a < b);
        }
    }.f);
    const new_gpu = try std.heap.page_allocator.alloc(bool, L * E);
    defer std.heap.page_allocator.free(new_gpu);
    @memset(new_gpu, false);
    var per_layer = try std.heap.page_allocator.alloc(usize, L);
    defer std.heap.page_allocator.free(per_layer);
    @memset(per_layer, 0);
    for (order) |idx| {
        const l = idx / E;
        if (per_layer[l] < gpu_slots) {
            new_gpu[idx] = true;
            per_layer[l] += 1;
        }
    }
    var ram_used: u64 = 0;
    for (order) |idx| {
        const in_ram = !new_gpu[idx] and ram_used + xbytes <= ram_bytes;
        if (in_ram) ram_used += xbytes;
        if (in_ram and !ram_set[idx]) st.promotions += 1;
        if (!in_ram and ram_set[idx]) st.demotions += 1;
        ram_set[idx] = in_ram;
    }
    @memcpy(gpu_set, new_gpu);
}

test "8 GB card: the plan leaves the expert cache ~3-4 GiB beside trunk and mirror" {
    const t = std.testing;
    for ([_]u64{ 8 * GiB, 7680 * MiB }) |free| {
        const m = machine(free, null, null);
        try t.expect(m.gpu_mb >= 2560 and m.gpu_mb <= 4608);
        try t.expect(m.gpu_slots >= 48);
    }
    // with MTP it still clears 2.5 GiB (placement's own split)
    const p = placement.plan(placement.qwen4, 8 * GiB, null, .{ .mtp = true });
    try t.expect(p.xcache_mb >= 2560);
}

test "16 GB machine: RAM tier is most of the free RAM minus margin, conversation and PLE" {
    const t = std.testing;
    const m = machine(null, 13 * GiB, null); // 16 GB less ~3 GiB of OS/desktop
    try t.expect(m.ram_bytes > 7 * GiB and m.ram_bytes < 9 * GiB);
    try t.expect(m.ram_bytes < m.file_bytes);
    // --ram 16 (the whole box as one budget) sizes the tier the same way, a little tighter
    const b = machine(null, null, 16 * GiB);
    try t.expect(b.ram_bytes > 10 * GiB and b.ram_bytes < m.file_bytes);
    try t.expectEqual(xtier_plan.tierBytes(m.file_bytes, 13 * GiB, oneConv(placement.qwen4)), m.ram_bytes);
}

fn synthTrace(gpa: std.mem.Allocator) !@import("route_trace.zig").Trace {
    // 2 layers x 16 experts, 200 tokens: experts 0..3 hot in layer 0, a topic shift at 100
    var ex: std.ArrayList(u16) = .empty;
    errdefer ex.deinit(gpa);
    var recs: std.ArrayList(@import("route_trace.zig").Trace.Rec) = .empty;
    errdefer recs.deinit(gpa);
    var w: std.ArrayList(f16) = .empty;
    errdefer w.deinit(gpa);
    for (0..200) |tok| {
        for (0..2) |li| {
            const hot: u16 = if (tok < 100 or li == 1) 0 else 8;
            try recs.append(gpa, .{ .li = @intCast(li), .rows = 1, .prefill = false, .at = @intCast(ex.items.len) });
            for ([_]u16{ hot, hot + 1 }) |e| {
                try ex.append(gpa, e);
                try w.append(gpa, 0.5);
            }
        }
    }
    return .{ .layers = 2, .experts = 16, .k = 2, .recs = try recs.toOwnedSlice(gpa), .ex = try ex.toOwnedSlice(gpa), .w = try w.toOwnedSlice(gpa) };
}

test "replay: GPU then RAM then SSD, prefetch hides its recall share, tiers adapt to a shift" {
    const t = std.testing;
    var tr = try synthTrace(t.allocator);
    defer tr.deinit(t.allocator);
    // 1 slot a layer (the hottest), RAM for 2 more experts a layer (2*16KiB each tier)
    const st = try replay(t.allocator, &tr, .{ .gpu_slots = 1, .ram_bytes = 4 * 16384, .expert_bytes = 16384, .recall16 = 0.72, .warmup_steps = 8, .rebalance_every = 16 });
    try t.expect(st.uses == 800 and st.steps == 200);
    try t.expect(st.gpu > 0 and st.ram > 0 and st.ssd > 0);
    try t.expect(st.gpu + st.ram + st.ssd == st.uses);
    // the two hot experts a layer are never on the SSD after warmup, whatever the topic
    try t.expect(st.ssd < st.uses / 4);
    // hidden share of SSD uses tracks the modelled recall, loosely (one draw a layer group)
    const hs = @as(f64, @floatFromInt(st.ssd_hidden)) / @as(f64, @floatFromInt(st.ssd));
    try t.expect(hs > 0.5 and hs < 0.9);
    try t.expect(st.promotions > 0); // the shift at token 100 promoted expert 8
    try t.expect(st.demotions > 0);
    // no tiers at all: everything is an SSD read, hidden only by prediction
    const cold = try replay(t.allocator, &tr, .{ .gpu_slots = 0, .ram_bytes = 0, .expert_bytes = 16384, .recall16 = 1, .warmup_steps = 1 << 30, .rebalance_every = 1 << 30 });
    try t.expectEqual(cold.uses, cold.ssd);
    try t.expectEqual(cold.ssd, cold.ssd_hidden);
}
