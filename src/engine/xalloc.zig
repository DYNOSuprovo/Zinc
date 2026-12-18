//! Bits per routed expert. Predicted KL is a sum over layers, experts and projections of
//! w * s * e(format): e is the held-out GPTQ output error (xerr table, per expert where
//! measured, the layer's otherwise), s the KL per unit of error (zn kld --xsens, or one
//! constant proxy-only), w the expert's share of routed tokens in its layer. A knapsack
//! over (layer, expert) pairs then picks the formats under a byte budget: exact DP when
//! the unit cap is small (per-layer plans), otherwise the Lagrangian with a greedy
//! byte-exact repair (per-expert plans at real scale: 10k items, ~10^5 unit cap).
const std = @import("std");
const Kind = @import("xmat.zig").Kind;
const xl = @import("xlayout.zig");
const xerr = @import("xerr.zig");

/// zn kld --xsens: KL with the attached file (formats `base_*`), and with one layer's
/// projection requantized to `to` by plain rounding.
pub const Sens = struct {
    base_kl: f64,
    base_gate_up: []const Kind,
    base_down: []const Kind,
    rotated: bool = false,
    /// What was measured: a hash of the reference's tokens and of the experts file.
    ref_hash: u64 = 0,
    experts_hash: u64 = 0,
    entries: []const Entry = &.{},

    pub const Entry = struct { layer: usize, down: bool, to: Kind, kl: f64 };
};

/// A plan as JSON (also what zn alloc writes). Per-expert plans carry `experts:`
/// ([layers][experts] gate_up/down kind names); `gate_up`/`down` then hold expert 0's.
pub const PlanFile = struct {
    gate_up: []const Kind,
    down: []const Kind,
    gate_up_e: ?[][]const Kind = null,
    down_e: ?[][]const Kind = null,
    experts: ?usize = null,
    bytes: usize = 0,
    predicted_kl: ?f64 = null,
};

pub fn planOf(p: *const PlanFile, layers: usize) !xl.Plan {
    if (p.gate_up.len != layers or p.down.len != layers or layers > xl.max_layers) return error.BadPlan;
    var plan: xl.Plan = .{};
    @memcpy(plan.gu[0..layers], p.gate_up);
    @memcpy(plan.dn[0..layers], p.down);
    if (p.gate_up_e != null) return error.BadPlan; // per-expert: planOfE owns the slices
    return plan;
}

/// planOf for a per-expert PlanFile: slices owned by allocator `a` (leak-free callers
/// pass an arena). Expert 0's entry must repeat `gate_up`/`down`.
pub fn planOfE(p: *const PlanFile, a: std.mem.Allocator, layers: usize, experts: usize) !xl.Plan {
    if (p.gate_up.len != layers or p.down.len != layers or layers > xl.max_layers) return error.BadPlan;
    const ge = p.gate_up_e orelse return error.BadPlan;
    const de = p.down_e orelse return error.BadPlan;
    const E = p.experts orelse return error.BadPlan;
    // the plan's expert count must be the model's (item 7: no out-of-bounds reads)
    if (E != experts) return error.BadPlan;
    if (ge.len != layers or de.len != layers or E == 0) return error.BadPlan;
    var plan: xl.Plan = .{};
    const gu = try a.alloc(Kind, layers * E);
    const dn = try a.alloc(Kind, layers * E);
    plan.gu_e = gu;
    plan.dn_e = dn;
    for (0..layers) |li| {
        if (ge[li].len != E or de[li].len != E) return error.BadPlan;
        if (ge[li][0] != p.gate_up[li] or de[li][0] != p.down[li]) return error.BadPlan;
        @memcpy(gu[li * E ..][0..E], ge[li]);
        @memcpy(dn[li * E ..][0..E], de[li]);
        plan.gu[li] = gu[li * E];
        plan.dn[li] = dn[li * E];
    }
    return plan;
}

/// A plan file's contents, or "GU,DN" (two formats) for the same in every layer.
pub fn parsePlan(a: std.mem.Allocator, text: []const u8, layers: usize, experts: usize) !xl.Plan {
    if (std.mem.indexOfScalar(u8, text, ',')) |c| if (std.mem.indexOfScalar(u8, text, '{') == null) {
        const g = Kind.parse(std.mem.trim(u8, text[0..c], " \n")) orelse return error.BadPlan;
        const d = Kind.parse(std.mem.trim(u8, text[c + 1 ..], " \n")) orelse return error.BadPlan;
        return .uniform(g, d);
    };
    const p = try std.json.parseFromSliceLeaky(PlanFile, a, text, .{ .ignore_unknown_fields = true });
    if (p.gate_up_e != null) return planOfE(&p, a, layers, experts);
    return planOf(&p, layers);
}

/// KL(plan) = offset + sum over layers of s_gu e_gu(gu) + s_dn e_dn(dn).
pub const Pred = struct {
    t: *const xerr.Table,
    s_gu: []f64,
    s_dn: []f64,
    offset: f64,
    calibrated: bool, // in KL; otherwise in units of relative error

    pub fn layer(p: *const Pred, li: usize, g: Kind, d: Kind) f64 {
        return p.s_gu[li] * p.t.rows[li].gate_up[xerr.index(g)] + p.s_dn[li] * p.t.rows[li].down[xerr.index(d)];
    }
    /// One expert's priced error: its share of its layer's routed tokens times its own
    /// (or the layer's) errors. Weights sum to 1 per layer, so a per-expert total is
    /// comparable to the per-layer one (and equals it at the layer's formats).
    pub fn expert(p: *const Pred, li: usize, e: usize, g: Kind, d: Kind) f64 {
        const w = p.weight(li, e);
        const pe = if (p.t.per_expert) |x| x[li * p.t.experts + e] else null;
        const eg = if (pe) |v| v.gate_up[xerr.index(g)] else p.t.rows[li].gate_up[xerr.index(g)];
        const ed = if (pe) |v| v.down[xerr.index(d)] else p.t.rows[li].down[xerr.index(d)];
        return w * (p.s_gu[li] * eg + p.s_dn[li] * ed);
    }
    pub fn weight(p: *const Pred, li: usize, e: usize) f64 {
        const pe = p.t.per_expert orelse return 1.0 / @as(f64, @floatFromInt(p.t.experts));
        var sum: f64 = 0;
        for (0..p.t.experts) |k| sum += @floatFromInt(pe[li * p.t.experts + k].count);
        if (sum <= 0) return 1.0 / @as(f64, @floatFromInt(p.t.experts));
        return @as(f64, @floatFromInt(pe[li * p.t.experts + e].count)) / sum;
    }
    pub fn totalE(p: *const Pred, plan: *const xl.Plan, layers: usize, experts: usize) f64 {
        var s = p.offset;
        for (0..layers) |li| for (0..experts) |e| {
            s += p.expert(li, e, plan.guKindE(li, e, experts), plan.dnKindE(li, e, experts));
        };
        return s;
    }
    pub fn total(p: *const Pred, plan: *const xl.Plan) f64 {
        var s = p.offset;
        for (0..p.t.layers) |li| s += p.layer(li, plan.gu[li], plan.dn[li]);
        return s;
    }
};

/// With `sens`: s = (KL - base KL) / (e_rtn(to) - e_gptq(base)) per measured layer and
/// projection (the median of the others where unmeasured or not positive). Without: one s,
/// base_kl / (errors of the default plan) if base_kl is given, else 1.
pub fn predictor(a: std.mem.Allocator, t: *const xerr.Table, sens: ?*const Sens, base_kl: ?f64) !Pred {
    const L = t.layers;
    var p: Pred = .{ .t = t, .s_gu = try a.alloc(f64, L), .s_dn = try a.alloc(f64, L), .offset = 0, .calibrated = sens != null or base_kl != null };
    const sn = sens orelse {
        var s: f64 = 1;
        if (base_kl) |k| {
            var e: f64 = 0;
            for (t.rows) |r| e += r.gate_up[xerr.index(.bp3)] + r.down[xerr.index(.q4)];
            s = if (e > 0) k / e else 1;
        }
        @memset(p.s_gu, s);
        @memset(p.s_dn, s);
        return p;
    };
    if (sn.base_gate_up.len != L or sn.base_down.len != L or sn.rotated != t.rotated) return error.BadSens;
    @memset(p.s_gu, -1);
    @memset(p.s_dn, -1);
    for (sn.entries) |en| {
        if (en.layer >= L) return error.BadSens;
        const r = &t.rows[en.layer];
        const base = if (en.down) r.down[xerr.index(sn.base_down[en.layer])] else r.gate_up[xerr.index(sn.base_gate_up[en.layer])];
        const pert = if (en.down) r.down_rtn[xerr.index(en.to)] else r.gate_up_rtn[xerr.index(en.to)];
        const dk = en.kl - sn.base_kl;
        if (pert > base and dk > 0) (if (en.down) p.s_dn else p.s_gu)[en.layer] = dk / (pert - base);
    }
    const mg = try median(a, p.s_gu);
    const md = try median(a, p.s_dn);
    fill(p.s_gu, mg orelse md orelse 1);
    fill(p.s_dn, md orelse mg orelse 1);
    var plan: xl.Plan = .{};
    @memcpy(plan.gu[0..L], sn.base_gate_up);
    @memcpy(plan.dn[0..L], sn.base_down);
    p.offset = sn.base_kl - p.total(&plan);
    return p;
}

/// The median of the known (non-negative) entries.
fn median(a: std.mem.Allocator, s: []const f64) !?f64 {
    var known: std.ArrayList(f64) = .empty;
    defer known.deinit(a);
    for (s) |v| if (v >= 0) try known.append(a, v);
    std.mem.sort(f64, known.items, {}, std.sort.asc(f64));
    return if (known.items.len > 0) known.items[known.items.len / 2] else null;
}

fn fill(s: []f64, m: f64) void {
    for (s) |*v| if (v.* < 0) {
        v.* = m;
    };
}

pub const Options = struct {
    /// Default per-layer options (item 2): tcq3 only with an explicit --gate-up
    /// (it has no GPU kernel and the streamed quant refuses it).
    gate_up: []const Kind = &.{ .bp2, .bp3, .q4 },
    down: []const Kind = &.{ .bp3, .q4, .q8 },
    /// Down gets more bits than gate_up (as GSQ-RCO's allocation found); tcq3
    /// (3 bits, trellis) counts as 3 here.
    down_above: bool = true,
    /// One format pair per (layer, expert) instead of per layer. PARKED behind
    /// --per-expert (item 1): such layers are never VRAM-cacheable, so this is
    /// CPU-only and defeats the 8 GB goal. Needs per-expert errors and counts.
    per_expert: bool = false,
    /// Per-layer plans only offer VRAM-cacheable pairs (no q8/tcq3). The CLI
    /// clears this on an explicit --gate-up/--down (item 2: tcq3 only explicit).
    cacheable_only: bool = true,
};

/// Bytes of the experts file for `plan`, in units of E*I*H/8 (gate_up costs 2 bits a unit,
/// down bits) plus what every plan pays (header, scales).
pub fn units(g: Kind, d: Kind) usize {
    return 2 * @as(usize, g.bits()) + d.bits();
}
pub fn unitBytes(l: xl.Layout) usize {
    return l.experts * l.inter * l.hidden / 8;
}
pub fn fixedBytes(l: xl.Layout) usize {
    return fixedBytesE(l, l.plan.perExpert());
}
/// fixedBytes for a plan of the given shape (the layout's own plan may be unset when
/// allocate runs: its output is what decides).
pub fn fixedBytesE(l: xl.Layout, per_expert: bool) usize {
    var ll = l;
    if (per_expert) ll.plan.gu_e = &.{.bp3}; // only the padded table size matters
    return @sizeOf(xl.Header) + ll.kindTableBytes() + l.layers * l.experts * 2 * (l.guScales() + l.dnScales());
}
/// Tiles bytes of one expert at (g, d), the knapsack's cost unit (bytes, exact).
pub fn expertBytes(l: xl.Layout, g: Kind, d: Kind) usize {
    return l.guTiles() * (l.hidden / 128) * g.tileBytes() + l.dnTiles() * (l.inter / 128) * d.tileBytes();
}

pub fn byteCap(l: xl.Layout, budget: usize) !usize {
    return byteCapE(l, budget, l.plan.perExpert());
}
pub fn byteCapE(l: xl.Layout, budget: usize, per_expert: bool) !usize {
    const fixed = fixedBytesE(l, per_expert);
    if (budget <= fixed) return error.TooSmall;
    return budget - fixed;
}

/// The plan with the least predicted KL whose file fits in `budget` bytes.
///
/// VRAM-aware by default (item 1): the per-layer allocator only offers
/// cacheable pairs (no q8/tcq3; q6 and q8s count as cacheable: CUDA runs them), and when the caller passes `slot_bits` (bpx.widest of the plan
/// being sized, or of the file it replaces) no option may exceed the widest
/// slot: a layer above the slot bits would shrink the whole VRAM cache to its
/// size (devstep sizes slots by the widest cacheable layer), so the allocator
/// never lets a plan force its own slots wider than they already are.
pub fn allocate(a: std.mem.Allocator, p: *const Pred, l: xl.Layout, budget: usize, o: Options) !xl.Plan {
    return allocateSlot(a, p, l, budget, o, null);
}

pub fn allocateSlot(a: std.mem.Allocator, p: *const Pred, l: xl.Layout, budget: usize, o: Options, slot_bits: ?[2]u8) !xl.Plan {
    var opts: std.ArrayList([2]Kind) = .empty;
    defer opts.deinit(a);
    for (o.gate_up) |g| for (o.down) |d| {
        if (o.down_above and d.bits() <= g.bits()) continue;
        if (o.per_expert) {
            try opts.append(a, .{ g, d });
        } else {
            // per-layer default: cacheable formats only (no q8/tcq3; q6 and q8s are CUDA-cacheable) unless the
            // caller explicitly asked for formats (cacheable_only=false), and
            // never wider than the widest slot the caller sized for.
            if (o.cacheable_only and (g == .q8 or d == .q8 or g == .tcq3 or d == .tcq3)) continue;
            if (slot_bits) |sb| {
                if (g.bits() > sb[0] or d.bits() > sb[1]) continue;
            }
            try opts.append(a, .{ g, d });
        }
    };
    if (opts.items.len == 0) return error.NoOptions;
    if (o.per_expert) return allocateExpert(a, p, l, budget, opts.items);
    const fixed = fixedBytes(l);
    if (budget < fixed) return error.TooSmall;
    const cap = @min((budget - fixed) / unitBytes(l), l.layers * 24);
    const cost = try a.alloc(usize, opts.items.len);
    defer a.free(cost);
    for (opts.items, cost) |op, *c| c.* = units(op[0], op[1]);
    const val = try a.alloc(f64, l.layers * opts.items.len);
    defer a.free(val);
    for (0..l.layers) |li| for (opts.items, 0..) |op, k| {
        val[li * opts.items.len + k] = p.layer(li, op[0], op[1]);
    };
    const pick = try knapsack(a, l.layers, cost, val, cap);
    defer a.free(pick);
    var plan: xl.Plan = .{};
    for (pick, 0..) |k, li| {
        plan.gu[li] = opts.items[k][0];
        plan.dn[li] = opts.items[k][1];
    }
    return plan;
}

/// Per-expert allocation: one option per (layer, expert). Prices come from Pred.expert
/// (route-weighted); costs are exact tile bytes. Small problems take the exact DP;
/// large ones a Lagrangian bisection on the byte price with greedy repair to fit.
pub fn allocateExpert(a: std.mem.Allocator, p: *const Pred, l: xl.Layout, budget: usize, opts: []const [2]Kind) !xl.Plan {
    const L = l.layers;
    const E = l.experts;
    if (p.t.per_expert == null) return error.NoPerExpertData;
    const N = L * E;
    const cap = try byteCapE(l, budget, true); // tiles bytes only; fixedBytes pays the rest
    const K = opts.len;
    var cost = try a.alloc(usize, K);
    defer a.free(cost);
    for (opts, 0..) |op, k| cost[k] = expertBytes(l, op[0], op[1]);
    var val = try a.alloc(f64, N * K);
    defer a.free(val);
    for (0..L) |li| for (0..E) |e| for (opts, 0..) |op, k| {
        val[(li * E + e) * K + k] = p.expert(li, e, op[0], op[1]);
    };
    // never-routed experts get a minimum format (item 6): below bp3/q4 their
    // priced error is inf, so they never end up at the cheapest. Relaxed when
    // no option reaches the minimum (explicit custom --gate-up).
    if (p.t.per_expert) |pe| {
        var any_min = false;
        for (opts) |op| if (op[0].bits() >= 3 and op[1].bits() >= 4 and op[0] != .tcq3 and op[1] != .tcq3) {
            any_min = true;
        };
        if (any_min) for (0..L) |li| for (0..E) |e| if (pe[li * E + e].count == 0) {
            for (opts, 0..) |op, k| {
                if (!(op[0].bits() >= 3 and op[1].bits() >= 4 and op[0] != .tcq3 and op[1] != .tcq3)) val[(li * E + e) * K + k] = std.math.inf(f64);
            }
        };
    }
    const pick = try a.alloc(usize, N);
    defer a.free(pick);
    // the cost unit is the gcd of the option costs (tile bytes share a divisor);
    // the DP is exact in those units when the table fits
    var unit: usize = 0;
    for (cost) |c| unit = std.math.gcd(unit, c);
    if (unit == 0) unit = 1;
    const capU = cap / @max(1, unit);
    if (@as(u128, N) * (capU + 1) <= 32_000_000) {
        // exact DP in units of the smallest tile cost (capU covers every option:
        // costs are multiples of unit only when bits share a divisor; fall back if not)
        var multiples = true;
        for (cost) |c| {
            if (c % unit != 0) multiples = false;
        }
        if (multiples) {
            const ucost = try a.alloc(usize, K);
            defer a.free(ucost);
            for (cost, 0..) |c, k| ucost[k] = c / unit;
            const got = try knapsack(a, N, ucost, val, capU);
            defer a.free(got);
            @memcpy(pick, got);
        } else try lagrangian(N, K, cost, val, cap, pick);
    } else try lagrangian(N, K, cost, val, cap, pick);
    var plan: xl.Plan = .{};
    const gu = try a.alloc(Kind, N);
    const dn = try a.alloc(Kind, N);
    plan.gu_e = gu;
    plan.dn_e = dn;
    for (0..L) |li| for (0..E) |e| {
        const k = pick[li * E + e];
        gu[li * E + e] = opts[k][0];
        dn[li * E + e] = opts[k][1];
        if (e == 0) {
            plan.gu[li] = gu[li * E + e];
            plan.dn[li] = dn[li * E + e];
        }
    };
    return plan;
}

/// Lagrangian knapsack: price bytes at lambda, bisect lambda until the picks fit,
/// then greedily demote the cheapest KL-per-byte losses until they do. `pick` is filled
/// with option indices; the caller owns it.
pub const lagrangianForTest = lagrangian;

fn lagrangian(N: usize, K: usize, cost: []const usize, val: []const f64, cap_bytes: usize, pick: []usize) !void {
    var lo: f64 = 0;
    var hi: f64 = 1;
    // grow hi until the picks at hi fit (or hi is huge: then everything is minimal)
    var total_min: usize = 0;
    for (0..N) |_| {
        var m: usize = std.math.maxInt(usize);
        for (cost) |c| m = @min(m, c);
        total_min += m;
    }
    if (total_min > cap_bytes) return error.NoFit;
    var guard: usize = 0;
    while (guard < 200) : (guard += 1) {
        choose(hi, N, K, cost, val, pick);
        if (bytesOf(pick, N, cost) <= cap_bytes) break;
        hi *= 2;
        if (hi > 1e30) return error.NoFit;
    }
    guard = 0;
    while (guard < 80) : (guard += 1) {
        const mid = (lo + hi) / 2;
        choose(mid, N, K, cost, val, pick);
        if (bytesOf(pick, N, cost) <= cap_bytes) hi = mid else lo = mid;
        if (hi - lo <= hi * 1e-9) break;
    }
    choose(hi, N, K, cost, val, pick);
    // The bisection's picks at hi fit by construction (hi was grown until its
    // picks fit, then bisected downward staying feasible), so no repair loop
    // runs here: the old demote-until-it-fits loop could never fire and its
    // unsigned `over -= saved` underflowed when it did (item 4).
    std.debug.assert(bytesOf(pick, N, cost) <= cap_bytes);
    // spend any slack the bisection's discrete jump left: best KL gained per byte, repeatedly
    while (true) {
        const slack = cap_bytes - bytesOf(pick, N, cost);
        if (slack == 0) break;
        var best_i: usize = 0;
        var best_k: usize = 0;
        var best_ratio: f64 = 0;
        for (0..N) |i| {
            const cur = pick[i];
            for (0..K) |k| {
                if (cost[k] <= cost[cur] or cost[k] - cost[cur] > slack) continue;
                const gain = val[i * K + cur] - val[i * K + k];
                if (gain <= 0) continue;
                const ratio = gain / @as(f64, @floatFromInt(cost[k] - cost[cur]));
                if (ratio > best_ratio) {
                    best_ratio = ratio;
                    best_i = i;
                    best_k = k;
                }
            }
        }
        if (best_ratio == 0) break;
        pick[best_i] = best_k;
    }
}

fn bytesOf(pick: []const usize, N: usize, cost: []const usize) usize {
    var s: usize = 0;
    for (0..N) |i| s += cost[pick[i]];
    return s;
}

fn choose(lam: f64, N: usize, K: usize, cost: []const usize, val: []const f64, pick: []usize) void {
    for (0..N) |i| {
        var bk: usize = 0;
        var bv: f64 = std.math.inf(f64);
        for (0..K) |k| {
            const v = val[i * K + k] + lam * @as(f64, @floatFromInt(cost[k]));
            if (v < bv) {
                bv = v;
                bk = k;
            }
        }
        pick[i] = bk;
    }
}

/// One option per layer (cost[k] units, value val[layer][k]) minimizing the summed value
/// with total cost <= cap. Exact (dynamic programming over the cost).
pub fn knapsack(a: std.mem.Allocator, layers: usize, cost: []const usize, val: []const f64, cap: usize) ![]usize {
    const K = cost.len;
    const inf = std.math.inf(f64);
    var dp = try a.alloc(f64, cap + 1);
    defer a.free(dp);
    var nx = try a.alloc(f64, cap + 1);
    defer a.free(nx);
    const from = try a.alloc(u8, layers * (cap + 1));
    defer a.free(from);
    @memset(dp, inf);
    dp[0] = 0;
    for (0..layers) |li| {
        @memset(nx, inf);
        for (0..cap + 1) |c| for (0..K) |k| {
            if (cost[k] > c or dp[c - cost[k]] == inf) continue;
            const v = dp[c - cost[k]] + val[li * K + k];
            if (v < nx[c]) {
                nx[c] = v;
                from[li * (cap + 1) + c] = @intCast(k);
            }
        };
        std.mem.swap([]f64, &dp, &nx);
    }
    var best: usize = 0;
    for (dp, 0..) |v, c| if (v < dp[best]) {
        best = c;
    };
    if (dp[best] == inf) return error.NoFit;
    const pick = try a.alloc(usize, layers);
    var c = best;
    var li = layers;
    while (li > 0) {
        li -= 1;
        pick[li] = from[li * (cap + 1) + c];
        c -= cost[pick[li]];
    }
    return pick;
}

test {
    _ = @import("xalloc_test.zig");
}
