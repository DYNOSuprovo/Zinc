//! `zn bench xcache`: replay a route trace (ZINC_ROUTE_TRACE) against expert-cache policies
//! and VRAM splits; `--gen FILE` writes a synthetic trace instead. No model, no GPU.
//!   zn bench xcache --gen FILE [--tokens N --seed N --walk N --head X --lam-lo X --lam-hi X --s-lo X --s-hi X --mix X --stick X --topic-len X]
//!   zn bench xcache --trace FILE [--mb N | --slots N | --vram-free 4.5G] [--skip N] [--cache-first N]
//!     [--rt-us X --bw X --total-ms X --gpu-us X --conv-us X] [--quick]
//! --slots: a budget in slots (the tiny model's traces); --conv-us 250: the old converted fills;
//! --seed-from TRACE: another session's frequencies seed the "seeded" rows (a saved profile).
//! ms a token = base + trips x rt + CPU expert bytes / bw + fill copies past the lm_head
//! + the cached layers' GPU kernels past the CPU's share (averaged over the token).
const std = @import("std");
const engine = @import("../engine/model.zig");
const placement = engine.placement;
const rt = @import("../engine/route_trace.zig");
const xsim = @import("../engine/xsim.zig");
const gen = @import("../engine/xsim_gen.zig");
const xslots = @import("../engine/xslots.zig");

const Model = struct {
    xbytes: f64 = 13281.0 * (1 << 20) / 10240.0, // an expert in RAM (the bitplane file / 40 x 256)
    bw: f64 = 57, // GB/s the CPU reads experts at
    rt_us: f64 = 60, // a layer's handoff to the CPU and back
    total_ms: f64 = 18.8, // a token with every expert on the CPU (53 tok/s measured)
    conv_us: f64 = 27, // a fill's copy into the pinned ring (measured; converted: ~250)
    hide_us: f64 = 850, // ... hidden behind the lm_head
    gpu_us: f64 = 21, // a cached layer's GPU kernels (`zn bench step`), beside the CPU's

    fn baseMs(m: Model, layers: f64, k: f64) f64 {
        return m.total_ms - layers * m.rt_us / 1e3 - layers * k * m.xbytes / m.bw / 1e6;
    }
};

pub fn run(io: std.Io, gpa: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    defer out.flush() catch {};
    var g: gen.Gen = .{};
    var gen_path: ?[]const u8 = null;
    var trace_path: ?[]const u8 = null;
    var mbs: std.ArrayList(u64) = .empty;
    defer mbs.deinit(gpa);
    var skip: usize = 1024;
    var quick = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--quick")) {
            quick = true;
            continue;
        }
        if (i + 1 >= args.len) return usage(out);
        i += 1;
        const v = args[i];
        const f = std.fmt.parseFloat(f32, v) catch 0;
        const n = std.fmt.parseInt(usize, v, 10) catch 0;
        if (std.mem.eql(u8, a, "--gen")) gen_path = v else if (std.mem.eql(u8, a, "--trace")) trace_path = v else if (std.mem.eql(u8, a, "--mb")) try mbs.append(gpa, n) else if (std.mem.eql(u8, a, "--vram-free")) {
            const p = placement.plan(placement.qwen4, placement.parseSize(v) orelse return usage(out), null, .{});
            try mbs.append(gpa, (p.xres_bytes >> 20) + p.xcache_mb + leftover(p));
        } else if (std.mem.eql(u8, a, "--seed-from")) {
            seed_path = v;
        } else if (std.mem.eql(u8, a, "--slots")) {
            try mbs.append(gpa, n | slots_bit);
        } else if (std.mem.eql(u8, a, "--conv-us")) {
            model.conv_us = f;
        } else if (std.mem.eql(u8, a, "--skip")) skip = n else if (std.mem.eql(u8, a, "--cache-first")) cache_first = n else if (std.mem.eql(u8, a, "--rt-us")) {
            model.rt_us = f;
        } else if (std.mem.eql(u8, a, "--gpu-us")) {
            model.gpu_us = f;
        } else if (std.mem.eql(u8, a, "--bw")) {
            model.bw = f;
        } else if (std.mem.eql(u8, a, "--total-ms")) {
            model.total_ms = f;
        } else if (std.mem.eql(u8, a, "--tokens")) g.tokens = n else if (std.mem.eql(u8, a, "--seed")) g.seed = n else if (std.mem.eql(u8, a, "--walk")) g.walk = n else if (std.mem.eql(u8, a, "--head")) g.head = f else if (std.mem.eql(u8, a, "--lam-lo")) g.lam_lo = f else if (std.mem.eql(u8, a, "--lam-hi")) g.lam_hi = f else if (std.mem.eql(u8, a, "--s-lo")) g.s_lo = f else if (std.mem.eql(u8, a, "--s-hi")) g.s_hi = f else if (std.mem.eql(u8, a, "--mix")) g.mix = f else if (std.mem.eql(u8, a, "--stick")) g.stick = f else if (std.mem.eql(u8, a, "--topic-len")) g.topic_len = f else return badFlag(out, a);
    }
    if (gen_path) |p| {
        const file = try std.Io.Dir.cwd().createFile(io, p, .{ .truncate = true });
        defer file.close(io);
        var buf: [1 << 16]u8 = undefined;
        var w = file.writer(io, &buf);
        try gen.write(gpa, g, &w.interface);
        try w.interface.flush();
        try out.print("wrote {s}: {d} tokens, {d} layers x {d} experts, top {d}\n", .{ p, g.tokens, g.layers, g.experts, g.k });
        if (trace_path == null) return 0;
    }
    const tp = trace_path orelse return usage(out);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, tp, gpa, .unlimited);
    defer gpa.free(bytes);
    var t = try rt.Trace.parse(gpa, bytes);
    defer t.deinit(gpa);
    if (seed_path) |sp| seed = try seedOf(io, gpa, sp, &t);
    defer if (seed) |sd| gpa.free(sd);
    const st = try gen.stats(gpa, &t, 511);
    try out.print("{s}: {d} layers x {d} experts, top {d}; first 511 tokens: busiest 10% {d:.0}%, 25% {d:.0}%, {d:.0} unused a layer, {d:.0}% chosen by the last token too (docs/09: 53%, 81%, 72)\n", .{ tp, t.layers, t.experts, t.k, 100 * st.top10, 100 * st.top25, st.unused, 100 * st.reuse });
    if (mbs.items.len == 0) try mbs.appendSlice(gpa, &.{ 768, 5939 });
    for (mbs.items) |mb| try budget(gpa, &t, mb, skip, quick, out);
    return 0;
}

/// VRAM the plan leaves unused past its 256 MB steps and min_slots (the experts could have it;
/// the adaptive runtime's 1-7 slot / 64 MB-grain growth is xadapt's, not the plan's).
fn leftover(p: placement.Plan) u64 {
    const v = p.vram orelse return 0;
    const used = p.trunk_bytes + placement.headroom + p.attn_bytes + p.mtp_bytes + p.xres_bytes + (p.xcache_mb << 20);
    return (v -| used) >> 20;
}

var cache_first: usize = placement.cache_first;
const slots_bit: u64 = 1 << 63; // a --slots entry in the budget list
var seed_path: ?[]const u8 = null;
var seed: ?[]f32 = null;

/// Decayed counts at lfu's default half-life from another trace's decode frequencies.
fn seedOf(io: std.Io, gpa: std.mem.Allocator, path: []const u8, t: *const rt.Trace) ![]f32 {
    const b = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited);
    defer gpa.free(b);
    var o = try rt.Trace.parse(gpa, b);
    defer o.deinit(gpa);
    if (o.layers != t.layers or o.experts != t.experts) return error.SeedShape;
    const acc = try xsim.accesses(gpa, &o);
    defer gpa.free(acc);
    const sd = try gpa.alloc(f32, t.layers * t.experts);
    @memset(sd, 0);
    for (acc) |x| sd[@as(usize, x.li) * t.experts + x.e] += 1;
    const steps: f32 = @floatFromInt(if (acc.len > 0) acc[acc.len - 1].step - acc[0].step + 1 else 1);
    const h = (xslots.Opts{}).half / @log(2.0);
    for (sd) |*v| v.* = v.* / steps * h;
    return sd;
}
var model: Model = .{};

fn badFlag(out: *std.Io.Writer, flag: []const u8) !u8 {
    return @import("cli_io.zig").badFlag(out, "bench xcache", flag, "usage: zn bench xcache --gen FILE [--tokens N --seed N --walk N --head X --lam-lo X --lam-hi X --s-lo X --s-hi X --mix X --stick X --topic-len X] | --trace FILE [--mb N | --slots N | --vram-free 4.5G] [--skip N] [--cache-first N] [--rt-us X --bw X --total-ms X --gpu-us X --conv-us X] [--quick]\n");
}

fn usage(out: *std.Io.Writer) !u8 {
    try out.writeAll("usage: zn bench xcache --gen FILE [--tokens N --seed N --walk N --head X --lam-lo X --lam-hi X --s-lo X --s-hi X --mix X --stick X --topic-len X] | --trace FILE [--mb N | --slots N | --vram-free 4.5G] [--skip N] [--cache-first N] [--rt-us X --bw X --total-ms X --gpu-us X --conv-us X] [--quick]\n");
    return 2;
}

const Row = struct { name: []const u8, quota: []usize, cfg: xsim.Cfg };

/// Every policy and split at `mb` MB of expert VRAM.
fn budget(gpa: std.mem.Allocator, t: *const rt.Trace, mb: u64, skip: usize, quick: bool, out: *std.Io.Writer) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const L = t.layers;
    const E = t.experts;
    const slot = placement.qwen4.slot;
    const n_slots: usize = @intCast(if (mb & slots_bit != 0) mb & ~slots_bit else (mb << 20) / slot);
    // the old plan: whole layers first, the rest a cache only past 16 slots a layer
    const nres = @min(L, n_slots / E);
    const left = n_slots - nres * E;
    const plan_q = try a.alloc(usize, L);
    for (plan_q, 0..) |*q, l| q.* = if (l < nres) E else if (left / L >= 16) @min(E, left / L) else 0;
    // the plan: the cache first, whole layers past cache_first slots a layer
    const nr = placement.residentFor(n_slots, L, E, cache_first);
    const new_q = try a.alloc(usize, L);
    for (new_q, 0..) |*q, l| q.* = if (l < nr) E else if (nr < L) @min(E, (n_slots - nr * E) / (L - nr)) else 0;
    const uni = try a.alloc(usize, L);
    @memset(uni, @min(E, n_slots / L));
    const glob = try globalQuota(a, t, n_slots, @max(skip, 512));
    try out.print("\n{d} MB of expert VRAM = {d} slots ({d:.1}% of experts): the old plan {d} resident layers + {d} a layer, the new {d} + {d}; uniform {d} a layer\n", .{ n_slots * slot >> 20, n_slots, 100 * @as(f64, @floatFromInt(n_slots)) / @as(f64, @floatFromInt(L * E)), nres, plan_q[L - 1], nr, new_q[L - 1], uni[0] });
    var rows: std.ArrayList(Row) = .empty;
    const lru2: xslots.Opts = .{ .policy = .lru2, .fills = 2 };
    try rows.append(a, .{ .name = "old plan, lru2 f2", .quota = plan_q, .cfg = .{ .quota = plan_q, .o = lru2 } });
    try rows.append(a, .{ .name = "new plan, lfu f3 h64", .quota = new_q, .cfg = .{ .quota = new_q } });
    const fills = if (quick) &[_]usize{ 2, 3 } else &[_]usize{ 2, 3, 4, 8, 16 };
    for (fills) |f| try rows.append(a, .{ .name = try std.fmt.allocPrint(a, "uniform lru2 f{d}", .{f}), .quota = uni, .cfg = .{ .quota = uni, .o = .{ .policy = .lru2, .fills = f } } });
    try rows.append(a, .{ .name = "uniform lru2 f64 (12-06)", .quota = uni, .cfg = .{ .quota = uni, .o = .{ .policy = .lru2, .fills = 64 } } });
    const halves = if (quick) &[_]f32{ 64, 128 } else &[_]f32{ 16, 64, 128, 256, 1024 };
    for (fills) |f| for (halves) |h| try rows.append(a, .{ .name = try std.fmt.allocPrint(a, "uniform lfu f{d} h{d}", .{ f, h }), .quota = uni, .cfg = .{ .quota = uni, .o = .{ .fills = f, .half = h } } });
    try rows.append(a, .{ .name = "uniform lfu f3 h1e6 (pin)", .quota = uni, .cfg = .{ .quota = uni, .o = .{ .fills = 3, .half = 1e6 } } });
    try rows.append(a, .{ .name = "uniform lru1 f3", .quota = uni, .cfg = .{ .quota = uni, .mode = .lru1, .o = .{ .fills = 3 } } });
    try rows.append(a, .{ .name = "uniform 2q f3", .quota = uni, .cfg = .{ .quota = uni, .mode = .twoq, .o = .{ .fills = 3 } } });
    const lw: xslots.Opts = .{ .half = 128, .weighted = true };
    try rows.append(a, .{ .name = "uniform lfu-w f3 h128", .quota = uni, .cfg = .{ .quota = uni, .o = lw } });
    try rows.append(a, .{ .name = "ranked quota lfu f3 h64", .quota = glob, .cfg = .{ .quota = glob } });
    // per-layer shares from the live counts (xshares), and Strata's batched swaps
    for ([_]u32{ 16, 64, 256 }) |rb| try rows.append(a, .{ .name = try std.fmt.allocPrint(a, "uniform lfu f3 h64 rebal{d}", .{rb}), .quota = uni, .cfg = .{ .quota = uni, .o = .{ .rebal = rb } } });
    try rows.append(a, .{ .name = "single pool lru f3", .quota = uni, .cfg = .{ .quota = uni, .mode = .pool, .o = .{ .fills = 3 } } });
    try rows.append(a, .{ .name = "single pool lru f64", .quota = uni, .cfg = .{ .quota = uni, .mode = .pool, .o = .{ .fills = 64 } } });
    for ([_]usize{ 3, 16, 192 }) |f| try rows.append(a, .{ .name = try std.fmt.allocPrint(a, "uniform strata f{d}", .{f}), .quota = uni, .cfg = .{ .quota = uni, .o = xslots.Opts.strata(f) } });
    for ([_]f32{ 0, 0.5, 2 }) |mg| try rows.append(a, .{ .name = try std.fmt.allocPrint(a, "single pool heat f3 h64 m{d}", .{mg}), .quota = uni, .cfg = .{ .quota = uni, .mode = .heat, .o = .{ .margin = mg } } });
    if (seed) |sd| {
        try rows.append(a, .{ .name = "seeded uniform lfu f3 h64", .quota = uni, .cfg = .{ .quota = uni, .seed = sd } });
        try rows.append(a, .{ .name = "seeded lfu rebal64", .quota = uni, .cfg = .{ .quota = uni, .seed = sd, .o = .{ .rebal = 64 } } });
        try rows.append(a, .{ .name = "seeded pool heat m0.5", .quota = uni, .cfg = .{ .quota = uni, .seed = sd, .mode = .heat, .o = .{ .margin = 0.5 } } });
    }
    var sr = xslots.Opts.strata(16);
    sr.rebal = 64;
    try rows.append(a, .{ .name = "uniform strata f16 rebal64", .quota = uni, .cfg = .{ .quota = uni, .o = sr } });
    try rows.append(a, .{ .name = "uniform warm-static 256", .quota = uni, .cfg = .{ .quota = uni, .mode = .warm, .warm = 256 } });
    try rows.append(a, .{ .name = "uniform static (oracle)", .quota = uni, .cfg = .{ .quota = uni, .mode = .static } });
    try rows.append(a, .{ .name = "global static (oracle)", .quota = glob, .cfg = .{ .quota = glob, .mode = .static } });
    try rows.append(a, .{ .name = "uniform belady (bound)", .quota = uni, .cfg = .{ .quota = uni, .mode = .belady } });
    const m = model;
    const base = m.baseMs(@floatFromInt(L), @floatFromInt(t.k));
    try out.writeAll("  policy                     hit%   saved MB/tok  fills/tok  fill MB/tok  trips/tok  idle%   ms/tok  tok/s\n");
    for (rows.items) |r| {
        const res = try xsim.run(gpa, t, withSkip(r.cfg, skip));
        const tok: f64 = @floatFromInt(@max(1, res.tokens));
        const per = struct {
            fn f(x: u64, n: f64) f64 {
                return @as(f64, @floatFromInt(x)) / n;
            }
        }.f;
        const miss = per(res.uses - res.hits, tok);
        const fl = per(res.fills, tok);
        var lc: f64 = 0; // cached layers
        for (r.quota) |q| lc += @floatFromInt(@intFromBool(q > 0 and q < E));
        const gpu = @max(0, lc * m.gpu_us / 1e3 - miss * m.xbytes / m.bw / 1e6);
        const ms = base + per(res.trips, tok) * m.rt_us / 1e3 + (miss + fl) * m.xbytes / m.bw / 1e6 + @max(0, fl * m.conv_us - m.hide_us) / 1e3 + gpu;
        const idle = 100 * per(res.idle, @floatFromInt(@max(1, res.trips)));
        try out.print("  {s:<25} {d:>5.1}  {d:>12.0}  {d:>9.2}  {d:>11.1}  {d:>9.1}  {d:>5.1}  {d:>7.2}  {d:>5.1}\n", .{ r.name, 100 * res.rate(), per(res.hits, tok) * m.xbytes / 1e6, fl, fl * m.xbytes / 1e6, per(res.trips, tok), idle, ms, 1e3 / ms });
    }
}

fn withSkip(c: xsim.Cfg, skip: usize) xsim.Cfg {
    var d = c;
    d.skip = skip;
    return d;
}

/// Slots a layer from the busiest (layer, expert) pairs of the first `n` steps, all layers
/// ranked together (the knapsack on static hit gain).
fn globalQuota(a: std.mem.Allocator, t: *const rt.Trace, n_slots: usize, n: usize) ![]usize {
    const L = t.layers;
    const E = t.experts;
    const cnt = try a.alloc(u32, L * E);
    @memset(cnt, 0);
    var step: u32 = 0;
    var prev: i32 = std.math.maxInt(i32);
    for (t.recs) |r| {
        if (r.prefill) continue;
        if (@as(i32, r.li) <= prev) step += 1;
        prev = r.li;
        if (step > n) break;
        for (t.ex[r.at..][0 .. @as(usize, r.rows) * t.k]) |e| {
            if (e != rt.none and e < E and r.li < L) cnt[@as(usize, r.li) * E + e] += 1;
        }
    }
    const ord = try a.alloc(u32, L * E);
    for (ord, 0..) |*o, i| o.* = @intCast(i);
    std.mem.sort(u32, ord, cnt, struct {
        fn f(c: []u32, x: u32, y: u32) bool {
            return c[x] > c[y] or (c[x] == c[y] and x < y);
        }
    }.f);
    const q = try a.alloc(usize, L);
    @memset(q, 0);
    for (ord[0..@min(n_slots, ord.len)]) |i| q[i / E] += 1;
    return q;
}
