//! `zn bench round`: speculative rounds (verify_dev) against plain steps on `zn bench step`'s
//! random model, with one weight copy an expert so the CPU reads DRAM (~0.35 GB of RAM).
//! Prints a round of n rows (the pending token and n-1 drafts) and two-branch trees: ms, the
//! CPU's expert part, GPU waits, trips, experts a layer; the CPU's expert pass alone over
//! rows x distinct experts; then spec_cost's tok/s at acceptance 0.5/0.7/0.85, 40 layers.
//! Random routers share almost no experts between rows; the model uses the paper's overlap.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const engine = @import("../engine/model.zig");
const sb = @import("step_bench.zig");
const verify_dev = @import("../engine/verify_dev.zig");
const moe = @import("../engine/moe.zig");
const prefill = @import("../engine/prefill.zig");
const cost = @import("../engine/spec_cost.zig");
const Gpu = engine.Gpu;
const Prof = @import("../engine/round_dev.zig").Prof;

const setenv = @import("../sys/pc.zig").setenv;

const max_n = 9;
const Med = struct { wall: f64, expert: f64, gpu: f64, trips: f64, distinct: f64, gpu_uses: f64 };

pub fn run(io: std.Io, gpa: std.mem.Allocator, out: *std.Io.Writer) !u8 {
    defer out.flush() catch {};
    _ = setenv("ZINC_XCACHE_MB", "0", 0); // every expert on the CPU unless asked
    const gpu = Gpu.init(gpa, 0) catch {
        try out.writeAll("zn bench round: no GPU (CUDA or Vulkan)\n");
        return 1;
    };
    defer gpu.deinit();
    const L = sb.env("ZINC_BENCH_LAYERS", 4);
    const vocab = sb.env("ZINC_BENCH_VOCAB", 248320 / 4);
    try out.writeAll("making random weights...\n");
    try out.flush();
    var model = try sb.build(gpa, L, vocab, 256); // one copy an expert
    defer model.deinit();
    const s = try engine.offload.upload(gpu, &model, .{ .reserve = 0, .q8 = true, .classes = false });
    if (s.skipped_bytes > 0) {
        try out.print("zn bench round: {d} MB did not fit in VRAM\n", .{s.skipped_bytes >> 20});
        return 1;
    }
    engine.devstep.gpu_attn = true;
    const d = try engine.devstep.Dev.init(gpa, gpu, &model);
    defer d.deinit();
    var st = try engine.State.init(gpa, &model);
    defer st.deinit();
    const pool = try engine.Pool.create(gpa, io, sb.env("ZINC_BENCH_THREADS", 8));
    defer pool.destroy();
    st.pool = pool;
    st.gpu = gpu;
    try d.push(&st);
    st.dev = d;
    for (0..sb.env("ZINC_BENCH_CTX", 1024)) |i| _ = try model.step(&st, @intCast((i * 7919) % vocab), false);
    d.greedy_rounds = true; // as greedy decoding: each row's argmax comes back
    const reps = sb.env("ZINC_BENCH_STEPS", 24);
    const fl: f64 = @floatFromInt(L);
    try out.print("{d} layers, vocab {d}, {d} reps, expert cache {s} MB\n", .{ L, vocab, reps, std.mem.span(libc.getenv("ZINC_XCACHE_MB").?) });

    // [n]: n = 0 plain steps, else rounds of n rows (all kept), interleaved
    var t: [max_n + 1][]Med = undefined;
    for (&t) |*x| x.* = try gpa.alloc(Med, reps);
    defer for (&t) |x| gpa.free(x);
    var toks: [2 * max_n]u32 = undefined;
    const logits = try gpa.alloc(f32, 2 * max_n * vocab);
    defer gpa.free(logits);
    for (0..reps + 2) |r| for (0..max_n + 1) |n| {
        for (&toks, 0..) |*x, i| x.* = @intCast((r * 131 + n * 17 + i * 7) % vocab);
        const v0 = if (d.vf) |v| v.prof else Prof{};
        const tr = gpu.trips;
        const b0 = gpu.busy_ns;
        const e0 = st.step_prof.moe;
        const w0 = Gpu.now();
        if (n == 0) {
            _ = try model.step(&st, toks[0], true);
        } else {
            try verify_dev.run(&model, &st, d, toks[0..n], &.{n}, logits, null);
            try verify_dev.keep(&model, &st, d, 0, toks[0..n], n);
        }
        const wall = Gpu.now() - w0;
        if (r < 2) continue; // graphs recorded
        const v1 = if (d.vf) |v| v.prof else Prof{};
        t[n][r - 2] = .{
            .wall = ms(wall),
            .expert = ms(st.step_prof.moe - e0),
            .gpu = ms(gpu.busy_ns - b0),
            .trips = @floatFromInt(gpu.trips - tr),
            .distinct = @as(f64, @floatFromInt(v1.distinct - v0.distinct)) / fl,
            .gpu_uses = @as(f64, @floatFromInt(v1.gpu_uses - v0.gpu_uses)) / fl,
        };
    };
    var med: [max_n + 1]Med = undefined;
    try out.writeAll("rows   ms  CPU experts  GPU waits  trips  experts a layer (CPU/VRAM)  ms a row\n");
    for (&t, &med, 0..) |x, *m, n| {
        m.* = median(x);
        const rows: f64 = @floatFromInt(@max(n, 1));
        try out.print("{s:>4} {d:>6.2} {d:>8.2} {d:>10.2} {d:>6.0}   {d:>6.1} / {d:<6.1}  {d:>12.2}\n", .{ if (n == 0) "step" else rowName(n), m.wall, m.expert, m.gpu, m.trips, m.distinct, m.gpu_uses, m.wall / rows });
    }
    if (libc.getenv("ZINC_BENCH_PROF") != null) for ([_]usize{ 1, max_n }) |n| try kernels(gpa, &model, &st, d, logits, n, out);
    try out.print("graphs: {d} replays, {d} re-records\n", .{ gpu.replays, gpu.rerecords });
    try trees(&model, &st, d, logits, reps, out);
    try gdnModes(&model, &st, d, logits, reps, out);
    const e = try expertPass(gpa, &model, &st, out);

    // the model on this rig: each size's trunk (round - its CPU experts) as measured, scaled
    // to 40 layers (the lm_head too: compare two ZINC_BENCH_LAYERS); experts by spec_cost
    const sc = 40 / fl;
    const vram = @as(f64, @floatFromInt(sb.env("ZINC_BENCH_VRAM", 20))) / 100;
    const draft = @as(f64, @floatFromInt(sb.env("ZINC_BENCH_DRAFT_US", 0))) / 1000;
    const c: cost.Costs = .{ .trunk_ms = 0, .row_ms = 0, .expert_ms = e[0], .pair_ms = e[1], .vram = vram };
    var tm: [max_n + 1]f64 = undefined; // [rows] ms, the drafts' included
    tm[0] = 0;
    for (1..max_n + 1) |n| tm[n] = (med[n].wall - med[n].expert) * sc + c.roundMs(n) + @as(f64, @floatFromInt(n - 1)) * draft;
    tm[1] = (med[0].wall - med[0].expert) * sc + c.roundMs(1); // no drafts: a plain step
    try out.print("model (40 layers): {d:.4} ms an expert, {d:.4} a pair, {d:.0}% of uses from VRAM (ZINC_BENCH_VRAM), draft {d:.2} ms; a round of n rows, ms:", .{ c.expert_ms, c.pair_ms, 100 * vram, draft });
    for (tm[1..]) |x| try out.print(" {d:.1}", .{x});
    try out.print("\n  plain {d:.1} tok/s\n", .{1000 / tm[1]});
    for ([_]f64{ 0.5, 0.7, 0.85 }) |a| {
        var k: usize = 0;
        for (1..max_n) |i| if (cost.chainTokens(&.{a}, i) / tm[i + 1] > cost.chainTokens(&.{a}, k) / tm[k + 1]) {
            k = i;
        };
        try out.print("  acceptance {d:.2}: best depth {d}, {d:.1} tok/s ({d:.2} tokens a round)\n", .{ a, k, 1000 * cost.chainTokens(&.{a}, k) / tm[k + 1], cost.chainTokens(&.{a}, k) });
    }
    for ([_]usize{ 4000, 200 }) |rounds| try simulate(&tm, rounds, out);
    return 0;
}

/// Depth policies on these round times, drafts held with probability a each: tok/s of a
/// fixed depth 2 and 8 (gen's MTP and lookup defaults) and spec.Depth from cold, each
/// reply `rounds` long (averaged over 4000 rounds).
fn simulate(tm: []const f64, rounds: usize, out: *std.Io.Writer) !void {
    try out.print("simulated tok/s, replies of {d} rounds (fixed 2 / fixed 8 / adaptive):", .{rounds});
    var prng = std.Random.DefaultPrng.init(5);
    const rnd = prng.random();
    for ([_]f64{ 0.2, 0.5, 0.7, 0.85 }) |a| {
        try out.print("  a={d:.2}", .{a});
        for (0..3) |pol| {
            var dp: engine.spec.Depth = .{};
            var toks: f64 = 0;
            var time: f64 = 0;
            for (0..4000) |r| {
                if (r % rounds == 0) dp = .{};
                const k = switch (pol) {
                    0 => 2,
                    1 => 8,
                    else => dp.pick(8),
                };
                var acc: usize = 0;
                while (acc < k and rnd.float(f64) < a) acc += 1;
                const t = tm[k + 1] * (0.95 + 0.1 * rnd.float(f64));
                dp.timed(k + 1, @intFromFloat(t * 1e6), 0, k, null);
                dp.observe(acc, k);
                toks += @floatFromInt(acc + 1);
                time += t;
            }
            try out.print("{s}{d:.1}", .{ if (pol == 0) " " else " / ", 1000 * toks / time });
        }
    }
    try out.writeAll("\n");
}

/// ZINC_BENCH_PROF=1: each kernel's time in a round of n rows (events, graphs off).
fn kernels(gpa: std.mem.Allocator, m: *const engine.Model, st: *engine.State, d: *engine.devstep.Dev, logits: []f32, n: usize, out: *std.Io.Writer) !void {
    const prof = @import("../engine/gpu_prof.zig");
    var toks: [max_n]u32 = undefined;
    for (&toks, 0..) |*x, i| x.* = @intCast(i * 5 + 3);
    prof.on = true;
    prof.reset();
    const reps = 4;
    for (0..reps) |_| {
        try verify_dev.run(m, st, d, toks[0..n], &.{n}, logits, null);
        try verify_dev.keep(m, st, d, 0, toks[0..n], n);
    }
    prof.on = false;
    prof.collect();
    const rows = try prof.entries(gpa);
    defer gpa.free(rows);
    var sum: f64 = 0;
    for (rows) |r| sum += r.t.ms / reps;
    try out.print("kernels, a round of {d} rows ({d:.2} ms):\n", .{ n, sum });
    for (rows) |r| {
        const t = r.t.ms / reps;
        if (r.t.n == 0 or t < 0.02) continue;
        try out.print("  {s:<40} {d:>4} {d:>7.3} ms\n", .{ r.k, r.t.n / reps, t });
    }
}

fn rowName(n: usize) []const u8 {
    const names = [_][]const u8{ "", "1", "2", "3", "4", "5", "6", "7", "8", "9" };
    return names[n];
}

/// Two-branch trees (gpu_attn's mirror): ms a round, kept to the first branch's end.
fn trees(m: *const engine.Model, st: *engine.State, d: *engine.devstep.Dev, logits: []f32, reps: usize, out: *std.Io.Writer) !void {
    const shapes = [_][2]usize{ .{ 3, 3 }, .{ 5, 3 }, .{ 9, 5 } };
    try out.writeAll("trees (branch rows):");
    for (shapes) |sh| {
        var nodes: [2 * max_n]u32 = undefined;
        const ts = try std.heap.page_allocator.alloc(f64, reps);
        defer std.heap.page_allocator.free(ts);
        for (0..reps + 2) |r| {
            for (&nodes, 0..) |*x, i| x.* = @intCast((r * 37 + i * 11) % m.cfg.vocab_size);
            nodes[sh[0]] = nodes[0];
            const w0 = Gpu.now();
            verify_dev.run(m, st, d, nodes[0 .. sh[0] + sh[1]], &.{ sh[0], sh[1] }, logits, null) catch |e| {
                try out.print(" {d}+{d} {s}", .{ sh[0], sh[1], @errorName(e) });
                break;
            };
            try verify_dev.keep(m, st, d, 0, nodes[0..sh[0]], sh[0]);
            if (r >= 2) ts[r - 2] = ms(Gpu.now() - w0);
        } else {
            std.mem.sort(f64, ts, {}, std.sort.asc(f64));
            try out.print(" {d}+{d} {d:.2} ms", .{ sh[0], sh[1], ts[reps / 2] });
        }
    }
    try out.writeAll("\n");
}

/// Rounds with the GDN state copied (ZINC_GDN_SNAP) against none (gdn_tree), interleaved:
/// chains of n kept whole or cut to one row, and a 5+5 tree kept to its first branch.
fn gdnModes(m: *const engine.Model, st: *engine.State, d: *engine.devstep.Dev, logits: []f32, reps: usize, out: *std.Io.Writer) !void {
    const gdn_round = @import("../engine/gdn_round.zig");
    defer gdn_round.snap = null;
    const Case = struct { segs: []const usize, kept: usize };
    const cases = [_]Case{ .{ .segs = &.{2}, .kept = 2 }, .{ .segs = &.{2}, .kept = 1 }, .{ .segs = &.{5}, .kept = 5 }, .{ .segs = &.{5}, .kept = 1 }, .{ .segs = &.{9}, .kept = 9 }, .{ .segs = &.{9}, .kept = 1 }, .{ .segs = &.{ 5, 5 }, .kept = 5 } };
    try out.writeAll("GDN copies / none, ms a round (rows kept):");
    for (cases) |cs| {
        var ts: [2][]f64 = undefined;
        for (&ts) |*x| x.* = try std.heap.page_allocator.alloc(f64, reps);
        defer for (ts) |x| std.heap.page_allocator.free(x);
        var n: usize = 0;
        for (cs.segs) |l| n += l;
        var nodes: [2 * max_n]u32 = undefined;
        for (0..reps + 2) |r| for (0..2) |mode| {
            gdn_round.snap = mode == 0;
            for (nodes[0..n], 0..) |*x, i| x.* = @intCast((r * 29 + i * 13 + mode) % m.cfg.vocab_size);
            if (cs.segs.len > 1) nodes[cs.segs[0]] = nodes[0];
            const w0 = Gpu.now();
            verify_dev.run(m, st, d, nodes[0..n], cs.segs, logits, null) catch |e| {
                try out.print(" {s}", .{@errorName(e)});
                return;
            };
            try verify_dev.keep(m, st, d, 0, nodes[0..cs.segs[0]], cs.kept);
            if (r >= 2) ts[mode][r - 2] = ms(Gpu.now() - w0);
        };
        for (ts) |x| std.mem.sort(f64, x, {}, std.sort.asc(f64));
        try out.print("  {d}", .{cs.segs[0]});
        if (cs.segs.len > 1) try out.print("+{d}", .{cs.segs[1]});
        try out.print("({d}) {d:.2}/{d:.2}", .{ cs.kept, ts[0][reps / 2], ts[1][reps / 2] });
    }
    try out.writeAll("\n");
}

/// The CPU's grouped expert pass (moe.batchChosen, one layer) for rows x distinct experts,
/// new experts each time; returns ms an expert (at 8 rows) and ms a (row, expert) pair.
fn expertPass(gpa: std.mem.Allocator, m: *const engine.Model, st: *engine.State, out: *std.Io.Writer) ![2]f64 {
    const c = &m.cfg;
    const H = c.hidden_size;
    const k = c.top_k;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var ch = try prefill.Chunk.init(arena.allocator(), m, max_n);
    for (ch.xs, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 17)) / 17 - 0.5;
    const ns = [_]usize{ 1, 2, 4, 8 };
    const ds = [_]usize{ 8, 16, 32, 64 };
    var tm: [ns.len][ds.len]f64 = @splat(@splat(0));
    var base: usize = 0;
    const reps = 40;
    try out.writeAll("CPU expert pass, ms a layer (rows x distinct experts):\n");
    for (ns, 0..) |n, ni| for (ds, 0..) |dn, di| {
        if (dn > n * k) continue;
        var ts: [reps]f64 = undefined;
        for (&ts) |*x| {
            for (0..n) |r| for (0..k) |j| {
                ch.mb.sel[r * k + j] = @intCast((base + (r * k + j) % dn) % c.num_experts);
                ch.mb.wts[r * k + j] = 0.125;
            };
            base += dn;
            const t0 = Gpu.now();
            moe.batchChosen(c, st, &m.layers[0].moe, 0, &ch.mb, n, ch.xs[0 .. n * H], ch.ys[0 .. n * H]);
            x.* = ms(Gpu.now() - t0);
        }
        std.mem.sort(f64, &ts, {}, std.sort.asc(f64));
        tm[ni][di] = ts[reps / 2];
        try out.print("  {d} x {d:>2}: {d:.3}\n", .{ n, dn, tm[ni][di] });
    };
    const per_e = (tm[3][3] - tm[3][0]) / 56; // 8 rows, 64 pairs, 8 -> 64 experts
    const per_p = @max(0, (tm[3][0] - tm[0][0]) / 56); // 8 experts, 8 -> 64 pairs
    return .{ per_e, per_p };
}

fn median(x: []Med) Med {
    var r: Med = undefined;
    inline for (comptime std.meta.fieldNames(Med)) |f| {
        var v: [256]f64 = undefined;
        const n = @min(x.len, v.len);
        for (x[0..n], v[0..n]) |a, *b| b.* = @field(a, f);
        std.mem.sort(f64, v[0..n], {}, std.sort.asc(f64));
        @field(r, f) = v[n / 2];
    }
    return r;
}

fn ms(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1e6;
}
