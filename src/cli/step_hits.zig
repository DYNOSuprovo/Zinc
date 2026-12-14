//! `ZINC_BENCH_HITS=5,38,85 zn bench step`: the routing on the GPU (xroute.zig) against
//! the CPU's at set cache hit rates. The router's logits come from a synthetic trace: each
//! of a layer's experts is a cached one with that probability (ZINC_BENCH_ALLHIT=f: also a
//! share f of layers with every expert cached). Fills are frozen after a warm-up, so the
//! rate holds. Rounds alternate the two modes; medians and the paired difference.
const std = @import("std");
const engine = @import("../engine/model.zig");
const xroute = @import("../engine/xroute.zig");
const Gpu = engine.Gpu;

const Trace = struct {
    rnd: std.Random,
    logits: []f32, // [L][E]
    uses: u64 = 0,
    hit: u64 = 0,
    layers: u64 = 0,
    all: u64 = 0, // layers with every expert cached

    /// One token's logits: k experts a layer, each cached with probability p.
    fn token(t: *Trace, xc: *const engine.xcache.XCache, k: usize, p: f32, allhit: f32) void {
        const E = xc.experts;
        for (0..xc.layers) |li| {
            const l = t.logits[li * E ..][0..E];
            for (l) |*v| v.* = t.rnd.float(f32) * 2 - 1;
            const so = xc.s.slot_of[li * E ..][0..E];
            const every = t.rnd.float(f32) < allhit;
            const q = if (allhit < 1) std.math.clamp((p - allhit) / (1 - allhit), 0, 1) else 1;
            var n_hit: usize = 0;
            for (0..k) |_| {
                const want = every or t.rnd.float(f32) < q;
                var e = t.rnd.uintLessThan(usize, E);
                var tries: usize = 0;
                while ((l[e] > 2 or (so[e] >= 0) != want) and tries < 64 * E) : (tries += 1) e = (e + 1) % E;
                l[e] = 4 + t.rnd.float(f32);
                n_hit += @intFromBool(so[e] >= 0);
            }
            t.uses += k;
            t.hit += n_hit;
            t.layers += 1;
            t.all += @intFromBool(n_hit == k);
        }
    }
};

fn median(x: []f64) f64 {
    std.mem.sort(f64, x, {}, std.sort.asc(f64));
    return x[x.len / 2];
}

pub fn run(gpa: std.mem.Allocator, model: *const engine.Model, st: *engine.State, spec: []const u8, reps: usize, out: *std.Io.Writer) !u8 {
    const xr_saved = .{ xroute.on, xroute.pipe }; // run leaves the routing flags as it found them
    defer xroute.on, xroute.pipe = xr_saved;
    const c = &model.cfg;
    const d = st.dev.?;
    const gpu = d.gpu;
    const xc = d.xc orelse {
        try out.writeAll("zn bench step: no expert cache\n");
        return 1;
    };
    const L = model.layers.len;
    const E = c.num_experts;
    const buf = try gpu.allocF32(L * E);
    defer gpu.freeDev(buf);
    engine.devstep.bench_logits = buf;
    defer engine.devstep.bench_logits = null;
    var prng = std.Random.DefaultPrng.init(0x417);
    var tr: Trace = .{ .rnd = prng.random(), .logits = try gpa.alloc(f32, L * E) };
    defer gpa.free(tr.logits);
    const allhit: f32 = if (std.c.getenv("ZINC_BENCH_ALLHIT")) |v| std.fmt.parseFloat(f32, std.mem.span(v)) catch 0 else 0;
    // warm-up: misses only, until every slot is filled; then no more fills
    for (0..xc.quota * L / @max(1, xc.s.o.fills) + 16) |i| {
        tr.token(xc, c.top_k, 0, 0);
        try gpu.put(buf, tr.logits);
        _ = try model.step(st, @intCast(i % c.vocab_size), true);
    }
    xc.s.o.fills = 0;
    try out.print("cache: {d} slots a layer, fills frozen; {d} layers; ms a token, CPU routing vs GPU routing (flags taken at once, or a layer behind) ({d} tokens a round)\n", .{ xc.quota, L, reps });
    const n = if (std.c.getenv("ZINC_BENCH_ROUNDS")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch 15 else 15;
    const names = [_][]const u8{ "CPU routing", "GPU, flags at once", "GPU, a layer behind" };
    const ts = try gpa.alloc(f64, 3 * reps);
    defer gpa.free(ts);
    const diff = try gpa.alloc(f64, 2 * n * reps); // CPU minus each GPU mode, token by token
    defer gpa.free(diff);
    const tot = try gpa.alloc(f64, 3 * n);
    defer gpa.free(tot);
    var it = std.mem.tokenizeScalar(u8, spec, ',');
    while (it.next()) |s| {
        const pct = std.fmt.parseFloat(f32, s) catch continue;
        const p = pct / 100;
        var cpu: [3]u64 = .{ 0, 0, 0 }; // CPU experts: the same work in each mode
        var rec: [3]u64 = .{ 0, 0, 0 }; // graphs recorded again while timed
        tr.uses = 0;
        tr.hit = 0;
        tr.layers = 0;
        tr.all = 0;
        for (0..n) |r| {
            for (0..3) |j| { // the modes in turn, each first in a third of the rounds
                const m = (r + j) % 3;
                xroute.on = m > 0;
                xroute.pipe = m == 2;
                for (0..4) |i| _ = try tok(model, st, &tr, buf, p, allhit, 1000 + i); // its graphs again
                prng = std.Random.DefaultPrng.init(0x5eed + r); // every mode: the same tokens
                const p0 = st.step_prof.moe;
                const r0 = gpu.rerecords;
                for (0..reps) |i| ts[m * reps + i] = try tok(model, st, &tr, buf, p, allhit, r * reps + i);
                cpu[m] += st.step_prof.moe - p0;
                rec[m] += gpu.rerecords - r0;
                var sum: f64 = 0;
                for (ts[m * reps ..][0..reps]) |x| sum += x;
                tot[m * n + r] = sum / @as(f64, @floatFromInt(reps));
            }
            for (0..reps) |i| for (0..2) |g| {
                diff[(g * n + r) * reps + i] = ts[i] - ts[(g + 1) * reps + i];
            };
        }
        xroute.on = true;
        xroute.pipe = true;
        const fl: f64 = @floatFromInt(L);
        try out.print("  hits {d:.1}% (asked {d:.0}), all-hit layers {d:.1}%:\n", .{
            100 * @as(f64, @floatFromInt(tr.hit)) / @as(f64, @floatFromInt(@max(1, tr.uses))),
            pct,
            100 * @as(f64, @floatFromInt(tr.all)) / @as(f64, @floatFromInt(@max(1, tr.layers))),
        });
        for (0..3) |m| {
            const idle = try idleOf(model, st, &tr, buf, p, allhit, m, reps);
            try out.print("    {s:<20} {d:.3} ms a token (GPU idle {d:.3}), CPU experts {d:.3} ms, {d} graphs recorded again", .{ names[m], median(tot[m * n ..][0..n]), idle, @as(f64, @floatFromInt(cpu[m])) / 1e6 / @as(f64, @floatFromInt(n * reps)), rec[m] });
            if (m > 0) {
                const sv = median(diff[(m - 1) * n * reps ..][0 .. n * reps]);
                try out.print("; saved {d:.3} ms ({d:.1} us a layer, {d:.2} ms at 40 layers)", .{ sv, sv * 1e3 / fl, sv * 40 / fl });
            }
            try out.writeAll("\n");
        }
    }
    try flagLatency(gpu, d, out);
    // the routing's kernels, timed with events (graphs off), at the last rate
    const prof = @import("../engine/gpu_prof.zig");
    for (0..2) |m| {
        xroute.on = m == 1;
        prof.on = true;
        prof.reset();
        for (0..8) |i| {
            tr.token(xc, c.top_k, 0.85, allhit);
            try gpu.put(buf, tr.logits);
            _ = try model.step(st, @intCast(i), true);
        }
        prof.on = false;
        prof.collect();
        const rows = try prof.entries(gpa);
        defer gpa.free(rows);
        try out.print("  {s} routing, us a call:", .{if (m == 1) "GPU" else "CPU"});
        for (rows) |e| if (e.t.n > 0 and (std.mem.startsWith(u8, e.k, "k_x") or std.mem.startsWith(u8, e.k, "k_handoff") or std.mem.startsWith(u8, e.k, "k_fetch") or std.mem.startsWith(u8, e.k, "k_add "))) {
            try out.print(" {s} {d:.1},", .{ e.k, e.t.ms * 1e3 / @as(f64, @floatFromInt(e.t.n)) });
        };
        try out.writeAll("\n");
    }
    xroute.on = true;
    return 0;
}

/// One token of the trace; ms.
fn tok(model: *const engine.Model, st: *engine.State, tr: *Trace, buf: anytype, p: f32, allhit: f32, i: usize) !f64 {
    const c = &model.cfg;
    tr.token(st.dev.?.xc.?, c.top_k, p, allhit);
    try st.dev.?.gpu.put(buf, tr.logits);
    const t0 = Gpu.now();
    _ = try model.step(st, @intCast((i * 104729) % c.vocab_size), true);
    return @as(f64, @floatFromInt(Gpu.now() - t0)) / 1e6;
}

/// Mode m's GPU idle time, ms a token: its wall time less its segments' GPU time.
fn idleOf(model: *const engine.Model, st: *engine.State, tr: *Trace, buf: anytype, p: f32, allhit: f32, m: usize, reps: usize) !f64 {
    const prof = @import("../engine/gpu_prof.zig");
    const saved = .{ xroute.on, xroute.pipe }; // restore what was there, not "on"
    defer xroute.on, xroute.pipe = saved;
    xroute.on = m > 0;
    xroute.pipe = m == 2;
    for (0..4) |i| _ = try tok(model, st, tr, buf, p, allhit, i);
    prof.segs = true;
    prof.reset();
    var wall: f64 = 0;
    for (0..reps) |i| wall += try tok(model, st, tr, buf, p, allhit, i);
    prof.segs = false;
    prof.collect();
    const segs = try prof.entries(st.dev.?.gpa);
    defer st.dev.?.gpa.free(segs);
    var busy: f64 = 0;
    for (segs) |e| busy += e.t.ms;
    return (wall - busy) / @as(f64, @floatFromInt(reps));
}

/// From launch to the host seeing the flag (median of 400, graphs on): k_xroute (routing,
/// lookup, x down) against the CPU routing's handoff (x and the logits down).
fn flagLatency(gpu: *Gpu, d: anytype, out: *std.Io.Writer) !void {
    const r = d.xr orelse return;
    const xc = d.xc.?;
    const H = xc.hidden;
    var t: [2][400]f64 = undefined;
    for (0..400) |i| for (0..2) |m| {
        gpu.stepBeginAt(30 + m);
        const t0 = Gpu.now();
        if (m == 0) try gpu.get(d.host_xl[0 .. H + r.experts], d.xl) else {
            r.clear();
            try r.lookup(gpu, xc, 0, d.xl + H * 4, 8, true, d.xl, d.pinned[0].dev_ptr, H);
            try gpu.segEnd();
            _ = try r.wait(gpu, 0);
        }
        t[m][i] = @as(f64, @floatFromInt(Gpu.now() - t0)) / 1e3;
    };
    try hal_sync(gpu);
    try out.print("  launch to flag (median): handoff {d:.1} us, k_xroute {d:.1} us\n", .{ median(&t[0]), median(&t[1]) });
}

fn hal_sync(gpu: *Gpu) !void {
    try @import("../gpu/hal.zig").Backend.syncStream(gpu.stream);
}
