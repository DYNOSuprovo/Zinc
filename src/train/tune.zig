//! Self-distillation of the head on stored windows: AdamW over the trained values, a window
//! a step, every 20th window held out (data.isHeld) for the loss and agreement it reports. Keeps the
//! values with the best held-out agreement (the draft's acceptance at depth 1); stops after
//! `patience` evaluations without a better one.
const std = @import("std");
const shutdown = @import("../sys/shutdown.zig");
const Pool = @import("../engine/pool.zig").Pool;
const nn = @import("nn.zig");
const head = @import("head.zig");
const loss = @import("loss.zig");
const data = @import("data.zig");

pub const Opts = struct {
    steps: usize = 1000,
    lr: f32 = 5e-5,
    warmup: usize = 50,
    clip: f32 = 1.0,
    wd: f32 = 0,
    eval_every: usize = 100,
    eval_windows: usize = 16,
    patience: usize = 4, // 0: never stop early
    seed: u64 = 1,
    /// Each id's row in a draft vocabulary's lm_head (net.lm_head its rows), or null.
    map: ?[]const ?u32 = null,
};

pub const Eval = struct {
    loss: f64 = 0, // mean KL per position
    agree: f64 = 0, // head top-1 = main model top-1
};

pub const Result = struct { before: Eval, after: Eval };

const Run = struct {
    gpa: std.mem.Allocator,
    pool: ?*Pool,
    net: *head.Net,
    rd: *data.Reader,
    win: data.Window,
    arena: std.heap.ArenaAllocator,
    map: ?[]const ?u32,

    /// One window: its loss stats, and gradients added when `grad`.
    fn window(r: *Run, i: usize, grad: bool) !loss.Stats {
        _ = r.arena.reset(.retain_capacity);
        try r.rd.read(i, &r.win);
        const c: nn.Ctx = .{ .gpa = r.gpa, .a = r.arena.allocator(), .pool = r.pool };
        const n: usize = r.rd.h.n;
        const H = r.net.cfg.hidden_size;
        const xf = try c.alloc(n * H);
        var f = try r.net.forward(c, n, r.win.hid, r.win.tok1, xf);
        const dxf = if (grad) try c.zeros(n * H) else null;
        const s = try loss.runMap(c, r.net.lm_head, r.map, n, r.rd.h.k, xf, r.win.ids, r.win.lq, 1.0 / @as(f32, @floatFromInt(n)), dxf);
        if (grad) try r.net.backward(c, n, &f, dxf.?);
        return s;
    }

    fn eval(r: *Run, list: []const u32) !Eval {
        var l: f64 = 0;
        var a: usize = 0;
        var n: usize = 0;
        for (list) |i| {
            const s = try r.window(i, false);
            l += s.loss;
            a += s.agree;
            n += s.n;
        }
        const nf: f64 = @floatFromInt(@max(n, 1));
        return .{ .loss = l / nf, .agree = @as(f64, @floatFromInt(a)) / nf };
    }
};

pub fn train(gpa: std.mem.Allocator, pool: ?*Pool, net: *head.Net, rd: *data.Reader, o: Opts, out: ?*std.Io.Writer) !Result {
    const nw: usize = rd.h.windows;
    if (nw == 0) return error.NoData;
    if (rd.h.width != net.cfg.hidden_size * net.cfg.hc_count or rd.h.vocab != net.cfg.vocab_size) return error.DataMismatch;
    var held: usize = 0;
    for (0..nw) |i| held += @intFromBool(data.isHeld(nw, i));
    const n_train = nw - held;
    var ar = std.heap.ArenaAllocator.init(gpa);
    defer ar.deinit();
    var r: Run = .{ .gpa = gpa, .pool = pool, .net = net, .rd = rd, .win = try data.Window.alloc(ar.allocator(), rd.h), .arena = std.heap.ArenaAllocator.init(gpa), .map = o.map };
    defer r.arena.deinit();
    const m = try ar.allocator().alloc(f32, net.theta.len);
    const v = try ar.allocator().alloc(f32, net.theta.len);
    @memset(m, 0);
    @memset(v, 0);
    const ev = try data.heldList(ar.allocator(), nw, o.eval_windows);
    if (ev.len == 0) return error.NoHeldOut; // one window: nothing to pick the best head by
    const order = try ar.allocator().alloc(u32, n_train);
    var j: usize = 0;
    for (0..nw) |i| if (!data.isHeld(nw, i)) {
        order[j] = @intCast(i);
        j += 1;
    };
    var prng = std.Random.DefaultPrng.init(o.seed);
    const rnd = prng.random();

    const before = try r.eval(ev);
    const best_theta = try ar.allocator().dupe(f32, net.theta);
    var best = before;
    var stale: usize = 0;
    if (out) |w| {
        w.print("mtp-tune: {d} windows of {d} ({d} held out), {d} values trained; held-out KL {d:.4}, top-1 agreement {d:.2}%\n", .{ nw, rd.h.n, held, net.theta.len, before.loss, 100 * before.agree }) catch {};
        w.flush() catch {}; // a failed progress line must not end the run
    }
    const b1: f32 = 0.9;
    const b2: f32 = 0.999;
    var tl: f64 = 0;
    var ta: usize = 0;
    var tn: usize = 0;
    for (0..o.steps) |s| {
        try shutdown.check();
        if (s % n_train == 0) rnd.shuffle(u32, order);
        @memset(net.grad, 0);
        const st = try r.window(order[s % n_train], true);
        tl += st.loss;
        ta += st.agree;
        tn += st.n;
        var g2: f64 = 0;
        for (net.grad) |g| g2 += g * g;
        const gn: f32 = @floatCast(@sqrt(g2));
        const clip = if (gn > o.clip) o.clip / gn else 1;
        const lr = schedule(o, s);
        const t: f32 = @floatFromInt(s + 1);
        const c1 = 1 - std.math.pow(f32, b1, t);
        const c2 = 1 - std.math.pow(f32, b2, t);
        for (net.theta, net.grad, m, v) |*p, g0, *mm, *vv| {
            const g = g0 * clip;
            mm.* = b1 * mm.* + (1 - b1) * g;
            vv.* = b2 * vv.* + (1 - b2) * g * g;
            p.* -= lr * ((mm.* / c1) / (@sqrt(vv.* / c2) + 1e-8) + o.wd * p.*);
        }
        const last = s + 1 == o.steps;
        if ((s + 1) % o.eval_every == 0 or last) {
            const e = try r.eval(ev);
            const better = e.agree > best.agree or (e.agree == best.agree and e.loss < best.loss);
            if (better) {
                best = e;
                @memcpy(best_theta, net.theta);
                stale = 0;
            } else stale += 1;
            if (out) |w| {
                const nf: f64 = @floatFromInt(@max(tn, 1));
                w.print("step {d}/{d}: train KL {d:.4} top-1 {d:.2}% | held-out KL {d:.4} top-1 {d:.2}%{s} | lr {e:.2} |g| {d:.3}\n", .{ s + 1, o.steps, tl / nf, 100 * @as(f64, @floatFromInt(ta)) / nf, e.loss, 100 * e.agree, if (better) " (best)" else "", lr, gn }) catch {};
                w.flush() catch {}; // a failed progress line must not end the run
            }
            tl = 0;
            ta = 0;
            tn = 0;
            if (o.patience > 0 and stale >= o.patience) {
                if (out) |w| w.print("mtp-tune: no better held-out agreement in {d} evaluations: stopping\n", .{stale}) catch {};
                break;
            }
        }
    }
    @memcpy(net.theta, best_theta);
    return .{ .before = before, .after = best };
}

/// Linear warmup, then cosine down to a tenth.
fn schedule(o: Opts, s: usize) f32 {
    if (s < o.warmup) return o.lr * @as(f32, @floatFromInt(s + 1)) / @as(f32, @floatFromInt(o.warmup));
    const span: f32 = @floatFromInt(@max(1, o.steps - @min(o.steps, o.warmup)));
    const x = @as(f32, @floatFromInt(s - o.warmup)) / span;
    return o.lr * (0.1 + 0.45 * (1 + @cos(std.math.pi * @min(x, 1))));
}
