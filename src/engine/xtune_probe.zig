//! `zn quant --probe LAYER --methods LIST`: quantize a sample of one layer's experts with
//! each method and compare on tokens not used to fit (every 4th block of 64, as
//! gptq_probe): gate, up and down output error with full-precision inputs, and the error of
//! the whole expert's output with both matrices quantized.
const std = @import("std");
const Model = @import("model.zig").Model;
const State = @import("state.zig").State;
const Pool = @import("pool.zig").Pool;
const Walk = @import("walk.zig").Walk;
const gl = @import("gptq_layer.zig");
const gptq = @import("gptq.zig");
const xtune = @import("xtune.zig");
const ar = @import("autoround.zig");
const rot = @import("rot.zig");
const Format = @import("qmat.zig").Format;
const Stats = @import("xwrite.zig").Stats;

pub const Method = enum {
    gptq,
    refine,
    gptaq,
    awq,
    @"ar-matrix",
    ar,
    @"ar-gptq",
    @"awq-ar-gptq",

    fn options(m: Method, base: gl.Options) gl.Options {
        var o = base;
        o.refine = if (m == .refine) @max(base.refine, 2) else 0;
        o.gptaq = m == .gptaq;
        o.awq = m == .awq or m == .@"awq-ar-gptq";
        o.round = switch (m) {
            .@"ar-matrix" => .ar_matrix,
            .ar => .ar,
            .@"ar-gptq", .@"awq-ar-gptq" => .ar_gptq,
            else => .gptq,
        };
        return o;
    }
};
const max_methods = std.enums.values(Method).len;
/// gate, up, down, expert output
const parts = 4;

fn heldOut(t: u32) bool {
    return (t / 64) % 4 == 3;
}

const Res = struct {
    e: usize = 0,
    n: usize = 0,
    ne: usize = 0,
    held: [max_methods][parts]Stats = @splat(@splat(.{})),
    ns: [max_methods]u64 = @splat(0),
};

const now = @import("gpu.zig").Gpu.now;

fn transposed(gpa: std.mem.Allocator, x: []const f32, n: usize, d: usize) ![]f32 {
    const t = try gpa.alloc(f32, d * @max(n, 1));
    for (0..n) |i| for (0..d) |c| {
        t[c * n + i] = x[i * d + c];
    };
    return t;
}

pub fn run(gpa: std.mem.Allocator, pool: ?*Pool, m: *const Model, st: *State, ids: []const u32, li: usize, o: gl.Options, methods: []const Method, samples: usize, out: *std.Io.Writer) !void {
    const c = &m.cfg;
    const H = c.hidden_size;
    const I = c.moe_inter;
    const E = c.num_experts;
    if (o.rot_seed != null and !(rot.ok(H) and rot.ok(I))) return error.RotateNeedsPowerOfTwo; // fwht overruns other sizes
    var walk = try Walk.init(gpa, m, st, ids, o.window, o.chunk);
    defer walk.deinit();
    walk.dev = o.dev;
    var col = try gl.Collector.init(gpa, m, &walk.base);
    defer col.deinit();
    for (0..li) |l| try walk.layer(l);
    const saved = st.collect;
    st.collect = col.hook();
    try walk.layer(li);
    st.collect = saved;
    if (col.failed) return error.OutOfMemory;
    if (o.rot_seed) |seed| try gl.rotateInputs(gpa, pool, &col, seed, li, false);
    const ro: ?rot.Rot = if (o.rot_seed) |seed| try rot.Rot.init(gpa, seed, li, H, I) else null;
    defer if (ro) |r| r.deinit(gpa);

    // layer averages from the fitting tokens only
    var train: std.ArrayList(f32) = .empty;
    defer train.deinit(gpa);
    for (0..col.all.items.len / H) |t| if (!heldOut(@intCast(t))) try train.appendSlice(gpa, col.all.items[t * H ..][0..H]);
    var acts: std.ArrayList(f32) = .empty;
    defer acts.deinit(gpa);
    for (0..E) |e| for (col.tok[e].items, 0..) |t, r| if (!heldOut(t)) try acts.appendSlice(gpa, col.act[e].items[r * I ..][0..I]);
    const avg = [2][]f32{ try gl.avgRows(gpa, pool, train.items, H), try gl.avgRows(gpa, pool, acts.items, I) };
    defer for (avg) |a| gpa.free(a);
    @import("linalg.zig").symmetrize(avg[1], I);

    var order: [1024]u32 = undefined;
    for (0..E) |e| order[e] = @intCast(e);
    std.mem.sort(u32, order[0..E], &col, struct {
        fn f(cl: *gl.Collector, a: u32, b: u32) bool {
            return cl.count(a) > cl.count(b);
        }
    }.f);
    const ns = @min(samples, E);
    const res = try gpa.alloc(Res, ns);
    defer gpa.free(res);
    for (res, 0..) |*r, i| r.* = .{ .e = order[i * E / ns] };

    const Job = struct {
        gpa: std.mem.Allocator,
        m: *const Model,
        li: usize,
        col: *const gl.Collector,
        o: gl.Options,
        methods: []const Method,
        avg: [2][]const f32,
        res: []Res,
        ro: ?rot.Rot,
        failed: ?anyerror = null,
        fn work(p: *anyopaque, i: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            j.one(&j.res[i]) catch |err| {
                j.failed = err;
            };
        }
        fn one(j: *@This(), r: *Res) !void {
            const g = j.gpa;
            const hid = j.m.cfg.hidden_size;
            const in = j.m.cfg.moe_inter;
            const moe = &j.m.layers[j.li].moe;
            const e = r.e;
            var x: [2]std.ArrayList(f32) = @splat(.empty); // fit, held
            var act: [2]std.ArrayList(f32) = @splat(.empty);
            defer for (0..2) |s| {
                x[s].deinit(g);
                act[s].deinit(g);
            };
            for (j.col.tok[e].items, 0..) |t, row| {
                const s: usize = @intFromBool(heldOut(t));
                try x[s].appendSlice(g, j.col.xs[e].items[row * hid ..][0..hid]);
                try act[s].appendSlice(g, j.col.act[e].items[row * in ..][0..in]);
            }
            const n = x[0].items.len / hid;
            const ne = x[1].items.len / hid;
            r.n = n;
            r.ne = ne;
            const w = try g.alloc(f32, 3 * in * hid);
            defer g.free(w);
            const gu = moe.gate_up.rowsView(e * 2 * in, 2 * in);
            for (0..2 * in) |row| gu.row(row, w[row * hid ..][0..hid]);
            const dn = moe.down.rowsView(e * hid, hid);
            for (0..hid) |row| dn.row(row, w[2 * in * hid + row * in ..][0..in]);
            // the full-precision expert output on the held-out tokens
            const y = try g.alloc(f32, 2 * ne * hid);
            defer g.free(y);
            {
                const wr = try g.dupe(f32, w);
                defer g.free(wr);
                if (j.ro) |ro_| {
                    rot.rotateRows(ro_.gu, wr[0 .. 2 * in * hid]);
                    rot.rotateRows(ro_.dn, wr[2 * in * hid ..]);
                }
                try ar.forwardExpert(g, wr[0 .. 2 * in * hid], wr[2 * in * hid ..], if (j.ro) |ro_| ro_.dn else null, x[1].items, ne, hid, in, y[0 .. ne * hid]);
            }
            const xt = try transposed(g, x[1].items, ne, hid);
            defer g.free(xt);
            const ybuf = try g.alloc(f32, 64 * @max(ne, 1));
            defer g.free(ybuf);
            const fmts = [2]Format{ .{ .bits = 3, .levels = 8, .group = 128 }, .{ .bits = 4, .levels = 16, .group = 128 } };
            for (j.methods, 0..) |method, mi| {
                const t0 = now();
                var q = try xtune.expert(g, method.options(j.o), .{ .fmts = fmts, .hid = hid, .inter = in, .n = n, .gu = w[0 .. 2 * in * hid], .dn = w[2 * in * hid ..], .x = x[0].items, .act = act[0].items, .avg_gu = j.avg[0], .avg_dn = j.avg[1], .ro = j.ro, .seed = j.li * j.m.cfg.num_experts + e });
                defer q.deinit(g);
                r.ns[mi] = now() - t0;
                // down's held-out inputs, scaled and rotated as this method's weights expect
                const had = try g.dupe(f32, act[1].items);
                defer g.free(had);
                var none: [0]f32 = .{};
                @import("awq.zig").apply(q.s, if (j.ro) |ro_| ro_.dn else null, &none, had);
                const at = try transposed(g, had, ne, in);
                defer g.free(at);
                // the quantized expert's output, before up's rows are unscaled
                const qw = [2][]f32{ try g.dupe(f32, q.w[0]), try g.dupe(f32, q.w[1]) };
                defer for (qw) |v| g.free(v);
                for (0..2) |k| for (qw[k], q.e[k]) |*a, b| {
                    a.* -= b;
                };
                try ar.forwardExpert(g, qw[0], qw[1], if (j.ro) |ro_| ro_.dn else null, x[1].items, ne, hid, in, y[ne * hid ..]);
                var s: Stats = .{};
                for (y[0 .. ne * hid], y[ne * hid ..]) |a, b| {
                    s.energy += a * a;
                    s.err += (a - b) * (a - b);
                }
                r.held[mi][3] = s;
                for (in..2 * in) |row| for (0..hid) |cc| {
                    q.w[0][row * hid + cc] *= q.s[row - in];
                    q.e[0][row * hid + cc] *= q.s[row - in];
                };
                for (0..2) |h| {
                    const v = gptq.outErr(in, hid, q.w[0][h * in * hid ..], q.e[0][h * in * hid ..], xt, ne, ybuf);
                    r.held[mi][h] = .{ .energy = v[0], .err = v[1] };
                }
                const v = gptq.outErr(hid, in, q.w[1], q.e[1], at, ne, ybuf);
                r.held[mi][2] = .{ .energy = v[0], .err = v[1] };
            }
        }
    };
    var job: Job = .{ .gpa = gpa, .m = m, .li = li, .col = &col, .o = o, .methods = methods, .avg = .{ avg[0], avg[1] }, .res = res, .ro = ro };
    if (pool) |p| p.run(ns, &job, Job.work) else for (0..ns) |i| Job.work(&job, i);
    if (job.failed) |err| return err;

    var fit: usize = 0;
    var held: usize = 0;
    for (res) |r| {
        fit += r.n;
        held += r.ne;
    }
    try out.print("\nlayer {d}, {d} tokens, {d} experts ({d} fit and {d} held-out tokens of theirs){s}; gate_up 3-bit, down 4-bit, iters {d}, batch {d}\n", .{ li, ids.len, ns, fit, held, if (o.rot_seed != null) ", rotated" else "", o.iters, o.batch });
    try out.writeAll("held-out relative output error (change against the first method; wins: experts with a lower expert-output error)\n");
    try out.writeAll("method         gate                 up                   down                 expert               wins  s/expert\n");
    var base: [parts]f64 = undefined;
    for (methods, 0..) |method, mi| {
        try out.print("{s:<13}", .{@tagName(method)});
        for (0..parts) |k| {
            var s: Stats = .{};
            for (res) |r| s.add(r.held[mi][k]);
            if (mi == 0) base[k] = s.rel();
            try out.print("  {e:.3} {d:>6.1}%  ", .{ s.rel(), 100 * (s.rel() / base[k] - 1) });
        }
        var wins: usize = 0;
        var ns_sum: u64 = 0;
        for (res) |r| {
            if (r.held[mi][3].err < r.held[0][3].err) wins += 1;
            ns_sum += r.ns[mi];
        }
        try out.print("{d:>2}/{d:<2} {d:.2}\n", .{ wins, ns, @as(f64, @floatFromInt(ns_sum)) / 1e9 / @as(f64, @floatFromInt(ns)) });
    }
    try out.flush();
}
