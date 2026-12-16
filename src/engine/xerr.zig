//! What each expert format costs: relative output error ||(W - Q) X^T||^2 / ||W X^T||^2
//! of GPTQ (plain rounding for the _rtn columns; trellis GPTQ for tcq3) at every format,
//! per layer and projection, on held-out tokens of the layer walk (every 4th block of
//! 64), over a sample of the layer's experts. `per_expert` adds every expert's errors
//! (sampled experts measured; the rest inherit the layer mean, relabelled below) and
//! routed-token counts, so `zn alloc` can spend bits per expert, hot ones first.
const std = @import("std");
const Model = @import("model.zig").Model;
const Pool = @import("pool.zig").Pool;
const gptq = @import("gptq.zig");
const gl = @import("gptq_layer.zig");
const rot = @import("rot.zig");
const Kind = @import("xmat.zig").Kind;
const Stats = @import("xwrite.zig").Stats;

pub const nk = Kind.measured.len;

/// Kind.measured's index of k (the uniform grids, then tcq3).
pub fn index(k: Kind) usize {
    return std.mem.indexOfScalar(Kind, &Kind.measured, k).?;
}

fn heldOut(t: u32) bool {
    return (t / 64) % 4 == 3;
}

/// One layer: relative errors by Kind.measured index.
pub const Row = struct {
    gate_up: [nk]f64 = @splat(0),
    down: [nk]f64 = @splat(0),
    gate_up_rtn: [nk]f64 = @splat(0),
    down_rtn: [nk]f64 = @splat(0),
    held_tokens: usize = 0,
};

pub const Table = struct {
    layers: usize,
    experts: usize,
    hidden: usize,
    inter: usize,
    rotated: bool,
    samples: usize,
    /// [layers][experts]: per-expert GPTQ relative errors and routed counts (0 where
    /// unmeasured; sampled experts hold measurements, the rest inherit the layer's).
    /// Null in files written before per-expert tables.
    per_expert: ?[]PerExpert = null,
    kinds: []const Kind = &Kind.measured,
    rows: []Row,
};

pub const PerExpert = struct {
    gate_up: [nk]f64 = @splat(0),
    down: [nk]f64 = @splat(0),
    count: usize = 0,
    measured: bool = false,
};

/// Fill `row` from layer li's collected inputs (already rotated when o.rot_seed is set).
pub fn layer(gpa: std.mem.Allocator, pool: ?*Pool, m: *const Model, li: usize, col: *const gl.Collector, o: gl.Options, samples: usize, row: *Row, tab: ?*Table) !void {
    const c = &m.cfg;
    const H = c.hidden_size;
    const I = c.moe_inter;
    const E = c.num_experts;
    // layer averages (the GPTQ prior) from the fitting tokens only
    var train: std.ArrayList(f32) = .empty;
    defer train.deinit(gpa);
    for (0..col.all.items.len / H) |t| if (!heldOut(@intCast(t))) try train.appendSlice(gpa, col.all.items[t * H ..][0..H]);
    var acts: std.ArrayList(f32) = .empty;
    defer acts.deinit(gpa);
    for (0..E) |e| for (col.tok[e].items, 0..) |t, r| if (!heldOut(t)) try acts.appendSlice(gpa, col.act[e].items[r * I ..][0..I]);
    const avg = [2][]f32{ try gl.avgRows(gpa, pool, train.items, H), try gl.avgRows(gpa, pool, acts.items, I) };
    defer for (avg) |a| gpa.free(a);
    // experts by token count, sampled evenly from busiest to idlest
    const order = try gpa.alloc(u32, E);
    defer gpa.free(order);
    for (order, 0..) |*v, e| v.* = @intCast(e);
    std.mem.sort(u32, order, col, struct {
        fn f(cl: *const gl.Collector, a: u32, b: u32) bool {
            return cl.count(a) > cl.count(b);
        }
    }.f);
    const ns = @min(samples, E);
    const res = try gpa.alloc(Res, ns);
    defer gpa.free(res);
    for (res, 0..) |*r, i| r.* = .{ .e = order[i * E / ns] };
    const ro: ?rot.Rot = if (o.rot_seed) |s| try rot.Rot.init(gpa, s, li, H, I) else null;
    defer if (ro) |r| r.deinit(gpa);
    var job: Job = .{ .gpa = gpa, .m = m, .li = li, .col = col, .o = o, .avg = .{ avg[0], avg[1] }, .rot = ro, .res = res };
    if (pool) |p| p.run(ns, &job, Job.work) else for (0..ns) |i| Job.work(&job, i);
    if (job.failed) |err| return err;
    var tot: Res = .{};
    for (res) |r| {
        tot.held += r.held;
        for (0..2) |k| for (0..nk) |f| for (0..2) |mi| tot.s[k][f][mi].add(r.s[k][f][mi]);
    }
    row.held_tokens = tot.held;
    for (0..nk) |f| {
        row.gate_up[f] = tot.s[0][f][0].rel();
        row.down[f] = tot.s[1][f][0].rel();
        row.gate_up_rtn[f] = tot.s[0][f][1].rel();
        row.down_rtn[f] = tot.s[1][f][1].rel();
    }
    // per-expert rows (when the table has them): counts first, then the sampled
    // experts' measurements; every other expert inherits the layer row (alloc
    // weights it by its route count, so a hot expert still prices by traffic)
    if (tab) |tb| {
        if (tb.per_expert) |pe| {
            for (0..E) |e| {
                const u = li * E + e;
                pe[u] = .{ .gate_up = row.gate_up, .down = row.down, .count = col.count(e), .measured = false };
            }
            for (res) |r| if (r.held > 0) {
                const u: usize = li * E + r.e;
                for (0..nk) |f| {
                    pe[u].gate_up[f] = r.s[0][f][0].rel();
                    pe[u].down[f] = r.s[1][f][0].rel();
                }
                pe[u].measured = true;
            };
        }
    }
}

/// Per sampled expert: [gate_up, down][format][gptq, rtn] held-out stats.
const Res = struct {
    e: usize = 0,
    held: usize = 0,
    s: [2][nk][2]Stats = @splat(@splat(@splat(.{}))),
};

const Job = struct {
    gpa: std.mem.Allocator,
    m: *const Model,
    li: usize,
    col: *const gl.Collector,
    o: gl.Options,
    avg: [2][]const f32,
    rot: ?rot.Rot,
    res: []Res,
    failed: ?anyerror = null,

    fn work(p: *anyopaque, i: usize) void {
        const j: *Job = @ptrCast(@alignCast(p));
        j.one(&j.res[i]) catch |err| {
            j.failed = err;
        };
    }

    fn one(j: *Job, r: *Res) !void {
        const cf = &j.m.cfg;
        const moe = &j.m.layers[j.li].moe;
        for (0..2) |k| {
            const rows = if (k == 0) 2 * cf.moe_inter else cf.hidden_size;
            const d = if (k == 0) cf.hidden_size else cf.moe_inter;
            const src = if (k == 0) j.col.xs[r.e].items else j.col.act[r.e].items;
            var xtr: std.ArrayList(f32) = .empty;
            defer xtr.deinit(j.gpa);
            var xev: std.ArrayList(f32) = .empty;
            defer xev.deinit(j.gpa);
            for (j.col.tok[r.e].items, 0..) |t, row| try (if (heldOut(t)) &xev else &xtr).appendSlice(j.gpa, src[row * d ..][0..d]);
            const n = xtr.items.len / d;
            const ne = xev.items.len / d;
            if (k == 0) r.held = ne;
            if (ne == 0) continue;
            const xt = try j.gpa.alloc(f32, d * ne);
            defer j.gpa.free(xt);
            for (0..ne) |t| for (0..d) |cc| {
                xt[cc * ne + t] = xev.items[t * d + cc];
            };
            const w = try j.gpa.alloc(f32, 2 * rows * d);
            defer j.gpa.free(w);
            const mat = if (k == 0) moe.gate_up.rowsView(r.e * rows, rows) else moe.down.rowsView(r.e * rows, rows);
            for (0..rows) |row| mat.row(row, w[row * d ..][0..d]);
            if (j.rot) |ro| rot.rotateRows(if (k == 0) ro.gu else ro.dn, w[0 .. rows * d]);
            const ew = w[rows * d ..];
            const codes = try j.gpa.alloc(u8, rows * d);
            defer j.gpa.free(codes);
            const scales = try j.gpa.alloc(f16, rows * d / 128);
            defer j.gpa.free(scales);
            const ybuf = try j.gpa.alloc(f32, 64 * ne);
            defer j.gpa.free(ybuf);
            const h = try j.gpa.alloc(f32, d * d);
            defer j.gpa.free(h);
            const xtt = try j.gpa.alloc(f32, d * @max(n, 1));
            defer j.gpa.free(xtt);
            const sc = try j.gpa.alloc(f32, 128 * d + d + rows * 128);
            defer j.gpa.free(sc);
            const v = sc[128 * d ..][0..d];
            // one factorization for every format (GPTQ below min_tokens: imatrix rounding)
            var ok = false;
            var damp = j.o.damp;
            if (n >= j.o.min_tokens) for (0..4) |_| {
                gl.buildH(xtr.items, n, d, j.avg[k], j.o.prior, xtt, h);
                if (gptq.prepare(h, d, damp, sc[0 .. 128 * d], v)) {
                    ok = true;
                    break;
                } else |_| damp *= 10;
            };
            const imp = try j.gpa.alloc(f32, d);
            defer j.gpa.free(imp);
            if (!ok) diagImp(xtr.items, n, d, j.avg[k], j.o.prior, xtt, h, imp);
            for (Kind.measured, 0..) |kind, f| {
                const fmt = kind.format();
                if (kind == .tcq3) {
                    const cb = @import("gptq_grid.zig");
                    // quantTcq3 rebuilds and damps its own H (with the diagonal fallback),
                    // exactly as the file writer runs it: the measured error is the file's.
                    const tiles = try j.gpa.alloc(u8, rows / 8 * (d / 128) * 384);
                    defer j.gpa.free(tiles);
                    const sc16 = try j.gpa.alloc(u16, rows * d / 128);
                    defer j.gpa.free(sc16);
                    _ = cb.quantTcq3(j.gpa, rows, d, w[0 .. rows * d], xtr.items, n, j.avg[k], j.o, ew, tiles, sc16) catch {
                        // item 6: a failed tcq3 measurement (incl. OOM) must not
                        // read as zero error: price it at bp3's, or inf if bp3
                        // itself has no measurement yet (tcq3 is last, so bp3 ran).
                        const bp3v = r.s[k][index(.bp3)][0].rel();
                        const fb = if (bp3v > 0) bp3v else std.math.inf(f64);
                        r.s[k][f][0] = .{ .energy = 1, .err = fb };
                        r.s[k][f][1] = r.s[k][f][0];
                        continue;
                    };
                    const q = gptq.outErr(rows, d, w, ew, xt, ne, ybuf);
                    r.s[k][f][0] = .{ .energy = q[0], .err = q[1] };
                    // no plain-rounding tcq3: mirror the GPTQ column (unused by sens,
                    // which only perturbs to uniform formats; keep it honest-ish)
                    r.s[k][f][1] = r.s[k][f][0];
                    continue;
                }
                if (ok) {
                    _ = gptq.solve(fmt, rows, d, w[0 .. rows * d], h, v, ew, sc[128 * d + d ..], codes, scales);
                } else gptq.rtn(fmt, rows, d, w[0 .. rows * d], imp, ew, codes, scales);
                const q = gptq.outErr(rows, d, w, ew, xt, ne, ybuf);
                r.s[k][f][0] = .{ .energy = q[0], .err = q[1] };
                gptq.rtn(fmt, rows, d, w[0 .. rows * d], null, ew, codes, scales);
                const q2 = gptq.outErr(rows, d, w, ew, xt, ne, ybuf);
                r.s[k][f][1] = .{ .energy = q2[0], .err = q2[1] };
            }
        }
    }
};

/// diag(H) importance, as gl.quantW's fallback.
fn diagImp(x: []const f32, n: usize, d: usize, avg: []const f32, prior: f32, xt: []f32, h: []f32, imp: []f32) void {
    gl.buildH(x, n, d, avg, prior, xt, h);
    var mean: f64 = 0;
    for (0..d) |i| mean += h[i * d + i];
    mean /= @floatFromInt(d);
    const inv: f32 = if (mean > 0) @floatCast(1 / mean) else 1;
    for (imp, 0..) |*m, i| m.* = @max(h[i * d + i] * inv, 1e-3);
}

pub fn write(io: std.Io, path: []const u8, t: *const Table) !void {
    const cwd = std.Io.Dir.cwd();
    var file = try cwd.createFileAtomic(io, path, .{ .replace = true });
    defer file.deinit(io);
    var buf: [16384]u8 = undefined;
    var w = file.file.writer(io, &buf);
    try std.json.Stringify.value(t.*, .{ .whitespace = .indent_1 }, &w.interface);
    try w.interface.writeByte('\n');
    try w.interface.flush();
    try file.replace(io);
}

pub fn parse(a: std.mem.Allocator, bytes: []const u8) !Table {
    // Legacy 4-column tables (pre-tcq3: Kind.all, no tcq3 column) must stay
    // readable (item 8): they parse into [4]f64 rows and std.json refuses the
    // length. Detect, pad tcq3 with bp3's error, and hand back a 5-col table.
    if (looksLegacy4(bytes)) return parseLegacy4(a, bytes);
    return std.json.parseFromSliceLeaky(Table, a, bytes, .{ .ignore_unknown_fields = true });
}

fn looksLegacy4(bytes: []const u8) bool {
    return std.mem.indexOf(u8, bytes, "\"gate_up\":[") != null and std.mem.indexOf(u8, bytes, "\"gate_up\":[1,1,1,1]") == null and blk: {
        // a 4-element first gate_up array: count commas before ']'
        const at = std.mem.indexOf(u8, bytes, "\"gate_up\":[").? + "\"gate_up\":[".len;
        const end = std.mem.indexOfScalarPos(u8, bytes, at, ']') orelse break :blk false;
        var commas: usize = 0;
        for (bytes[at..end]) |c| if (c == ',') {
            commas += 1;
        };
        break :blk commas == 3;
    };
}

const Row4 = struct {
    gate_up: [4]f64 = @splat(0),
    down: [4]f64 = @splat(0),
    gate_up_rtn: [4]f64 = @splat(0),
    down_rtn: [4]f64 = @splat(0),
    held_tokens: usize = 0,
};
const Table4 = struct {
    layers: usize,
    experts: usize,
    hidden: usize,
    inter: usize,
    rotated: bool,
    samples: usize,
    rows: []Row4,
};

fn parseLegacy4(a: std.mem.Allocator, bytes: []const u8) !Table {
    const t4 = try std.json.parseFromSliceLeaky(Table4, a, bytes, .{ .ignore_unknown_fields = true });
    const rows = try a.alloc(Row, t4.rows.len);
    for (t4.rows, 0..) |r, i| {
        rows[i] = .{ .held_tokens = r.held_tokens };
        for (0..4) |f| {
            rows[i].gate_up[f] = r.gate_up[f];
            rows[i].down[f] = r.down[f];
            rows[i].gate_up_rtn[f] = r.gate_up_rtn[f];
            rows[i].down_rtn[f] = r.down_rtn[f];
        }
        // Kind.measured order is all ++ tcq3, so tcq3 inherits bp3 (index 1)
        rows[i].gate_up[4] = r.gate_up[index(.bp3)];
        rows[i].down[4] = r.down[index(.bp3)];
        rows[i].gate_up_rtn[4] = r.gate_up_rtn[index(.bp3)];
        rows[i].down_rtn[4] = r.down_rtn[index(.bp3)];
    }
    return .{ .layers = t4.layers, .experts = t4.experts, .hidden = t4.hidden, .inter = t4.inter, .rotated = t4.rotated, .samples = t4.samples, .rows = rows };
}

test "legacy 4-column error tables stay readable, tcq3 inherits bp3 (item 8)" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const row = "{\"gate_up\":[0.4,0.3,0.2,0.1],\"down\":[0.5,0.35,0.25,0.15],\"gate_up_rtn\":[0.45,0.32,0.22,0.12],\"down_rtn\":[0.55,0.4,0.3,0.2],\"held_tokens\":7}";
    const text = try std.fmt.allocPrint(a, "{{\"layers\":1,\"experts\":4,\"hidden\":128,\"inter\":128,\"rotated\":false,\"samples\":1,\"rows\":[{s}]}}", .{row});
    defer a.free(text);
    const t = try parse(a, text);
    try std.testing.expectEqual(@as(usize, 5), nk);
    try std.testing.expectApproxEqAbs(@as(f64, 0.3), t.rows[0].gate_up[index(.bp3)], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.3), t.rows[0].gate_up[index(.tcq3)], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.35), t.rows[0].down[index(.tcq3)], 1e-12);
    // a current 5-column table parses normally
    const row5 = "{\"gate_up\":[0.4,0.3,0.2,0.1,0.25],\"down\":[0.5,0.35,0.25,0.15,0.3],\"gate_up_rtn\":[0.45,0.32,0.22,0.12,0.27],\"down_rtn\":[0.55,0.4,0.3,0.2,0.33],\"held_tokens\":7}";
    const text5 = try std.fmt.allocPrint(a, "{{\"layers\":1,\"experts\":4,\"hidden\":128,\"inter\":128,\"rotated\":false,\"samples\":1,\"rows\":[{s}]}}", .{row5});
    defer a.free(text5);
    const t5 = try parse(a, text5);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), t5.rows[0].gate_up[index(.tcq3)], 1e-12);
}
