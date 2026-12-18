//! GPTQ experts: a teacher-forced layer-major walk collects each expert's inputs, then
//! every expert of the layer is quantized with its own Hessians (gate_up from the MoE
//! input, down from silu(gate) * up of the original weights), one expert per pool task.
//! H = (X^T X + prior * layer average) / (n + prior), damped by damp * mean(diag).
const std = @import("std");
const shutdown = @import("../sys/shutdown.zig");
const Model = @import("model.zig").Model;
const State = @import("state.zig").State;
const Pool = @import("pool.zig").Pool;
const Mat = @import("mat.zig").Mat;
const qmat = @import("qmat.zig");
const Format = qmat.Format;
const gptq = @import("gptq.zig");
const bpx = @import("bpx.zig");
const rot = @import("rot.zig");
const refine = @import("refine.zig");
const xfile = @import("xfile.zig");
const Walk = @import("walk.zig").Walk;
const Stats = @import("xwrite.zig").Stats;

pub const Options = struct {
    damp: f32 = 0.01,
    /// Pseudo-tokens of the layer-average Hessian mixed into each expert's.
    prior: f32 = 64,
    /// Experts with fewer tokens get imatrix RTN (diag(H) importance).
    min_tokens: usize = 8,
    window: usize = 2048,
    chunk: usize = 1024,
    /// Drop each layer's source pages when done (mmapped checkpoints only).
    release: bool = false,
    /// Bitplane only: rotate every expert's inputs (rot.zig). Weights become W R^T and the
    /// collected inputs R x, so the Hessians are R H R^T.
    rot_seed: ?u64 = null,
    /// Passes of rounding refinement after GPTQ (refine.zig); 0: off.
    refine: u8 = 0,
    /// Then refit each row's scales jointly with the codes fixed (stune.zig).
    scale_tune: bool = false,
    /// down from the quantized gate_up's activations with original targets (gptaq.zig).
    gptaq: bool = false,
    /// AWQ input scaling of down, folded into the up rows (awq.zig).
    awq: bool = false,
    /// Rounding: GPTQ or AutoRound (xtune.zig), its iterations and tokens a step.
    round: @import("xtune.zig").Round = .gptq,
    iters: u16 = 200,
    batch: u16 = 256,
    /// Keep at most this many tokens an expert (evenly spaced; 0: all). With a calibration
    /// text several times longer, rare experts get more samples while common ones stay
    /// capped: expert-balanced calibration at the cost of a longer walk.
    cap: usize = 0,
    /// Also measure every format's held-out error per layer (xerr.zig) into this table,
    /// over this many experts a layer.
    errors: ?*@import("xerr.zig").Table = null,
    err_samples: usize = 32,
    /// Write the experts (off: only the error table).
    write: bool = true,
    /// Quantize only layers [first, last): one chunk of a longer build, resumed into the
    /// same file. The walk still runs the layers before them (they feed the later ones).
    /// The header is not written: the caller writes it once its record lists every layer.
    layers: ?[2]usize = null,
    /// The GPU-resident trunk for the walk (walk_dev.zig), or null: the CPU.
    dev: ?*@import("devstep.zig").Dev = null,
    /// Streamed Hessians (no per-expert activations held) and a resumable layer
    /// checkpoint under this directory (null: none). See fill.
    stream_dir: ?[]const u8 = null,
};

/// Every routed expert's inputs of one layer, with token indices.
pub const Collector = struct {
    gpa: std.mem.Allocator,
    k: usize,
    H: usize,
    I: usize,
    base: *const usize,
    xs: []std.ArrayList(f32),
    act: []std.ArrayList(f32),
    tok: []std.ArrayList(u32),
    all: std.ArrayList(f32) = .empty,
    failed: bool = false,

    pub fn init(gpa: std.mem.Allocator, m: *const Model, base: *const usize) !Collector {
        const E = m.cfg.num_experts;
        const c: Collector = .{ .gpa = gpa, .k = m.cfg.top_k, .H = m.cfg.hidden_size, .I = m.cfg.moe_inter, .base = base, .xs = try gpa.alloc(std.ArrayList(f32), E), .act = try gpa.alloc(std.ArrayList(f32), E), .tok = try gpa.alloc(std.ArrayList(u32), E) };
        for (c.xs, c.act, c.tok) |*a, *b, *t| {
            a.* = .empty;
            b.* = .empty;
            t.* = .empty;
        }
        return c;
    }

    pub fn clear(c: *Collector) void {
        for (c.xs, c.act, c.tok) |*a, *b, *t| {
            a.clearAndFree(c.gpa);
            b.clearAndFree(c.gpa);
            t.clearAndFree(c.gpa);
        }
        c.all.clearAndFree(c.gpa);
    }

    pub fn deinit(c: *Collector) void {
        c.clear();
        c.gpa.free(c.xs);
        c.gpa.free(c.act);
        c.gpa.free(c.tok);
    }

    /// Every expert down to at most `cap` evenly spaced tokens.
    pub fn capTo(c: *Collector, cap: usize) void {
        for (c.xs, c.act, c.tok) |*a, *b, *t| {
            const n = t.items.len;
            if (n <= cap) continue;
            for (0..cap) |i| {
                const s = i * n / cap;
                @memmove(a.items[i * c.H ..][0..c.H], a.items[s * c.H ..][0..c.H]);
                @memmove(b.items[i * c.I ..][0..c.I], b.items[s * c.I ..][0..c.I]);
                t.items[i] = t.items[s];
            }
            a.shrinkAndFree(c.gpa, cap * c.H);
            b.shrinkAndFree(c.gpa, cap * c.I);
            t.shrinkAndFree(c.gpa, cap);
        }
    }

    pub fn count(c: *const Collector, e: usize) usize {
        return c.tok[e].items.len;
    }

    pub fn hook(c: *Collector) @import("state.zig").Collect {
        return .{ .ctx = c, .tokens = tokens, .expert = expert };
    }

    fn tokens(ctx: *anyopaque, x: []const f32) void {
        const c: *Collector = @ptrCast(@alignCast(ctx));
        c.all.appendSlice(c.gpa, x) catch {
            c.failed = true;
        };
    }

    fn expert(ctx: *anyopaque, e: usize, slots: []const u32, xs: []const f32, act: []const f32) void {
        const c: *Collector = @ptrCast(@alignCast(ctx));
        c.xs[e].appendSlice(c.gpa, xs) catch {
            c.failed = true;
        };
        c.act[e].appendSlice(c.gpa, act) catch {
            c.failed = true;
        };
        for (slots) |s| c.tok[e].append(c.gpa, @intCast(c.base.* + s / c.k)) catch {
            c.failed = true;
        };
    }
};

/// Mean of x x^T over the rows of all parts (lower triangle). The parts' Grams are
/// computed in waves across the pool but summed in part order, so the result is
/// bit-identical one part at a time; a 256-row part's Gram is one gemm k-block.
pub fn avgGram(gpa: std.mem.Allocator, pool: ?*Pool, parts: []const []const f32, d: usize) ![]f32 {
    const T = 8;
    const Job = struct {
        parts: []const []const f32,
        d: usize,
        base: usize = 0,
        part: [T][]f32,
        xt: [T][]f32,
        fn work(p: *anyopaque, g: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            const x = j.parts[j.base + g];
            const n = x.len / j.d;
            if (n == 0) return;
            @import("gptq.zig").gram(x, n, j.d, j.xt[g][0 .. j.d * n], j.part[g]);
        }
    };
    var job: Job = .{ .parts = parts, .d = d, .part = undefined, .xt = undefined };
    var most: usize = 0;
    var rows: usize = 0;
    for (parts) |x| {
        most = @max(most, x.len / d);
        rows += x.len / d;
    }
    const buf = try gpa.alloc(f32, T * (d * d + d * @max(most, 1)));
    defer gpa.free(buf);
    @memset(buf, 0);
    for (0..T) |g| {
        job.part[g] = buf[g * (d * d + d * @max(most, 1)) ..][0 .. d * d];
        job.xt[g] = buf[g * (d * d + d * @max(most, 1)) + d * d ..][0 .. d * @max(most, 1)];
    }
    const out = try gpa.alloc(f32, d * d);
    @memset(out, 0);
    var base: usize = 0;
    while (base < parts.len) : (base += T) {
        const cnt = @min(T, parts.len - base);
        job.base = base;
        if (pool) |p| p.run(cnt, &job, Job.work) else for (0..cnt) |g| Job.work(&job, g);
        for (0..cnt) |g| for (out, job.part[g]) |*o, v| {
            o.* += v;
        };
    }
    const inv: f32 = 1 / @as(f32, @floatFromInt(@max(1, rows)));
    for (out) |*o| o.* *= inv;
    return out;
}

/// avgGram of the rows of x [n x d] in 256-row blocks (gemm's k-block), summed in
/// order: bit-identical to StreamH's iall accumulation over the same rows.
pub fn avgRows(gpa: std.mem.Allocator, pool: ?*Pool, x: []const f32, d: usize) ![]f32 {
    const n = x.len / d;
    const nb = (n + 255) / 256;
    const parts = try gpa.alloc([]const f32, @max(nb, 1));
    defer gpa.free(parts);
    for (0..@max(nb, 1)) |i| {
        const lo = @min(i * 256, n);
        const hi = @min((i + 1) * 256, n);
        parts[i] = x[lo * d .. hi * d];
    }
    return avgGram(gpa, pool, parts[0..@max(nb, 1)], d);
}

/// H for inputs x [n x d] (lower), blended with the layer average; xt gets X^T.
pub fn buildH(x: []const f32, n: usize, d: usize, avg: ?[]const f32, prior: f32, xt: []f32, h: []f32) void {
    gptq.gram(x, n, d, xt, h);
    const nf: f32 = @floatFromInt(n);
    const p: f32 = if (avg != null) prior else 0;
    const inv = 1 / @max(nf + p, 1);
    if (avg) |a| {
        for (h, a) |*o, v| o.* = (o.* + p * v) * inv;
    } else for (h) |*o| {
        o.* *= inv;
    }
}

pub const Mode = enum { gptq, rtn };

/// Quantize w [rows x d] for inputs x [n x d]; e gets w - q. Returns in-sample
/// [||W X^T||^2, ||E X^T||^2]. Falls back to diag-weighted RTN below min_tokens or when
/// H stays indefinite after raising the damping.
/// quantW from a ready Hessian (lower, blended): GPTQ, refine/stune, or diag RTN.
/// Returns in-sample [||W X^T||^2, ||E X^T||^2] via `hsum` (X^T X before blending).
pub fn quantWH(gpa: std.mem.Allocator, fmt: Format, rows: usize, d: usize, w: []const f32, n: usize, avg: ?[]const f32, o: Options, hsum: []const f32, e: []f32, codes: []u8, scales: []f16) ![2]f64 {
    const h = try gpa.dupe(f32, hsum[0 .. d * d]);
    defer gpa.free(h);
    const p: f32 = if (avg != null) o.prior else 0;
    const inv = 1 / @max(@as(f32, @floatFromInt(n)) + p, 1);
    if (avg) |a| {
        for (h, a) |*v, av| v.* = (v.* + p * av) * inv;
    } else for (h) |*v| v.* *= inv;
    var done = false;
    if (n >= o.min_tokens) {
        const sc = try gpa.alloc(f32, 128 * d + d + rows * fmt.group);
        defer gpa.free(sc);
        const v = sc[128 * d ..][0..d];
        const t = sc[128 * d + d ..];
        const keep_h = o.refine > 0 or o.scale_tune;
        const hc = try gpa.alloc(f32, if (keep_h) d * d else 0);
        defer gpa.free(hc);
        var damp = o.damp;
        for (0..4) |_| {
            const hb = try gpa.dupe(f32, h);
            defer gpa.free(hb);
            if (keep_h) @memcpy(hc, hb);
            gptq.prepare(hb, d, damp, sc[0 .. 128 * d], v) catch {
                damp *= 10;
                continue;
            };
            {
                _ = gptq.solve(fmt, rows, d, w, hb, v, e, t, codes, scales);
                if (keep_h) refine.regularize(hc, d, damp);
                if (o.refine > 0) _ = try refine.refine(gpa, fmt, rows, d, w, hc, o.refine, e, codes, scales);
                if (o.scale_tune) _ = try @import("stune.zig").tune(gpa, fmt, rows, d, hc, codes, scales, e);
                done = true;
                break;
            }
        }
    }
    if (!done) {
        const imp = try gpa.alloc(f32, d);
        defer gpa.free(imp);
        var mean: f64 = 0;
        for (0..d) |i| mean += h[i * d + i];
        mean /= @floatFromInt(d);
        const iv: f32 = if (mean > 0) @floatCast(1 / mean) else 1;
        for (imp, 0..) |*mm, i| mm.* = @max(h[i * d + i] * iv, 1e-3);
        gptq.rtn(fmt, rows, d, w, imp, e, codes, scales);
    }
    const hsym = try gpa.alloc(f32, d * d);
    defer gpa.free(hsym);
    const ybuf = try gpa.alloc(f32, 64 * d);
    defer gpa.free(ybuf);
    return gptq.outErrH(rows, d, w, e, hsum, hsym, ybuf);
}

/// quantW from ready Hessians, taking over gptaq use below.
pub fn quantW(gpa: std.mem.Allocator, mode: Mode, fmt: Format, rows: usize, d: usize, w: []const f32, x: []const f32, n: usize, avg: ?[]const f32, o: Options, e: []f32, codes: []u8, scales: []f16) ![2]f64 {
    const h = try gpa.alloc(f32, d * d);
    defer gpa.free(h);
    const xt = try gpa.alloc(f32, d * @max(n, 1));
    defer gpa.free(xt);
    buildH(x, n, d, avg, o.prior, xt, h);
    var done = false;
    if (mode == .gptq and n >= o.min_tokens) {
        const sc = try gpa.alloc(f32, 128 * d + d + rows * fmt.group);
        defer gpa.free(sc);
        const v = sc[128 * d ..][0..d];
        const t = sc[128 * d + d ..];
        // prepare consumes H: refinement keeps a copy
        const keep_h = o.refine > 0 or o.scale_tune;
        const hc = try gpa.alloc(f32, if (keep_h) d * d else 0);
        defer gpa.free(hc);
        var damp = o.damp;
        for (0..4) |_| {
            if (keep_h) @memcpy(hc, h);
            if (gptq.prepare(h, d, damp, sc[0 .. 128 * d], v)) {
                _ = gptq.solve(fmt, rows, d, w, h, v, e, t, codes, scales);
                if (keep_h) refine.regularize(hc, d, damp);
                if (o.refine > 0) _ = try refine.refine(gpa, fmt, rows, d, w, hc, o.refine, e, codes, scales);
                if (o.scale_tune) _ = try @import("stune.zig").tune(gpa, fmt, rows, d, hc, codes, scales, e);
                done = true;
                break;
            } else |_| {
                damp *= 10;
                buildH(x, n, d, avg, o.prior, xt, h);
            }
        }
    }
    if (!done) {
        const imp = try gpa.alloc(f32, d);
        defer gpa.free(imp);
        var mean: f64 = 0;
        for (0..d) |i| mean += h[i * d + i];
        mean /= @floatFromInt(d);
        const inv: f32 = if (mean > 0) @floatCast(1 / mean) else 1;
        for (imp, 0..) |*m, i| m.* = @max(h[i * d + i] * inv, 1e-3);
        gptq.rtn(fmt, rows, d, w, imp, e, codes, scales);
    }
    const ybuf = try gpa.alloc(f32, 64 * @max(n, 1));
    defer gpa.free(ybuf);
    return gptq.outErr(rows, d, w, e, xt, n, ybuf);
}

// (streamed Hessians are below, appended before quantLayer)

/// Codes [rows][cols] and scales [rows][cols/128] into kernel tiles of format k.
pub fn packBpx(k: bpx.Kind, rows: usize, cols: usize, codes: []const u8, scales: []const f16, data: []u8, sc: []u16) void {
    const G = 128;
    const ng = cols / G;
    const tb = k.tileBytes();
    for (0..rows / 8) |rt| for (0..ng) |g| {
        var tc: [8][G]u8 = undefined;
        for (0..8) |rr| @memcpy(&tc[rr], codes[(rt * 8 + rr) * cols + g * G ..][0..G]);
        const tile = data[(rt * ng + g) * tb ..][0..tb];
        bpx.xmat.pack(k, &tc, tile);
        // kernel: w = s (c - zp); ours: w = d (2c - (L-1)), so s = 2d
        for (0..8) |rr| sc[(rt * ng + g) * 8 + rr] = @bitCast(@as(f16, @floatCast(2.0 * @as(f32, scales[(rt * 8 + rr) * ng + g]))));
    };
}

/// Expert e's gate_up (or down) codes and scales into layer li's bytes (buf starts at the layer).
pub fn putBpx(l: bpx.Layout, li: usize, e: usize, down: bool, codes: []const u8, scales: []const f16, buf: []u8) void {
    const at = bpxAt(l, li, e, down, buf);
    packBpx(if (down) l.dnKind(li, e) else l.guKind(li, e), if (down) l.hidden else 2 * l.inter, if (down) l.inter else l.hidden, codes, scales, at.data, at.scales);
}

/// Expert e's gate_up (or down) tiles and scales in layer li's bytes (buf starts at the layer).
pub fn bpxAt(l: bpx.Layout, li: usize, e: usize, down: bool, buf: []u8) struct { data: []u8, scales: []u16 } {
    const at = l.layerOffset(li);
    if (!down) return .{ .data = buf[l.guPlanesAt(li, e) - at ..][0..l.guExp(li, e)], .scales = @alignCast(std.mem.bytesAsSlice(u16, buf[l.guScalesAt(li, e) - at ..][0 .. 2 * l.guScales()])) };
    return .{ .data = buf[l.dnDataAt(li, e) - at ..][0..l.dnExp(li, e)], .scales = @alignCast(std.mem.bytesAsSlice(u16, buf[l.dnScalesAt(li, e) - at ..][0 .. 2 * l.dnScales()])) };
}

/// Codes [rows][padded cols] and scales into qmat rows (xfile).
pub fn packRows(fmt: Format, rows: usize, cols: usize, codes: []const u8, scales: []const f16, out: []u8) void {
    const pc = fmt.paddedCols(cols);
    const ng = pc / fmt.group;
    var p: usize = 0;
    for (0..rows) |r| for (0..ng) |g| {
        std.mem.writeInt(u16, out[p..][0..2], @bitCast(scales[r * ng + g]), .little);
        p += 2;
        for (0..fmt.group / qmat.block) |b| {
            qmat.packBlock(fmt.bits, codes[r * pc + g * fmt.group + b * qmat.block ..][0..qmat.block], out[p..]);
            p += fmt.blockBytes();
        }
    };
}

/// Where the experts go: the bitplane file or a qmat experts file.
pub const Target = union(enum) {
    bpx: bpx.Layout,
    xfile: xfile.Layout,

    fn formats(t: Target, li: usize) [2]Format {
        return switch (t) {
            .bpx => |l| .{ l.guKind(li, 0).format(), l.dnKind(li, 0).format() },
            .xfile => |l| .{ l.gate_up, l.down },
        };
    }
    fn layerBytes(t: Target, li: usize) usize {
        return switch (t) {
            .bpx => |l| l.layerBytes(li),
            .xfile => |l| l.gateUpBytes() + l.downBytes(),
        };
    }
    fn maxLayerBytes(t: Target) usize {
        return switch (t) {
            .bpx => |l| l.maxLayerBytes(),
            .xfile => |l| l.gateUpBytes() + l.downBytes(),
        };
    }
    fn layerOffset(t: Target, li: usize) usize {
        return switch (t) {
            inline else => |l| l.layerOffset(li),
        };
    }
};

pub const Totals = struct {
    gate_up: Stats = .{},
    down: Stats = .{},
    rtn: usize = 0,
    /// Nanoseconds in the walk and in quantizing (fill only).
    walk_ns: u64 = 0,
    quant_ns: u64 = 0,
};
const now = @import("gpu.zig").Gpu.now;

/// Whether experts go through xtune.expert, which takes down's inputs unrotated.
pub fn whole(o: Options) bool {
    return o.awq or o.round != .gptq;
}

/// Per-expert Hessians streamed during the walk: each expert's rows are buffered and
/// flushed into its summed Gram every exactly 256 rows (gemm's k-block, so the sums
/// are bit-identical to one Gram over all rows, whatever the hook's chunk sizes).
/// Past `cap` an expert, later rows drop out. With a rotation (`rot_gu`/`rot_dn`) the
/// rows are rotated as they arrive (R x), so every Gram already is R H R^T -- the same
/// basis the in-memory path's rotated inputs give -- and the layer averages built from
/// them rotate with the experts.
pub const StreamH = struct {
    gpa: std.mem.Allocator,
    H: usize,
    I: usize,
    E: usize,
    counts: []usize,
    hgu: []f32,
    hdn: []f32,
    iall: []f32,
    iall_buf: std.ArrayList(f32) = .empty,
    iall_n: usize = 0,
    bp: []std.ArrayList(f32),
    ba: []std.ArrayList(f32),
    cap: usize = 0,
    failed: bool = false,
    /// Rotation signs for gate_up/down inputs (owned by the fill loop), or null.
    rot_gu: ?[]const f32 = null,
    rot_dn: ?[]const f32 = null,
    toks_buf: std.ArrayList(f32) = .empty,

    pub const flush_at = 256;

    pub fn init(gpa: std.mem.Allocator, m: *const Model, cap: usize) !StreamH {
        const c = &m.cfg;
        const E = c.num_experts;
        const s: StreamH = .{ .gpa = gpa, .H = c.hidden_size, .I = c.moe_inter, .E = E, .counts = try gpa.alloc(usize, E), .hgu = try gpa.alloc(f32, E * c.hidden_size * c.hidden_size), .hdn = try gpa.alloc(f32, E * c.moe_inter * c.moe_inter), .iall = try gpa.alloc(f32, c.hidden_size * c.hidden_size), .bp = try gpa.alloc(std.ArrayList(f32), E), .ba = try gpa.alloc(std.ArrayList(f32), E), .cap = cap };
        for (s.bp, s.ba) |*a, *b| {
            a.* = .empty;
            b.* = .empty;
        }
        @memset(s.counts, 0);
        @memset(s.hgu, 0);
        @memset(s.hdn, 0);
        @memset(s.iall, 0);
        return s;
    }

    pub fn deinit(s: *StreamH) void {
        s.gpa.free(s.counts);
        s.gpa.free(s.hgu);
        s.gpa.free(s.hdn);
        s.gpa.free(s.iall);
        s.iall_buf.deinit(s.gpa);
        s.toks_buf.deinit(s.gpa);
        for (s.bp, s.ba) |*a, *b| {
            a.deinit(s.gpa);
            b.deinit(s.gpa);
        }
        s.gpa.free(s.bp);
        s.gpa.free(s.ba);
    }

    pub fn clear(s: *StreamH) void {
        @memset(s.counts, 0);
        @memset(s.hgu, 0);
        @memset(s.hdn, 0);
        @memset(s.iall, 0);
        s.iall_buf.clearRetainingCapacity();
        s.iall_n = 0;
        s.toks_buf.clearRetainingCapacity();
        for (s.bp, s.ba) |*a, *b| {
            a.clearRetainingCapacity();
            b.clearRetainingCapacity();
        }
    }

    pub fn hook(s: *StreamH) @import("state.zig").Collect {
        return .{ .ctx = s, .tokens = shTokens, .expert = shExpert };
    }

    fn shTokens(ctx: *anyopaque, x: []const f32) void {
        const s: *StreamH = @ptrCast(@alignCast(ctx));
        // rotate a copy (R x): the iall average must be in the same basis as the
        // rotated per-expert Grams, as rotateInputs rotates col.all in memory.
        const src = if (s.rot_gu) |signs| blk: {
            s.toks_buf.clearRetainingCapacity();
            s.toks_buf.appendSlice(s.gpa, x) catch {
                s.failed = true;
                return;
            };
            rot.rotateRows(signs, s.toks_buf.items);
            break :blk s.toks_buf.items;
        } else x;
        s.iall_buf.appendSlice(s.gpa, src) catch {
            s.failed = true;
            return;
        };
        s.iall_n += src.len / s.H;
        while (s.iall_buf.items.len / s.H >= flush_at) {
            _ = s.flushIallBlock() catch {
                s.failed = true;
                return;
            };
        }
    }

    fn flushIallBlock(s: *StreamH) !usize {
        const xt = try s.gpa.alloc(f32, s.H * flush_at);
        defer s.gpa.free(xt);
        gptq.gramAdd(s.iall_buf.items[0 .. flush_at * s.H], flush_at, s.H, xt, s.iall, 1);
        const rest = s.iall_buf.items.len - flush_at * s.H;
        if (rest > 0) std.mem.copyForwards(f32, s.iall_buf.items[0..rest], s.iall_buf.items[flush_at * s.H ..]);
        s.iall_buf.shrinkRetainingCapacity(rest);
        return flush_at;
    }

    fn flushIall(s: *StreamH) !void {
        while (s.iall_buf.items.len / s.H >= flush_at) _ = try s.flushIallBlock();
        if (s.iall_buf.items.len == 0) return;
        const n = s.iall_buf.items.len / s.H;
        const xt = try s.gpa.alloc(f32, s.H * @max(n, 1));
        defer s.gpa.free(xt);
        gptq.gramAdd(s.iall_buf.items, n, s.H, xt, s.iall, 1);
        s.iall_buf.clearRetainingCapacity();
    }

    fn shExpert(ctx: *anyopaque, e: usize, slots: []const u32, xs: []const f32, act: []const f32) void {
        const s: *StreamH = @ptrCast(@alignCast(ctx));
        _ = slots;
        s.add(e, xs, act) catch {
            s.failed = true;
        };
    }

    pub fn add(s: *StreamH, e: usize, xs: []const f32, act: []const f32) !void {
        if (s.cap > 0 and s.counts[e] >= s.cap) return;
        const room = if (s.cap == 0) std.math.maxInt(usize) else s.cap - s.counts[e];
        const take = @min(@min(xs.len / s.H, act.len / s.I), room);
        if (take == 0) return;
        // rotate copies (R x) so the Grams are R H R^T, matching weights W R^T.
        // (Rotating the summed H afterwards would differ in rounding from the
        // in-memory path's rotated rows.)
        if (s.rot_gu) |signs| {
            const tmp = try s.gpa.alloc(f32, take * s.H);
            defer s.gpa.free(tmp);
            @memcpy(tmp, xs[0 .. take * s.H]);
            rot.rotateRows(signs, tmp);
            try s.bp[e].appendSlice(s.gpa, tmp);
        } else try s.bp[e].appendSlice(s.gpa, xs[0 .. take * s.H]);
        if (s.rot_dn) |signs| {
            const tmp = try s.gpa.alloc(f32, take * s.I);
            defer s.gpa.free(tmp);
            @memcpy(tmp, act[0 .. take * s.I]);
            rot.rotateRows(signs, tmp);
            try s.ba[e].appendSlice(s.gpa, tmp);
        } else try s.ba[e].appendSlice(s.gpa, act[0 .. take * s.I]);
        s.counts[e] += take;
        while (s.bp[e].items.len / s.H >= flush_at) try s.flushBlock(e);
    }

    fn flushBlock(s: *StreamH, e: usize) !void {
        const xt = try s.gpa.alloc(f32, s.H * flush_at);
        defer s.gpa.free(xt);
        const xt2 = try s.gpa.alloc(f32, s.I * flush_at);
        defer s.gpa.free(xt2);
        gptq.gramAdd(s.bp[e].items[0 .. flush_at * s.H], flush_at, s.H, xt, s.hgu[e * s.H * s.H ..][0 .. s.H * s.H], 1);
        gptq.gramAdd(s.ba[e].items[0 .. flush_at * s.I], flush_at, s.I, xt2, s.hdn[e * s.I * s.I ..][0 .. s.I * s.I], 1);
        const rest_p = s.bp[e].items.len - flush_at * s.H;
        if (rest_p > 0) std.mem.copyForwards(f32, s.bp[e].items[0..rest_p], s.bp[e].items[flush_at * s.H ..]);
        s.bp[e].shrinkRetainingCapacity(rest_p);
        const rest_a = s.ba[e].items.len - flush_at * s.I;
        if (rest_a > 0) std.mem.copyForwards(f32, s.ba[e].items[0..rest_a], s.ba[e].items[flush_at * s.I ..]);
        s.ba[e].shrinkRetainingCapacity(rest_a);
    }

    pub fn flush(s: *StreamH, e: usize) !void {
        while (s.bp[e].items.len / s.H >= flush_at) try s.flushBlock(e);
        if (s.bp[e].items.len == 0) return;
        const xt = try s.gpa.alloc(f32, s.H * @max(s.bp[e].items.len / s.H, 1));
        defer s.gpa.free(xt);
        const xt2 = try s.gpa.alloc(f32, s.I * @max(s.ba[e].items.len / s.I, 1));
        defer s.gpa.free(xt2);
        gptq.gramAdd(s.bp[e].items, s.bp[e].items.len / s.H, s.H, xt, s.hgu[e * s.H * s.H ..][0 .. s.H * s.H], 1);
        gptq.gramAdd(s.ba[e].items, s.ba[e].items.len / s.I, s.I, xt2, s.hdn[e * s.I * s.I ..][0 .. s.I * s.I], 1);
        s.bp[e].clearRetainingCapacity();
        s.ba[e].clearRetainingCapacity();
    }

    pub fn flushAll(s: *StreamH) !void {
        for (0..s.E) |e| try s.flush(e);
        try s.flushIall();
    }
};

/// One layer's experts from streamed Hessians, into buf. The Grams are already in the
/// rotated basis when o.rot_seed is set (StreamH rotates rows on arrival), so only the
/// weights rotate here; the averages come from those same Grams. False: a mode that needs
/// raw rows (whole-expert xtune, GPTAQ, tcq3) — the caller used the collector.
pub fn quantLayerH(gpa: std.mem.Allocator, pool: ?*Pool, m: *const Model, li: usize, sh: *StreamH, total: usize, o: Options, target: Target, buf: []u8) !Totals {
    const c = &m.cfg;
    const E = c.num_experts;
    const H = c.hidden_size;
    const I = c.moe_inter;
    const avg_gu = try gpa.alloc(f32, H * H);
    defer gpa.free(avg_gu);
    const inv: f32 = 1 / @as(f32, @floatFromInt(@max(1, total)));
    for (sh.iall, avg_gu) |v, *x| x.* = v * inv;
    const avg_dn = try gpa.alloc(f32, I * I);
    defer gpa.free(avg_dn);
    var slots: usize = 0;
    for (sh.counts) |n| slots += n;
    const invd: f32 = 1 / @as(f32, @floatFromInt(@max(1, slots)));
    @memset(avg_dn, 0);
    for (0..E) |e| {
        const row = sh.hdn[e * I * I ..][0 .. I * I];
        for (row, avg_dn) |v, *x| x.* += v * invd;
    }
    const Job = struct {
        gpa: std.mem.Allocator,
        m: *const Model,
        li: usize,
        sh: *StreamH,
        o: Options,
        target: Target,
        buf: []u8,
        avg: [2][]const f32,
        rot: ?rot.Rot,
        res: []Totals,
        failed: ?anyerror = null,
        fn work(p: *anyopaque, e: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            j.one(e) catch |err| {
                j.failed = err;
            };
        }
        fn one(j: *@This(), e: usize) !void {
            try shutdown.check();
            const hs = [2][]const f32{ j.sh.hgu[e * j.sh.H * j.sh.H ..][0 .. j.sh.H * j.sh.H], j.sh.hdn[e * j.sh.I * j.sh.I ..][0 .. j.sh.I * j.sh.I] };
            for (0..2) |k| {
                const rows = if (k == 0) 2 * j.sh.I else j.sh.H;
                const d = if (k == 0) j.sh.H else j.sh.I;
                const mat: Mat = if (k == 0) j.m.layers[j.li].moe.gate_up.rowsView(e * rows, rows) else j.m.layers[j.li].moe.down.rowsView(e * rows, rows);
                // per-expert kind, as quantLayer's Job.one (item 3): expert 0's
                // grid for every expert would pack garbage into other experts' tiles
                const kind: ?bpx.Kind = switch (j.target) {
                    .bpx => |l| if (k == 0) l.guKind(j.li, e) else l.dnKind(j.li, e),
                    .xfile => null,
                };
                const fmt = if (kind) |kd| kd.format() else j.target.formats(j.li)[k];
                const pc = fmt.paddedCols(d);
                const w = try j.gpa.alloc(f32, 2 * rows * d);
                defer j.gpa.free(w);
                const codes = try j.gpa.alloc(u8, rows * pc);
                defer j.gpa.free(codes);
                const scales = try j.gpa.alloc(f16, rows * pc / fmt.group);
                defer j.gpa.free(scales);
                for (0..rows) |r| mat.row(r, w[r * d ..][0..d]);
                if (j.rot) |r| rot.rotateRows(if (k == 0) r.gu else r.dn, w[0 .. rows * d]);
                const hsum = hs[k];
                const st = try quantWH(j.gpa, fmt, rows, d, w[0 .. rows * d], j.sh.counts[e], j.avg[k], j.o, hsum, w[rows * d ..], codes, scales);
                if (k == 0) j.res[e].gate_up = .{ .energy = st[0], .err = st[1] } else j.res[e].down = .{ .energy = st[0], .err = st[1] };
                if (j.sh.counts[e] < j.o.min_tokens) j.res[e].rtn = 1;
                switch (j.target) {
                    .bpx => |l| putBpx(l, j.li, e, k == 1, codes, scales, j.buf),
                    .xfile => |l| {
                        const rb = fmt.rowBytes(d);
                        const off = if (k == 0) e * rows * rb else l.gateUpBytes() + e * rows * rb;
                        packRows(fmt, rows, d, codes, scales, j.buf[off..][0 .. rows * rb]);
                    },
                }
            }
        }
    };
    const res = try gpa.alloc(Totals, E);
    defer gpa.free(res);
    @memset(res, .{});
    const ro: ?rot.Rot = if (o.rot_seed) |s| try rot.Rot.init(gpa, s, li, H, I) else null;
    defer if (ro) |r| r.deinit(gpa);
    var job: Job = .{ .gpa = gpa, .m = m, .li = li, .sh = sh, .o = o, .target = target, .buf = buf, .avg = .{ avg_gu, avg_dn }, .rot = ro, .res = res };
    if (pool) |p| p.run(E, &job, Job.work) else for (0..E) |e| Job.work(&job, e);
    if (job.failed) |err| return err;
    var tot: Totals = .{};
    for (res) |r| {
        tot.gate_up.add(r.gate_up);
        tot.down.add(r.down);
        tot.rtn += r.rtn;
    }
    return tot;
}

/// /// Quantize layer li's experts into buf (the layer's bytes in the target's layout).
pub fn quantLayer(gpa: std.mem.Allocator, pool: ?*Pool, m: *const Model, li: usize, col: *const Collector, o: Options, target: Target, buf: []u8) !Totals {
    // tcq3 is quantized by its own trellis GPTQ (quantTcq3), not AWQ or AutoRound
    if (whole(o) and target == .bpx) blk: {
        const l = target.bpx;
        for (0..m.cfg.num_experts) |e| {
            if (l.guKind(li, e) == .tcq3 or l.dnKind(li, e) == .tcq3) return error.TcqNeedsGptq;
        }
        break :blk;
    }
    const c = &m.cfg;
    const E = c.num_experts;
    const avg_gu = try avgRows(gpa, pool, col.all.items, c.hidden_size);
    defer gpa.free(avg_gu);
    const parts = try gpa.alloc([]const f32, E);
    defer gpa.free(parts);
    for (parts, col.act) |*p, a| p.* = a.items;
    const avg_dn = try avgGram(gpa, pool, parts[0..E], c.moe_inter);
    defer gpa.free(avg_dn);
    if (whole(o)) @import("linalg.zig").symmetrize(avg_dn, c.moe_inter);
    const Job = struct {
        gpa: std.mem.Allocator,
        m: *const Model,
        li: usize,
        col: *const Collector,
        o: Options,
        target: Target,
        buf: []u8,
        avg: [2][]const f32,
        rot: ?rot.Rot,
        res: []Totals,
        failed: ?anyerror = null,
        fn work(p: *anyopaque, e: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            j.one(e) catch |err| {
                j.failed = err;
            };
        }
        fn one(j: *@This(), e: usize) !void {
            try shutdown.check(); // Ctrl+C: the caller drops the partial file
            const cf = &j.m.cfg;
            const hid = cf.hidden_size;
            const I = cf.moe_inter;
            const moe = &j.m.layers[j.li].moe;
            const n = j.col.count(e);
            if (whole(j.o)) return j.wholeExpert(e);
            var xq: ?[]f32 = null; // down's inputs through the quantized gate_up (gptaq)
            defer if (xq) |v| j.gpa.free(v);
            for (0..2) |k| {
                const rows = if (k == 0) 2 * I else hid;
                const d = if (k == 0) hid else I;
                const mat: Mat = if (k == 0) moe.gate_up.rowsView(e * rows, rows) else moe.down.rowsView(e * rows, rows);
                const kind: ?bpx.Kind = switch (j.target) {
                    .bpx => |l| if (k == 0) l.guKind(j.li, e) else l.dnKind(j.li, e),
                    .xfile => null,
                };
                // per-expert formats: the grid follows this expert's kind, not the layer's
                const fmt = if (kind) |kd| kd.format() else j.target.formats(j.li)[k];
                const pc = fmt.paddedCols(d);
                const w = try j.gpa.alloc(f32, 2 * rows * d);
                defer j.gpa.free(w);
                const codes = try j.gpa.alloc(u8, rows * pc);
                defer j.gpa.free(codes);
                const scales = try j.gpa.alloc(f16, rows * pc / fmt.group);
                defer j.gpa.free(scales);
                for (0..rows) |r| mat.row(r, w[r * d ..][0..d]);
                if (j.rot) |ro| rot.rotateRows(if (k == 0) ro.gu else ro.dn, w[0 .. rows * d]);
                const x = if (k == 0) j.col.xs[e].items else j.col.act[e].items;
                const s = if (kind == .tcq3) blk: {
                    const at = bpxAt(j.target.bpx, j.li, e, k == 1, j.buf);
                    break :blk try @import("gptq_grid.zig").quantTcq3(j.gpa, rows, d, w[0 .. rows * d], x, n, j.avg[k], j.o, w[rows * d ..], at.data, at.scales);
                } else if (k == 1 and xq != null)
                    try @import("gptaq.zig").quantDown(j.gpa, fmt, rows, d, w[0 .. rows * d], x, xq.?, n, j.avg[k], j.o, w[rows * d ..], codes, scales)
                else
                    try quantW(j.gpa, .gptq, fmt, rows, d, w[0 .. rows * d], x, n, j.avg[k], j.o, w[rows * d ..], codes, scales);
                if (k == 0 and j.o.gptaq and n >= j.o.min_tokens) {
                    xq = try @import("gptaq.zig").actQ(j.gpa, x, n, hid, I, w[0 .. rows * d], w[rows * d ..]);
                    if (j.rot) |ro| rot.rotateRows(ro.dn, xq.?);
                }
                const st: Stats = .{ .energy = s[0], .err = s[1] };
                if (k == 0) j.res[e].gate_up = st else j.res[e].down = st;
                if (k == 0 and n < j.o.min_tokens and kind != .tcq3) j.res[e].rtn = 1;
                if (kind == .tcq3) continue; // quantTcq3 wrote the tiles
                j.put(e, k, rows, d, codes, scales);
            }
        }
        fn put(j: *@This(), e: usize, k: usize, rows: usize, d: usize, codes: []const u8, scales: []const f16) void {
            switch (j.target) {
                .bpx => |l| putBpx(l, j.li, e, k == 1, codes, scales, j.buf),
                .xfile => |l| {
                    const fmt = j.target.formats(j.li)[k];
                    const rb = fmt.rowBytes(d);
                    const off = if (k == 0) e * rows * rb else l.gateUpBytes() + e * rows * rb;
                    packRows(fmt, rows, d, codes, scales, j.buf[off..][0 .. rows * rb]);
                },
            }
        }
        fn wholeExpert(j: *@This(), e: usize) !void {
            const hid = j.m.cfg.hidden_size;
            const I = j.m.cfg.moe_inter;
            const moe = &j.m.layers[j.li].moe;
            const n = j.col.count(e);
            const w = try j.gpa.alloc(f32, 3 * I * hid);
            defer j.gpa.free(w);
            const gu = moe.gate_up.rowsView(e * 2 * I, 2 * I);
            for (0..2 * I) |r| gu.row(r, w[r * hid ..][0..hid]);
            const dn = moe.down.rowsView(e * hid, hid);
            for (0..hid) |r| dn.row(r, w[2 * I * hid + r * I ..][0..I]);
            const fmts: [2]Format = switch (j.target) {
                .bpx => |l| .{ l.guKind(j.li, e).format(), l.dnKind(j.li, e).format() },
                .xfile => j.target.formats(j.li),
            };
            var out = try @import("xtune.zig").expert(j.gpa, j.o, .{ .fmts = fmts, .hid = hid, .inter = I, .n = n, .gu = w[0 .. 2 * I * hid], .dn = w[2 * I * hid ..], .x = j.col.xs[e].items, .act = j.col.act[e].items, .avg_gu = j.avg[0], .avg_dn = j.avg[1], .ro = j.rot, .seed = j.li * j.m.cfg.num_experts + e });
            defer out.deinit(j.gpa);
            for (0..2) |k| {
                const rows = if (k == 0) 2 * I else hid;
                const d = if (k == 0) hid else I;
                const x = if (k == 0) j.col.xs[e].items else out.xdn;
                const xt = try j.gpa.alloc(f32, d * @max(n, 1));
                defer j.gpa.free(xt);
                for (0..n) |t| for (0..d) |cc| {
                    xt[cc * n + t] = x[t * d + cc];
                };
                const ybuf = try j.gpa.alloc(f32, 64 * @max(n, 1));
                defer j.gpa.free(ybuf);
                const s = gptq.outErr(rows, d, out.w[k], out.e[k], xt, n, ybuf);
                const st: Stats = .{ .energy = s[0], .err = s[1] };
                if (k == 0) j.res[e].gate_up = st else j.res[e].down = st;
                j.put(e, k, rows, d, out.codes[k], out.scales[k]);
            }
            if (n < j.o.min_tokens) j.res[e].rtn = 1;
        }
    };
    const res = try gpa.alloc(Totals, E);
    defer gpa.free(res);
    @memset(res, .{});
    const ro: ?rot.Rot = if (o.rot_seed) |s| try rot.Rot.init(gpa, s, li, c.hidden_size, c.moe_inter) else null;
    defer if (ro) |r| r.deinit(gpa);
    var job: Job = .{ .gpa = gpa, .m = m, .li = li, .col = col, .o = o, .target = target, .buf = buf, .avg = .{ avg_gu, avg_dn }, .rot = ro, .res = res };
    if (pool) |p| p.run(E, &job, Job.work) else for (0..E) |e| Job.work(&job, e);
    if (job.failed) |err| return err;
    var tot: Totals = .{};
    for (res) |r| {
        tot.gate_up.add(r.gate_up);
        tot.down.add(r.down);
        tot.rtn += r.rtn;
    }
    return tot;
}

/// The collected inputs of layer li, rotated in place (x by R1, h by R2), one expert a task.
/// With act false, down's inputs stay as they are (xtune.expert scales them first).
pub fn rotateInputs(gpa: std.mem.Allocator, pool: ?*Pool, col: *Collector, seed: u64, li: usize, act: bool) !void {
    const r = try rot.Rot.init(gpa, seed, li, col.H, col.I);
    defer r.deinit(gpa);
    const Job = struct {
        col: *Collector,
        r: rot.Rot,
        act: bool,
        fn work(p: *anyopaque, e: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            if (e == j.col.xs.len) return rot.rotateRows(j.r.gu, j.col.all.items);
            rot.rotateRows(j.r.gu, j.col.xs[e].items);
            if (j.act) rot.rotateRows(j.r.dn, j.col.act[e].items);
        }
    };
    var job: Job = .{ .col = col, .r = r, .act = act };
    const n = col.xs.len + 1;
    if (pool) |p| p.run(n, &job, Job.work) else for (0..n) |e| Job.work(&job, e);
}

/// Walk ids through the model (teacher-forced) and write every layer's GPTQ experts to
/// sink (`put(offset, bytes)`), then the header: only a run without `layers`, which writes
/// the whole file. st must run bf16 experts.
/// With `stream_dir` (GPTQ, no gptaq/whole/tcq3/errors, no `layers`): Hessians stream in
/// 256-row flushes and the walk streams spill to disk past 65536 tokens, so peak RAM does
/// not grow with the token count; each finished layer is checkpointed under stream_dir
/// and a rerun resumes after the last one. A `layers` chunk runs the in-memory walk.
pub fn fill(gpa: std.mem.Allocator, pool: ?*Pool, m: *const Model, st: *State, ids: []const u32, o: Options, target: Target, sink: anytype, log: ?*std.Io.Writer) !Totals {
    if (!tableFits(target)) return error.KindTableTooLarge;
    const streamed = o.stream_dir != null and o.layers == null and o.write and o.errors == null and !whole(o) and !o.gptaq;
    if (streamed and target == .bpx and target.bpx.plan.trellis(m.cfg.numLayers(), m.cfg.num_experts)) return error.TcqNeedsCollector;
    if (streamed) return fillStreamed(gpa, pool, m, st, ids, o, target, sink, log);
    var walk = try Walk.init(gpa, m, st, ids, o.window, o.chunk);
    defer walk.deinit();
    walk.dev = o.dev;
    var col = try Collector.init(gpa, m, &walk.base);
    defer col.deinit();
    const buf = try gpa.alloc(u8, target.maxLayerBytes());
    defer gpa.free(buf);
    var tot: Totals = .{};
    const saved = st.collect;
    defer st.collect = saved;
    const lo = if (o.layers) |r| r[0] else 0;
    const hi = if (o.layers) |r| r[1] else m.layers.len;
    if (lo > hi or hi > m.layers.len) return error.BadLayerRange;
    // nothing of this chunk is left: only the header is written again, no walk
    for (0..if (lo == hi) 0 else hi) |li| {
        try shutdown.check();
        const mine = li >= lo;
        if (mine) st.collect = col.hook();
        const t0 = now();
        try walk.layer(li);
        const t1 = now();
        if (!mine) continue;
        tot.walk_ns += t1 - t0;
        defer tot.quant_ns += now() - t1;
        st.collect = null;
        if (col.failed) return error.OutOfMemory;
        // routed counts BEFORE capTo truncates them (item 6: the error table's
        // per-expert counts are traffic, not the capped sample size)
        var pre_counts: ?[]usize = null;
        defer if (pre_counts) |v| gpa.free(v);
        if (o.errors != null and o.cap > 0) {
            pre_counts = try gpa.alloc(usize, col.xs.len);
            for (pre_counts.?, 0..) |*n, e| n.* = col.count(e);
        }
        if (o.cap > 0) col.capTo(o.cap);
        if (o.rot_seed) |s| try rotateInputs(gpa, pool, &col, s, li, !whole(o));
        if (o.errors) |t| {
            try @import("xerr.zig").layer(gpa, pool, m, li, &col, o, o.err_samples, &t.rows[li], t);
            if (pre_counts) |pc| if (t.per_expert) |pe| for (0..m.cfg.num_experts) |e| {
                pe[li * m.cfg.num_experts + e].count = pc[e];
            };
        }
        const lb = buf[0..target.layerBytes(li)];
        const lt = if (o.write) try quantLayer(gpa, pool, m, li, &col, o, target, lb) else Totals{};
        col.clear();
        if (o.write) try sink.put(target.layerOffset(li), lb);
        tot.gate_up.add(lt.gate_up);
        tot.down.add(lt.down);
        tot.rtn += lt.rtn;
        if (o.release) {
            m.layers[li].moe.gate_up.dontNeed();
            m.layers[li].moe.down.dontNeed();
        }
        if (log) |w| {
            if (o.errors) |t| try logErrs(w, li, &t.rows[li]);
            if (o.write) try w.print("layer {d}/{d}: relative output error on the calibration tokens: gate_up {e:.3}, down {e:.3}\n", .{ li + 1, m.layers.len, lt.gate_up.rel(), lt.down.rel() });
            if (lt.rtn > 0) try w.print("  {d} experts under {d} tokens: imatrix rounding\n", .{ lt.rtn, o.min_tokens });
            try w.flush();
        }
    }
    if (o.write and o.layers == null) try putHeader(sink, o, target, xfile.fingerprint(m), gpa);
    return tot;
}

pub const header_max = @max(@sizeOf(bpx.Header) + 4096, @sizeOf(xfile.Header));

/// A per-expert plan's kind table fits header()'s buffer (layers x experts <= 2048).
pub fn tableFits(target: Target) bool {
    return switch (target) {
        .bpx => |l| l.kindTableBytes() <= header_max - @sizeOf(bpx.Header),
        .xfile => true,
    };
}

/// Bytes naming this run's file for the .progress record: the header plus, for a
/// per-expert plan, its (padded) kind table (item 3: the record must hash the
/// per-expert kinds, not only expert 0's). `buf` must be header_max bytes.
pub fn header(o: Options, target: Target, fp: u64, buf: *[header_max]u8) []const u8 {
    switch (target) {
        .bpx => |l| {
            const h = bpx.Header.make(fp, l, o.rot_seed);
            @memcpy(buf[0..@sizeOf(bpx.Header)], std.mem.asBytes(&h));
            if (l.plan.perExpert()) {
                @memset(buf[@sizeOf(bpx.Header)..][0..l.kindTableBytes()], 0);
                bpx.Header.writeKindTable(l, buf[@sizeOf(bpx.Header)..][0..l.kindTableBytes()]);
                return buf[0 .. @sizeOf(bpx.Header) + l.kindTableBytes()];
            }
            return buf[0..@sizeOf(bpx.Header)];
        },
        .xfile => |l| {
            const h = l.header(fp);
            @memcpy(buf[0..@sizeOf(xfile.Header)], std.mem.asBytes(&h));
            return buf[0..@sizeOf(xfile.Header)];
        },
    }
}

/// Write header (+ kind table for per-expert plans) to sink. Every finish path
/// goes through here so no path can forget the table (item 3).
pub fn putHeader(sink: anytype, o: Options, target: Target, fp: u64, gpa: std.mem.Allocator) !void {
    _ = gpa;
    var hbuf: [header_max]u8 = undefined;
    const head = header(o, target, fp, &hbuf);
    switch (target) {
        .bpx => |l| {
            try sink.put(0, head[0..@sizeOf(bpx.Header)]);
            if (l.plan.perExpert()) try sink.put(@sizeOf(bpx.Header), head[@sizeOf(bpx.Header)..]);
        },
        .xfile => try sink.put(0, head),
    }
}

fn fillStreamed(gpa: std.mem.Allocator, pool: ?*Pool, m: *const Model, st: *State, ids: []const u32, o: Options, target: Target, sink: anytype, log: ?*std.Io.Writer) !Totals {
    const io = st.io();
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, o.stream_dir.?);
    // spill under the stream dir (with the checkpoints), never TMPDIR/RAM-disk
    var walk = try Walk.initCap(gpa, m, st, ids, o.window, o.chunk, 65536, o.stream_dir.?);
    defer walk.deinit();
    walk.dev = o.dev;
    var sh = try StreamH.init(gpa, m, o.cap);
    defer sh.deinit();
    const buf = try gpa.alloc(u8, target.maxLayerBytes());
    defer gpa.free(buf);
    var tot: Totals = .{};
    const saved = st.collect;
    defer st.collect = saved;
    const seed = ckptSeed(m, ids, o, target);
    var li: usize = 0;
    // resume: walk checkpointed layers with collect off (their streams must advance),
    // applying their bytes to sink; the first missing layer starts fresh collection.
    while (li < m.layers.len) : (li += 1) {
        const lb = try layerCkpt(gpa, io, o.stream_dir.?, li, seed, target.layerBytes(li));
        if (lb == null) break;
        try sink.put(target.layerOffset(li), lb.?);
        gpa.free(lb.?);
        st.collect = null;
        try walk.layer(li);
        if (log) |w| {
            try w.print("layer {d}/{d}: resumed from checkpoint\n", .{ li + 1, m.layers.len });
            try w.flush();
        }
    }
    for (li..m.layers.len) |l| {
        try shutdown.check();
        sh.clear();
        var rr: ?rot.Rot = null;
        if (o.rot_seed) |s| {
            rr = try rot.Rot.init(gpa, s, l, sh.H, sh.I);
            sh.rot_gu = rr.?.gu;
            sh.rot_dn = rr.?.dn;
        } else {
            sh.rot_gu = null;
            sh.rot_dn = null;
        }
        defer if (rr) |r| r.deinit(gpa);
        st.collect = sh.hook();
        const t0 = now();
        try walk.layer(l);
        const t1 = now();
        tot.walk_ns += t1 - t0;
        defer tot.quant_ns += now() - t1;
        st.collect = null;
        if (sh.failed) return error.OutOfMemory;
        try sh.flushAll();
        const lb = buf[0..target.layerBytes(l)];
        @memset(lb, 0);
        const lt = try quantLayerH(gpa, pool, m, l, &sh, ids.len, o, target, lb);
        try sink.put(target.layerOffset(l), lb);
        try putCkpt(io, o.stream_dir.?, l, seed, lb);
        tot.gate_up.add(lt.gate_up);
        tot.down.add(lt.down);
        tot.rtn += lt.rtn;
        if (o.release) {
            m.layers[l].moe.gate_up.dontNeed();
            m.layers[l].moe.down.dontNeed();
        }
        if (log) |w| {
            try w.print("layer {d}/{d}: relative output error on the calibration tokens: gate_up {e:.3}, down {e:.3}\n", .{ l + 1, m.layers.len, lt.gate_up.rel(), lt.down.rel() });
            if (lt.rtn > 0) try w.print("  {d} experts under {d} tokens: imatrix rounding\n", .{ lt.rtn, o.min_tokens });
            try w.flush();
        }
    }
    try putHeader(sink, o, target, xfile.fingerprint(m), gpa);
    return tot;
}

/// Identity of a streamed run for its per-layer checkpoints: the model fingerprint,
/// the full token ids' hash, the walk shape, every quantizer knob that changes codes,
/// and the target plan. A checkpoint of a different run never matches this seed.
pub const ckptSeedForTest = ckptSeed;

fn ckptSeed(m: *const Model, ids: []const u32, o: Options, target: Target) u64 {
    var h = std.hash.Wyhash.init(0x9e37);
    h.update(std.mem.asBytes(&xfile.fingerprint(m)));
    h.update(std.mem.asBytes(&@as(u64, @intCast(ids.len))));
    var ih = std.hash.Wyhash.init(0xc0ffee);
    for (ids) |t| ih.update(std.mem.asBytes(&t));
    h.update(std.mem.asBytes(&ih.final()));
    h.update(std.mem.asBytes(&@as(u64, @intCast(o.window))));
    h.update(std.mem.asBytes(&@as(u64, @intCast(o.chunk))));
    h.update(std.mem.asBytes(&@as(u64, @intCast(o.cap))));
    h.update(std.mem.asBytes(&@as(f32, o.damp)));
    h.update(std.mem.asBytes(&@as(f32, o.prior)));
    h.update(std.mem.asBytes(&@as(u64, o.min_tokens)));
    h.update(std.mem.asBytes(&@as(u64, o.rot_seed orelse 0)));
    h.update(std.mem.asBytes(&@as(u8, o.refine)));
    h.update(std.mem.asBytes(&@as(u8, @intFromBool(o.scale_tune))));
    h.update(std.mem.asBytes(&@as(u8, @intFromBool(o.gptaq))));
    h.update(std.mem.asBytes(&@as(u8, @intFromBool(o.awq))));
    h.update(std.mem.asBytes(&@as(u8, @backingInt(o.round))));
    h.update(std.mem.asBytes(&@as(u16, o.iters)));
    h.update(std.mem.asBytes(&@as(u16, o.batch)));
    switch (target) {
        .bpx => |l| {
            h.update("bpx");
            for (0..l.layers) |i| {
                h.update(std.mem.asBytes(&l.plan.gu[i].code()));
                h.update(std.mem.asBytes(&l.plan.dn[i].code()));
            }
            // per-expert kinds too (item 3): expert 0's pair does not name them
            if (l.plan.perExpert()) {
                h.update("bpx-e");
                for (l.plan.gu_e) |g| h.update(std.mem.asBytes(&g.code()));
                h.update("bpx-d");
                for (l.plan.dn_e) |d| h.update(std.mem.asBytes(&d.code()));
            }
        },
        .xfile => |l| {
            h.update("xfile");
            h.update(std.mem.asBytes(&@as(u8, l.gate_up.bits)));
            h.update(std.mem.asBytes(&@as(u16, l.gate_up.levels)));
            h.update(std.mem.asBytes(&@as(u16, l.gate_up.group)));
            h.update(std.mem.asBytes(&@as(u8, l.down.bits)));
            h.update(std.mem.asBytes(&@as(u16, l.down.levels)));
            h.update(std.mem.asBytes(&@as(u16, l.down.group)));
        },
    }
    return h.final();
}

fn ckptPath(gpa: std.mem.Allocator, dir: []const u8, li: usize, seed: u64) ![]u8 {
    return std.fmt.allocPrint(gpa, "{s}/layer{d}-{x:0>12}.bin", .{ dir, li, seed });
}

fn layerCkpt(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, li: usize, seed: u64, want: usize) !?[]u8 {
    const p = try ckptPath(gpa, dir, li, seed);
    defer gpa.free(p);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, p, gpa, .limited(@intCast(want + 1))) catch return null;
    if (bytes.len != want) {
        gpa.free(bytes);
        return null;
    }
    return bytes;
}

fn putCkpt(io: std.Io, dir: []const u8, li: usize, seed: u64, bytes: []const u8) !void {
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const p = try std.fmt.bufPrintSentinel(&pb, "{s}/layer{d}-{x:0>12}.tmp", .{ dir, li, seed }, 0);
    const cwd = std.Io.Dir.cwd();
    const f = try cwd.createFile(io, p, .{ .truncate = true });
    defer f.close(io);
    try f.writePositionalAll(io, bytes, 0);
    try f.sync(io);
    var fb: [std.fs.max_path_bytes]u8 = undefined;
    const fin = try std.fmt.bufPrintSentinel(&fb, "{s}/layer{d}-{x:0>12}.bin", .{ dir, li, seed }, 0);
    try cwd.rename(p, cwd, fin, io);
}

fn logErrs(w: *std.Io.Writer, li: usize, r: *const @import("xerr.zig").Row) !void {
    try w.print("layer {d} held-out GPTQ error ({d} tokens) gate_up", .{ li + 1, r.held_tokens });
    for (bpx.Kind.measured, r.gate_up) |k, e| try w.print(" {s} {e:.3}", .{ @tagName(k), e });
    try w.writeAll(", down");
    for (bpx.Kind.measured, r.down) |k, e| try w.print(" {s} {e:.3}", .{ @tagName(k), e });
    try w.writeAll("\n");
}
