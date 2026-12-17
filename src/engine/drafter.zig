//! A tiny dense Eagle-style drafter (`zn gen --drafter FILE`, docs/39): no experts, no
//! attention, no KV cache of its own. One stateless function drafted a step at a time:
//!
//!   feat = Wh.hidden * rms(streams)      (the first draft of a round; chained drafts
//!        + We.emb  * rms(embed(token))      reuse the previous step's output instead)
//!   y    = feat + sum of L residual blocks (rms -> W1 -> silu -> W2)
//!   next = argmax over the draft vocabulary of lm_head(Wo.rms(y))   (head_mode target)
//!          or of Whead.rms(y)                                        (head_mode own)
//!
//! The target's final HC streams (State.streams) and embedding row are the inputs, fed
//! by Session exactly as for the MTP head (spec.zig's Drafter.accept/prompt/mark). The
//! chain never needs a target forward: step k+1 reads y_k and embed(draft_k).
//! Weights are packed 4-bit (qmat.zig blocks, group 64) in a ZDR1 file (see parseHeader).
//! CPU only in v1; verification is unchanged (spec.zig / verify_dev.zig), so greedy
//! output is identical to plain decoding by construction.
const std = @import("std");
const engine = @import("model.zig");
const Mat = @import("mat.zig").Mat;
const mat = @import("mat.zig");
const math = @import("math.zig");
const qmat = @import("qmat.zig");
const quantize = @import("quantize.zig");
const sampler = @import("../tok/sampler.zig");
const spec = @import("spec.zig");

pub const fmt4: qmat.Format = .{ .bits = 4, .levels = 16, .group = 64 };

pub const Dims = struct {
    w: usize, // target streams width (hidden * hc_count)
    h: usize, // target hidden size
    d: usize, // drafter width
    layers: usize,
    vocab: usize, // target vocabulary
    subset_n: usize,
    own_head: bool,
    eps: f32,
};

fn rmsInto(out: []f32, x: []const f32, w: []const f32, eps: f32) void {
    var ss: f32 = 0;
    for (x) |v| ss += v * v;
    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    for (out, x, w) |*o, v, g| o.* = v * inv * g;
}

fn topProb(logits: []const f32, j: usize) f32 {
    const top = logits[j];
    var s: f32 = 0;
    for (logits) |v| s += @exp(v - top);
    return if (s > 0 and std.math.isFinite(s)) 1 / s else 0;
}

/// Pack f32 row-major weights as qmat 4-bit rows (the trainer's packing decodes alike).
pub fn packQ4(gpa: std.mem.Allocator, rows: usize, cols: usize, data: []const f32) !qmat.QMat {
    std.debug.assert(data.len == rows * cols and cols <= qmat.max_cols);
    const rb = fmt4.rowBytes(cols);
    const buf = try gpa.alloc(u8, rows * rb);
    errdefer gpa.free(buf);
    for (0..rows) |r| _ = quantize.row(fmt4, .{ .clips = &.{ 1.0, 0.9, 0.8 }, .refit_iters = 2 }, data[r * cols ..][0..cols], buf[r * rb ..][0..rb]);
    return .{ .fmt = fmt4, .rows = rows, .cols = cols, .data = buf };
}

pub fn deinitQ4(gpa: std.mem.Allocator, q: *qmat.QMat) void {
    gpa.free(@constCast(q.data));
    q.* = undefined;
}

pub const Norms = struct {
    hidden: []f32, // [w]
    emb: []f32, // [h]
    blocks: []f32, // [layers * d]
    out: []f32, // [d]
};

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    arena: std.heap.ArenaAllocator, // owns the file bytes, norms and subset ids
    dims: Dims,
    norms: Norms,
    w_hidden: qmat.QMat, // [d][w]
    w_emb: qmat.QMat, // [d][h]
    w1: []qmat.QMat, // [layers] each [d][d]
    w2: []qmat.QMat,
    w_out: ?qmat.QMat = null, // [h][d] (target head)
    w_head: ?qmat.QMat = null, // [subset_n][d] (own head)
    subset: []const u32,
    embed: Mat, // the target's
    lm_head: Mat, // the target's
    pool: ?*engine.Pool = null,

    hidden: []f32, // last consumed streams [w]
    mark_hidden: []f32,
    seen: std.ArrayList(u32) = .empty,
    ready: bool = false,
    hidden_valid: bool = false,
    mark_len: usize = 0,
    mark_valid: bool = false,
    // scratch
    buf: []f32 = &.{}, // 2d (y ping-pong) + 3d + h + subset_n logits
    conf: [32]f32 = undefined,
    n_conf: usize = 0,
    drafts: u64 = 0,

    fn mv(self: *Drafter, q: qmat.QMat, x: []const f32, y: []f32) void {
        if (self.pool) |p| qmat.poolMatvec(p, q, x, y) else qmat.matvec(q, x, y);
    }

    /// From packed weights (loader and tests). embed/lm_head are the target's and must
    /// outlive the drafter; norms/subset are copied into the arena.
    pub fn initPacked(gpa: std.mem.Allocator, dims: Dims, norms: Norms, w_hidden: qmat.QMat, w_emb: qmat.QMat, w1: []qmat.QMat, w2: []qmat.QMat, w_out: ?qmat.QMat, w_head: ?qmat.QMat, subset: []const u32, embed: Mat, lm_head: Mat) !*Drafter {
        const self = try gpa.create(Drafter);
        errdefer gpa.destroy(self);
        self.* = .{
            .gpa = gpa,
            .arena = .init(gpa),
            .dims = dims,
            .w_hidden = w_hidden,
            .w_emb = w_emb,
            .w1 = w1,
            .w2 = w2,
            .w_out = w_out,
            .w_head = w_head,
            .embed = embed,
            .lm_head = lm_head,
            .norms = .{ .hidden = &.{}, .emb = &.{}, .blocks = &.{}, .out = &.{} },
            .subset = &.{},
            .hidden = &.{},
            .mark_hidden = &.{},
        };
        const a = self.arena.allocator();
        self.norms = .{
            .hidden = try a.dupe(f32, norms.hidden),
            .emb = try a.dupe(f32, norms.emb),
            .blocks = try a.dupe(f32, norms.blocks),
            .out = try a.dupe(f32, norms.out),
        };
        self.subset = try a.dupe(u32, subset);
        self.hidden = try a.alloc(f32, dims.w);
        self.mark_hidden = try a.alloc(f32, dims.w);
        self.buf = try a.alloc(f32, 6 * dims.d + @max(dims.w, dims.d) + 2 * dims.h + self.subset.len); // (mid after the logits: it must not sit inside tmp, the We input)
        return self;
    }

    /// From f32 weights (tests and the toy trainer check): packed to 4 bits here.
    pub fn initF32(gpa: std.mem.Allocator, dims: Dims, norms: Norms, w_hidden: []const f32, w_emb: []const f32, w1: []const f32, w2: []const f32, w_out: ?[]const f32, w_head: ?[]const f32, subset: []const u32, embed: Mat, lm_head: Mat) !*Drafter {
        const d = dims.d;
        const L = dims.layers;
        const h = dims.h;
        const w = dims.w;
        const pack = struct {
            fn f(g: std.mem.Allocator, rows: usize, cols: usize, x: []const f32) !qmat.QMat {
                return packQ4(g, rows, cols, x);
            }
        }.f;
        const wh0 = try pack(gpa, d, w, w_hidden);
        var wh = wh0;
        errdefer deinitQ4(gpa, &wh);
        const we = try pack(gpa, d, h, w_emb);
        const b1 = try gpa.alloc(qmat.QMat, L);
        const b2 = try gpa.alloc(qmat.QMat, L);
        for (b1, 0..) |*q, i| q.* = try pack(gpa, d, d, w1[i * d * d ..][0 .. d * d]);
        for (b2, 0..) |*q, i| q.* = try pack(gpa, d, d, w2[i * d * d ..][0 .. d * d]);
        const wo = if (w_out) |x| try pack(gpa, h, d, x) else null;
        const whd = if (w_head) |x| try pack(gpa, dims.subset_n, d, x) else null;
        return Drafter.initPacked(gpa, dims, norms, wh, we, b1, b2, wo, whd, subset, embed, lm_head);
    }

    pub fn deinit(self: *Drafter) void {
        deinitQ4(self.gpa, &self.w_hidden);
        deinitQ4(self.gpa, &self.w_emb);
        for (self.w1) |*q| deinitQ4(self.gpa, q);
        for (self.w2) |*q| deinitQ4(self.gpa, q);
        if (self.w_out) |*q| deinitQ4(self.gpa, q);
        if (self.w_head) |*q| deinitQ4(self.gpa, q);
        self.gpa.free(self.w1);
        self.gpa.free(self.w2);
        self.seen.deinit(self.gpa);
        self.arena.deinit();
        self.gpa.destroy(self);
    }

    pub fn params(self: *const Drafter) usize {
        const c = self.dims;
        var n: usize = self.w_hidden.rows * self.w_hidden.cols + self.w_emb.rows * self.w_emb.cols;
        for (self.w1, self.w2) |a, b| n += a.rows * a.cols + b.rows * b.cols;
        if (self.w_out) |q| n += q.rows * q.cols;
        if (self.w_head) |q| n += q.rows * q.cols;
        _ = c;
        return n;
    }

    /// Packed bytes the drafter reads once per draft step (the size budget's numerator).
    pub fn bytes(self: *const Drafter) usize {
        var n: usize = self.w_hidden.data.len + self.w_emb.data.len;
        for (self.w1, self.w2) |a, b| n += a.data.len + b.data.len;
        if (self.w_out) |q| n += q.data.len;
        if (self.w_head) |q| n += q.data.len;
        return n;
    }

    fn parts(self: *Drafter) struct { y0: []f32, y1: []f32, acc: []f32, tmp: []f32, mid: []f32, embrow: []f32, outh: []f32, logits: []f32 } {
        const d = self.dims.d;
        const h = self.dims.h;
        const w = self.dims.w;
        const t = @max(w, d);
        const o1 = 2 * d;
        const o2 = o1 + d;
        const o4 = o2 + 2 * d;
        const o5 = o4 + t;
        const o6 = o5 + h;
        const o7 = o6 + h;
        const o8 = o7 + self.subset.len;
        const b = self.buf;
        return .{
            .y0 = b[0..d],
            .y1 = b[d..][0..d],
            .acc = b[o1..][0..d],
            .tmp = b[o2..][0..t],
            .mid = b[o8..][0..d],
            .embrow = b[o5..][0..h],
            .outh = b[o6..][0..h],
            .logits = b[o7..][0..self.subset.len],
        };
    }

    /// One draft step: from the first call's target streams (chained=false) or the
    /// previous y (chained=true) plus embed(token), write y and return the argmax
    /// draft (and its subset-logit index via idx).
    pub fn step(self: *Drafter, source: []const f32, chained: bool, token: u32, y: []f32, idx: *usize) u32 {
        const c = self.dims;
        const d = c.d;
        const p = self.parts();
        const acc = p.acc;
        if (chained) {
            @memcpy(acc, source[0..d]);
        } else {
            rmsInto(p.tmp, source[0..c.w], self.norms.hidden, c.eps);
            self.mv(self.w_hidden, p.tmp, acc);
        }
        self.embed.row(token, p.embrow);
        rmsInto(p.tmp[0..p.embrow.len], p.embrow, self.norms.emb, c.eps);
        // We into tmp2 reusing mid, then add (mid is free until the blocks)
        self.mv(self.w_emb, p.tmp[0..p.embrow.len], p.mid);
        for (acc, p.mid) |*x, v| x.* += v;
        for (0..c.layers) |l| {
            rmsInto(p.tmp[0..acc.len], acc, self.norms.blocks[l * d ..][0..d], c.eps);
            self.mv(self.w1[l], p.tmp[0..acc.len], p.mid);
            for (p.mid) |*v| v.* = math.silu(v.*);
            self.mv(self.w2[l], p.mid, p.tmp[0..acc.len]);
            for (acc, p.tmp[0..acc.len]) |*x, v| x.* += v;
        }
        @memcpy(y, acc);
        rmsInto(p.tmp[0..y.len], y, self.norms.out, c.eps);
        if (self.w_head) |q| {
            self.mv(q, p.tmp[0..y.len], p.logits);
        } else {
            self.mv(self.w_out.?, p.tmp[0..y.len], p.outh);
            mat.matvecGather(self.lm_head, p.outh, self.subset, p.logits);
        }
        const j = sampler.argmax(p.logits);
        idx.* = j;
        if (self.n_conf < self.conf.len) {} // confidence is read by propose via lastLogits
        return self.subset[j];
    }

    /// The logits of the last step (valid until the next step).
    pub fn lastLogits(self: *Drafter) []const f32 {
        return self.parts().logits;
    }

    pub fn drafter(self: *Drafter) spec.Drafter {
        return .{ .ctx = self, .propose = propose, .prompt = prompt, .accept = accept, .mark = mark, .confidence = confidence };
    }

    fn confidence(ctx: *anyopaque, out: []f32) usize {
        const self: *Drafter = @ptrCast(@alignCast(ctx));
        const n = @min(out.len, self.n_conf);
        @memcpy(out[0..n], self.conf[0..n]);
        return n;
    }

    fn prompt(ctx: *anyopaque, prefix: []const u32, kept: bool) void {
        const self: *Drafter = @ptrCast(@alignCast(ctx));
        const n = prefix.len;
        if (kept and self.ready and n <= self.seen.items.len and std.mem.eql(u32, prefix, self.seen.items[0..n])) {
            if (n == self.seen.items.len) return;
            self.seen.shrinkRetainingCapacity(n);
            if (n == self.mark_len and self.mark_valid) {
                @memcpy(self.hidden, self.mark_hidden);
                self.hidden_valid = true;
            } else self.hidden_valid = false; // streams for position n-1 are gone
            return;
        }
        self.seen.clearRetainingCapacity();
        self.seen.appendSlice(self.gpa, prefix) catch {
            self.ready = false;
            return;
        };
        self.ready = true;
        self.hidden_valid = false;
        self.mark_len = 0;
        self.mark_valid = false;
    }

    fn mark(ctx: *anyopaque) void {
        const self: *Drafter = @ptrCast(@alignCast(ctx));
        self.mark_len = self.seen.items.len;
        self.mark_valid = self.hidden_valid;
        if (self.mark_valid) @memcpy(self.mark_hidden, self.hidden);
    }

    fn accept(ctx: *anyopaque, tokens: []const u32, streams: []const f32) void {
        const self: *Drafter = @ptrCast(@alignCast(ctx));
        if (!self.ready or tokens.len == 0) return;
        self.seen.appendSlice(self.gpa, tokens) catch {
            self.ready = false;
            return;
        };
        const w = self.dims.w;
        if (streams.len >= w) {
            @memcpy(self.hidden, streams[(tokens.len - 1) * w ..][0..w]);
            self.hidden_valid = true;
        } else self.hidden_valid = false;
    }

    fn propose(ctx: *anyopaque, history: []const u32, out: []u32) usize {
        const self: *Drafter = @ptrCast(@alignCast(ctx));
        if (!self.ready or !self.hidden_valid or out.len == 0) return 0;
        if (history.len != self.seen.items.len + 1) return 0;
        const p = self.parts();
        var prev: []f32 = p.y0;
        var cur: []f32 = p.y1;
        self.n_conf = 0;
        var tok = history[history.len - 1];
        var n: usize = 0;
        while (n < out.len) : (n += 1) {
            var idx: usize = 0;
            const src: []const f32 = if (n == 0) self.hidden else prev;
            tok = self.step(src, n > 0, tok, cur, &idx);
            if (idx >= self.subset.len or tok >= self.dims.vocab) return n;
            if (self.n_conf < self.conf.len) {
                const lg = self.lastLogits();
                self.conf[self.n_conf] = topProb(lg, idx);
                self.n_conf += 1;
            }
            out[n] = tok;
            const swap = prev;
            prev = cur;
            cur = swap;
        }
        self.drafts += 1;
        return n;
    }
};

const Header = struct {
    w: usize,
    h: usize,
    d: usize,
    layers: usize,
    vocab: usize,
    eps: f32 = 1e-6,
    mode: []const u8, // "target" or "own"
    subset_n: usize,
};

/// Parse a ZDR1 file held in `bytes` (kept alive by the caller's arena copy below).
/// Layout: "ZDR1", u32 header length, header JSON, then f32le norms (hidden[w],
/// emb[h], blocks[layers*d], out[d]), then qmat-4bit payloads (w_hidden [d][w],
/// w_emb [d][h], per layer w1/w2 [d][d], then w_out [h][d] or w_head [subset_n][d]),
/// then subset ids u32le[subset_n].
pub fn parse(gpa: std.mem.Allocator, bytes: []const u8, embed: Mat, lm_head: Mat, target_vocab: usize, target_hidden: usize, target_w: usize) !*Drafter {
    if (bytes.len < 8 or !std.mem.eql(u8, bytes[0..4], "ZDR1")) return error.BadDrafterFile;
    const hlen = std.mem.readInt(u32, bytes[4..][0..4], .little);
    if (8 + hlen > bytes.len) return error.BadDrafterFile;
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    const hdr = std.json.parseFromSliceLeaky(Header, a, bytes[8..][0..hlen], .{ .ignore_unknown_fields = true }) catch return error.BadDrafterFile;
    const own = std.mem.eql(u8, hdr.mode, "own");
    if (!own and !std.mem.eql(u8, hdr.mode, "target")) return error.BadDrafterFile;
    if (hdr.w != target_w or hdr.h != target_hidden or hdr.vocab != target_vocab) return error.DrafterTargetMismatch;
    if (hdr.w > qmat.max_cols or hdr.h > qmat.max_cols) return error.BadDrafterFile; // qmat's stack rows
    if (hdr.d == 0 or hdr.d > 8192 or hdr.layers == 0 or hdr.layers > 16 or hdr.subset_n == 0 or hdr.subset_n > hdr.vocab) return error.BadDrafterFile;
    if (embed.cols != hdr.h or lm_head.cols != hdr.h or lm_head.rows != hdr.vocab) return error.DrafterTargetMismatch;
    const dims: Dims = .{ .w = hdr.w, .h = hdr.h, .d = hdr.d, .layers = hdr.layers, .vocab = hdr.vocab, .subset_n = hdr.subset_n, .own_head = own, .eps = hdr.eps };
    var cur: usize = 8 + hlen;
    const need = struct {
        fn f(o: *usize, n: usize, total: usize) !void {
            if (n > total -| o.*) return error.BadDrafterFile;
            o.* += n;
        }
    }.f;
    const f32s = struct {
        fn f(bytes_: []const u8, o: *usize, n: usize, a_: std.mem.Allocator) ![]f32 {
            try need(o, 4 * n, bytes_.len);
            const raw = bytes_[o.* - 4 * n ..][0 .. 4 * n];
            const out = try a_.alloc(f32, n);
            for (out, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
            return out;
        }
    }.f;
    const norms: Norms = .{
        .hidden = try f32s(bytes, &cur, hdr.w, a),
        .emb = try f32s(bytes, &cur, hdr.h, a),
        .blocks = try f32s(bytes, &cur, hdr.layers * hdr.d, a),
        .out = try f32s(bytes, &cur, hdr.d, a),
    };
    const takeQ = struct {
        fn f(bytes_: []const u8, o: *usize, rows: usize, cols: usize) !qmat.QMat {
            const rb = fmt4.rowBytes(cols);
            try need(o, rows * rb, bytes_.len);
            const start = o.* - rows * rb;
            return .{ .fmt = fmt4, .rows = rows, .cols = cols, .data = bytes_[start..][0 .. rows * rb] };
        }
    }.f;
    const w_hidden = try takeQ(bytes, &cur, hdr.d, hdr.w);
    const w_emb = try takeQ(bytes, &cur, hdr.d, hdr.h);
    const w1 = try a.alloc(qmat.QMat, hdr.layers);
    const w2 = try a.alloc(qmat.QMat, hdr.layers);
    for (w1) |*q| q.* = try takeQ(bytes, &cur, hdr.d, hdr.d);
    for (w2) |*q| q.* = try takeQ(bytes, &cur, hdr.d, hdr.d);
    var w_out: ?qmat.QMat = null;
    var w_head: ?qmat.QMat = null;
    if (own) w_head = try takeQ(bytes, &cur, hdr.subset_n, hdr.d) else w_out = try takeQ(bytes, &cur, hdr.h, hdr.d);
    try need(&cur, 4 * hdr.subset_n, bytes.len);
    const subset = try a.alloc(u32, hdr.subset_n);
    for (subset, 0..) |*v, i| {
        v.* = std.mem.readInt(u32, bytes[cur - 4 * hdr.subset_n + i * 4 ..][0..4], .little);
        if (v.* >= hdr.vocab) return error.BadDrafterFile;
    }
    if (cur != bytes.len) return error.BadDrafterFile;
    var sorted = true;
    for (subset[1..], subset[0 .. subset.len - 1]) |x, y| if (x <= y) {
        sorted = false;
    };
    if (!sorted) return error.BadDrafterFile;
    const dupeQ = struct {
        fn f(g: std.mem.Allocator, q: qmat.QMat) !qmat.QMat {
            return .{ .fmt = q.fmt, .rows = q.rows, .cols = q.cols, .data = try g.dupe(u8, q.data) };
        }
    }.f;
    const d = try Drafter.initPacked(gpa, dims, norms, try dupeQ(gpa, w_hidden), try dupeQ(gpa, w_emb), blk: {
        const ws = try gpa.alloc(qmat.QMat, hdr.layers);
        for (ws, w1) |*x, q| x.* = try dupeQ(gpa, q);
        break :blk ws;
    }, blk: {
        const ws = try gpa.alloc(qmat.QMat, hdr.layers);
        for (ws, w2) |*x, q| x.* = try dupeQ(gpa, q);
        break :blk ws;
    }, if (w_out) |q| try dupeQ(gpa, q) else null, if (w_head) |q| try dupeQ(gpa, q) else null, subset, embed, lm_head);
    arena.deinit(); // norms/subset are copied by initPacked; payloads are gpa-owned
    return d;
}

/// Load a ZDR1 drafter file for a target of the given shapes.
pub fn loadFile(io: std.Io, gpa: std.mem.Allocator, path: []const u8, embed: Mat, lm_head: Mat, target_vocab: usize, target_hidden: usize, target_w: usize) !*Drafter {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(256 << 20));
    defer gpa.free(bytes);
    return parse(gpa, bytes, embed, lm_head, target_vocab, target_hidden, target_w);
}

/// The ZDR1 bytes for packed weights (tests; the trainer writes the same layout).
pub fn writePacked(gpa: std.mem.Allocator, dims: Dims, norms: Norms, w_hidden: qmat.QMat, w_emb: qmat.QMat, w1: []const qmat.QMat, w2: []const qmat.QMat, w_out: ?qmat.QMat, w_head: ?qmat.QMat, subset: []const u32) ![]u8 {
    var hdr: std.Io.Writer.Allocating = .init(gpa);
    defer hdr.deinit();
    try hdr.writer.print("{{\"w\":{d},\"h\":{d},\"d\":{d},\"layers\":{d},\"vocab\":{d},\"eps\":{d},\"mode\":\"{s}\",\"subset_n\":{d}}}", .{ dims.w, dims.h, dims.d, dims.layers, dims.vocab, dims.eps, if (dims.own_head) "own" else "target", dims.subset_n });
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, "ZDR1");
    var sz: [4]u8 = undefined;
    std.mem.writeInt(u32, &sz, @intCast(hdr.written().len), .little);
    try out.appendSlice(gpa, &sz);
    try out.appendSlice(gpa, hdr.written());
    const putF = struct {
        fn f(l: *std.ArrayList(u8), g: std.mem.Allocator, xs: []const f32) !void {
            for (xs) |v| {
                var b: [4]u8 = undefined;
                std.mem.writeInt(u32, &b, @bitCast(v), .little);
                try l.appendSlice(g, &b);
            }
        }
    }.f;
    try putF(&out, gpa, norms.hidden);
    try putF(&out, gpa, norms.emb);
    try putF(&out, gpa, norms.blocks);
    try putF(&out, gpa, norms.out);
    try out.appendSlice(gpa, w_hidden.data);
    try out.appendSlice(gpa, w_emb.data);
    for (w1) |q| try out.appendSlice(gpa, q.data);
    for (w2) |q| try out.appendSlice(gpa, q.data);
    if (w_out) |q| try out.appendSlice(gpa, q.data);
    if (w_head) |q| try out.appendSlice(gpa, q.data);
    for (subset) |v| {
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, v, .little);
        try out.appendSlice(gpa, &b);
    }
    return out.toOwnedSlice(gpa);
}

// ---- tests ----

const testing = std.testing;

/// Deterministic small weights for dims (norms near 1, matrices shrinking with fan-in).
fn toyWeights(a: std.mem.Allocator, dims: Dims, seed: u64) !struct { norms: Norms, wh: []f32, we: []f32, w1: []f32, w2: []f32, wo: ?[]f32, whd: ?[]f32 } {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const fill = struct {
        fn f(al: std.mem.Allocator, n: usize, scale: f32, r: std.Random) ![]f32 {
            const out = try al.alloc(f32, n);
            for (out) |*v| v.* = (r.float(f32) - 0.5) * 2 * scale;
            return out;
        }
        fn norm(al: std.mem.Allocator, n: usize, r: std.Random) ![]f32 {
            const out = try al.alloc(f32, n);
            for (out) |*v| v.* = 1 + (r.float(f32) - 0.5) * 0.2;
            return out;
        }
    };
    const d = dims.d;
    const h = dims.h;
    const w = dims.w;
    const L = dims.layers;
    return .{
        .norms = .{
            .hidden = try fill.norm(a, w, rng),
            .emb = try fill.norm(a, h, rng),
            .blocks = try fill.norm(a, L * d, rng),
            .out = try fill.norm(a, d, rng),
        },
        .wh = try fill.f(a, d * w, 0.3 / @sqrt(@as(f32, @floatFromInt(w))), rng),
        .we = try fill.f(a, d * h, 0.3 / @sqrt(@as(f32, @floatFromInt(h))), rng),
        .w1 = try fill.f(a, L * d * d, 0.3 / @sqrt(@as(f32, @floatFromInt(d))), rng),
        .w2 = try fill.f(a, L * d * d, 0.3 / @sqrt(@as(f32, @floatFromInt(d))), rng),
        .wo = if (dims.own_head) null else try fill.f(a, h * d, 0.3 / @sqrt(@as(f32, @floatFromInt(d))), rng),
        .whd = if (dims.own_head) try fill.f(a, dims.subset_n * d, 0.3 / @sqrt(@as(f32, @floatFromInt(d))), rng) else null,
    };
}

fn tinyTarget() !struct { ckpt: engine.Checkpoint, model: engine.Model } {
    var ckpt = engine.Checkpoint.init(testing.allocator);
    errdefer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    const model = try engine.Model.init(testing.allocator, &ckpt, engine.testdata.config);
    return .{ .ckpt = ckpt, .model = model };
}

test "drafter: a step matches a scalar reference over the dequantized weights" {
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tgt = try tinyTarget();
    defer tgt.model.deinit();
    defer tgt.ckpt.deinit();
    const c = tgt.model.cfg;
    const dims: Dims = .{ .w = c.hidden_size * c.hc_count, .h = c.hidden_size, .d = 32, .layers = 2, .vocab = c.vocab_size, .subset_n = 64, .own_head = false, .eps = c.rms_norm_eps };
    var subset: [64]u32 = undefined;
    for (&subset, 0..) |*v, i| v.* = @intCast(5 * i);
    const tw = try toyWeights(a, dims, 39);
    var df = try Drafter.initF32(gpa, dims, tw.norms, tw.wh, tw.we, tw.w1, tw.w2, tw.wo, null, &subset, tgt.model.embed, tgt.model.lm_head);
    defer df.deinit();
    var prng = std.Random.DefaultPrng.init(7);
    const rng = prng.random();
    const hidden = try a.alloc(f32, dims.w);
    for (hidden) |*v| v.* = rng.floatNorm(f32);

    // scalar reference over the packed (dequantized) weights the drafter actually holds
    const ref = struct {
        fn rmsInto2(out: []f32, x: []const f32, w: []const f32, eps: f32) void {
            rmsInto(out, x, w, eps);
        }
        fn mvq(q: qmat.QMat, x: []const f32, y: []f32, out: []f32) void {
            qmat.dequantRow(q, 0, out); // placeholder, replaced below
            _ = x;
            _ = y;
        }
    };
    _ = ref;
    // reference: dequantize each used row on the fly
    const d = dims.d;
    const h = dims.h;
    const w = dims.w;
    const L = dims.layers;
    const acc = try a.alloc(f32, d);
    const tmp = try a.alloc(f32, @max(@max(d, h), w));
    const row = try a.alloc(f32, @max(w, d));
    const mvv = struct {
        fn f(q: qmat.QMat, x: []const f32, y: []f32, row_: []f32) void {
            for (0..q.rows) |r| {
                qmat.dequantRow(q, r, row_[0..q.cols]);
                var s: f32 = 0;
                for (row_[0..q.cols], x) |wv, xv| s += wv * xv;
                y[r] = s;
            }
        }
    }.f;
    rmsInto(tmp[0..w], hidden, df.norms.hidden, dims.eps);
    mvv(df.w_hidden, tmp[0..w], acc, row);
    const embrow = try a.alloc(f32, h);
    tgt.model.embed.row(17, embrow);
    rmsInto(tmp[0..h], embrow, df.norms.emb, dims.eps);
    const mid = try a.alloc(f32, d);
    mvv(df.w_emb, tmp[0..h], mid, row);
    for (acc, mid) |*x, v| x.* += v;
    for (0..L) |l| {
        rmsInto(tmp[0..d], acc, df.norms.blocks[l * d ..][0..d], dims.eps);
        mvv(df.w1[l], tmp[0..d], mid, row);
        for (mid) |*v| v.* = math.silu(v.*);
        mvv(df.w2[l], mid, tmp[0..d], row);
        for (acc, tmp[0..d]) |*x, v| x.* += v;
    }
    const want_y = acc;
    const y = try a.alloc(f32, d);
    var idx: usize = 0;
    const tok = df.step(hidden, false, 17, y, &idx);
    for (want_y, y) |wv, gv| try testing.expectApproxEqAbs(wv, gv, 1e-4);
    try testing.expect(idx < subset.len and tok == subset[idx]);
    // chained step: previous y plus the draft's embedding
    const y2 = try a.alloc(f32, d);
    var idx2: usize = 0;
    const tok2 = df.step(y, true, tok, y2, &idx2);
    try testing.expect(tok2 < dims.vocab);
    // confidence of a flat logit row is ~1/n
    const flat = try a.alloc(f32, subset.len);
    @memset(flat, 0);
    try testing.expectApproxEqAbs(@as(f32, 1.0 / @as(f32, @floatFromInt(subset.len))), topProb(flat, 0), 1e-6);
}

test "drafter: a step is the same with the pool and without (h above d: We reads what mid would overwrite)" {
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tgt = try tinyTarget();
    defer tgt.model.deinit();
    defer tgt.ckpt.deinit();
    const c = tgt.model.cfg;
    const dims: Dims = .{ .w = c.hidden_size * c.hc_count, .h = c.hidden_size, .d = 32, .layers = 2, .vocab = c.vocab_size, .subset_n = 64, .own_head = false, .eps = c.rms_norm_eps };
    try testing.expect(dims.h > dims.d);
    var subset: [64]u32 = undefined;
    for (&subset, 0..) |*v, i| v.* = @intCast(5 * i);
    const tw = try toyWeights(a, dims, 39);
    var one = try Drafter.initF32(gpa, dims, tw.norms, tw.wh, tw.we, tw.w1, tw.w2, tw.wo, null, &subset, tgt.model.embed, tgt.model.lm_head);
    defer one.deinit();
    var many = try Drafter.initF32(gpa, dims, tw.norms, tw.wh, tw.we, tw.w1, tw.w2, tw.wo, null, &subset, tgt.model.embed, tgt.model.lm_head);
    defer many.deinit();
    const pool = try engine.Pool.create(gpa, testing.io, 3);
    defer pool.destroy();
    many.pool = pool;
    var prng = std.Random.DefaultPrng.init(7);
    const hidden = try a.alloc(f32, dims.w);
    for (hidden) |*v| v.* = prng.random().floatNorm(f32);
    const y1 = try a.alloc(f32, dims.d);
    const y2 = try a.alloc(f32, dims.d);
    var ix1: usize = 0;
    var ix2: usize = 0;
    _ = one.step(hidden, false, 17, y1, &ix1);
    _ = many.step(hidden, false, 17, y2, &ix2);
    try testing.expectEqualSlices(f32, y1, y2);
    try testing.expectEqual(ix1, ix2);
}

test "drafter: a Session with the toy drafter keeps plain greedy output (lossless)" {
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tgt = try tinyTarget();
    defer tgt.model.deinit();
    defer tgt.ckpt.deinit();
    const c = tgt.model.cfg;
    const dims: Dims = .{ .w = c.hidden_size * c.hc_count, .h = c.hidden_size, .d = 32, .layers = 2, .vocab = c.vocab_size, .subset_n = 64, .own_head = false, .eps = c.rms_norm_eps };
    var subset: [64]u32 = undefined;
    for (&subset, 0..) |*v, i| v.* = @intCast(5 * i);
    const tw = try toyWeights(a, dims, 43);
    var df = try Drafter.initF32(gpa, dims, tw.norms, tw.wh, tw.we, tw.w1, tw.w2, tw.wo, null, &subset, tgt.model.embed, tgt.model.lm_head);
    defer df.deinit();
    const prompt = [_]u32{ 11, 22, 33, 44, 55, 66, 77, 88 };
    var plain = try engine.Session.init(gpa, &tgt.model, null);
    defer plain.deinit();
    const want = try plain.generate(a, &prompt, 24, null, .{});
    var specd = try engine.Session.init(gpa, &tgt.model, null);
    defer specd.deinit();
    specd.speculative = .{ .drafter = df.drafter(), .max_draft = 4 };
    const got = try specd.generate(a, &prompt, 24, null, .{});
    try testing.expectEqualSlices(u32, want, got);
    try testing.expect(specd.spec_stats.drafted >= 24);
}

test "drafter: ZDR1 round-trip through writePacked and parse; bad files refused" {
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tgt = try tinyTarget();
    defer tgt.model.deinit();
    defer tgt.ckpt.deinit();
    const c = tgt.model.cfg;
    const dims: Dims = .{ .w = c.hidden_size * c.hc_count, .h = c.hidden_size, .d = 24, .layers = 1, .vocab = c.vocab_size, .subset_n = 32, .own_head = true, .eps = c.rms_norm_eps };
    var subset: [32]u32 = undefined;
    for (&subset, 0..) |*v, i| v.* = @intCast(7 * i + 1);
    const tw = try toyWeights(a, dims, 41);
    var df = try Drafter.initF32(gpa, dims, tw.norms, tw.wh, tw.we, tw.w1, tw.w2, null, tw.whd, &subset, tgt.model.embed, tgt.model.lm_head);
    defer df.deinit();
    const bytes = try writePacked(a, dims, df.norms, df.w_hidden, df.w_emb, df.w1, df.w2, null, df.w_head, &subset);
    var df2 = try parse(gpa, bytes, tgt.model.embed, tgt.model.lm_head, c.vocab_size, c.hidden_size, c.hidden_size * c.hc_count);
    defer df2.deinit();
    try testing.expectEqual(df.params(), df2.params());
    var prng = std.Random.DefaultPrng.init(3);
    const rng = prng.random();
    const hidden = try a.alloc(f32, dims.w);
    for (hidden) |*v| v.* = rng.floatNorm(f32);
    const y1 = try a.alloc(f32, dims.d);
    const y2 = try a.alloc(f32, dims.d);
    var i1x: usize = 0;
    var i2x: usize = 0;
    try testing.expectEqual(df.step(hidden, false, 5, y1, &i1x), df2.step(hidden, false, 5, y2, &i2x));
    try testing.expectEqualSlices(f32, y1, y2);
    // refusals: wrong magic, truncated, target mismatch, unsorted subset
    var bad = try a.dupe(u8, bytes);
    bad[0] = 'X';
    try testing.expectError(error.BadDrafterFile, parse(gpa, bad, tgt.model.embed, tgt.model.lm_head, c.vocab_size, c.hidden_size, c.hidden_size * c.hc_count));
    try testing.expectError(error.BadDrafterFile, parse(gpa, bytes[0 .. bytes.len - 1], tgt.model.embed, tgt.model.lm_head, c.vocab_size, c.hidden_size, c.hidden_size * c.hc_count));
    try testing.expectError(error.DrafterTargetMismatch, parse(gpa, bytes, tgt.model.embed, tgt.model.lm_head, c.vocab_size + 1, c.hidden_size, c.hidden_size * c.hc_count));
    var bad2 = try a.dupe(u8, bytes);
    const swapped = bad2[bad2.len - 4 ..][0..4];
    @memcpy(swapped, bad2[bad2.len - 8 ..][0..4]);
    try testing.expectError(error.BadDrafterFile, parse(gpa, bad2, tgt.model.embed, tgt.model.lm_head, c.vocab_size, c.hidden_size, c.hidden_size * c.hc_count));
}
