//! Pure-Zig CPU BERT / MiniLM / BGE sentence embedding encoder.
//! Reuses Zinc's mmap Checkpoint, Mat, matmat, vision_attn, and Pool so there are
//! zero external dependencies and zero VRAM footprint.
const std = @import("std");
const Checkpoint = @import("../engine/checkpoint.zig").Checkpoint;
const Mat = @import("../engine/mat.zig").Mat;
const qmat = @import("../engine/qmat.zig");
const mm = @import("../engine/matmat.zig");
const Pool = @import("../engine/pool.zig").Pool;
const vattn = @import("../engine/vision_attn.zig");
const safetensors = @import("../pack/safetensors.zig");
const WordPiece = @import("wordpiece.zig").Tokenizer;

pub const max_hidden_size: usize = 4096;
pub const max_intermediate_size: usize = qmat.max_cols;
pub const max_num_layers: usize = 48;
pub const max_position_embeddings: usize = 8192;
pub const max_vocab_size: usize = 1_000_000;
pub const max_type_vocab_size: usize = 16;

pub const Pooling = enum { mean, cls };
pub const Act = enum { gelu, gelu_tanh };

pub const Config = struct {
    hidden_size: usize,
    num_layers: usize,
    num_heads: usize,
    intermediate_size: usize,
    vocab_size: usize,
    max_position_embeddings: usize = 512,
    type_vocab_size: usize = 2,
    layer_norm_eps: f32 = 1e-12,
    act: Act = .gelu,
    pooling: Pooling = .mean,

    pub fn parse(a: std.mem.Allocator, cfg_json: []const u8, pooling_json: ?[]const u8) !Config {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, cfg_json, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidEmbedConfig;
        const o = parsed.value.object;

        const hidden = reqUsize(o, "hidden_size") orelse return error.InvalidEmbedConfig;
        const layers = reqUsize(o, "num_hidden_layers") orelse return error.InvalidEmbedConfig;
        const heads = reqUsize(o, "num_attention_heads") orelse return error.InvalidEmbedConfig;
        const inter = reqUsize(o, "intermediate_size") orelse return error.InvalidEmbedConfig;
        const vocab = reqUsize(o, "vocab_size") orelse return error.InvalidEmbedConfig;
        const max_pos = optUsize(o, "max_position_embeddings", 512) orelse return error.InvalidEmbedConfig;
        const type_vocab = optUsize(o, "type_vocab_size", 2) orelse return error.InvalidEmbedConfig;

        if (hidden == 0 or layers == 0 or heads == 0 or inter == 0 or vocab == 0 or max_pos < 2) return error.InvalidEmbedConfig;
        if (hidden % heads != 0 or hidden / heads > vattn.max_hd) return error.InvalidEmbedConfig;
        if (hidden > max_hidden_size or inter > max_intermediate_size or layers > max_num_layers) return error.InvalidEmbedConfig;
        if (std.mem.alignForward(usize, hidden, 16) > qmat.max_cols or std.mem.alignForward(usize, inter, 16) > qmat.max_cols) return error.InvalidEmbedConfig;
        if (max_pos > max_position_embeddings or vocab > max_vocab_size or type_vocab > max_type_vocab_size) return error.InvalidEmbedConfig;

        var eps: f32 = 1e-12;
        if (o.get("layer_norm_eps")) |v| switch (v) {
            .float => |f| {
                if (!std.math.isFinite(f) or f <= 0) return error.InvalidEmbedConfig;
                eps = @floatCast(f);
            },
            .integer => |iv| {
                if (iv <= 0) return error.InvalidEmbedConfig;
                eps = @floatFromInt(iv);
            },
            else => return error.InvalidEmbedConfig,
        };

        var act: Act = .gelu;
        if (o.get("hidden_act")) |v| {
            if (v != .string) return error.UnsupportedActivation;
            if (std.mem.eql(u8, v.string, "gelu") or std.mem.eql(u8, v.string, "gelu_accurate")) {
                act = .gelu;
            } else if (std.mem.eql(u8, v.string, "gelu_new") or std.mem.eql(u8, v.string, "gelu_fast") or std.mem.eql(u8, v.string, "gelu_pytorch_tanh")) {
                act = .gelu_tanh;
            } else {
                return error.UnsupportedActivation;
            }
        }

        var pooling: Pooling = .mean;
        if (pooling_json) |pj| {
            var pp = std.json.parseFromSlice(std.json.Value, a, pj, .{}) catch return error.InvalidEmbedConfig;
            defer pp.deinit();
            if (pp.value != .object) return error.InvalidEmbedConfig;
            const po = pp.value.object;
            const cls_on = try optBool(po, "pooling_mode_cls_token");
            const mean_on = try optBool(po, "pooling_mode_mean_tokens");
            const max_on = try optBool(po, "pooling_mode_max_tokens");
            const sqrt_on = try optBool(po, "pooling_mode_mean_sqrt_len_tokens");
            const weighted_on = try optBool(po, "pooling_mode_weightedmean_tokens");
            const last_on = try optBool(po, "pooling_mode_lasttoken");
            if (max_on or sqrt_on or weighted_on or last_on) return error.UnsupportedPooling;
            if (cls_on == mean_on) return error.UnsupportedPooling;
            pooling = if (cls_on) .cls else .mean;
        }

        return .{
            .hidden_size = hidden,
            .num_layers = layers,
            .num_heads = heads,
            .intermediate_size = inter,
            .vocab_size = vocab,
            .max_position_embeddings = max_pos,
            .type_vocab_size = type_vocab,
            .layer_norm_eps = eps,
            .act = act,
            .pooling = pooling,
        };
    }
};

fn reqUsize(o: std.json.ObjectMap, k: []const u8) ?usize {
    const v = o.get(k) orelse return null;
    if (v != .integer or v.integer < 0 or v.integer > 1 << 24) return null;
    return @intCast(v.integer);
}

fn optUsize(o: std.json.ObjectMap, k: []const u8, def: usize) ?usize {
    const v = o.get(k) orelse return def;
    if (v != .integer or v.integer < 0 or v.integer > 1 << 24) return null;
    return @intCast(v.integer);
}

fn optBool(o: std.json.ObjectMap, k: []const u8) !bool {
    const v = o.get(k) orelse return false;
    if (v != .bool) return error.InvalidEmbedConfig;
    return v.bool;
}

fn validateModules(a: std.mem.Allocator, modules_json: []const u8) !void {
    var parsed = std.json.parseFromSlice(std.json.Value, a, modules_json, .{}) catch return error.InvalidEmbedConfig;
    defer parsed.deinit();
    if (parsed.value != .array) return error.InvalidEmbedConfig;
    for (parsed.value.array.items) |item| {
        if (item != .object) return error.InvalidEmbedConfig;
        const tv = item.object.get("type") orelse return error.InvalidEmbedConfig;
        if (tv != .string) return error.InvalidEmbedConfig;
        const ok = std.mem.endsWith(u8, tv.string, ".Transformer") or
            std.mem.endsWith(u8, tv.string, ".Pooling") or
            std.mem.endsWith(u8, tv.string, ".Normalize") or
            std.mem.eql(u8, tv.string, "Transformer") or
            std.mem.eql(u8, tv.string, "Pooling") or
            std.mem.eql(u8, tv.string, "Normalize");
        if (!ok) return error.UnsupportedEmbedModule;
    }
}

const Layer = struct {
    q_w: Mat,
    q_b: []f32,
    k_w: Mat,
    k_b: []f32,
    v_w: Mat,
    v_b: []f32,
    o_w: Mat,
    o_b: []f32,
    attn_ln_w: []f32,
    attn_ln_b: []f32,
    ff1_w: Mat,
    ff1_b: []f32,
    ff2_w: Mat,
    ff2_b: []f32,
    ff_ln_w: []f32,
    ff_ln_b: []f32,
};

pub const EncodeResult = struct {
    vec: []f32,
    tokens: usize,
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    arena: std.heap.ArenaAllocator,
    ckpt: Checkpoint,
    tok: WordPiece,
    cfg: Config,
    name: []const u8,
    word_emb: Mat,
    pos_emb: Mat,
    type_emb: ?Mat,
    emb_ln_w: []f32,
    emb_ln_b: []f32,
    layers: []Layer,
    pool: ?*Pool = null,
    run_lock: *std.atomic.Mutex = undefined,

    pub fn deinit(self: *Model) void {
        if (self.pool) |p| p.destroy();
        self.tok.deinit();
        self.ckpt.deinit();
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn loadDir(gpa: std.mem.Allocator, io: std.Io, dir_path: []const u8, threads: usize) !Model {
        var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
        defer dir.close(io);

        if (dir.readFileAlloc(io, "modules.json", gpa, .limited(1 << 20))) |mj| {
            defer gpa.free(mj);
            try validateModules(gpa, mj);
        } else |e| switch (e) {
            error.FileNotFound => {},
            else => return e,
        }
        if (dir.statFile(io, "2_Dense/config.json", .{})) |_| {
            return error.UnsupportedEmbedModule;
        } else |e| switch (e) {
            error.FileNotFound, error.NotDir => {},
            else => return e,
        }

        const cfg_json = try dir.readFileAlloc(io, "config.json", gpa, .limited(4 << 20));
        defer gpa.free(cfg_json);
        const pool_json: ?[]u8 = dir.readFileAlloc(io, "1_Pooling/config.json", gpa, .limited(1 << 20)) catch |e| switch (e) {
            error.FileNotFound, error.NotDir => null,
            else => return e,
        };
        defer if (pool_json) |p| gpa.free(p);

        const cfg = try Config.parse(gpa, cfg_json, pool_json);
        var tok = try WordPiece.loadDir(gpa, io, dir_path);
        errdefer tok.deinit();

        var ckpt = Checkpoint.init(gpa);
        errdefer ckpt.deinit();
        const st_path = try std.fs.path.join(gpa, &.{ dir_path, "model.safetensors" });
        defer gpa.free(st_path);
        try ckpt.addFile(io, st_path);

        const base = std.fs.path.basename(std.mem.trimEnd(u8, dir_path, "/\\"));
        return initFromParts(gpa, io, ckpt, tok, cfg, if (base.len > 0) base else "embed", threads);
    }

    /// Build a Model from already-loaded parts (used by loadDir and synthetic unit tests).
    pub fn initFromParts(gpa: std.mem.Allocator, io: std.Io, ckpt: Checkpoint, tok: WordPiece, cfg: Config, name: []const u8, threads: usize) !Model {
        var m: Model = .{
            .gpa = gpa,
            .io = io,
            .arena = std.heap.ArenaAllocator.init(gpa),
            .ckpt = ckpt,
            .tok = tok,
            .cfg = cfg,
            .name = "",
            .word_emb = undefined,
            .pos_emb = undefined,
            .type_emb = null,
            .emb_ln_w = undefined,
            .emb_ln_b = undefined,
            .layers = &.{},
        };
        errdefer {
            if (m.pool) |p| p.destroy();
            m.arena.deinit();
        }
        const a = m.arena.allocator();
        m.name = try a.dupe(u8, name);
        m.run_lock = try a.create(std.atomic.Mutex);
        m.run_lock.* = .unlocked;

        const H = cfg.hidden_size;
        const I = cfg.intermediate_size;
        const prefix: []const u8 = if (m.ckpt.map.contains("bert.embeddings.word_embeddings.weight")) "bert." else "";

        m.word_emb = try loadMat(&m.ckpt, prefix, "embeddings.word_embeddings.weight", &.{ cfg.vocab_size, H });
        m.pos_emb = try loadMat(&m.ckpt, prefix, "embeddings.position_embeddings.weight", &.{ cfg.max_position_embeddings, H });
        if (cfg.type_vocab_size > 0) {
            var tt_buf: [160]u8 = undefined;
            const tt_name = try std.fmt.bufPrint(&tt_buf, "{s}embeddings.token_type_embeddings.weight", .{prefix});
            if (m.ckpt.map.contains(tt_name)) {
                m.type_emb = try m.ckpt.mat(tt_name, &.{ cfg.type_vocab_size, H });
            }
        }
        m.emb_ln_w = try loadNormVec(a, &m.ckpt, prefix, "embeddings.LayerNorm", true, H);
        m.emb_ln_b = try loadNormVec(a, &m.ckpt, prefix, "embeddings.LayerNorm", false, H);

        m.layers = try a.alloc(Layer, cfg.num_layers);
        for (m.layers, 0..) |*l, li| {
            var pbuf: [96]u8 = undefined;
            const lp = try std.fmt.bufPrint(&pbuf, "{s}encoder.layer.{d}.", .{ prefix, li });
            l.* = .{
                .q_w = try loadMat(&m.ckpt, lp, "attention.self.query.weight", &.{ H, H }),
                .q_b = try loadBias(a, &m.ckpt, lp, "attention.self.query.bias", H),
                .k_w = try loadMat(&m.ckpt, lp, "attention.self.key.weight", &.{ H, H }),
                .k_b = try loadBias(a, &m.ckpt, lp, "attention.self.key.bias", H),
                .v_w = try loadMat(&m.ckpt, lp, "attention.self.value.weight", &.{ H, H }),
                .v_b = try loadBias(a, &m.ckpt, lp, "attention.self.value.bias", H),
                .o_w = try loadMat(&m.ckpt, lp, "attention.output.dense.weight", &.{ H, H }),
                .o_b = try loadBias(a, &m.ckpt, lp, "attention.output.dense.bias", H),
                .attn_ln_w = try loadNormVec(a, &m.ckpt, lp, "attention.output.LayerNorm", true, H),
                .attn_ln_b = try loadNormVec(a, &m.ckpt, lp, "attention.output.LayerNorm", false, H),
                .ff1_w = try loadMat(&m.ckpt, lp, "intermediate.dense.weight", &.{ I, H }),
                .ff1_b = try loadBias(a, &m.ckpt, lp, "intermediate.dense.bias", I),
                .ff2_w = try loadMat(&m.ckpt, lp, "output.dense.weight", &.{ H, I }),
                .ff2_b = try loadBias(a, &m.ckpt, lp, "output.dense.bias", H),
                .ff_ln_w = try loadNormVec(a, &m.ckpt, lp, "output.LayerNorm", true, H),
                .ff_ln_b = try loadNormVec(a, &m.ckpt, lp, "output.LayerNorm", false, H),
            };
        }

        const n_threads = @min(@max(threads, 1), 4);
        if (n_threads > 1) m.pool = try Pool.createPinned(gpa, io, n_threads, .off, false);
        return m;
    }

    /// Encode a single text into an L2-normalized embedding vector (optional `dims` truncation).
    pub fn embedText(self: *const Model, out_alloc: std.mem.Allocator, text: []const u8, dims: ?usize) !EncodeResult {
        return self.embedTextWithCancel(out_alloc, text, dims, null);
    }

    pub fn embedTextWithCancel(self: *const Model, out_alloc: std.mem.Allocator, text: []const u8, dims: ?usize, cancel: ?*const std.atomic.Value(bool)) !EncodeResult {
        const out_dim = dims orelse self.cfg.hidden_size;
        if (out_dim == 0 or out_dim > self.cfg.hidden_size) return error.InvalidDimensions;
        if (cancel) |cf| if (cf.load(.acquire)) return error.RequestCancelled;

        // isolated per-call scratch arena so concurrent callers never race on self.gpa
        var tok_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer tok_arena.deinit();
        const ids = try self.tok.encode(tok_arena.allocator(), text, self.cfg.max_position_embeddings);

        const vec = try self.embedIdsWithCancel(out_alloc, ids, out_dim, cancel);
        return .{ .vec = vec, .tokens = ids.len };
    }

    pub fn embedIds(self: *const Model, out_alloc: std.mem.Allocator, ids: []const u32, out_dim: usize) ![]f32 {
        return self.embedIdsWithCancel(out_alloc, ids, out_dim, null);
    }

    pub fn embedIdsWithCancel(self: *const Model, out_alloc: std.mem.Allocator, ids: []const u32, out_dim: usize, cancel: ?*const std.atomic.Value(bool)) ![]f32 {
        const c = self.cfg;
        const H = c.hidden_size;
        const I = c.intermediate_size;
        const N = ids.len;
        if (N == 0 or N > c.max_position_embeddings) return error.InvalidSequenceLength;
        if (out_dim == 0 or out_dim > H) return error.InvalidDimensions;

        // serialize forwards so concurrent HTTP threads share the thread pool cleanly,
        // keep peak scratch RAM bounded to one forward, and never race on scratch state
        while (!self.run_lock.tryLock()) {
            if (cancel) |cf| if (cf.load(.acquire)) return error.RequestCancelled;
            std.Io.sleep(self.io, .fromMilliseconds(2), .awake) catch std.atomic.spinLoopHint();
        }
        defer self.run_lock.unlock();
        if (cancel) |cf| if (cf.load(.acquire)) return error.RequestCancelled;

        const pool = self.pool;
        var scratch_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer scratch_arena.deinit();
        const scratch = scratch_arena.allocator();

        const x = try scratch.alloc(f32, N * H);
        const q = try scratch.alloc(f32, N * H);
        const k = try scratch.alloc(f32, N * H);
        const v = try scratch.alloc(f32, N * H);
        const qkv = try scratch.alloc(f32, N * 3 * H);
        const attn_out = try scratch.alloc(f32, N * H);
        const proj = try scratch.alloc(f32, N * H);
        const inter = try scratch.alloc(f32, N * I);
        const row_tmp = try scratch.alloc(f32, H);

        var type0: ?[]f32 = null;
        if (self.type_emb) |te| {
            type0 = try scratch.alloc(f32, H);
            te.row(0, type0.?);
        }

        for (ids, 0..) |raw_id, pos| {
            const tid: usize = if (raw_id < c.vocab_size) raw_id else @min(self.tok.unk_id, @as(u32, @intCast(c.vocab_size - 1)));
            const dst = x[pos * H ..][0..H];
            self.word_emb.row(tid, dst);
            self.pos_emb.row(pos, row_tmp);
            for (dst, row_tmp) |*d, p| d.* += p;
            if (type0) |t0| for (dst, t0) |*d, t| {
                d.* += t;
            };
        }
        layerNormInPlace(x, self.emb_ln_w, self.emb_ln_b, H, c.layer_norm_eps);

        for (self.layers) |*l| {
            if (cancel) |cf| if (cf.load(.acquire)) return error.RequestCancelled;
            mm.run(pool, .{ .m = l.q_w }, N, x, q);
            addBias(q, l.q_b);
            mm.run(pool, .{ .m = l.k_w }, N, x, k);
            addBias(k, l.k_b);
            mm.run(pool, .{ .m = l.v_w }, N, x, v);
            addBias(v, l.v_b);

            for (0..N) |t| {
                @memcpy(qkv[t * 3 * H ..][0..H], q[t * H ..][0..H]);
                @memcpy(qkv[t * 3 * H + H ..][0..H], k[t * H ..][0..H]);
                @memcpy(qkv[t * 3 * H + 2 * H ..][0..H], v[t * H ..][0..H]);
            }

            try vattn.run(scratch, pool, qkv, N, H, c.num_heads, attn_out);
            mm.run(pool, .{ .m = l.o_w }, N, attn_out, proj);
            addBias(proj, l.o_b);
            for (x, proj) |*dst, d| dst.* += d;
            layerNormInPlace(x, l.attn_ln_w, l.attn_ln_b, H, c.layer_norm_eps);

            mm.run(pool, .{ .m = l.ff1_w }, N, x, inter);
            addBias(inter, l.ff1_b);
            switch (c.act) {
                .gelu => for (inter) |*e| {
                    e.* = geluErf(e.*);
                },
                .gelu_tanh => for (inter) |*e| {
                    e.* = geluTanh(e.*);
                },
            }
            mm.run(pool, .{ .m = l.ff2_w }, N, inter, proj);
            addBias(proj, l.ff2_b);
            for (x, proj) |*dst, d| dst.* += d;
            layerNormInPlace(x, l.ff_ln_w, l.ff_ln_b, H, c.layer_norm_eps);
        }

        const out = try out_alloc.alloc(f32, out_dim);
        errdefer out_alloc.free(out);
        switch (c.pooling) {
            .cls => @memcpy(out, x[0..out_dim]),
            .mean => {
                @memset(out, 0);
                for (0..N) |t| {
                    const row = x[t * H ..][0..out_dim];
                    for (out, row) |*o, e| o.* += e;
                }
                const inv: f32 = 1.0 / @as(f32, @floatFromInt(N));
                for (out) |*o| o.* *= inv;
            },
        }
        l2Normalize(out);
        return out;
    }
};

pub fn cosine(a: []const f32, b: []const f32) f32 {
    const n = @min(a.len, b.len);
    var dot: f32 = 0;
    for (a[0..n], b[0..n]) |x, y| dot += x * y;
    return dot;
}

pub fn l2Normalize(v: []f32) void {
    var sq: f64 = 0;
    for (v) |x| sq += @as(f64, x) * @as(f64, x);
    if (sq <= 1e-24) return;
    const inv: f32 = @floatCast(1.0 / @sqrt(sq));
    for (v) |*x| x.* *= inv;
}

fn loadMat(ckpt: *const Checkpoint, prefix: []const u8, suffix: []const u8, shape: []const usize) !Mat {
    var buf: [160]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, suffix });
    return ckpt.mat(name, shape);
}

fn loadBias(a: std.mem.Allocator, ckpt: *const Checkpoint, prefix: []const u8, suffix: []const u8, len: usize) ![]f32 {
    var buf: [160]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, suffix });
    return ckpt.vecF32(a, name, &.{len});
}

fn loadNormVec(a: std.mem.Allocator, ckpt: *const Checkpoint, prefix: []const u8, base: []const u8, is_weight: bool, len: usize) ![]f32 {
    var buf: [160]u8 = undefined;
    const primary = try std.fmt.bufPrint(&buf, "{s}{s}.{s}", .{ prefix, base, if (is_weight) "weight" else "bias" });
    if (ckpt.map.contains(primary)) return ckpt.vecF32(a, primary, &.{len});
    const legacy = try std.fmt.bufPrint(&buf, "{s}{s}.{s}", .{ prefix, base, if (is_weight) "gamma" else "beta" });
    return ckpt.vecF32(a, legacy, &.{len});
}

fn addBias(y: []f32, b: []const f32) void {
    const H = b.len;
    var i: usize = 0;
    while (i < y.len) : (i += H) {
        for (y[i..][0..H], b) |*e, bv| e.* += bv;
    }
}

fn layerNormInPlace(x: []f32, w: []const f32, b: []const f32, H: usize, eps: f32) void {
    var i: usize = 0;
    while (i < x.len) : (i += H) {
        const row = x[i..][0..H];
        var mean: f64 = 0;
        for (row) |e| mean += e;
        mean /= @floatFromInt(H);
        var var_sum: f64 = 0;
        for (row) |e| {
            const d = @as(f64, e) - mean;
            var_sum += d * d;
        }
        const inv: f32 = @floatCast(1.0 / @sqrt(var_sum / @as(f64, @floatFromInt(H)) + eps));
        const m32: f32 = @floatCast(mean);
        for (row, w, b) |*e, wi, bi| e.* = (e.* - m32) * inv * wi + bi;
    }
}

fn geluTanh(x: f32) f32 {
    const k: f32 = 0.7978845608028654; // sqrt(2 / pi)
    return 0.5 * x * (1.0 + std.math.tanh(k * (x + 0.044715 * x * x * x)));
}

fn geluErf(x: f32) f32 {
    // abramowitz-stegun 7.1.26 erf approximation, max error < 1.5e-7
    const z = x * 0.7071067811865475;
    const ax = @abs(z);
    const t = 1.0 / (1.0 + 0.3275911 * ax);
    const poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    const er = 1.0 - poly * @exp(-ax * ax);
    return 0.5 * x * (1.0 + if (z < 0) -er else er);
}

/// Write a tiny deterministic synthetic BERT checkpoint into `dir` for tests.
pub fn writeSyntheticDir(io: std.Io, alloc: std.mem.Allocator, dir: std.Io.Dir) !void {
    const H: usize = 8;
    const I: usize = 16;
    const V: usize = 12;
    const P: usize = 16;
    try dir.writeFile(io, .{ .sub_path = "config.json", .data =
        \\{"hidden_size":8,"num_hidden_layers":1,"num_attention_heads":2,"intermediate_size":16,"vocab_size":12,"max_position_embeddings":16,"type_vocab_size":2,"layer_norm_eps":1e-12,"hidden_act":"gelu"}
    });
    try dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data =
        \\{"normalizer":{"lowercase":true},"model":{"unk_token":"[UNK]","continuing_subword_prefix":"##","vocab":{"[PAD]":0,"[UNK]":1,"[CLS]":2,"[SEP]":3,"cat":4,"cats":5,"dog":6,"feline":7,"zinc":8,"zip":9,"search":10,"hello":11}}}
    });

    const Spec = struct { name: []const u8, shape: []const usize, seed: u32 };
    const specs = [_]Spec{
        .{ .name = "embeddings.word_embeddings.weight", .shape = &.{ V, H }, .seed = 1 },
        .{ .name = "embeddings.position_embeddings.weight", .shape = &.{ P, H }, .seed = 2 },
        .{ .name = "embeddings.token_type_embeddings.weight", .shape = &.{ 2, H }, .seed = 3 },
        .{ .name = "embeddings.LayerNorm.weight", .shape = &.{H}, .seed = 100 },
        .{ .name = "embeddings.LayerNorm.bias", .shape = &.{H}, .seed = 200 },
        .{ .name = "encoder.layer.0.attention.self.query.weight", .shape = &.{ H, H }, .seed = 4 },
        .{ .name = "encoder.layer.0.attention.self.query.bias", .shape = &.{H}, .seed = 200 },
        .{ .name = "encoder.layer.0.attention.self.key.weight", .shape = &.{ H, H }, .seed = 5 },
        .{ .name = "encoder.layer.0.attention.self.key.bias", .shape = &.{H}, .seed = 200 },
        .{ .name = "encoder.layer.0.attention.self.value.weight", .shape = &.{ H, H }, .seed = 6 },
        .{ .name = "encoder.layer.0.attention.self.value.bias", .shape = &.{H}, .seed = 200 },
        .{ .name = "encoder.layer.0.attention.output.dense.weight", .shape = &.{ H, H }, .seed = 7 },
        .{ .name = "encoder.layer.0.attention.output.dense.bias", .shape = &.{H}, .seed = 200 },
        .{ .name = "encoder.layer.0.attention.output.LayerNorm.weight", .shape = &.{H}, .seed = 100 },
        .{ .name = "encoder.layer.0.attention.output.LayerNorm.bias", .shape = &.{H}, .seed = 200 },
        .{ .name = "encoder.layer.0.intermediate.dense.weight", .shape = &.{ I, H }, .seed = 8 },
        .{ .name = "encoder.layer.0.intermediate.dense.bias", .shape = &.{I}, .seed = 200 },
        .{ .name = "encoder.layer.0.output.dense.weight", .shape = &.{ H, I }, .seed = 9 },
        .{ .name = "encoder.layer.0.output.dense.bias", .shape = &.{H}, .seed = 200 },
        .{ .name = "encoder.layer.0.output.LayerNorm.weight", .shape = &.{H}, .seed = 100 },
        .{ .name = "encoder.layer.0.output.LayerNorm.bias", .shape = &.{H}, .seed = 200 },
    };

    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(alloc);
    var payload: std.ArrayList(u8) = .empty;
    defer payload.deinit(alloc);

    try hdr.append(alloc, '{');
    for (specs, 0..) |sp, idx| {
        if (idx > 0) try hdr.append(alloc, ',');
        var elems: usize = 1;
        for (sp.shape) |d| elems *= d;
        const start = payload.items.len;
        const end = start + elems * 4;
        try hdr.print(alloc, "\"{s}\":{{\"dtype\":\"F32\",\"shape\":[", .{sp.name});
        for (sp.shape, 0..) |d, si| {
            if (si > 0) try hdr.append(alloc, ',');
            try hdr.print(alloc, "{d}", .{d});
        }
        try hdr.print(alloc, "],\"data_offsets\":[{d},{d}]}}", .{ start, end });

        for (0..elems) |k| {
            const val: f32 = if (sp.seed == 100) 1.0 else if (sp.seed == 200) 0.0 else blk: {
                // make token 4 ("cat") and token 7 ("feline") share similar embeddings for hybrid RAG tests
                if (sp.seed == 1) {
                    const row = k / H;
                    const col = k % H;
                    const base_row: usize = if (row == 7) 4 else row;
                    const s = @as(f32, @floatFromInt(((base_row * 17 + col * 31 + 7) % 19))) - 9.0;
                    break :blk s * 0.1 + (if (row == 7) @as(f32, 0.01) else 0.0);
                }
                const s = @as(f32, @floatFromInt(((sp.seed * 37 + k * 13 + 5) % 23))) - 11.0;
                break :blk s * 0.05;
            };
            const bytes = std.mem.asBytes(&val);
            try payload.appendSlice(alloc, bytes);
        }
    }
    try hdr.append(alloc, '}');

    var file_bytes: std.ArrayList(u8) = .empty;
    defer file_bytes.deinit(alloc);
    const hlen: u64 = hdr.items.len;
    try file_bytes.appendSlice(alloc, std.mem.asBytes(&hlen));
    try file_bytes.appendSlice(alloc, hdr.items);
    try file_bytes.appendSlice(alloc, payload.items);
    try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = file_bytes.items });
}

test "bert synthetic checkpoint encodes L2-normalized embeddings and respects dimensions" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeSyntheticDir(io, a, tmp.dir);

    var pbuf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const root = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    var model = try Model.loadDir(a, io, root, 2);
    defer model.deinit();

    const r1 = try model.embedText(a, "cat", null);
    defer a.free(r1.vec);
    const r2 = try model.embedText(a, "feline", null);
    defer a.free(r2.vec);
    const r3 = try model.embedText(a, "zinc zip", null);
    defer a.free(r3.vec);

    try std.testing.expectEqual(@as(usize, 8), r1.vec.len);
    try std.testing.expectEqual(@as(usize, 3), r1.tokens); // [CLS] cat [SEP]
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), cosine(r1.vec, r1.vec), 1e-5);
    try std.testing.expect(cosine(r1.vec, r2.vec) > cosine(r1.vec, r3.vec));

    const r_trunc = try model.embedText(a, "cat", 4);
    defer a.free(r_trunc.vec);
    try std.testing.expectEqual(@as(usize, 4), r_trunc.vec.len);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), cosine(r_trunc.vec, r_trunc.vec), 1e-5);
    try std.testing.expectError(error.InvalidDimensions, model.embedText(a, "cat", 0));
    try std.testing.expectError(error.InvalidDimensions, model.embedText(a, "cat", 9));
}

test "bert config rejects oversized dims, unknown activations, unsupported pooling, and Dense modules" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // intermediate_size > qmat.max_cols (8192) would overflow matmat stack buffers
    try std.testing.expectError(error.InvalidEmbedConfig, Config.parse(a,
        \\{"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2,"intermediate_size":16384,"vocab_size":100,"max_position_embeddings":512}
    , null));
    try std.testing.expectError(error.InvalidEmbedConfig, Config.parse(a,
        \\{"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2,"intermediate_size":128,"vocab_size":100,"max_position_embeddings":100000}
    , null));
    try std.testing.expectError(error.InvalidEmbedConfig, Config.parse(a,
        \\{"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2,"intermediate_size":128,"vocab_size":2000000,"max_position_embeddings":512}
    , null));
    try std.testing.expectError(error.InvalidEmbedConfig, Config.parse(a,
        \\{"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2,"intermediate_size":128,"vocab_size":100,"type_vocab_size":64}
    , null));
    try std.testing.expectError(error.UnsupportedActivation, Config.parse(a,
        \\{"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2,"intermediate_size":128,"vocab_size":100,"hidden_act":"relu"}
    , null));
    try std.testing.expectError(error.UnsupportedPooling, Config.parse(a,
        \\{"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2,"intermediate_size":128,"vocab_size":100}
    ,
        \\{"pooling_mode_max_tokens":true}
    ));
    try std.testing.expectError(error.InvalidEmbedConfig, Config.parse(a,
        \\{"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2,"intermediate_size":128,"vocab_size":100}
    , "{bad json"));

    // Dense projection module in modules.json fails loudly instead of returning unprojected vectors
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeSyntheticDir(io, a, tmp.dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "modules.json", .data =
        \\[{"idx":0,"type":"sentence_transformers.models.Transformer"},{"idx":1,"type":"sentence_transformers.models.Pooling"},{"idx":2,"type":"sentence_transformers.models.Dense"}]
    });
    var pbuf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const root = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
    try std.testing.expectError(error.UnsupportedEmbedModule, Model.loadDir(a, io, root, 1));
}

test "bert rejects wrong-shape token_type_embeddings and supports concurrent embedText" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // wrong-shape token_type_embeddings must error instead of silently dropping
    var tmp_bad = std.testing.tmpDir(.{});
    defer tmp_bad.cleanup();
    try writeSyntheticDir(io, a, tmp_bad.dir);
    try tmp_bad.dir.writeFile(io, .{ .sub_path = "config.json", .data =
        \\{"hidden_size":8,"num_hidden_layers":1,"num_attention_heads":2,"intermediate_size":16,"vocab_size":12,"max_position_embeddings":16,"type_vocab_size":4,"layer_norm_eps":1e-12,"hidden_act":"gelu"}
    });
    var pbuf1: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const bad_root = pbuf1[0..try tmp_bad.dir.realPath(io, &pbuf1)];
    try std.testing.expectError(error.ShapeMismatch, Model.loadDir(a, io, bad_root, 1));

    // concurrent embedText calls produce identical vectors without racing on scratch memory
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeSyntheticDir(io, a, tmp.dir);
    var pbuf2: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const root = pbuf2[0..try tmp.dir.realPath(io, &pbuf2)];
    var model = try Model.loadDir(a, io, root, 2);
    defer model.deinit();

    const ref = try model.embedText(a, "cat feline", null);
    defer a.free(ref.vec);

    const Worker = struct {
        m: *const Model,
        ref: []const f32,
        ok: bool = false,
        fn run(w: *@This()) void {
            var local = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer local.deinit();
            for (0..8) |_| {
                const r = w.m.embedText(local.allocator(), "cat feline", null) catch return;
                if (r.vec.len != w.ref.len) return;
                for (r.vec, w.ref) |x, y| if (@abs(x - y) > 1e-5) return;
            }
            w.ok = true;
        }
    };
    var ws: [4]Worker = undefined;
    var ths: [4]std.Thread = undefined;
    for (&ws, &ths) |*w, *t| {
        w.* = .{ .m = &model, .ref = ref.vec };
        t.* = try std.Thread.spawn(.{}, Worker.run, .{w});
    }
    for (&ths) |*t| t.join();
    for (ws) |w| try std.testing.expect(w.ok);
}
