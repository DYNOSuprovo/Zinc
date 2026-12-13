//! Pure-Zig CPU BERT / MiniLM / BGE sentence embedding encoder.
//! Reuses Zinc's mmap Checkpoint, Mat, matmat, vision_attn, and Pool so there are
//! zero external dependencies and zero VRAM footprint.
const std = @import("std");
const Checkpoint = @import("../engine/checkpoint.zig").Checkpoint;
const Mat = @import("../engine/mat.zig").Mat;
const mm = @import("../engine/matmat.zig");
const Pool = @import("../engine/pool.zig").Pool;
const vattn = @import("../engine/vision_attn.zig");
const safetensors = @import("../pack/safetensors.zig");
const WordPiece = @import("wordpiece.zig").Tokenizer;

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
        if (hidden > 8192 or inter > 32768 or layers > 64) return error.InvalidEmbedConfig;

        var eps: f32 = 1e-12;
        if (o.get("layer_norm_eps")) |v| switch (v) {
            .float => |f| if (f > 0) {
                eps = @floatCast(f);
            },
            else => {},
        };

        var act: Act = .gelu;
        if (o.get("hidden_act")) |v| if (v == .string) {
            if (std.mem.eql(u8, v.string, "gelu_new") or std.mem.eql(u8, v.string, "gelu_fast")) act = .gelu_tanh;
        };

        var pooling: Pooling = .mean;
        if (pooling_json) |pj| {
            if (std.json.parseFromSlice(std.json.Value, a, pj, .{})) |pp| {
                defer pp.deinit();
                if (pp.value == .object) {
                    const po = pp.value.object;
                    const cls_on = if (po.get("pooling_mode_cls_token")) |v| (v == .bool and v.bool) else false;
                    const mean_on = if (po.get("pooling_mode_mean_tokens")) |v| (v == .bool and v.bool) else false;
                    if (cls_on and !mean_on) pooling = .cls else if (mean_on) pooling = .mean;
                }
            } else |_| {}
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
    pool_lock: *std.atomic.Mutex = undefined,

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

        const cfg_json = try dir.readFileAlloc(io, "config.json", gpa, .limited(4 << 20));
        defer gpa.free(cfg_json);
        const pool_json = dir.readFileAlloc(io, "1_Pooling/config.json", gpa, .limited(1 << 20)) catch null;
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
        m.pool_lock = try a.create(std.atomic.Mutex);
        m.pool_lock.* = .unlocked;

        const H = cfg.hidden_size;
        const I = cfg.intermediate_size;
        const prefix: []const u8 = if (m.ckpt.map.contains("bert.embeddings.word_embeddings.weight")) "bert." else "";

        m.word_emb = try loadMat(&m.ckpt, prefix, "embeddings.word_embeddings.weight", &.{ cfg.vocab_size, H });
        m.pos_emb = try loadMat(&m.ckpt, prefix, "embeddings.position_embeddings.weight", &.{ cfg.max_position_embeddings, H });
        if (cfg.type_vocab_size > 0) {
            m.type_emb = loadMat(&m.ckpt, prefix, "embeddings.token_type_embeddings.weight", &.{ cfg.type_vocab_size, H }) catch null;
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
        if (n_threads > 1) m.pool = try Pool.create(gpa, io, n_threads);
        return m;
    }

    /// Encode a single text into an L2-normalized embedding vector (optional `dims` truncation).
    /// Scratch buffers use the model's gpa so arena callers only retain the returned vector.
    pub fn embedText(self: *const Model, out_alloc: std.mem.Allocator, text: []const u8, dims: ?usize) !EncodeResult {
        const out_dim = dims orelse self.cfg.hidden_size;
        if (out_dim == 0 or out_dim > self.cfg.hidden_size) return error.InvalidDimensions;

        const ids = try self.tok.encode(self.gpa, text, self.cfg.max_position_embeddings);
        defer self.gpa.free(ids);

        const vec = try self.embedIds(out_alloc, ids, out_dim);
        return .{ .vec = vec, .tokens = ids.len };
    }

    pub fn embedIds(self: *const Model, out_alloc: std.mem.Allocator, ids: []const u32, out_dim: usize) ![]f32 {
        const c = self.cfg;
        const H = c.hidden_size;
        const I = c.intermediate_size;
        const N = ids.len;
        if (N == 0 or N > c.max_position_embeddings) return error.InvalidSequenceLength;

        // pool.run is not reentrant, so concurrent requests either borrow the pool or run single-threaded
        var pool: ?*Pool = null;
        var locked_pool = false;
        if (self.pool) |p| {
            if (self.pool_lock.tryLock()) {
                pool = p;
                locked_pool = true;
            }
        }
        defer if (locked_pool) self.pool_lock.unlock();

        const scratch = self.gpa;
        const x = try scratch.alloc(f32, N * H);
        defer scratch.free(x);
        const q = try scratch.alloc(f32, N * H);
        defer scratch.free(q);
        const k = try scratch.alloc(f32, N * H);
        defer scratch.free(k);
        const v = try scratch.alloc(f32, N * H);
        defer scratch.free(v);
        const qkv = try scratch.alloc(f32, N * 3 * H);
        defer scratch.free(qkv);
        const attn_out = try scratch.alloc(f32, N * H);
        defer scratch.free(attn_out);
        const proj = try scratch.alloc(f32, N * H);
        defer scratch.free(proj);
        const inter = try scratch.alloc(f32, N * I);
        defer scratch.free(inter);
        const row_tmp = try scratch.alloc(f32, H);
        defer scratch.free(row_tmp);

        var type0: ?[]f32 = null;
        defer if (type0) |t0| scratch.free(t0);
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
