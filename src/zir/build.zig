//! `zn zir build`: a ZIR package from the raw checkpoint and a Q4ZB experts file. Streams:
//! weights are read through mmap or 4 MiB reads and written through one shard buffer.
const std = @import("std");
const vmem = @import("../sys/vmem.zig");
const shutdown = @import("../sys/shutdown.zig");
const mf = @import("manifest.zig");
const diag = @import("../engine/diag.zig");
const bpx = @import("../engine/bpx.zig");
const Config = @import("../engine/config.zig").Config;
const ckpt_zig = @import("../engine/checkpoint.zig");
const mat = @import("../engine/mat.zig");
const gpu = @import("../engine/gpu.zig");
const rowq = @import("../quant/rowq.zig");
const rot = @import("../engine/rot.zig");
const hot = @import("hot.zig");
const ple_hot = @import("../engine/ple_hot.zig");
const draft_vocab = @import("../engine/draft_vocab.zig");
const mount = @import("mount.zig");
const bpe = @import("../tok/bpe.zig");

pub const Options = struct {
    model_dir: []const u8,
    experts: []const u8,
    out_dir: []const u8,
    mtp: ?[]const u8 = null,
    /// The head's draft vocabulary; default `<mtp>.vocab` when it exists (mount.draftVocab).
    mtp_vocab: ?[]const u8 = null,
    /// No side file: make the vocabulary as gen does (the CLI's default).
    make_vocab: bool = false,
    vision: bool = true,
    ple_q8: bool = false,
    /// PLE n-gram tables in a compact row codec (q8g128 or q4g32); wins over ple_q8.
    ple_rows: ?rowq.Codec = null,
    /// With ple_rows: keep this many hot rows BF16 (hot.auto: 1%); null: none (ple.hot1).
    ple_hot: ?usize = null,
    /// The text whose rows are hot; null: the built-in calibration text (reproducible).
    hot_text: ?[]const u8 = null,
    /// false: every tensor raw (tests compare such a package bit for bit).
    q8: bool = true,
    /// Shards close once this full; a multiple of 4096 (experts are cut into pieces this size).
    shard_max: u64 = 1 << 30,
    upstream_repo: []const u8 = "Qwen/Qwen4-35B-A3B",
    /// Upstream commit; default: what `hf download` recorded in the model directory.
    revision: ?[]const u8 = null,
};

pub const notice = "Derived from the upstream model named above, licensed under the Apache License 2.0; " ++
    "its LICENSE and NOTICE files ship in the config component when upstream has them. " ++
    "Modified: quantized by zinc (see 'modified'). Not endorsed by the original publisher.";

const lm = "model.language_model.";
// matrices offload.zig sends to the GPU as int8 (with lm_head); the rest stays raw. Not here: the
// mixer and the GDN a/b gates (in_proj_a/b), which gpu_prec.default_exact runs bf16 (a q8r64 entry
// cannot), and the hyper-connections (input_mix_weight_*, block_inject_weight), which are made int8
// at upload by default and stay raw so that ZINC_GPU_EXACT=hyper can still run them bf16.
const q8_suffixes = [_][]const u8{
    ".in_proj_qkv.weight",             ".in_proj_z.weight",               ".out_proj.weight",
    ".q_proj.weight",                  ".k_proj.weight",                  ".v_proj.weight",
    ".o_proj.weight",                  ".index_qk_proj.weight",           ".key_proj.weight",
    ".value_proj.weight",              ".shared_expert.gate_proj.weight", ".shared_expert.up_proj.weight",
    ".shared_expert.down_proj.weight",
};
// offload.zig's exact(): the router and the shared-expert gate scalar
const exact_suffixes = [_][]const u8{ ".mlp.gate.weight", ".shared_expert_gate.weight" };

pub const Class = struct { comp: []const u8, codec: mf.Codec = .raw, exact: bool = false };

fn q8able(t: ckpt_zig.Tensor) bool {
    return (t.dtype == .bf16 or t.dtype == .f16 or t.dtype == .f32) and t.shape.len >= 2 and t.shape[t.shape.len - 1] % 64 == 0 and t.shape[t.shape.len - 1] <= 1 << 20; // a wider row is left raw, not a 16 GiB scratch row
}

fn endsAny(s: []const u8, list: []const []const u8) bool {
    for (list) |x| if (std.mem.endsWith(u8, s, x)) return true;
    return false;
}

/// Which component a checkpoint tensor goes to; null: left out (raw experts, or vision when off).
pub fn classify(name: []const u8, t: ckpt_zig.Tensor, o: *const Options) error{UnknownTensor}!?Class {
    const q8: mf.Codec = if (o.q8 and q8able(t)) .q8r64 else .raw;
    if (std.mem.eql(u8, name, "lm_head.weight")) return .{ .comp = "lm_head", .codec = q8 };
    if (std.mem.eql(u8, name, lm ++ "embed_tokens.weight")) return .{ .comp = "embed" };
    if (std.mem.startsWith(u8, name, "model.visual.")) return if (o.vision) .{ .comp = "vision" } else null;
    if (std.mem.startsWith(u8, name, "mtp.")) return .{ .comp = "mtp" };
    if (!std.mem.startsWith(u8, name, lm)) return unknown(name);
    if (std.mem.endsWith(u8, name, ".mlp.experts.gate_up_proj") or std.mem.endsWith(u8, name, ".mlp.experts.down_proj")) return null; // in the Q4ZB file
    if (std.mem.indexOf(u8, name, ".ple_embedding.ngram_embedding.") != null) return .{ .comp = "ple", .codec = pleCodec(t, o) };
    if (endsAny(name, &exact_suffixes)) return .{ .comp = "trunk", .exact = true };
    if (endsAny(name, &q8_suffixes)) return .{ .comp = "trunk", .codec = q8 };
    return .{ .comp = "trunk" };
}

fn pleCodec(t: ckpt_zig.Tensor, o: *const Options) mf.Codec {
    const ok = (t.dtype == .bf16 or t.dtype == .f16 or t.dtype == .f32) and t.shape.len == 2;
    if (o.ple_rows) |c| return if (!ok) .raw else switch (c) {
        .q8g128 => .q8g128,
        .q4g32 => .q4g32,
        .q8g32 => .q8g32,
    };
    return if (o.ple_q8 and q8able(t)) .q8r64 else .raw;
}

fn unknown(name: []const u8) error{UnknownTensor} {
    diag.set("tensor '{s}' belongs to no ZIR component", .{name});
    return error.UnknownTensor;
}

/// xfile.fingerprint() from the checkpoint alone (the Q4ZB header carries it). Keep in step.
pub fn fingerprint(ck: *const ckpt_zig.Checkpoint, c: *const Config) !u64 {
    var h = std.hash.Fnv1a_64.init();
    for ([_]usize{ c.numLayers(), c.num_experts, c.hidden_size, c.moe_inter }) |v| h.update(std.mem.asBytes(&@as(u64, v)));
    var buf: [128]u8 = undefined;
    for (0..c.numLayers()) |li| {
        for ([_][]const u8{ "gate_up_proj", "down_proj" }) |w| {
            const name = try std.fmt.bufPrint(&buf, lm ++ "layers.{d}.mlp.experts.{s}", .{ li, w });
            const t = ck.get(name) orelse {
                diag.set("checkpoint is missing tensor '{s}'", .{name});
                return error.MissingTensor;
            };
            const d = t.data;
            if (d.len < 64) return error.MissingTensor;
            for (0..8) |i| h.update(d[(d.len - 64) / 7 * i ..][0..64]);
        }
    }
    return h.final();
}

pub const Summary = struct {
    shards: usize = 0,
    bytes: u64 = 0,
    comp_bytes: [mf.components.len]u64 = @splat(0),
};

const Builder = struct {
    io: std.Io,
    a: std.mem.Allocator, // arena: lives as long as the manifest
    o: *const Options,
    shards: std.ArrayList(mf.Shard) = .empty,
    comps: std.ArrayList(mf.Component) = .empty,
    entries: std.ArrayList(mf.Entry) = .empty,
    // the open shard
    file: ?std.Io.File = null,
    fw: std.Io.File.Writer = undefined,
    sha: std.crypto.hash.sha2.Sha256 = undefined,
    pos: u64 = 0,
    buf: []u8,
    tmp: []const u8,
    row_f32: std.ArrayList(f32) = .empty,
    row_q8: std.ArrayList(u8) = .empty,
    hot: []const hot.Layer = &.{},

    fn put(b: *Builder, bytes: []const u8) !void {
        try shutdown.check(); // Ctrl+C: the open shard is deleted below
        b.sha.update(bytes);
        try b.fw.interface.writeAll(bytes);
        b.pos += bytes.len;
    }

    /// Room for `n` bytes, 64-aligned, in the open shard or a new one.
    fn place(b: *Builder, n: u64) !mf.Part {
        var at = std.mem.alignForward(u64, b.pos, mf.align_bytes);
        if (b.file != null and b.pos > 0 and at + n > b.o.shard_max) try b.close();
        if (b.file == null) {
            const f = try std.Io.Dir.cwd().createFile(b.io, b.tmp, .{ .truncate = true });
            b.file = f;
            b.fw = .init(f, b.io, b.buf);
            b.sha = .init(.{});
            b.pos = 0;
        }
        at = std.mem.alignForward(u64, b.pos, mf.align_bytes);
        const zeros: [64]u8 = @splat(0);
        try b.put(zeros[0..@intCast(at - b.pos)]);
        return .{ .shard = @intCast(b.shards.items.len), .offset = at, .bytes = n };
    }

    /// Finish the open shard: name it by its hash.
    fn close(b: *Builder) !void {
        const f = b.file orelse return;
        try b.fw.interface.flush();
        try f.sync(b.io);
        f.close(b.io);
        b.file = null;
        var d: [32]u8 = undefined;
        b.sha.final(&d);
        const hex = try std.fmt.allocPrint(b.a, "{x}", .{d});
        for (b.shards.items) |s| if (std.mem.eql(u8, s.sha256, hex)) return error.DuplicateShard;
        const cwd = std.Io.Dir.cwd();
        try cwd.rename(b.tmp, cwd, try std.fmt.allocPrint(b.a, "{s}/shards/{s}", .{ b.o.out_dir, hex }), b.io);
        try b.shards.append(b.a, .{ .sha256 = hex, .bytes = b.pos });
    }

    fn beginComponent(b: *Builder) !void {
        try b.close(); // components never share shards: each downloads on its own
        b.entries = .empty;
    }

    fn endComponent(b: *Builder, name: []const u8, optional: bool) !void {
        if (b.entries.items.len == 0) return;
        try b.comps.append(b.a, .{ .name = name, .optional = optional, .entries = try b.entries.toOwnedSlice(b.a) });
    }

    fn addFile(b: *Builder, name: []const u8, path: []const u8) !void {
        const f = try std.Io.Dir.cwd().openFile(b.io, path, .{});
        defer f.close(b.io);
        const n = (try f.stat(b.io)).size;
        if (n == 0) return error.EmptyFile;
        const p = try b.place(n);
        try b.copy(f, 0, n);
        try b.entries.append(b.a, .{ .name = name, .kind = .file, .parts = try b.a.dupe(mf.Part, &.{p}) });
    }

    fn copy(b: *Builder, f: std.Io.File, from: u64, n: u64) !void {
        var chunk: [4 << 20]u8 = undefined;
        var done: u64 = 0;
        while (done < n) {
            const want: usize = @intCast(@min(chunk.len, n - done));
            if (try f.readPositionalAll(b.io, chunk[0..want], from + done) != want) return error.ShortRead;
            try b.put(chunk[0..want]);
            done += want;
        }
    }

    fn addTensor(b: *Builder, name: []const u8, t: ckpt_zig.Tensor, c: Class) !void {
        const shape = try b.a.alloc(u64, t.shape.len);
        for (shape, t.shape) |*d, s| d.* = s;
        const n = mf.tensorBytes(t.dtype, shape, c.codec) orelse return error.BadTensor;
        const p = try b.place(n);
        switch (c.codec) {
            .raw => try b.put(t.data),
            .q8r64 => {
                const cols = t.shape[t.shape.len - 1];
                const enc = encOf(t.dtype);
                const stride = cols * t.dtype.size();
                try b.row_f32.resize(b.a, cols);
                try b.row_q8.resize(b.a, gpu.Gpu.q8RowBytes(cols));
                for (0..t.data.len / stride) |r| {
                    mat.decode(enc, t.data[r * stride ..][0..stride], b.row_f32.items);
                    @memset(b.row_q8.items, 0);
                    gpu.quantRowQ8(b.row_f32.items, b.row_q8.items);
                    try b.put(b.row_q8.items);
                }
            },
            .q8g128, .q4g32, .q8g32 => {
                const rc = c.codec.row().?;
                const cols = t.shape[1];
                const stride = cols * t.dtype.size();
                try b.row_f32.resize(b.a, cols);
                try b.row_q8.resize(b.a, rc.rowBytes(cols));
                const h = hot.find(b.hot, name);
                const base: usize = if (h) |x| x[1] * x[0].rows_per_shard else 0;
                var k: usize = if (h) |x| ple_hot.lowerBound(x[0].ids, base) else 0;
                for (0..t.data.len / stride) |r| {
                    if (h != null and k < h.?[0].ids.len and h.?[0].ids[k] == base + r) {
                        rowq.markHot(rc, cols, @intCast(k), b.row_q8.items); // exact in hot_rows
                        k += 1;
                    } else {
                        mat.decode(encOf(t.dtype), t.data[r * stride ..][0..stride], b.row_f32.items);
                        rowq.encodeRow(rc, b.row_f32.items, b.row_q8.items);
                    }
                    try b.put(b.row_q8.items);
                }
            },
        }
        dontNeed(t.data);
        try b.entries.append(b.a, .{
            .name = name,
            .kind = .tensor,
            .dtype = t.dtype,
            .shape = shape,
            .codec = c.codec,
            .exact = c.exact,
            .parts = try b.a.dupe(mf.Part, &.{p}),
        });
    }

    /// A raw tensor from bytes written by `fill` (exactly `n` of them).
    fn addRaw(b: *Builder, name: []const u8, dtype: mf.Dtype, shape: []const u64, n: u64, ctx: anytype, comptime fill: fn (*Builder, @TypeOf(ctx)) anyerror!void) !void {
        const p = try b.place(n);
        const at = b.pos;
        try fill(b, ctx);
        if (b.pos - at != n) return error.BadTensor;
        try b.entries.append(b.a, .{ .name = name, .kind = .tensor, .dtype = dtype, .shape = try b.a.dupe(u64, shape), .codec = .raw, .parts = try b.a.dupe(mf.Part, &.{p}) });
    }

    /// hot_ids and hot_rows of each layer with hot rows (hot.zig).
    fn addHot(b: *Builder, ck: *const ckpt_zig.Checkpoint) !void {
        for (b.hot) |*l| {
            const n: u64 = l.ids.len;
            if (n == 0) continue;
            try b.addRaw(try std.mem.concat(b.a, u8, &.{ l.prefix, hot.ids_name }), .i32, &.{n}, n * 4, l, struct {
                fn f(bb: *Builder, x: *const hot.Layer) !void {
                    for (x.ids) |id| try bb.put(std.mem.asBytes(&std.mem.nativeToLittle(u32, id)));
                }
            }.f);
            const Ctx = struct { l: *const hot.Layer, ck: *const ckpt_zig.Checkpoint };
            try b.addRaw(try std.mem.concat(b.a, u8, &.{ l.prefix, hot.rows_name }), .bf16, &.{ n, l.row_dim }, n * 2 * l.row_dim, Ctx{ .l = l, .ck = ck }, struct {
                fn f(bb: *Builder, x: Ctx) !void {
                    var nb: [256]u8 = undefined;
                    for (x.l.ids) |id| {
                        const t = x.ck.get(try hot.shardName(&nb, x.l, id)) orelse return error.MissingTensor;
                        const rb = 2 * x.l.row_dim;
                        try bb.put(t.data[(id % x.l.rows_per_shard) * rb ..][0..rb]);
                    }
                }
            }.f);
        }
    }
};

fn encOf(d: mf.Dtype) mat.Mat.Enc {
    return switch (d) {
        .bf16 => .bf16,
        .f16 => .f16,
        else => .f32,
    };
}

/// Drop the mapped pages behind us so a 50 GB checkpoint does not crowd out everything else.
fn dontNeed(d: []const u8) void {
    if (@import("builtin").os.tag != .linux or d.len == 0) return;
    const pg = std.heap.pageSize();
    const lo = std.mem.alignForward(usize, @intFromPtr(d.ptr), pg);
    const hi = std.mem.alignBackward(usize, @intFromPtr(d.ptr) + d.len, pg);
    if (hi > lo) vmem.madvise(@ptrFromInt(lo), hi - lo, vmem.MADV.DONTNEED) catch {};
}

fn exists(io: std.Io, path: []const u8) bool {
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return false;
    f.close(io);
    return true;
}

fn firstExisting(io: std.Io, a: std.mem.Allocator, dir: []const u8, names: []const []const u8) !?[]const u8 {
    for (names) |n| {
        const p = try std.fmt.allocPrint(a, "{s}/{s}", .{ dir, n });
        if (exists(io, p)) return p;
    }
    return null;
}

/// The commit `hf download` recorded for `name` in `dir`.
fn recorded(io: std.Io, a: std.mem.Allocator, dir: []const u8, name: []const u8) ![]const u8 {
    const p = try std.fmt.allocPrint(a, "{s}/.cache/huggingface/download/{s}.metadata", .{ dir, name });
    const raw = std.Io.Dir.cwd().readFileAlloc(io, p, a, .limited(4096)) catch return error.NoRevision;
    var it = std.mem.tokenizeAny(u8, raw, "\r\n");
    const line = it.next() orelse return error.NoRevision;
    if (!mf.isHex(line, 40)) return error.NoRevision;
    return line;
}

/// The upstream commit, only if config.json and every weight file record the same one.
fn readRevision(io: std.Io, a: std.mem.Allocator, dir: []const u8) ![]const u8 {
    const rev = try recorded(io, a, dir, "config.json");
    const idx_path = try std.fmt.allocPrint(a, "{s}/model.safetensors.index.json", .{dir});
    const idx = std.Io.Dir.cwd().readFileAlloc(io, idx_path, a, .limited(64 << 20)) catch {
        if (!std.mem.eql(u8, rev, try recorded(io, a, dir, "model.safetensors"))) return error.NoRevision;
        return rev;
    };
    const v = std.json.parseFromSliceLeaky(std.json.Value, a, idx, .{}) catch return error.NoRevision;
    const wm = if (v == .object) v.object.get("weight_map") else null;
    if (wm == null or wm.? != .object) return error.NoRevision;
    for (wm.?.object.values()) |s| {
        if (s != .string or !std.mem.eql(u8, rev, try recorded(io, a, dir, s.string))) return error.NoRevision;
    }
    return rev;
}

/// Check the experts file's header against the config and the checkpoint's weights.
fn checkExperts(io: std.Io, a: std.mem.Allocator, path: []const u8, c: *const Config, fp: u64) !struct { std.Io.File, mf.Q4zb, u64 } {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    errdefer f.close(io);
    var hb: [@sizeOf(bpx.Header)]u8 = undefined;
    if (try f.readPositionalAll(io, &hb, 0) != hb.len) return badExperts("shorter than its header");
    const h = std.mem.bytesToValue(bpx.Header, &hb);
    if (!std.mem.eql(u8, &h.magic, "Q4ZB") or (h.version < 1 or h.version > 4)) return badExperts("not a Q4ZB bitplane experts file");
    if (std.mem.indexOfNone(u8, &h._pad, &.{0}) != null or h._r != 0 or h.rot > 1) return badExperts("unknown header fields");
    var l: bpx.Layout = .{ .layers = h.layers, .experts = h.experts, .hidden = h.hidden, .inter = h.inter };
    // v3 (tcq3) names a capability the manifest does not know yet: refuse now, not after the shards
    if (h.version >= 3) return badExperts("trellis and per-expert experts files are not packaged yet");
    l.plan = h.plan() orelse return badExperts("unknown expert formats");
    if (l.layers != c.numLayers() or l.experts != c.num_experts or l.hidden != c.hidden_size or l.inter != c.moe_inter or !l.ok())
        return badExperts("made for another model shape");
    if (h.rot == 1 and !(rot.ok(l.hidden) and rot.ok(l.inter))) return badExperts("rotated, but the sizes are not powers of two");
    if (h.fingerprint != fp) return badExperts("made from other weights (fingerprint differs)");
    const size = (try f.stat(io)).size;
    if (size != l.fileBytes()) return badExperts("wrong size (damaged or truncated)");
    var q: mf.Q4zb = .{ .layers = h.layers, .experts = h.experts, .hidden = h.hidden, .inter = h.inter, .fingerprint = "" };
    if (h.rot == 1) q.rot_seed = try std.fmt.allocPrint(a, "{x:0>16}", .{h.rot_seed});
    if (h.version >= 2) {
        const p = try a.alloc([]const u8, l.layers);
        for (p, 0..) |*s, li| s.* = try std.fmt.allocPrint(a, "{s}/{s}", .{ @tagName(l.plan.gu[li]), @tagName(l.plan.dn[li]) });
        q.plan = p;
    }
    return .{ f, q, size };
}

fn badExperts(why: []const u8) error{BadExperts} {
    diag.set("experts file: {s}", .{why});
    return error.BadExperts;
}

/// Every tensor's component, in name order (deterministic output); fails before any write.
fn plan(a: std.mem.Allocator, ck: *const ckpt_zig.Checkpoint, o: *const Options) !struct { []const []const u8, []const ?Class } {
    var names: std.ArrayList([]const u8) = .empty;
    var it = ck.map.keyIterator();
    while (it.next()) |k| try names.append(a, k.*);
    std.mem.sort([]const u8, names.items, {}, struct {
        fn f(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.f);
    const classes = try a.alloc(?Class, names.items.len);
    for (names.items, classes) |n, *c| {
        const t = ck.get(n).?;
        c.* = try classify(n, t, o);
        const cl = c.* orelse continue;
        var shape: [mf.max_dims]u64 = undefined;
        if (t.shape.len > shape.len) return badTensor(n);
        for (t.shape, 0..) |d, i| shape[i] = d;
        if (mf.tensorBytes(t.dtype, shape[0..t.shape.len], cl.codec) == null) return badTensor(n);
    }
    return .{ names.items, classes };
}

/// The head's draft vocabulary as `gen.vocabFor` makes it when there is no side file: the
/// built-in calibration text's counts, the added tokens always, default_n ids.
fn makeVocab(io: std.Io, a: std.mem.Allocator, tok_path: []const u8, vocab_size: usize) ![]const u32 {
    const tj = try std.Io.Dir.cwd().readFileAlloc(io, tok_path, a, .limited(64 << 20));
    var t = try bpe.Tokenizer.loadHuggingFaceJson(a, tj);
    const ids = try t.encode(a, hot.calib_text);
    const counts = try draft_vocab.count(a, vocab_size, ids);
    var always: std.ArrayList(u32) = .empty;
    var it = t.special_to_id.valueIterator();
    while (it.next()) |id| try always.append(a, id.*);
    return draft_vocab.build(a, vocab_size, draft_vocab.default_n, counts, always.items);
}

fn badTensor(name: []const u8) error{BadTensor} {
    diag.set("tensor '{s}' has a shape ZIR cannot store", .{name});
    return error.BadTensor;
}

/// Build the package in o.out_dir (created; must not hold a manifest yet).
pub fn build(io: std.Io, gpa: std.mem.Allocator, o: *const Options, log: ?*std.Io.Writer) !Summary {
    if (o.shard_max == 0 or o.shard_max % mf.page != 0) return error.BadShardSize;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const cwd = std.Io.Dir.cwd();
    const manifest_path = try std.fmt.allocPrint(a, "{s}/manifest.json", .{o.out_dir});
    if (exists(io, manifest_path)) {
        diag.set("'{s}' already holds a package", .{o.out_dir});
        return error.PackageExists;
    }

    const config_path = try std.fmt.allocPrint(a, "{s}/config.json", .{o.model_dir});
    const cfg_raw = cwd.readFileAlloc(io, config_path, a, .limited(1 << 20)) catch |e| {
        diag.set("cannot read '{s}'", .{config_path});
        return e;
    };
    const cfg = try Config.parse(a, cfg_raw);
    var ck = try ckpt_zig.Checkpoint.openDir(io, gpa, o.model_dir);
    defer ck.deinit();
    if (o.mtp) |p| try ck.addFile(io, p);
    const revision = o.revision orelse readRevision(io, a, o.model_dir) catch {
        diag.set("'{s}' does not record one upstream revision for config and every weight file; pass --revision", .{o.model_dir});
        return error.NoRevision;
    };
    const names, const classes = try plan(a, &ck, o);
    const fp = try fingerprint(&ck, &cfg);
    const ex_file, var q4zb, const ex_size = try checkExperts(io, a, o.experts, &cfg, fp);
    defer ex_file.close(io);
    q4zb.fingerprint = try std.fmt.allocPrint(a, "{x:0>16}", .{fp});
    const tok = try firstExisting(io, a, o.model_dir, &.{ "tokenizer.json", "tokenizer-compat/tokenizer.json" }) orelse {
        diag.set("no tokenizer.json in '{s}'", .{o.model_dir});
        return error.NoTokenizer;
    };
    var vocab: ?[]const u32 = null;
    if (o.mtp) |p| {
        const vp = o.mtp_vocab orelse try draft_vocab.sidePath(a, p);
        vocab = draft_vocab.load(io, a, vp, cfg.vocab_size) catch |e| {
            diag.set("draft vocabulary '{s}': {s}", .{ vp, @errorName(e) });
            return e;
        };
        if (vocab == null and o.mtp_vocab != null) return error.FileNotFound;
        if (vocab == null and o.make_vocab) vocab = try makeVocab(io, a, tok, cfg.vocab_size);
    }
    var hot_layers: []const hot.Layer = &.{};
    if (o.ple_rows != null) if (o.ple_hot) |n| {
        const tj = try cwd.readFileAlloc(io, tok, a, .limited(64 << 20));
        const text = if (o.hot_text) |p| try cwd.readFileAlloc(io, p, a, .limited(256 << 20)) else hot.calib_text;
        hot_layers = try hot.pick(gpa, a, &ck, cfg_raw, tj, text, n);
    };
    try cwd.createDirPath(io, try std.fmt.allocPrint(a, "{s}/shards", .{o.out_dir})); // inputs good: write

    var b: Builder = .{
        .io = io,
        .a = a,
        .o = o,
        .buf = try a.alloc(u8, 1 << 20),
        .tmp = try std.fmt.allocPrint(a, "{s}/shards/.partial", .{o.out_dir}),
        .hot = hot_layers,
    };
    errdefer if (b.file) |f| {
        f.close(io);
        cwd.deleteFile(io, b.tmp) catch {};
    };

    // files
    try b.beginComponent();
    try b.addFile("config.json", config_path);
    for ([_][]const u8{ "generation_config.json", "LICENSE", "NOTICE" }) |n| {
        if (try firstExisting(io, a, o.model_dir, &.{n})) |p| try b.addFile(n, p);
    }
    try b.endComponent("config", false);
    try b.beginComponent();
    try b.addFile("tokenizer.json", tok);
    for ([_][]const u8{ "tokenizer_config.json", "chat_template.jinja" }) |n| {
        if (try firstExisting(io, a, o.model_dir, &.{n})) |p| try b.addFile(n, p);
    }
    try b.endComponent("tokenizer", false);

    for (mf.components) |comp| {
        const name, const optional = comp;
        try b.beginComponent();
        if (std.mem.eql(u8, name, "experts")) {
            var off: u64 = 0;
            var parts: std.ArrayList(mf.Part) = .empty;
            while (off < ex_size) {
                const n = @min(o.shard_max, ex_size - off);
                try b.close();
                try parts.append(a, try b.place(n));
                try b.copy(ex_file, off, n);
                off += n;
            }
            try b.entries.append(a, .{ .name = "experts", .kind = .q4zb, .q4zb = q4zb, .parts = parts.items });
        } else for (names, classes) |n, c| {
            const cl = c orelse continue;
            if (std.mem.eql(u8, cl.comp, name)) try b.addTensor(n, ck.get(n).?, cl);
        }
        if (std.mem.eql(u8, name, "ple")) try b.addHot(&ck);
        if (std.mem.eql(u8, name, "mtp") and b.entries.items.len > 0) if (vocab) |v|
            try b.addRaw(mount.draft_vocab_name, .i32, &.{v.len}, 4 * v.len, v, struct {
                fn f(bb: *Builder, ids: []const u32) !void {
                    for (ids) |id| try bb.put(std.mem.asBytes(&std.mem.nativeToLittle(u32, id)));
                }
            }.f);
        try b.close();
        const n = b.entries.items.len;
        try b.endComponent(name, optional);
        if (log) |w| if (n > 0) {
            try w.print("  {s}: {d} entries\n", .{ name, n });
            try w.flush();
        };
    }

    // requires: what this package uses
    var caps: std.ArrayList([]const u8) = .empty;
    try caps.appendSlice(a, &.{ "arch.qwen4_moe", "experts.q4zb1" });
    var used = std.EnumSet(mf.Codec).empty;
    for (b.comps.items) |c| for (c.entries) |e| if (e.codec) |k| used.insert(k);
    var it = used.iterator();
    while (it.next()) |k| try caps.append(a, k.cap());
    if (q4zb.rot_seed != null) try caps.append(a, "experts.rot1");
    if (q4zb.plan != null) try caps.append(a, "experts.plan1");
    for (hot_layers) |l| if (l.ids.len > 0) {
        try caps.append(a, "ple.hot1");
        break;
    };
    var kinds = std.EnumSet(bpx.Kind).empty;
    const lay = mf.q4zbLayout(q4zb).?;
    for (0..lay.layers) |li| for ([_]bpx.Kind{ lay.plan.gu[li], lay.plan.dn[li] }) |k| if (mf.kindCap(k) != null) kinds.insert(k);
    var ki = kinds.iterator();
    while (ki.next()) |k| try caps.append(a, mf.kindCap(k).?);

    const m: mf.Manifest = .{
        .format = mf.format,
        .schema = mf.schema,
        .arch = "qwen4_moe",
        .provenance = .{
            .upstream_repo = o.upstream_repo,
            .upstream_revision = revision,
            .license = "Apache-2.0",
            .notice = notice,
            .modified = try std.fmt.allocPrint(a, "{s}{s}{s}{s}", .{
                if (o.ple_rows) |r| switch (r) {
                    .q8g128 => "trunk and lm_head int8 rows, PLE int8 rows (q8g128), routed experts Q4ZB bitplanes",
                    .q8g32 => "trunk and lm_head int8 rows, PLE int8 rows (q8g32), routed experts Q4ZB bitplanes",
                    .q4g32 => "trunk and lm_head int8 rows, PLE 4-bit rows (q4g32), routed experts Q4ZB bitplanes",
                } else if (o.ple_q8) "trunk and lm_head int8 rows, PLE int8 rows, routed experts Q4ZB bitplanes" else "trunk and lm_head int8 rows, routed experts Q4ZB bitplanes",
                if (q4zb.rot_seed != null) ", Hadamard-rotated experts" else "",
                if (q4zb.plan != null) ", per-layer expert formats" else "",
                if (hot_layers.len > 0) ", PLE hot rows kept BF16" else "",
            }),
            .converter = "zn zir build",
        },
        .requires = caps.items,
        .shards = b.shards.items,
        .components = b.comps.items,
    };
    try mf.validate(gpa, &m); // never publish what a reader would refuse

    const tmp = try std.fmt.allocPrint(a, "{s}.partial", .{manifest_path});
    {
        const f = try cwd.createFile(io, tmp, .{ .truncate = true });
        defer f.close(io);
        var fw: std.Io.File.Writer = .init(f, io, b.buf);
        try mf.write(&m, &fw.interface);
        try fw.interface.flush();
        try f.sync(io);
    }
    try cwd.rename(tmp, cwd, manifest_path, io);

    var s: Summary = .{ .shards = m.shards.len };
    for (m.shards) |sh| s.bytes += sh.bytes;
    for (m.components) |c| {
        const ci = for (mf.components, 0..) |k, i| {
            if (std.mem.eql(u8, k[0], c.name)) break i;
        } else unreachable;
        for (c.entries) |e| for (e.parts) |p| {
            s.comp_bytes[ci] += p.bytes;
        };
    }
    return s;
}
