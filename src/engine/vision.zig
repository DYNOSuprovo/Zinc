//! The vision encoder (Qwen4MoeVisionModel): an image's 16-px patches in, one embedding of the
//! language model's width out per 2x2 block of patches; those take the place of the image's
//! pad tokens in the prompt. CPU, f32 activations over the BF16 weights.
const std = @import("std");
const Checkpoint = @import("checkpoint.zig").Checkpoint;
const Mat = @import("mat.zig").Mat;
const mm = @import("matmat.zig");
const Pool = @import("pool.zig").Pool;
const Gpu = @import("gpu.zig").Gpu;
const Hook = @import("state.zig").Hook;
const vattn = @import("vision_attn.zig");
const vision_gpu = @import("vision_gpu.zig");

pub const VConfig = struct {
    depth: usize = 27,
    hidden: usize = 1152,
    heads: usize = 16,
    inter: usize = 4304,
    out: usize = 2048,
    patch: usize = 16,
    merge: usize = 2,
    temporal: usize = 2,
    pos_side: usize = 48, // sqrt(num_position_embeddings)
    theta: f32 = 10000,

    /// From config.json's vision_config (null when the model has none).
    pub fn parse(root: std.json.Value) ?VConfig {
        if (root != .object) return null;
        const vc = root.object.get("vision_config") orelse return null;
        if (vc != .object) return null;
        const v = vc.object;
        var c: VConfig = .{};
        // a negative or huge number is an unusable config, not a cast to wrap
        var bad = false;
        const I = struct {
            fn get(o: std.json.ObjectMap, k: []const u8, d: usize, bad_: *bool) usize {
                const x = o.get(k) orelse return d;
                if (x != .integer) return d;
                if (x.integer < 0 or x.integer > 1 << 20) {
                    bad_.* = true;
                    return d;
                }
                return @intCast(x.integer);
            }
        };
        c.depth = I.get(v, "depth", c.depth, &bad);
        c.hidden = I.get(v, "hidden_size", c.hidden, &bad);
        c.heads = I.get(v, "num_heads", c.heads, &bad);
        c.inter = I.get(v, "intermediate_size", c.inter, &bad);
        c.out = I.get(v, "out_hidden_size", c.out, &bad);
        c.patch = I.get(v, "patch_size", c.patch, &bad);
        c.merge = I.get(v, "spatial_merge_size", c.merge, &bad);
        c.temporal = I.get(v, "temporal_patch_size", c.temporal, &bad);
        c.pos_side = std.math.sqrt(I.get(v, "num_position_embeddings", c.pos_side * c.pos_side, &bad));
        if (bad) return null;
        // every one of these is a divisor or a loop bound below; the head width must fit vision_attn
        const nz = [_]usize{ c.depth, c.hidden, c.heads, c.inter, c.out, c.patch, c.merge, c.temporal, c.pos_side };
        for (nz) |x| if (x == 0) return null;
        if (c.hidden % c.heads != 0 or c.hidden / c.heads > vattn.max_hd) return null;
        // image.zig cuts 16 px patches and the merger/GPU tower assume merge 2; rope fills
        // quarter-width tables; every matmul width must fit qmat's stack rows
        if (c.patch != 16 or c.merge != 2 or (c.hidden / c.heads) % 4 != 0) return null;
        const wide = [_]usize{ c.hidden, c.inter, c.out, c.hidden * c.merge * c.merge, c.patchDim() };
        for (wide) |x| if (x > @import("qmat.zig").max_cols) return null;
        return c;
    }

    pub fn patchDim(c: VConfig) usize {
        return 3 * c.patch * c.patch; // one frame: the temporal copies are summed into the weights
    }
};

/// Most patches one image may have: 2048 x 2048 pixels at 16 px.
pub const max_patches = 16384;

/// An image for encodeMany: patches as encodeWith takes them, and its output.
pub const Img = struct { patches: []const f32, gh: usize, gw: usize, out: []f32 };

pub const Block = struct {
    n1w: []f32,
    n1b: []f32,
    n2w: []f32,
    n2b: []f32,
    qkv: Mat,
    qkv_b: []f32,
    proj: Mat,
    proj_b: []f32,
    fc1: Mat,
    fc1_b: []f32,
    fc2: Mat,
    fc2_b: []f32,
};

pub const Vision = struct {
    c: VConfig,
    patch_w: Mat, // [hidden][3 * P * P] f32, the conv summed over its temporal taps
    patch_b: []f32,
    pos: []f32, // [side * side][hidden]
    blocks: []Block,
    mnw: []f32,
    mnb: []f32,
    mfc1: Mat,
    mfc1_b: []f32,
    mfc2: Mat,
    mfc2_b: []f32,

    pub fn init(a: std.mem.Allocator, ckpt: *const Checkpoint, c: VConfig) !Vision {
        const H = c.hidden;
        var nb: [128]u8 = undefined;
        const L = struct {
            ck: *const Checkpoint,
            a: std.mem.Allocator,
            buf: *[128]u8,
            fn n(s: @This(), comptime f: []const u8, args: anytype) []const u8 {
                return std.fmt.bufPrint(s.buf, "model.visual." ++ f, args) catch unreachable;
            }
            fn vec(s: @This(), name: []const u8, len: usize) ![]f32 {
                return s.ck.vecF32(s.a, name, &.{len});
            }
        };
        const ld: L = .{ .ck = ckpt, .a = a, .buf = &nb };
        // conv3d [H, 3, T, P, P] -> [H, 3 * P * P]: an image repeats its frame T times
        const P = c.patch;
        const conv = try ckpt.vecF32(a, ld.n("patch_embed.proj.weight", .{}), &.{ H, 3, c.temporal, P, P });
        const pw = try a.alloc(f32, H * 3 * P * P);
        for (0..H) |o| for (0..3) |ch| for (0..P * P) |k| {
            var s: f32 = 0;
            for (0..c.temporal) |t| s += conv[(((o * 3 + ch) * c.temporal + t) * P * P) + k];
            pw[(o * 3 + ch) * P * P + k] = s;
        };
        var v: Vision = .{
            .c = c,
            .patch_w = .{ .enc = .f32, .rows = H, .cols = 3 * P * P, .data = std.mem.sliceAsBytes(pw) },
            .patch_b = try ld.vec(ld.n("patch_embed.proj.bias", .{}), H),
            .pos = try ckpt.vecF32(a, ld.n("pos_embed.weight", .{}), &.{ c.pos_side * c.pos_side, H }),
            .blocks = try a.alloc(Block, c.depth),
            .mnw = try ld.vec(ld.n("merger.norm.weight", .{}), H),
            .mnb = try ld.vec(ld.n("merger.norm.bias", .{}), H),
            .mfc1 = undefined,
            .mfc1_b = undefined,
            .mfc2 = undefined,
            .mfc2_b = undefined,
        };
        const M = H * c.merge * c.merge;
        v.mfc1 = try ckpt.mat(ld.n("merger.linear_fc1.weight", .{}), &.{ M, M });
        v.mfc1_b = try ld.vec(ld.n("merger.linear_fc1.bias", .{}), M);
        v.mfc2 = try ckpt.mat(ld.n("merger.linear_fc2.weight", .{}), &.{ c.out, M });
        v.mfc2_b = try ld.vec(ld.n("merger.linear_fc2.bias", .{}), c.out);
        for (v.blocks, 0..) |*b, i| {
            b.* = .{
                .n1w = try ld.vec(ld.n("blocks.{d}.norm1.weight", .{i}), H),
                .n1b = try ld.vec(ld.n("blocks.{d}.norm1.bias", .{i}), H),
                .n2w = try ld.vec(ld.n("blocks.{d}.norm2.weight", .{i}), H),
                .n2b = try ld.vec(ld.n("blocks.{d}.norm2.bias", .{i}), H),
                .qkv = try ckpt.mat(ld.n("blocks.{d}.attn.qkv.weight", .{i}), &.{ 3 * H, H }),
                .qkv_b = try ld.vec(ld.n("blocks.{d}.attn.qkv.bias", .{i}), 3 * H),
                .proj = try ckpt.mat(ld.n("blocks.{d}.attn.proj.weight", .{i}), &.{ H, H }),
                .proj_b = try ld.vec(ld.n("blocks.{d}.attn.proj.bias", .{i}), H),
                .fc1 = try ckpt.mat(ld.n("blocks.{d}.mlp.linear_fc1.weight", .{i}), &.{ c.inter, H }),
                .fc1_b = try ld.vec(ld.n("blocks.{d}.mlp.linear_fc1.bias", .{i}), c.inter),
                .fc2 = try ckpt.mat(ld.n("blocks.{d}.mlp.linear_fc2.weight", .{i}), &.{ H, c.inter }),
                .fc2_b = try ld.vec(ld.n("blocks.{d}.mlp.linear_fc2.bias", .{i}), H),
            };
        }
        return v;
    }

    pub const Opts = struct {
        pool: ?*Pool = null,
        /// Run on this GPU when the activations fit in its free VRAM (else the CPU).
        gpu: ?*Gpu = null,
        /// Called after each layer of each image (keep-alives; an error stops the encode).
        hook: ?Hook = null,
        /// The GPU tower's weights already in VRAM.
        resident: ?*const vision_gpu.Resident = null,
    };

    pub const Path = enum { cpu, gpu };

    pub fn encode(v: *const Vision, a: std.mem.Allocator, pool: ?*Pool, patches: []const f32, gh: usize, gw: usize, out: []f32) !void {
        _ = try v.encodeWith(a, .{ .pool = pool }, patches, gh, gw, out);
    }

    /// One image: `patches` [gh * gw][3 * P * P] in 2x2-merge-block order (as the preprocessor
    /// lays them out), gh and gw in patches (even). `out` gets [gh * gw / 4][c.out].
    pub fn encodeWith(v: *const Vision, a: std.mem.Allocator, o: Opts, patches: []const f32, gh: usize, gw: usize, out: []f32) !Path {
        return v.encodeMany(a, o, &.{.{ .patches = patches, .gh = gh, .gw = gw, .out = out }});
    }

    /// Several images: one batch on the GPU when it fits, else each on the GPU or the CPU.
    pub fn encodeMany(v: *const Vision, a: std.mem.Allocator, o: Opts, imgs: []const Img) !Path {
        const c = v.c;
        for (imgs) |im| if (im.gh * im.gw > max_patches or im.gh % c.merge != 0 or im.gw % c.merge != 0) return error.ImageTooLarge;
        // the mapped weights in now, in large reads (a cold first image faults them in slowly)
        for (v.blocks) |b| for ([_]Mat{ b.qkv, b.proj, b.fc1, b.fc2 }) |m| m.willNeed();
        v.mfc1.willNeed();
        v.mfc2.willNeed();
        const g = o.gpu orelse {
            for (imgs) |im| try v.encodeCpu(a, o, im);
            return .cpu;
        };
        if (try vision_gpu.encode(v, a, g, o, imgs)) return .gpu;
        if (imgs.len == 1) {
            try v.encodeCpu(a, o, imgs[0]);
            return .cpu;
        }
        var path: Path = .gpu;
        for (imgs) |im| if (!try vision_gpu.encode(v, a, g, o, &.{im})) {
            try v.encodeCpu(a, o, im);
            path = .cpu;
        };
        return path;
    }

    fn encodeCpu(v: *const Vision, a: std.mem.Allocator, o: Opts, im: Img) !void {
        const c = v.c;
        const H = c.hidden;
        const gh = im.gh;
        const gw = im.gw;
        const patches = im.patches;
        const out = im.out;
        const N = gh * gw;
        const pool = o.pool;
        const x = try a.alloc(f32, N * H);
        defer a.free(x);
        const h = try a.alloc(f32, N * H);
        defer a.free(h);
        const qkv = try a.alloc(f32, N * 3 * H);
        defer a.free(qkv);
        const big = try a.alloc(f32, N * c.inter);
        defer a.free(big);
        const cos = try a.alloc(f32, N * (H / c.heads));
        defer a.free(cos);
        const sin = try a.alloc(f32, N * (H / c.heads));
        defer a.free(sin);

        v.embed(pool, patches, gh, gw, x);
        ropeTables(c, gw, N, cos, sin);
        for (v.blocks) |*b| {
            layerNorm(x, h, b.n1w, b.n1b, H);
            mmChunked(pool, b.qkv, N, h, qkv);
            addBias(qkv, b.qkv_b);
            const hd = H / c.heads;
            for (0..N) |i| for (0..2) |s| for (0..c.heads) |hh| {
                rotateHalf(qkv[i * 3 * H + s * H + hh * hd ..][0..hd], cos[i * hd ..][0..hd], sin[i * hd ..][0..hd]);
            };
            try vattn.run(a, pool, qkv, N, H, c.heads, h);
            mmChunked(pool, b.proj, N, h, big[0 .. N * H]);
            addBias(big[0 .. N * H], b.proj_b);
            for (x, big[0 .. N * H]) |*e, d| e.* += d;
            layerNorm(x, h, b.n2w, b.n2b, H);
            mmChunked(pool, b.fc1, N, h, big);
            addBias(big, b.fc1_b);
            for (big) |*e| e.* = geluTanh(e.*);
            mmChunked(pool, b.fc2, N, big, h);
            addBias(h, b.fc2_b);
            for (x, h) |*e, d| e.* += d;
            if (o.hook) |hk| try hk.f(hk.ctx);
        }

        // merger: norm each patch, then each 2x2 block's 4 patches as one vector
        layerNorm(x, h, v.mnw, v.mnb, H);
        const nm = N / (c.merge * c.merge);
        const M = H * c.merge * c.merge;
        mmChunked(pool, v.mfc1, nm, h, big[0 .. nm * M]);
        addBias(big[0 .. nm * M], v.mfc1_b);
        for (big[0 .. nm * M]) |*e| e.* = geluErf(e.*);
        mmChunked(pool, v.mfc2, nm, big[0 .. nm * M], out[0 .. nm * c.out]);
        addBias(out[0 .. nm * c.out], v.mfc2_b);
    }

    /// Patch embedding plus the learned position grid resampled to this image (bilinear,
    /// corners aligned), by each patch's (row, col). x: [gh * gw][hidden].
    pub fn embed(v: *const Vision, pool: ?*Pool, patches: []const f32, gh: usize, gw: usize, x: []f32) void {
        const H = v.c.hidden;
        const N = gh * gw;
        mmChunked(pool, v.patch_w, N, patches, x);
        for (0..N) |i| {
            const rc = rowCol(i, gw, v.c.merge);
            const row = x[i * H ..][0..H];
            for (row, v.patch_b) |*e, b| e.* += b;
            addPos(v, row, rc[0], rc[1], gh, gw);
        }
    }
};

/// The 2D rope angles of each patch, [N][hd]: [h freqs | w freqs] twice over the head.
pub fn ropeTables(c: VConfig, gw: usize, N: usize, cos: []f32, sin: []f32) void {
    const hd = c.hidden / c.heads;
    const nf = hd / 4; // frequencies per axis
    for (0..N) |i| {
        const rc = rowCol(i, gw, c.merge);
        for (0..nf) |f| {
            const inv = ropeInv(c, f);
            const ah = @as(f32, @floatFromInt(rc[0])) * inv;
            const aw = @as(f32, @floatFromInt(rc[1])) * inv;
            for ([_]usize{ f, nf + f, 2 * nf + f, 3 * nf + f }, [_]f32{ ah, aw, ah, aw }) |k, ang| {
                cos[i * hd + k] = @cos(ang);
                sin[i * hd + k] = @sin(ang);
            }
        }
    }
}

/// Rope frequency f of an axis.
pub fn ropeInv(c: VConfig, f: usize) f32 {
    const hd = c.hidden / c.heads;
    return 1.0 / std.math.pow(f32, c.theta, @as(f32, @floatFromInt(2 * f)) / @as(f32, @floatFromInt(hd / 2)));
}

/// matmat over token chunks: each chunk's activations stay in cache while every row reads them.
fn mmChunked(pool: ?*Pool, m: Mat, n: usize, x: []const f32, y: []f32) void {
    const step = 256;
    var t: usize = 0;
    while (t < n) : (t += step) {
        const k = @min(step, n - t);
        mm.run(pool, .{ .m = m }, k, x[t * m.cols ..][0 .. k * m.cols], y[t * m.rows ..][0 .. k * m.rows]);
    }
}

/// Row and column of the i-th patch in merge-block order (blocks raster, then inside a block).
pub fn rowCol(i: usize, gw: usize, m: usize) [2]usize {
    const in_col = i % m;
    const in_row = (i / m) % m;
    const blocks_w = gw / m;
    const block_col = (i / (m * m)) % blocks_w;
    const block_row = i / (m * m * blocks_w);
    return .{ block_row * m + in_row, block_col * m + in_col };
}

/// The position table (side x side) sampled bilinearly at (row, col) of a gh x gw grid, with
/// the corners aligned (F.interpolate(align_corners=True)), added to `x`.
fn addPos(v: *const Vision, x: []f32, row: usize, col: usize, gh: usize, gw: usize) void {
    const side = v.c.pos_side;
    const H = v.c.hidden;
    const S: f32 = @floatFromInt(side - 1);
    const sr = @as(f32, @floatFromInt(row)) * S / @as(f32, @floatFromInt(@max(gh - 1, 1)));
    const sc = @as(f32, @floatFromInt(col)) * S / @as(f32, @floatFromInt(@max(gw - 1, 1)));
    const r0: usize = @intFromFloat(@floor(sr));
    const c0: usize = @intFromFloat(@floor(sc));
    const fr = sr - @floor(sr);
    const fc = sc - @floor(sc);
    const r1 = @min(r0 + 1, side - 1);
    const c1 = @min(c0 + 1, side - 1);
    const taps = [_]struct { r: usize, c: usize, w: f32 }{
        .{ .r = r0, .c = c0, .w = (1 - fr) * (1 - fc) }, .{ .r = r0, .c = c1, .w = (1 - fr) * fc },
        .{ .r = r1, .c = c0, .w = fr * (1 - fc) },       .{ .r = r1, .c = c1, .w = fr * fc },
    };
    for (taps) |t| {
        const e = v.pos[(t.r * side + t.c) * H ..][0..H];
        for (x, e) |*o, p| o.* += t.w * p;
    }
}

fn layerNorm(x: []const f32, y: []f32, w: []const f32, b: []const f32, H: usize) void {
    var i: usize = 0;
    while (i < x.len) : (i += H) {
        const r = x[i..][0..H];
        var mean: f32 = 0;
        for (r) |e| mean += e;
        mean /= @floatFromInt(H);
        var vs: f32 = 0;
        for (r) |e| vs += (e - mean) * (e - mean);
        const inv = 1.0 / @sqrt(vs / @as(f32, @floatFromInt(H)) + 1e-6);
        for (y[i..][0..H], r, w, b) |*o, e, ww, bb| o.* = (e - mean) * inv * ww + bb;
    }
}

fn addBias(y: []f32, b: []const f32) void {
    var i: usize = 0;
    while (i < y.len) : (i += b.len) for (y[i..][0..b.len], b) |*o, bb| {
        o.* += bb;
    };
}

fn geluTanh(x: f32) f32 {
    const k: f32 = 0.7978845608028654; // sqrt(2 / pi)
    return 0.5 * x * (1 + std.math.tanh(k * (x + 0.044715 * x * x * x)));
}

fn geluErf(x: f32) f32 {
    return 0.5 * x * @as(f32, @floatCast(1 + erf(x / std.math.sqrt2)));
}

extern "c" fn erf(x: f64) f64; // libc: exact, for nn.GELU() in the merger

fn rotateHalf(v: []f32, cos: []const f32, sin: []const f32) void {
    const half = v.len / 2;
    for (0..half) |k| {
        const a = v[k];
        const b = v[half + k];
        v[k] = a * cos[k] - b * sin[k];
        v[half + k] = b * cos[half + k] + a * sin[half + k];
    }
}

test "merge-block order: each 2x2 block's four patches, blocks in raster order" {
    // a 4 x 4 grid of patches
    const want = [_][2]usize{ .{ 0, 0 }, .{ 0, 1 }, .{ 1, 0 }, .{ 1, 1 }, .{ 0, 2 }, .{ 0, 3 }, .{ 1, 2 }, .{ 1, 3 }, .{ 2, 0 }, .{ 2, 1 }, .{ 3, 0 }, .{ 3, 1 } };
    for (want, 0..) |rc, i| try std.testing.expectEqual(rc, rowCol(i, 4, 2));
}

test "a tiny random encoder runs, is finite, and gives the same with and without the pool" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c: VConfig = .{ .depth = 2, .hidden = 8, .heads = 2, .inter = 12, .out = 6, .patch = 2, .merge = 2, .pos_side = 3 };
    const v = try @import("vision_rand.zig").make(a, 9, c, .f32, false);
    const gh = 4;
    const gw = 6;
    const px = try @import("vision_rand.zig").patches(a, 1, c, gh, gw);
    const o1 = try a.alloc(f32, gh * gw / 4 * c.out);
    const o2 = try a.alloc(f32, o1.len);
    try v.encode(a, null, px, gh, gw, o1);
    const pool = try Pool.create(std.testing.allocator, std.testing.io, 3);
    defer pool.destroy();
    try v.encode(a, pool, px, gh, gw, o2);
    for (o1, o2) |x, y| {
        try std.testing.expect(std.math.isFinite(x));
        try std.testing.expectApproxEqAbs(x, y, 1e-5);
    }
}

fn parseVConfigText(json_bytes: []const u8) !?VConfig {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, json_bytes, .{});
    defer parsed.deinit();
    return VConfig.parse(parsed.value);
}

test "vision config: a negative integer is rejected, not cast to usize" {
    try std.testing.expectEqual(@as(?VConfig, null), try parseVConfigText("{\"vision_config\":{\"depth\":-1}}"));
}

test "vision config: a non-object vision_config is rejected, not unwrapped" {
    try std.testing.expectEqual(@as(?VConfig, null), try parseVConfigText("{\"vision_config\":null}"));
    try std.testing.expectEqual(@as(?VConfig, null), try parseVConfigText("{\"vision_config\":42}"));
    try std.testing.expectEqual(@as(?VConfig, null), try parseVConfigText("{\"vision_config\":[1,2]}"));
}

test "vision config: spatial_merge_size 0 is rejected" {
    try std.testing.expectEqual(@as(?VConfig, null), try parseVConfigText("{\"vision_config\":{\"spatial_merge_size\":0}}"));
}

test "vision config: num_heads 0 is rejected" {
    try std.testing.expectEqual(@as(?VConfig, null), try parseVConfigText("{\"vision_config\":{\"num_heads\":0}}"));
}

test "vision config: num_position_embeddings 0 is rejected" {
    try std.testing.expectEqual(@as(?VConfig, null), try parseVConfigText("{\"vision_config\":{\"num_position_embeddings\":0}}"));
}

test "vision config: head dim above vision_attn.max_hd is rejected" {
    try std.testing.expectEqual(@as(?VConfig, null), try parseVConfigText("{\"vision_config\":{\"hidden_size\":1024,\"num_heads\":2}}"));
}

test "vision config: empty and full valid configs parse with the defaults" {
    const empty = (try parseVConfigText("{\"vision_config\":{}}")).?;
    const d: VConfig = .{};
    try std.testing.expectEqual(d.depth, empty.depth);
    try std.testing.expectEqual(d.hidden, empty.hidden);
    try std.testing.expectEqual(d.heads, empty.heads);
    try std.testing.expectEqual(d.pos_side, empty.pos_side);

    const full = (try parseVConfigText(
        "{\"vision_config\":{\"depth\":27,\"hidden_size\":1152,\"num_heads\":16,\"intermediate_size\":4304," ++
            "\"out_hidden_size\":2048,\"patch_size\":16,\"spatial_merge_size\":2,\"temporal_patch_size\":2," ++
            "\"num_position_embeddings\":2304}}",
    )).?;
    try std.testing.expectEqual(@as(usize, 27), full.depth);
    try std.testing.expectEqual(@as(usize, 1152), full.hidden);
    try std.testing.expectEqual(@as(usize, 16), full.heads);
    try std.testing.expectEqual(@as(usize, 4304), full.inter);
    try std.testing.expectEqual(@as(usize, 2048), full.out);
    try std.testing.expectEqual(@as(usize, 16), full.patch);
    try std.testing.expectEqual(@as(usize, 2), full.merge);
    try std.testing.expectEqual(@as(usize, 2), full.temporal);
    try std.testing.expectEqual(@as(usize, 48), full.pos_side);
}
