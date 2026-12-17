//! A request's images -> the session's image list: each image is decoded, cut into patches
//! and encoded, and its one <|image_pad|> in the prompt becomes one pad per merged patch.
//! Two steps: `plan` (decode and resize: cheap, and where a bad image is refused) and
//! `run` (the encoder: slow on the CPU).
const std = @import("std");
const vision = @import("vision.zig");
const image = @import("image.zig");
const Image = @import("session.zig").Image;
const Pool = @import("pool.zig").Pool;
const Gpu = @import("gpu.zig").Gpu;
const Hook = @import("state.zig").Hook;

pub const Out = struct {
    ids: []u32,
    images: []Image,
    store: [][]f32, // the encoder outputs the images point into

    pub fn deinit(o: *Out, a: std.mem.Allocator) void {
        for (o.store) |s| a.free(s);
        a.free(o.store);
        a.free(o.images);
        a.free(o.ids);
    }
};

pub const Opts = struct {
    pool: ?*Pool = null,
    gpu: ?*Gpu = null,
    hook: ?Hook = null,
    /// Null: the model's limit when the GPU tower can take it, else image.cpu_max_pixels,
    /// shrunk so the images fit in `room` tokens.
    max_pixels: ?usize = null,
    resident: ?*const @import("vision_gpu.zig").Resident = null,
    room: ?usize = null,
    cache: ?*Cache = null,
    log: bool = false, // a line per encode: path, size, time
};

/// The last few encoded images (a chat resends its images every turn), by bytes and budget.
pub const Cache = struct {
    a: std.mem.Allocator,
    ents: [8]?Ent = @splat(null),
    next: usize = 0,

    const Ent = struct { key: u64, h: usize, w: usize, emb: []f32 };

    pub fn deinit(c: *Cache) void {
        for (c.ents) |e| if (e) |x| c.a.free(x.emb);
    }

    fn get(c: *const Cache, key: u64) ?Ent {
        for (c.ents) |e| if (e) |x| if (x.key == key) return x;
        return null;
    }

    fn put(c: *Cache, key: u64, h: usize, w: usize, emb: []const f32) void {
        const copy = c.a.dupe(f32, emb) catch return;
        if (c.ents[c.next]) |old| c.a.free(old.emb);
        c.ents[c.next] = .{ .key = key, .h = h, .w = w, .emb = copy };
        c.next = (c.next + 1) % c.ents.len;
    }
};

const One = struct {
    hash: u64, // of the bytes (the session's image identity)
    key: u64, // bytes and budget (the cache's)
    gh: usize = 0, // in patches
    gw: usize = 0,
    patches: []f32 = &.{}, // empty when cached
    emb: []f32 = &.{}, // the cached encoding (run takes it)
};

pub const Plan = struct {
    ones: []One,

    pub fn deinit(p: *Plan, a: std.mem.Allocator) void {
        for (p.ones) |o| {
            a.free(o.patches);
            a.free(o.emb);
        }
        a.free(p.ones);
    }

    /// Patches the encoder still has to run (0: all cached).
    pub fn work(p: Plan) usize {
        var n: usize = 0;
        for (p.ones) |o| n += o.patches.len;
        return n;
    }
};

/// Tokens of the context kept for the reply when the images are fitted (`Opts.room` is the
/// context less the text and this).
pub const reply_reserve = 1024;

/// Pixels each of n images may have.
pub fn budget(v: *const vision.Vision, o: Opts, n: usize) usize {
    if (o.max_pixels) |px| return px;
    const gpu = if (o.gpu) |g| @import("vision_gpu.zig").fits(v, g, vision.max_patches) else false;
    var px: usize = if (gpu) image.max_pixels else image.cpu_max_pixels;
    const tok_px = v.c.patch * v.c.patch * v.c.merge * v.c.merge; // pixels an image token covers
    if (o.room) |r| px = @min(px, r / @max(n, 1) * tok_px);
    return @max(px, image.min_pixels);
}

/// Decode and resize each image (to at most `budget`); `ids` holds one `pad` per image.
pub fn plan(a: std.mem.Allocator, v: *const vision.Vision, ids: []const u32, pad: u32, images_b64: []const []const u8, o: Opts) !Plan {
    var n_pads: usize = 0;
    for (ids) |t| n_pads += @intFromBool(t == pad);
    if (n_pads != images_b64.len) return error.InvalidImage;
    const ones = try a.alloc(One, images_b64.len);
    var done: usize = 0;
    errdefer {
        for (ones[0..done]) |x| {
            a.free(x.patches);
            a.free(x.emb);
        }
        a.free(ones);
    }
    const px_max = budget(v, o, images_b64.len);
    var toks: usize = 0; // image tokens so far: past the context, refuse before holding more patches
    for (ones, images_b64) |*one, b64| {
        if (o.room) |r| if (toks > r +| reply_reserve) return error.ContextTooLong;
        const raw = try decodeBase64(a, b64);
        defer a.free(raw);
        one.* = .{ .hash = std.hash.Wyhash.hash(0, raw), .key = std.hash.Wyhash.hash(px_max, raw) };
        if (o.cache) |c| if (c.get(one.key)) |e| {
            one.gh = e.h * v.c.merge;
            one.gw = e.w * v.c.merge;
            one.emb = try a.dupe(f32, e.emb);
            done += 1;
            toks += e.h * e.w;
            continue;
        };
        const rgb = try image.decode(raw);
        defer rgb.deinit();
        var px: std.ArrayList(f32) = .empty;
        errdefer px.deinit(a);
        const g = try image.patches(a, rgb.pixels, rgb.h, rgb.w, px_max, &px);
        one.gh = g[0];
        one.gw = g[1];
        one.patches = try px.toOwnedSlice(a);
        done += 1;
        toks += g[0] * g[1] / (v.c.merge * v.c.merge);
    }
    return .{ .ones = ones };
}

/// Image tokens the plan's images become.
pub fn tokens(p: Plan, v: *const vision.Vision) usize {
    var n: usize = 0;
    for (p.ones) |x| n += x.gh * x.gw / (v.c.merge * v.c.merge);
    return n;
}

/// Encode the planned images and expand each pad.
pub fn run(a: std.mem.Allocator, v: *const vision.Vision, p: *Plan, ids: []const u32, pad: u32, o: Opts) !Out {
    var out_ids: std.ArrayList(u32) = .empty;
    errdefer out_ids.deinit(a);
    const imgs = try a.alloc(Image, p.ones.len);
    errdefer a.free(imgs);
    const store = try a.alloc([]f32, p.ones.len);
    var stored: usize = 0;
    errdefer {
        for (store[0..stored]) |s| a.free(s);
        a.free(store);
    }
    // the images not cached, encoded as one batch
    const m = v.c.merge;
    const todo = try a.alloc(vision.Img, p.ones.len);
    defer a.free(todo);
    var nt: usize = 0;
    for (p.ones, store) |*one, *s| {
        if (one.patches.len == 0) {
            s.* = one.emb;
            one.emb = &.{};
        } else {
            s.* = try a.alloc(f32, one.gh / m * (one.gw / m) * v.c.out);
            todo[nt] = .{ .patches = one.patches, .gh = one.gh, .gw = one.gw, .out = s.* };
            nt += 1;
        }
        stored += 1;
    }
    if (nt > 0) {
        const t0 = Gpu.now();
        const path = try v.encodeMany(a, .{ .pool = o.pool, .gpu = o.gpu, .hook = o.hook, .resident = o.resident }, todo[0..nt]);
        const ms = (Gpu.now() - t0) / 1_000_000;
        if (o.log) for (todo[0..nt]) |im| std.debug.print("zn: image {d}x{d} patches ({d} tokens) encoded on the {s} in {d} ms{s}\n", .{ im.gh, im.gw, im.gh * im.gw / (m * m), @tagName(path), ms, if (nt > 1) " (one batch)" else "" });
        for (p.ones, store) |one, s| if (one.patches.len > 0) if (o.cache) |c| c.put(one.key, one.gh / m, one.gw / m, s);
    }
    var k: usize = 0;
    for (ids) |t| {
        if (t != pad) {
            try out_ids.append(a, t);
            continue;
        }
        const one = &p.ones[k];
        const h = one.gh / m;
        const w = one.gw / m;
        imgs[k] = .{ .start = out_ids.items.len, .h = h, .w = w, .emb = store[k], .hash = one.hash };
        try out_ids.appendNTimes(a, pad, h * w);
        k += 1;
    }
    return .{ .ids = try out_ids.toOwnedSlice(a), .images = imgs, .store = store };
}

/// plan and run in one, at the default budget.
pub fn prepare(a: std.mem.Allocator, v: *const vision.Vision, pool: ?*Pool, ids: []const u32, pad: u32, images_b64: []const []const u8) !Out {
    var p = try plan(a, v, ids, pad, images_b64, .{});
    defer p.deinit(a);
    return run(a, v, &p, ids, pad, .{ .pool = pool });
}

/// Standard base64, whitespace (line breaks in pasted data) ignored.
fn decodeBase64(a: std.mem.Allocator, s: []const u8) ![]u8 {
    var clean: std.ArrayList(u8) = .empty;
    defer clean.deinit(a);
    for (s) |ch| if (!std.ascii.isWhitespace(ch)) try clean.append(a, ch);
    const dec = std.base64.standard.Decoder;
    const n = dec.calcSizeForSlice(clean.items) catch return error.InvalidImage;
    const out = try a.alloc(u8, n);
    errdefer a.free(out);
    dec.decode(out, clean.items) catch return error.InvalidImage;
    return out;
}

test "base64 with line breaks decodes; junk is refused" {
    const a = std.testing.allocator;
    const got = try decodeBase64(a, "aGVs\nbG8=");
    defer a.free(got);
    try std.testing.expectEqualStrings("hello", got);
    try std.testing.expectError(error.InvalidImage, decodeBase64(a, "!!!"));
}
