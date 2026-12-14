//! `zn bench long`: the long-context cost model (engine/long_cost.zig) with its rates measured
//! on synthetic data at the real shapes, no model: a layer's index scan, top-k and attend,
//! CPU and GPU, at 128K/512K/1M tokens (ZINC_BENCH_CTX=K,K,...), and a prefill chunk's
//! selection. One layer at a time; the attend's KV is 64K tokens (its cost has no n term).
//! Merge note: captain/vram changes attn.Paged(T) to Paged(T, codec); this file's three
//! Paged(u16)/Paged(u8) calls (cpuAttend, chunkAttend) then need a codec argument
//! (.bf16 for u16, .nvfp4 for u8) — a one-line change per call when stacked on vram.
const std = @import("std");
const Gpu = @import("../engine/gpu.zig").Gpu;
const Pool = @import("../engine/pool.zig").Pool;
const Config = @import("../engine/config.zig").Config;
const attn = @import("../engine/attn.zig");
const indexer = @import("../engine/indexer.zig");
const math = @import("../engine/math.zig");
const attn_dev = @import("../engine/attn_dev.zig");
const cost = @import("../engine/long_cost.zig");
const Rows = @import("../kv/pages.zig").Rows;
const nvfp4 = @import("../kv/nvfp4.zig");
const fp8 = @import("../kv/fp8.zig");
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;
const f32ToBf16 = @import("../pack/safetensors.zig").f32ToBf16;
const lgpu = @import("long_bench_gpu.zig");

const s = cost.qwen4;
const kvt = 65536; // the attend's table

pub fn run(io: std.Io, gpa: std.mem.Allocator, out: *std.Io.Writer) !u8 {
    var buf: [8]usize = undefined;
    const ctxs = ctxList(&buf);
    const pool = try Pool.create(gpa, io, 8);
    defer pool.destroy();
    var prng = std.Random.DefaultPrng.init(5);
    const r = prng.random();
    try memTable(ctxs, out);
    try out.flush();
    const gpu: ?*Gpu = Gpu.init(gpa, 0) catch null;
    defer if (gpu) |g| g.deinit();
    var before: [8]cost.Rates = @splat(.{});
    var after: [8]cost.Rates = @splat(.{});
    const tab = try Table.init(gpa, r);
    defer tab.deinit(gpa);
    const ca = cpuAttend(tab, pool);
    var ga: [2]f64 = .{ 0, 0 };
    if (gpu) |gg| ga = lgpu.attend(gpa, gg, r) catch .{ 0, 0 };
    try out.print("\nattend a layer (2048 tokens), ms: cpu bf16 {d:.3}, nvfp4 {d:.3}; gpu bf16 {d:.3}, nvfp4 {d:.3}\n", .{ ca[0], ca[1], ga[0], ga[1] });
    try out.print("prefill's CPU attend, a layer and a 2048-token chunk (one token a thread, 8): ~{d:.0} ms\n", .{chunkAttend(tab)});
    try out.writeAll("decode select a layer, ms (best of 3); GPU before -> after (score2, two-level top-k)\n  ctx    cpu scan  cpu topk  gpu score f32       fp8                 topk                pick\n");
    for (ctxs, 0..) |n, i| {
        const c = try cpuSelect(gpa, pool, r, n);
        var g: lgpu.Sel = .{};
        if (gpu) |gg| g = lgpu.select(gpa, gg, r, n) catch |e| blk: {
            try out.print("  (GPU: {s})\n", .{@errorName(e)});
            break :blk .{};
        };
        try out.print("  {d:>4}K  {d:>8.3}  {d:>8.3}  {d:>6.3} -> {d:>6.3}  {d:>6.3} -> {d:>6.3}  {d:>6.3} -> {d:>6.3}  {d:>6.3}\n", .{ n >> 10, c[0], c[1], g.score, g.score2, g.score8, g.score2_8, g.topk, g.topk2, g.pick });
        try out.flush();
        const ng: f64 = @floatFromInt(n / s.gsz);
        for ([_]*cost.Rates{ &before[i], &after[i] }, 0..) |rt, k| {
            rt.cpu_key_gbs = ng * 4 * s.D / (c[0] * 1e6);
            rt.cpu_topk_ns = c[1] * 1e6 / ng;
            rt.cpu_attend_ms = ca[0];
            if (g.score == 0) continue;
            rt.gpu_attend_ms = ga[0];
            rt.gpu_key_gbs = ng * 4 * s.D / ((if (k == 0) g.score else g.score2) * 1e6);
            rt.gpu_key8_gbs = ng * 132 / ((if (k == 0) g.score8 else g.score2_8) * 1e6);
            rt.gpu_topk_ns = (if (k == 0) g.topk else g.topk2) * 1e6 / ng;
            rt.trip_ms = @max(0, g.pick - g.score2 - g.topk2);
        }
    }
    try decodeTable(ctxs, &before, &after, out);
    try out.flush();
    try prefillSel(gpa, pool, gpu, r, ctxs, out);
    try switchCost(gpa, pool, r, out);
    if (std.c.getenv("ZINC_BENCH_DISK")) |d| try @import("long_bench_disk.zig").run(std.mem.span(d), out);
    try out.flush();
    return 0;
}

fn ctxList(buf: []usize) []usize {
    const dflt = [_]usize{ 128 << 10, 512 << 10, 1 << 20 };
    const v = std.mem.span(std.c.getenv("ZINC_BENCH_CTX") orelse "");
    var n: usize = 0;
    var it = std.mem.tokenizeScalar(u8, v, ',');
    while (it.next()) |x| if (n < buf.len) {
        buf[n] = (std.fmt.parseInt(usize, x, 10) catch continue) << 10;
        n += 1;
    };
    if (n > 0) return buf[0..n];
    @memcpy(buf[0..3], &dflt);
    return buf[0..3];
}

fn gib(b: u64) f64 {
    return @as(f64, @floatFromInt(b)) / (1 << 30);
}

fn memTable(ctxs: []const usize, out: *std.Io.Writer) !void {
    try out.writeAll("memory, all 10 attention layers, GiB\n  ctx    KV bf16  KV nvfp4  keys f32  keys fp8  mirror  mirror nv4+f8\n");
    for (ctxs) |n| {
        const m = cost.mem(s, n);
        try out.print("  {d:>4}K  {d:>7.2}  {d:>8.2}  {d:>8.2}  {d:>8.2}  {d:>6.2}  {d:>13.2}\n", .{ n >> 10, gib(m.kv_bf16), gib(m.kv_nv4), gib(m.keys_f32), gib(m.keys_f8), gib(m.mirror), gib(m.mirror_nv4) });
    }
}

fn decodeTable(ctxs: []const usize, before: []const cost.Rates, after: []const cost.Rates, out: *std.Io.Writer) !void {
    try out.print("\ndecode ms a token, 10 layers (rest {d:.0} ms): total (scan+select+attend)\n  ctx    all on CPU            mirror, old kernels   keys on GPU f32       keys fp8              full mirror\n", .{after[0].rest_ms});
    for (ctxs, 0..) |n, i| {
        try out.print("  {d:>4}K", .{n >> 10});
        const cols = [_]struct { r: cost.Rates, w: cost.Where, f8: bool }{
            .{ .r = before[i], .w = .cpu, .f8 = false },
            .{ .r = before[i], .w = .mirror, .f8 = false },
            .{ .r = after[i], .w = .keys, .f8 = false },
            .{ .r = after[i], .w = .keys, .f8 = true },
            .{ .r = after[i], .w = .mirror, .f8 = false },
        };
        for (cols) |cl| {
            const d = cost.decode(s, cl.r, n, cl.w, cl.f8);
            try out.print("  {d:>5.1} ({d:.1}+{d:.1}+{d:.1})", .{ d.total(), d.scan, d.select, d.attend });
        }
        try out.writeAll("\n");
    }
}

/// CPU scan and top-k of a token at n tokens: ms.
fn cpuSelect(gpa: std.mem.Allocator, pool: *Pool, r: std.Random, n: usize) ![2]f64 {
    const ng = n / s.gsz;
    var rows = Rows.init(4 * s.D);
    defer rows.deinit(gpa);
    var key: [128]f32 = undefined;
    for (0..ng) |g| {
        for (&key) |*v| v.* = r.floatNorm(f32);
        @memcpy(try rows.put(gpa, g), std.mem.sliceAsBytes(&key));
    }
    const iq = try gpa.alloc(f32, s.ih * s.D);
    defer gpa.free(iq);
    for (iq) |*v| v.* = r.floatNorm(f32);
    const sc = try gpa.alloc(f32, ng);
    defer gpa.free(sc);
    var sel: [512]u32 = undefined;
    var best: [2]f64 = @splat(1e9);
    for (0..3) |_| {
        const t0 = Gpu.now();
        indexer.scoreGroups(pool, iq, .of(&rows, s.D), s.ih, s.D, sc);
        const t1 = Gpu.now();
        math.selectTopK(sc, &sel);
        const t2 = Gpu.now();
        best[0] = @min(best[0], ms(t1 - t0));
        best[1] = @min(best[1], ms(t2 - t1));
    }
    return best;
}

pub fn ms(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1e6;
}

/// KV of kvt tokens, BF16 and NVFP4, and a token's 512 selected groups (sorted).
const Table = struct {
    k: Rows,
    k4: Rows,
    q: []f32,
    sel: []u32,

    fn init(gpa: std.mem.Allocator, r: std.Random) !*Table {
        const x = try gpa.create(Table);
        const kvd = s.nkv * s.hd;
        const rb = nvfp4.rowBytes(s.hd);
        x.* = .{ .k = .init(2 * kvd), .k4 = .init(s.nkv * rb), .q = try gpa.alloc(f32, s.nh * s.hd), .sel = try gpa.alloc(u32, s.kb) };
        var row: [512]f32 = undefined;
        for (0..kvt) |t| {
            for (&row) |*v| v.* = r.floatNorm(f32);
            for (std.mem.bytesAsSlice(u16, try x.k.put(gpa, t)), row) |*d, v| d.* = f32ToBf16(v);
            const o = try x.k4.put(gpa, t);
            for (0..s.nkv) |h| nvfp4.encodeRow(row[h * s.hd ..][0..s.hd], o[h * rb ..][0..rb]);
        }
        for (x.q) |*v| v.* = r.floatNorm(f32);
        randomSel(r, x.sel, kvt / s.gsz);
        return x;
    }

    fn deinit(x: *Table, gpa: std.mem.Allocator) void {
        x.k.deinit(gpa);
        x.k4.deinit(gpa);
        gpa.free(x.q);
        gpa.free(x.sel);
        gpa.destroy(x);
    }
};

/// out.len distinct groups below ng, ascending.
pub fn randomSel(r: std.Random, out: []u32, ng: usize) void {
    const step = ng / out.len;
    for (out, 0..) |*v, i| v.* = @intCast(i * step + r.uintLessThan(usize, step));
}

fn cpuAttend(x: *Table, pool: *Pool) [2]f64 {
    var c: Config = undefined;
    c.num_heads = s.nh;
    c.num_kv_heads = s.nkv;
    c.head_dim = s.hd;
    c.idx_group = s.gsz;
    const n_vis = s.kb * s.gsz;
    var w: [16 * 2048]f32 = undefined;
    var o: [16 * 256]f32 = undefined;
    var best: [2]f64 = @splat(1e9);
    for (0..3) |_| {
        const t0 = Gpu.now();
        for (0..10) |_| attn.attend(attn.Paged(u16, .bf16), .of(&x.k, &x.k, s.nkv, s.hd), &c, pool, x.sel, kvt, kvt, x.q, &w, n_vis, &o);
        const t1 = Gpu.now();
        for (0..10) |_| attn.attend(attn.Paged(u8, .nvfp4), .of(&x.k4, &x.k4, s.nkv, s.hd), &c, pool, x.sel, kvt, kvt, x.q, &w, n_vis, &o);
        const t2 = Gpu.now();
        best[0] = @min(best[0], ms(t1 - t0) / 10);
        best[1] = @min(best[1], ms(t2 - t1) / 10);
    }
    return best;
}

/// One token's attend on one thread (as attn.chunk's blocks run), x 2048 / 8: ms.
fn chunkAttend(x: *Table) f64 {
    var c: Config = undefined;
    c.num_heads = s.nh;
    c.num_kv_heads = s.nkv;
    c.head_dim = s.hd;
    c.idx_group = s.gsz;
    const n_vis = s.kb * s.gsz;
    var w: [16 * 2048]f32 = undefined;
    var o: [16 * 256]f32 = undefined;
    var best: f64 = 1e9;
    for (0..3) |_| {
        const t0 = Gpu.now();
        for (0..10) |_| attn.attend(attn.Paged(u16, .bf16), .of(&x.k, &x.k, s.nkv, s.hd), &c, null, x.sel, kvt, kvt, x.q, &w, n_vis, &o);
        best = @min(best, ms(Gpu.now() - t0) / 10);
    }
    return best * 2048 / 8;
}

/// A prefill chunk's selection (256 tokens, scaled to 2048: linear in the chunk) at each n.
fn prefillSel(gpa: std.mem.Allocator, pool: *Pool, gpu: ?*Gpu, r: std.Random, ctxs: []const usize, out: *std.Io.Writer) !void {
    try out.writeAll("\nprefill selection, a layer and a 2048-token chunk, ms\n  ctx    cpu       gpu\n");
    const n = 256;
    const stride = (s.ih + 1) * s.D;
    const iq = try gpa.alloc(f32, n * stride);
    defer gpa.free(iq);
    for (iq) |*v| v.* = r.floatNorm(f32);
    const sel = try gpa.alloc(u32, n * s.kb);
    defer gpa.free(sel);
    for (ctxs) |ctx| {
        const ng = ctx / s.gsz;
        const keys = try gpa.alloc(f32, ng * s.D);
        defer gpa.free(keys);
        for (keys) |*v| v.* = r.floatNorm(f32);
        const kf = indexer.Keys.flat(&keys.ptr, s.D, ng);
        const t0 = Gpu.now();
        try indexer.selectChunk(pool, gpa, iq, stride, kf, s.ih, s.D, ctx - n, n, s.gsz, s.kb, sel);
        const c = ms(Gpu.now() - t0) * 2048 / n;
        const g = if (gpu) |gg| lgpu.prefill(gpa, gg, keys, iq, ctx, n) catch -1 else -1;
        try out.print("  {d:>4}K  {d:>8.1}  {d:>8.1}\n", .{ ctx >> 10, c, g * 2048 / n });
        try out.flush();
    }
}

/// kv_room.toNvfp4's work (BF16 rows to NVFP4, pages over the pool) on 16K tokens of a
/// layer's K, scaled to the switch at --kv-nvfp4-after (131072 tokens, 10 layers, K and V).
fn switchCost(gpa: std.mem.Allocator, pool: *Pool, r: std.Random, out: *std.Io.Writer) !void {
    const n = 16384;
    const kvd = s.nkv * s.hd;
    var src = Rows.init(2 * kvd);
    defer src.deinit(gpa);
    var row: [512]u16 = undefined;
    for (0..n) |t| {
        for (&row) |*v| v.* = f32ToBf16(r.floatNorm(f32));
        @memcpy(try src.put(gpa, t), std.mem.sliceAsBytes(&row));
    }
    var dst = Rows.init(s.nkv * nvfp4.rowBytes(s.hd));
    defer dst.deinit(gpa);
    try dst.resetTo(gpa, n);
    const kv_room = @import("../engine/kv_room.zig");
    var job: kv_room.Job = .{ .src = &src, .dst = &dst, .nkv = s.nkv, .hd = s.hd };
    var t0 = Gpu.now();
    for (0..dst.pages.items.len) |i| kv_room.Job.work(&job, i);
    const one = ms(Gpu.now() - t0);
    t0 = Gpu.now();
    pool.run(dst.pages.items.len, &job, kv_room.Job.work);
    const all = ms(Gpu.now() - t0);
    const k = 2 * 8 * 10; // K and V, 131072 / 16384, 10 layers
    try out.print("\nNVFP4 switch at 131072 tokens: {d:.0} ms on one thread, {d:.0} ms on the pool (8)\n", .{ one * k, all * k });
}
