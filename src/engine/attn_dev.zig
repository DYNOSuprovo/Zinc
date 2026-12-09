//! attn.core for decode on the GPU (default; ZINC_GPU_ATTN=0 turns it off): norms, rope, the KV append, the
//! indexer's top groups and the attention run as five launches a layer, nothing coming back
//! mid-token. The host KV stays authoritative: each step's new rows go down in one copy
//! before the step's last download and land in the host pages after it. The device mirror
//! is rebuilt from the host when it may be stale (push, another state, a rewind, growth).
//! NVFP4 host KV is mirrored as its codes (prep encodes, attend decodes in registers);
//! ZINC_IDX_FP8=1 keeps the mirror's index keys in FP8 (the host's stay f32). What does
//! not fit in VRAM runs on the CPU: fewer layers mirrored, or none (attn_fit.zig).
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;
const Gpu = @import("gpu.zig").Gpu;
const Config = @import("config.zig").Config;
const State = @import("state.zig").State;
const AttnState = @import("attn.zig").AttnState;
const Rows = @import("../kv/pages.zig").Rows;
const nvfp4 = @import("../kv/nvfp4.zig");
const fit = @import("attn_fit.zig");
const Ptr = hal.DevPtr;

pub const Dims = struct {
    nh: usize,
    nkv: usize,
    hd: usize,
    rot: usize,
    ih: usize,
    D: usize,
    gsz: usize,
    kb: usize, // budget in groups
    eps: f32,

    pub fn of(c: *const Config) Dims {
        return .{ .nh = c.num_heads, .nkv = c.num_kv_heads, .hd = c.head_dim, .rot = c.rotary_dim, .ih = c.idx_heads, .D = c.idx_head_dim, .gsz = c.idx_group, .kb = c.idx_budget / c.idx_group, .eps = c.rms_norm_eps };
    }

    /// Shapes the kernels handle.
    pub fn ok(m: Dims) bool {
        return m.hd % 32 == 0 and m.hd <= 256 and m.nkv > 0 and m.nh % m.nkv == 0 and m.D <= 1024 and
            m.ih > 0 and m.ih <= 16 and m.scoreSmem() <= 48 << 10 and m.rot % 2 == 0 and
            m.rot <= @min(m.hd, m.D) and m.kb > 0 and m.gsz > 0;
    }

    /// Shared bytes of k_attn_score: 64 keys, the queries, the heads' dots.
    fn scoreSmem(m: Dims) usize {
        return 4 * (64 * (m.D + 1) + m.ih * (m.D + 64));
    }

    fn kvd(m: Dims) usize {
        return m.nkv * m.hd;
    }

    /// Mirror bytes a token and layer: K and V (BF16) and the group keys.
    pub fn tokBytes(m: Dims) usize {
        return 4 * m.kvd() + 4 * m.D / m.gsz;
    }

    /// Bytes of an NVFP4 head row.
    pub fn rb(m: Dims) usize {
        return nvfp4.rowBytes(m.hd);
    }

    pub fn shape(m: Dims, nv4: bool, f8: bool) fit.Shape {
        return .{ .nkv = m.nkv, .hd = m.hd, .D = m.D, .gsz = m.gsz, .nv4 = nv4, .f8 = f8 };
    }

    /// u32 words of a layer's staged row: K and V (BF16), the closed group, the tail.
    fn stageWords(m: Dims) usize {
        return m.kvd() + 2 * m.D;
    }
};

/// A layer's mirror (K, V rows; group keys; the open group's sum) and its norms; on when
/// mirrored (else its core runs on the CPU).
pub const Layer = struct { k: Ptr = 0, v: Ptr = 0, g: Ptr = 0, tail: Ptr = 0, norms: Ptr = 0, tail0: Ptr = 0, on: bool = false };

/// Tokens of room past the context when the mirror is (re)built (tests shrink it).
pub var min_room: usize = 1024;
/// The most tokens the mirror may hold (placement's plan, counted in BF16 rows): its
/// bytes are the mirror's budget; past it, layers on the CPU core.
pub var max_cap: usize = std.math.maxInt(usize);
/// VRAM the mirror leaves free (scratch allocated later).
pub var vram_keep: usize = 256 << 20;
/// Batched round rows (layerRows); ZINC_ATTN_ROWS=0 forces the per-row loop (read once,
/// then cached here; tests may set it). CUDA only: Vulkan/HIP/Metal take the old path.
pub var attn_rows: ?bool = null;

const RowsF = struct {
    prep: hal.Func = null,
    score: hal.Func = null,
    score8: hal.Func = null,
    topk: hal.Func = null,
    attend: hal.Func = null,
    attend4: hal.Func = null,
    combine: hal.Func = null,
};
/// FP8 index keys in the mirror (ZINC_IDX_FP8=1 at init).
pub var idx_fp8 = false;
/// The mirror's VRAM budget in place of free - vram_keep (tests).
pub var budget: ?usize = null;
/// Before sizing: make `bytes` free past vram_keep if the expert cache borrowed them
/// (xadapt.mirrorGrant, ZINC_MIRROR_BORROW).
pub var grant: ?*const fn (bytes: u64, keep: u64) void = null;

pub const AttnDev = struct {
    gpa: std.mem.Allocator,
    gpu: *Gpu,
    m: Dims,
    layers: []?Layer, // by model layer; null for the others
    cap: usize = 0, // tokens the mirror holds
    meta: Ptr = 0, // [n_tok, -, -, -, cos, sin, cos2, sin2]
    scores: Ptr = 0,
    sel: Ptr = 0,
    q: Ptr = 0,
    part: Ptr = 0,
    stage: Ptr = 0,
    host_meta: []f32 = &.{},
    host_stage: []u32 = &.{},
    ring: hal.HostRing = .{},
    splits: usize,
    chunk: usize,
    // prep, score, topk, attend, combine; prepq, score8, attend4, key8
    f: [9]hal.Func,
    combine_q: hal.Func,
    nv4: bool = false, // the mirror's K/V are NVFP4 (the host's codec at build)
    f8: bool = false, // its index keys are FP8
    kst: Ptr = 0, // a page of f32 keys on the way to FP8
    stale: bool = true,
    off: bool = false, // building failed (out of VRAM): the CPU core until the next push
    st: ?*const State = null,
    pos: usize = 0, // the position the mirror takes next
    /// VRAM this mirror may take (several conversations' mirrors share the budget).
    limit: usize = std.math.maxInt(usize),
    /// Tokens it may hold in place of max_cap (an MTP head's mirror: its own plan).
    own_cap: ?usize = null,
    // a speculative round's tokens: a meta and a staged row set each (made on use)
    rcap: usize = 0,
    metas: Ptr = 0,
    stages: Ptr = 0,
    host_metas: []f32 = &.{},
    host_stages: []u32 = &.{},
    rring: hal.HostRing = .{},
    // batched rounds (layerRows, CUDA only): per-row q, selection, scores and partials
    rf: RowsF = .{},
    rows_on: bool = false,
    bcap: usize = 0, // rows rq/rsel/rpart/rscores hold
    rscores_n: usize = 0, // floats a row of rscores holds (cap/gsz at allocation)
    rq: Ptr = 0,
    rsel: Ptr = 0,
    rpart: Ptr = 0,
    rscores: Ptr = 0,

    pub fn init(gpa: std.mem.Allocator, gpu: *Gpu, m: Dims, n_layers: usize) !*AttnDev {
        if (!m.ok()) return error.UnsupportedShape;
        const a = try gpa.create(AttnDev);
        errdefer gpa.destroy(a);
        const vis = m.kb * m.gsz + m.gsz; // most tokens a query sees
        const splits = @min(32, (vis + 63) / 64);
        const f8 = (idx_fp8 or std.c.getenv("ZINC_IDX_FP8") != null) and m.D % 4 == 0;
        a.* = .{ .gpa = gpa, .gpu = gpu, .m = m, .layers = &.{}, .splits = splits, .chunk = (vis + splits - 1) / splits, .f = undefined, .combine_q = undefined, .f8 = f8 };
        errdefer a.free();
        a.layers = try gpa.alloc(?Layer, n_layers);
        @memset(a.layers, null);
        for (&a.f, [_][*:0]const u8{ "k_attn_prep", "k_attn_score", "k_attn_topk", "k_attn_attend", "k_attn_combine", "k_attn_prepq", "k_attn_score8", "k_attn_attend4", "k_attn_key8" }) |*f, n| f.* = try gpu.func(n);
        a.combine_q = try gpu.func("k_attn_combine_q");
        a.meta = try gpu.allocF32(4 + 2 * m.rot);
        a.sel = try gpu.allocF32(m.kb);
        a.q = try gpu.allocF32(m.nh * m.hd);
        a.part = try gpu.allocF32(m.nh * splits * (m.hd + 2));
        a.stage = try gpu.allocF32(n_layers * m.stageWords());
        a.host_meta = try gpa.alloc(f32, 4 + 2 * m.rot);
        const sw = n_layers * m.stageWords();
        if (B.allocHostRing(sw * 4)) |r| {
            a.ring = r;
            a.host_stage = @as([*]u32, @ptrCast(@alignCast(r.host_ptr.?)))[0..sw];
        } else |_| a.host_stage = try gpa.alloc(u32, sw);
        return a;
    }

    /// For a model's attention layers, their norms uploaded.
    pub fn forModel(gpa: std.mem.Allocator, gpu: *Gpu, c: *const Config, layers: anytype) !*AttnDev {
        const a = try init(gpa, gpu, Dims.of(c), layers.len);
        errdefer a.deinit();
        const m = a.m;
        for (layers, a.layers) |*l, *dl| {
            const at = l.attn orelse continue;
            dl.* = .{};
            dl.*.?.norms = try gpu.allocF32(2 * m.hd + 2 * m.D);
            for ([_][]const f32{ at.q_norm1p, at.k_norm1p, at.idx_q1p, at.idx_k1p }, [_]usize{ 0, m.hd, 2 * m.hd, 2 * m.hd + m.D }) |v, o| try gpu.put(dl.*.?.norms + o * 4, v);
        }
        return a;
    }

    pub fn deinit(a: *AttnDev) void {
        a.free();
        a.gpa.destroy(a);
    }

    fn free(a: *AttnDev) void {
        a.dropMirror();
        for (a.layers) |l| if (l) |x| {
            if (x.norms != 0) B.free(x.norms);
            if (x.tail0 != 0) B.free(x.tail0);
        };
        a.gpa.free(a.layers);
        for ([_]Ptr{ a.meta, a.sel, a.q, a.part, a.stage, a.kst }) |p| if (p != 0) B.free(p);
        a.gpa.free(a.host_meta);
        a.freeRound();
        if (a.ring.host_ptr != null) B.freeHostRing(&a.ring) else a.gpa.free(a.host_stage);
    }

    pub fn dropMirror(a: *AttnDev) void {
        for (a.layers) |*l| if (l.*) |*x| {
            for ([_]*Ptr{ &x.k, &x.v, &x.g, &x.tail }) |p| {
                if (p.* != 0) B.free(p.*);
                p.* = 0;
            }
            x.on = false;
        };
        if (a.scores != 0) B.free(a.scores);
        a.scores = 0;
        a.cap = 0;
        a.stale = true;
    }

    /// Room for cap tokens' scores (the mirror's own buffers are build's).
    pub fn reserve(a: *AttnDev, cap: usize) !void {
        if (a.scores != 0) B.free(a.scores);
        a.scores = 0;
        a.scores = try a.gpu.allocF32(cap / a.m.gsz);
        a.cap = cap;
    }

    /// Whether this step can run on the mirror; rebuilds it first when it may be stale.
    /// Call before the step's first launch (building syncs the stream).
    pub fn ready(a: *AttnDev, st: *const State) bool {
        return a.readyFor(st, 1);
    }

    /// ready for n tokens from st.pos (a speculative round).
    pub fn readyFor(a: *AttnDev, st: *const State, n: usize) bool {
        if (st.kv_f32 or a.off or (a.own_cap orelse max_cap) == 0) return false;
        const nv4 = st.kv_codec == .nvfp4;
        if (nv4 and a.m.hd % nvfp4.blk != 0) return false;
        if (!a.stale and a.st == st and a.pos == st.pos and st.pos + n <= a.cap and a.nv4 == nv4) return true;
        a.build(st, n) catch |e| {
            a.dropMirror();
            if (e == error.KvMismatch) return false;
            std.debug.print("gpu attention: {s} at {d} tokens, on the CPU until the next push\n", .{ @errorName(e), st.pos });
            a.off = true;
            return false;
        };
        return true;
    }

    /// VRAM the mirror's rows take now.
    pub fn bytes(a: *const AttnDev) usize {
        var on: usize = 0;
        for (a.layers) |l| if (l) |x| {
            on += @intFromBool(x.on);
        };
        return if (on == 0) 0 else a.m.shape(a.nv4, a.f8).bytes(on, a.cap);
    }

    /// Whether layer li's core runs on the mirror.
    pub fn has(a: *const AttnDev, li: usize) bool {
        return if (a.layers[li]) |x| x.on else false;
    }

    /// Whether every attention layer is mirrored.
    pub fn full(a: *const AttnDev) bool {
        for (a.layers) |l| if (l) |x| if (!x.on) return false;
        return true;
    }

    /// The host's K and V rows in the mirror's codec.
    fn kvRows(a: *const AttnDev, as: *AttnState) [2]*Rows {
        return if (a.nv4) .{ &as.k4, &as.v4 } else .{ &as.k, &as.v };
    }

    /// Mirror the host's KV, index keys and open group (st.pos tokens).
    fn build(a: *AttnDev, st: *const State, more: usize) !void {
        const m = a.m;
        const n = st.pos;
        const nv4 = st.kv_codec == .nvfp4;
        for (st.layers, a.layers) |*ls, l| if (l != null) {
            const as = &ls.attn.?;
            const kv = if (nv4) [2]*Rows{ &as.k4, &as.v4 } else [2]*Rows{ &as.k, &as.v };
            if (kv[0].len != n or kv[1].len != n or as.groups.len != n / m.gsz or as.tail_n != n % m.gsz) return error.KvMismatch;
        };
        try a.gpu.segEnd(); // allocating and copying sync the stream: no capture open
        if (n + more > a.cap or nv4 != a.nv4) {
            a.dropMirror();
            a.nv4 = nv4;
            const sh = m.shape(nv4, a.f8);
            var want: usize = 0;
            for (a.layers) |l| want += @intFromBool(l != null);
            const planned = std.math.mul(usize, a.own_cap orelse max_cap, want * m.tokBytes()) catch std.math.maxInt(usize);
            if (grant) |g| g(@min(planned, (n + more + @max(min_room, n / 4)) * want * m.tokBytes()), vram_keep);
            const avail = if (B.memInfo()) |mi| mi.free -| vram_keep else std.math.maxInt(usize);
            const bud = budget orelse @min(avail, planned, a.limit);
            const p = fit.plan(sh, want, n, more, @max(min_room, n / 4), min_room, bud);
            if (p.layers == 0) return error.MirrorDoesNotFit;
            if (p.layers < want) std.debug.print("gpu attention: {d} of {d} layers fit in VRAM at {d} tokens, the rest on the CPU\n", .{ p.layers, want, n });
            try a.reserve(p.cap);
            var k = p.layers;
            for (a.layers) |*l| if (l.*) |*x| {
                if (k == 0) break;
                k -= 1;
                x.k = try B.alloc(p.cap * sh.kvRow());
                x.v = try B.alloc(p.cap * sh.kvRow());
                x.g = try B.alloc(p.cap / m.gsz * sh.keyRow());
                x.tail = try B.alloc(m.D * 4);
                x.on = true;
            };
        }
        try a.gpu.segEnd();
        for (st.layers, a.layers) |*ls, l| if (l) |x| if (x.on) try a.upLayer(&ls.attn.?, x, 0);
        try B.syncStream(a.gpu.stream); // the host pages may change once this returns
        a.st = st;
        a.pos = n;
        a.stale = false;
    }

    /// A layer's host rows from token lo (keys from group lo/gsz) and open group up.
    fn upLayer(a: *AttnDev, as: *AttnState, x: Layer, lo: usize) !void {
        const s = a.gpu.stream;
        const kv = a.kvRows(as);
        try upRows(x.k, kv[0], lo, s);
        try upRows(x.v, kv[1], lo, s);
        if (a.f8) try a.upKeys8(x.g, &as.groups, lo / a.m.gsz) else try upRows(x.g, &as.groups, lo / a.m.gsz, s);
        try B.upload(x.tail, std.mem.sliceAsBytes(as.tail), s);
    }

    /// Rows lo.. of r to d (row t at t * row_bytes), a copy a page.
    fn upRows(d: Ptr, r: *const Rows, lo: usize, s: hal.Stream) !void {
        var t = lo;
        while (t < r.len) {
            const end = @min(r.len, (t / r.pageRows() + 1) * r.pageRows());
            const p = r.pages.items[t >> r.shift] + (t & (r.pageRows() - 1)) * r.row_bytes;
            try B.upload(d + t * r.row_bytes, p[0 .. (end - t) * r.row_bytes], s);
            t = end;
        }
    }

    /// f32 key rows lo.. of r to FP8 rows at d, through a page of staging (as prep encodes).
    fn upKeys8(a: *AttnDev, d: Ptr, r: *const Rows, lo: usize) !void {
        const s = a.gpu.stream;
        if (a.kst == 0) a.kst = try B.alloc(r.pageBytes());
        var t = lo;
        while (t < r.len) {
            const end = @min(r.len, (t / r.pageRows() + 1) * r.pageRows());
            const p = r.pages.items[t >> r.shift] + (t & (r.pageRows() - 1)) * r.row_bytes;
            try B.upload(a.kst, p[0 .. (end - t) * r.row_bytes], s);
            var src = a.kst;
            var dst = d + t * (a.m.D + 4);
            var D: u32 = @intCast(a.m.D);
            var ps = [_]?*anyopaque{ &src, &dst, &D };
            try B.launch(a.f[8], .{ @intCast(end - t), 1, 1 }, .{ 128, 1, 1 }, 0, s, &ps);
            t = end;
        }
    }

    /// Catch up with host rows written or cut since the mirror last matched (a speculative
    /// round): only rows from min(pos, st.pos) and the open group go up. A mirror that
    /// cannot (stale, another state, no room) is left to ready's rebuild.
    pub fn sync(a: *AttnDev, st: *const State) !void {
        if (a.stale or a.off or a.st != st or st.pos + 1 > a.cap or a.nv4 != (st.kv_codec == .nvfp4)) {
            a.stale = true;
            return;
        }
        errdefer a.stale = true;
        const m = a.m;
        const from = @min(a.pos, st.pos);
        try a.gpu.segEnd();
        for (st.layers, a.layers) |*ls, l| if (l) |x| if (x.on) {
            const as = &ls.attn.?;
            if (a.kvRows(as)[0].len != st.pos or as.groups.len != st.pos / m.gsz) return error.KvMismatch;
            try a.upLayer(as, x, from);
        };
        if (from < st.pos) try B.syncStream(a.gpu.stream); // the host pages may change once this returns
        a.pos = st.pos;
    }

    /// This token's position and rope tables (st.cos/sin hold its rotation).
    pub fn begin(a: *AttnDev, st: *const State) !void {
        const r2 = a.m.rot / 2;
        const pos = st.pos;
        a.setMeta(pos + 1);
        @memcpy(a.host_meta[4..][0..r2], st.cos[0..r2]);
        @memcpy(a.host_meta[4 + r2 ..][0..r2], st.sin[0..r2]);
        st.ropeAt(st.pos3(pos - pos % a.m.gsz), a.host_meta[4 + 2 * r2 ..][0..r2], a.host_meta[4 + 3 * r2 ..][0..r2]);
        try a.gpu.put(a.meta, a.host_meta);
    }

    pub fn setMeta(a: *AttnDev, n_tok: usize) void {
        a.host_meta[0] = @bitCast(@as(u32, @intCast(n_tok)));
    }

    /// Layer li's core: proj [qg | k | v | iq] from the projections, out the gated heads.
    pub fn layer(a: *AttnDev, li: usize, proj: Ptr, out: Ptr) !void {
        try a.layerWithQuant(li, proj, out, false);
    }

    pub fn layerWithQuant(a: *AttnDev, li: usize, proj: Ptr, out: Ptr, quant: bool) !void {
        const x = a.layers[li].?;
        try a.prep(x, li, proj);
        const iq = proj + 4 * (2 * a.m.nh * a.m.hd + 2 * a.m.kvd());
        try a.select(x.g, iq);
        try a.attendWithQuant(x.k, x.v, proj, out, quant);
    }

    fn prep(a: *AttnDev, x: Layer, li: usize, proj: Ptr) !void {
        const m = a.m;
        var p = proj;
        var q = a.q;
        var k = x.k;
        var v = x.v;
        var g = x.g;
        var t = x.tail;
        var sg = a.stage + li * m.stageWords() * 4;
        var me = a.meta;
        var nr = x.norms;
        var u = [_]u32{ @intCast(m.nh), @intCast(m.nkv), @intCast(m.hd), @intCast(m.rot), @intCast(m.ih), @intCast(m.D), @intCast(m.gsz) };
        var eps = m.eps;
        var rb: u32 = @intCast(m.rb());
        var flags: u32 = @as(u32, @intFromBool(a.nv4)) | @as(u32, @intFromBool(a.f8)) << 1;
        var ps = [_]?*anyopaque{ &p, &q, &k, &v, &g, &t, &sg, &me, &nr, &u[0], &u[1], &u[2], &u[3], &u[4], &u[5], &u[6], &eps, &rb, &flags };
        const grid = [3]u32{ @intCast(m.nh + m.nkv + m.ih + 1), 1, 1 };
        try a.gpu.launch(a.f[if (flags == 0) 0 else 5], grid, .{ 256, 1, 1 }, 0, if (flags == 0) ps[0..17] else &ps);
    }

    /// The top groups of keys g (at most cap/gsz) for index queries iq into sel.
    pub fn select(a: *AttnDev, groups: Ptr, iq: Ptr) !void {
        const m = a.m;
        var g = groups;
        var q = iq;
        var me = a.meta;
        var sc = a.scores;
        var se = a.sel;
        var ih: u32 = @intCast(m.ih);
        var D: u32 = @intCast(m.D);
        var gs: u32 = @intCast(m.gsz);
        var kb: u32 = @intCast(m.kb);
        var inv: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(m.D)));
        var p1 = [_]?*anyopaque{ &g, &q, &me, &sc, &ih, &D, &gs, &kb, &inv };
        const ng = a.cap / m.gsz;
        try a.gpu.launch(a.f[if (a.f8) 6 else 1], .{ @intCast(@max(1, (ng + 63) / 64)), 1, 1 }, .{ @intCast(64 * m.ih), 1, 1 }, @intCast(m.scoreSmem()), &p1);
        var p2 = [_]?*anyopaque{ &sc, &me, &se, &gs, &kb };
        try a.gpu.launch(a.f[2], .{ 1, 1, 1 }, .{ 1024, 1, 1 }, 0, &p2);
    }

    /// Attention of q over sel's groups and the open tail of K, V; gated by proj into out.
    pub fn attend(a: *AttnDev, k: Ptr, v: Ptr, proj: Ptr, out: Ptr) !void {
        try a.attendWithQuant(k, v, proj, out, false);
    }

    pub fn attendWithQuant(a: *AttnDev, k: Ptr, v: Ptr, proj: Ptr, out: Ptr, quant: bool) !void {
        const m = a.m;
        var q = a.q;
        var kk = k;
        var vv = v;
        var se = a.sel;
        var me = a.meta;
        var pa = a.part;
        var u = [_]u32{ @intCast(m.nh), @intCast(m.nkv), @intCast(m.hd), @intCast(m.gsz), @intCast(m.kb), @intCast(a.chunk) };
        var scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(m.hd)));
        var rb: u32 = @intCast(m.rb());
        var p1 = [_]?*anyopaque{ &q, &kk, &vv, &se, &me, &pa, &u[0], &u[1], &u[2], &u[3], &u[4], &u[5], &scale, &rb };
        const grid = [3]u32{ @intCast(m.nh), @intCast(a.splits), 1 };
        try a.gpu.launch(a.f[if (a.nv4) 7 else 3], grid, .{ 128, 1, 1 }, 0, if (a.nv4) &p1 else p1[0..13]);
        var pr = proj;
        var o = out;
        var sp: u32 = @intCast(a.splits);
        if (quant and m.hd % 64 == 0 and m.hd <= 256) { // k_attn_combine_q's merged[256]
            if (try a.gpu.slotFor(out, m.nh * m.hd)) |sl| {
                var xq = sl.xq;
                var xs = sl.xs;
                var p2 = [_]?*anyopaque{ &pa, &pr, &o, &sp, &u[2], &xq, &xs };
                return a.gpu.launch(a.combine_q, .{ @intCast(m.nh), 1, 1 }, .{ @intCast(m.hd), 1, 1 }, 0, &p2);
            }
        }
        var p2 = [_]?*anyopaque{ &pa, &pr, &o, &sp, &u[2] };
        try a.gpu.launch(a.f[4], .{ @intCast(m.nh), 1, 1 }, .{ @intCast(m.hd), 1, 1 }, 0, &p2);
        if (quant) try a.gpu.quantX(out, m.nh * m.hd);
    }

    /// Queue the step's new rows down (lands with the step's next download).
    pub fn send(a: *AttnDev) !void {
        try a.gpu.segEnd();
        try B.download(std.mem.sliceAsBytes(a.host_stage), a.stage, a.gpu.stream);
    }

    /// After that download: token pos's rows into the host state, as attn.core leaves them.
    pub fn land(a: *AttnDev, st: *State, pos: usize) !void {
        errdefer a.stale = true;
        const m = a.m;
        const kvd = m.kvd();
        const rw = m.shape(a.nv4, false).kvRow();
        for (st.layers, a.layers, 0..) |*ls, l, li| if (l != null and l.?.on) {
            const as = &ls.attn.?;
            const w = a.host_stage[li * m.stageWords() ..][0..m.stageWords()];
            const kv = std.mem.sliceAsBytes(w[0..kvd]);
            const r = a.kvRows(as);
            @memcpy(try r[0].put(st.allocator, pos), kv[0..rw]);
            @memcpy(try r[1].put(st.allocator, pos), kv[rw..][0..rw]);
            if (as.tail_n == 0) as.tail_pos3 = st.pos3(pos);
            as.tail_n += 1;
            if (as.tail_n == m.gsz) {
                @memcpy(try as.groups.put(st.allocator, (pos + 1) / m.gsz - 1), std.mem.sliceAsBytes(w[kvd..][0..m.D]));
                as.tail_n = 0;
            }
            @memcpy(as.tail, @as([]const f32, @ptrCast(w[kvd + m.D ..][0..m.D])));
        };
        a.pos = pos + 1;
    }

    fn metaWords(a: *const AttnDev) usize {
        return 4 + 2 * a.m.rot;
    }

    fn freeRows(a: *AttnDev) void {
        for ([_]*Ptr{ &a.rq, &a.rsel, &a.rpart, &a.rscores }) |p| {
            if (p.* != 0) B.free(p.*);
            p.* = 0;
        }
        a.bcap = 0;
        a.rscores_n = 0;
    }

    fn freeRound(a: *AttnDev) void {
        a.freeRows();
        for ([_]Ptr{ a.metas, a.stages }) |p| if (p != 0) B.free(p);
        a.gpa.free(a.host_metas);
        if (a.rring.host_ptr != null) B.freeHostRing(&a.rring) else a.gpa.free(a.host_stages);
        a.metas = 0;
        a.stages = 0;
        a.host_metas = &.{};
        a.host_stages = &.{};
        a.rring = .{};
        a.rcap = 0;
    }

    /// Whether rounds run batched (layerRows): CUDA only, unless ZINC_ATTN_ROWS=0.
    pub fn rowsBatched(a: *const AttnDev) bool {
        _ = a;
        if (hal.metal or hal.vulkan() or hal.hip) return false;
        if (attn_rows) |v| return v;
        attn_rows = if (std.c.getenv("ZINC_ATTN_ROWS")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        return attn_rows.?;
    }

    fn loadRows(a: *AttnDev) !void {
        if (a.rows_on) return;
        a.rf.prep = try a.gpu.func("k_attn_prep_rows");
        a.rf.score = try a.gpu.func("k_attn_score_rows");
        a.rf.score8 = try a.gpu.func("k_attn_score8_rows");
        a.rf.topk = try a.gpu.func("k_attn_topk_rows");
        a.rf.attend = try a.gpu.func("k_attn_attend_rows");
        a.rf.attend4 = try a.gpu.func("k_attn_attend4_rows");
        a.rf.combine = try a.gpu.func("k_attn_combine_rows");
        a.rows_on = true;
    }

    /// Room for n batched rows' q, selection, scores and partials (scores a row needs
    /// cap/gsz floats). Called from beginRound, before any launch of the round. False (out
    /// of VRAM, or the kernels are missing): the per-row loop, as with the switch off.
    pub fn ensureRows(a: *AttnDev, n: usize) !bool {
        const need = @max(1, a.cap / a.m.gsz);
        if (n <= a.bcap and need <= a.rscores_n) return true;
        a.loadRows() catch return false;
        try a.gpu.segEnd(); // allocating syncs: not inside a capture
        a.freeRows();
        const m = a.m;
        a.rq = a.gpu.allocF32(n * m.nh * m.hd) catch return false;
        a.rsel = a.gpu.allocF32(n * m.kb) catch return false;
        a.rpart = a.gpu.allocF32(n * m.nh * a.splits * (m.hd + 2)) catch return false;
        a.rscores = a.gpu.allocF32(n * need) catch return false;
        a.bcap = n;
        a.rscores_n = need;
        return true;
    }

    /// The round buffers (metas, stages) for n tokens, made once at their largest size.
    pub fn roundBufs(a: *AttnDev, n: usize) !void {
        const mw = a.metaWords();
        const sw = a.layers.len * a.m.stageWords();
        if (n <= a.rcap) return;
        try a.gpu.segEnd(); // allocating syncs: not inside a capture
        a.freeRound();
        a.metas = try a.gpu.allocF32(n * mw);
        a.stages = try a.gpu.allocF32(n * sw);
        a.host_metas = try a.gpa.alloc(f32, n * mw);
        if (B.allocHostRing(n * sw * 4)) |r| {
            a.rring = r;
            a.host_stages = @as([*]u32, @ptrCast(@alignCast(r.host_ptr.?)))[0 .. n * sw];
        } else |_| a.host_stages = try a.gpa.alloc(u32, n * sw);
        a.rcap = n;
        for (a.layers) |*l| if (l.*) |*x| {
            if (x.tail0 == 0) x.tail0 = try a.gpu.allocF32(a.m.D);
        };
    }

    /// A round of n tokens from st.pos: their positions and rope tables go up (one copy).
    /// segs: the round's paths, each from st.pos (a tree's branches; one for a chain).
    pub fn beginRound(a: *AttnDev, st: *State, segs: []const usize) !void {
        var n: usize = 0;
        for (segs) |l| n += l;
        const mw = a.metaWords();
        try a.roundBufs(n);
        if (segs.len == 1 and a.rowsBatched()) _ = try a.ensureRows(n);
        const r2 = a.m.rot / 2;
        const one = a.host_meta;
        defer a.host_meta = one;
        var t: usize = 0;
        for (segs) |len| for (0..len) |j| {
            defer t += 1;
            const pos = st.pos + j;
            a.host_meta = a.host_metas[t * mw ..][0..mw];
            a.setMeta(pos + 1);
            st.ropeAt(st.pos3(pos), a.host_meta[4..][0..r2], a.host_meta[4 + r2 ..][0..r2]);
            st.ropeAt(st.pos3(pos - pos % a.m.gsz), a.host_meta[4 + 2 * r2 ..][0..r2], a.host_meta[4 + 3 * r2 ..][0..r2]);
        };
        try a.gpu.put(a.metas, a.host_metas[0 .. n * mw]);
        // each branch starts from the open group as it is now
        if (segs.len > 1) for (a.layers) |l| if (l) |x| try a.gpu.copy(x.tail0, x.tail, a.m.D);
    }

    /// Layer li's open group back to the round's start (the next branch).
    pub fn restartTail(a: *AttnDev, li: usize) !void {
        const x = a.layers[li].?;
        try a.gpu.copy(x.tail, x.tail0, a.m.D);
    }

    /// The round's node t into the host state at pos, as attn.core leaves it.
    pub fn landNode(a: *AttnDev, st: *State, t: usize, pos: usize) !void {
        const one = a.host_stage;
        defer a.host_stage = one;
        const sw = a.layers.len * a.m.stageWords();
        a.host_stage = a.host_stages[t * sw ..][0..sw];
        try a.land(st, pos);
    }

    /// Layer li's core for the round's token t.
    pub fn layerAt(a: *AttnDev, li: usize, t: usize, proj: Ptr, out: Ptr) !void {
        const meta = a.meta;
        const stage = a.stage;
        defer {
            a.meta = meta;
            a.stage = stage;
        }
        a.meta = a.metas + t * a.metaWords() * 4;
        a.stage = a.stages + t * a.layers.len * a.m.stageWords() * 4;
        try a.layer(li, proj, out);
    }

    /// Layer li's cores for the round's n chain rows in one set of launches: prep writes
    /// every row's K/V and closed group first (its tail block takes the rows in turn, the
    /// head blocks in parallel), then select, attend and combine run per row under the
    /// grid's row dimension with each row's own meta, q, selection and partials. Every
    /// block does its row's per-row work in the same order, so each row's out, staged
    /// rows, KV, groups and tail are bit-identical to n layerAt calls. proj is the rows'
    /// [n][2q | k | v | idx] (the indexer queries are normed in place, as layerAt's).
    pub fn layerRows(a: *AttnDev, li: usize, n: usize, proj: Ptr, out: Ptr) !void {
        if (n == 0) return;
        std.debug.assert(a.metas != 0 and a.stages != 0 and n <= a.rcap); // beginRound(n)
        const m = a.m;
        const qd = m.nh * m.hd;
        const kvd = m.kvd();
        const pw = 2 * qd + 2 * kvd + (m.ih + 1) * m.D;
        if (n > a.bcap or !a.rows_on or a.cap / m.gsz > a.rscores_n) { // no room: the per-row loop
            for (0..n) |t| try a.layerAt(li, t, proj + t * pw * 4, out + t * qd * 4);
            return;
        }
        try a.loadRows();
        const x = a.layers[li].?;
        var proj_stride: u32 = @intCast(pw);
        var q_stride: u32 = @intCast(qd);
        var meta_stride: u32 = @intCast(a.metaWords());
        var stage_stride: u32 = @intCast(a.layers.len * m.stageWords());
        var nn: u32 = @intCast(n);
        // prep: every row's KV and groups land before anything reads them
        {
            var p = proj;
            var q = a.rq;
            var k = x.k;
            var v = x.v;
            var g = x.g;
            var t = x.tail;
            var sg = a.stages + li * m.stageWords() * 4;
            var me = a.metas;
            var nr = x.norms;
            var u = [_]u32{ @intCast(m.nh), @intCast(m.nkv), @intCast(m.hd), @intCast(m.rot), @intCast(m.ih), @intCast(m.D), @intCast(m.gsz) };
            var eps = m.eps;
            var rb: u32 = @intCast(m.rb());
            var flags: u32 = @as(u32, @intFromBool(a.nv4)) | @as(u32, @intFromBool(a.f8)) << 1;
            var ps = [_]?*anyopaque{ &p, &q, &k, &v, &g, &t, &sg, &me, &nr, &u[0], &u[1], &u[2], &u[3], &u[4], &u[5], &u[6], &eps, &rb, &flags, &proj_stride, &q_stride, &meta_stride, &stage_stride, &nn };
            try a.gpu.launch(a.rf.prep, .{ @intCast(m.nh + m.nkv + m.ih + 1), @intCast(n), 1 }, .{ 256, 1, 1 }, 0, &ps);
        }
        // select: each row scores and picks over its own closed groups (meta caps them)
        var scores_stride: u32 = @intCast(a.rscores_n);
        var sel_stride: u32 = @intCast(m.kb);
        {
            var g = x.g;
            var iq = proj + 4 * (2 * qd + 2 * kvd);
            var me = a.metas;
            var sc = a.rscores;
            var ih: u32 = @intCast(m.ih);
            var D: u32 = @intCast(m.D);
            var gs: u32 = @intCast(m.gsz);
            var kb: u32 = @intCast(m.kb);
            var inv: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(m.D)));
            var p1 = [_]?*anyopaque{ &g, &iq, &me, &sc, &ih, &D, &gs, &kb, &inv, &proj_stride, &meta_stride, &scores_stride };
            const ng = a.cap / m.gsz;
            try a.gpu.launch(if (a.f8) a.rf.score8 else a.rf.score, .{ @intCast(@max(1, (ng + 63) / 64)), @intCast(n), 1 }, .{ @intCast(64 * m.ih), 1, 1 }, @intCast(m.scoreSmem()), &p1);
            var se = a.rsel;
            var p2 = [_]?*anyopaque{ &sc, &me, &se, &gs, &kb, &scores_stride, &meta_stride, &sel_stride };
            try a.gpu.launch(a.rf.topk, .{ @intCast(n), 1, 1 }, .{ 1024, 1, 1 }, 0, &p2);
        }
        // attend: each row over its selection and open tail, capped by its meta
        var part_stride: u32 = @intCast(m.nh * a.splits * (m.hd + 2));
        {
            var q = a.rq;
            var kk = x.k;
            var vv = x.v;
            var se = a.rsel;
            var me = a.metas;
            var pa = a.rpart;
            var u = [_]u32{ @intCast(m.nh), @intCast(m.nkv), @intCast(m.hd), @intCast(m.gsz), @intCast(m.kb), @intCast(a.chunk) };
            var scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(m.hd)));
            var rb: u32 = @intCast(m.rb());
            var p1 = [_]?*anyopaque{ &q, &kk, &vv, &se, &me, &pa, &u[0], &u[1], &u[2], &u[3], &u[4], &u[5], &scale, &rb, &q_stride, &meta_stride, &sel_stride, &part_stride };
            const grid = [3]u32{ @intCast(m.nh), @intCast(a.splits), @intCast(n) };
            if (a.nv4) {
                try a.gpu.launch(a.rf.attend4, grid, .{ 128, 1, 1 }, 0, &p1);
            } else {
                // the BF16 kernel takes no rb: its params are p1 without &rb (index 13)
                var p0 = [_]?*anyopaque{ &q, &kk, &vv, &se, &me, &pa, &u[0], &u[1], &u[2], &u[3], &u[4], &u[5], &scale, &q_stride, &meta_stride, &sel_stride, &part_stride };
                try a.gpu.launch(a.rf.attend, grid, .{ 128, 1, 1 }, 0, &p0);
            }
        }
        // combine: each row merged and gated into its out row
        {
            var pa = a.rpart;
            var pr = proj;
            var o = out;
            var sp: u32 = @intCast(a.splits);
            var hd: u32 = @intCast(m.hd);
            var p2 = [_]?*anyopaque{ &pa, &pr, &o, &sp, &hd, &part_stride, &proj_stride, &q_stride };
            try a.gpu.launch(a.rf.combine, .{ @intCast(m.nh), 1, @intCast(n) }, .{ @intCast(m.hd), 1, 1 }, 0, &p2);
        }
    }

    /// Queue the round's n staged row sets down (land with the next download).
    pub fn sendRound(a: *AttnDev, n: usize) !void {
        try a.gpu.segEnd();
        const sw = a.layers.len * a.m.stageWords();
        try B.download(std.mem.sliceAsBytes(a.host_stages[0 .. n * sw]), a.stages, a.gpu.stream);
    }

    /// Layer li's open-group sum after the round's token t (from the staged rows).
    pub fn tailAfter(a: *const AttnDev, li: usize, t: usize) []const f32 {
        const m = a.m;
        const w = a.host_stages[t * a.layers.len * m.stageWords() + li * m.stageWords() ..][0..m.stageWords()];
        return @ptrCast(w[m.kvd() + m.D ..][0..m.D]);
    }
};
