//! Decode routing on the GPU for layers with cached experts: k_route picks the experts,
//! k_xlookup finds the cached ones in a map in VRAM, and the hits run at once. The host reads
//! a flag in mapped memory: a layer whose experts are all cached sends nothing else down, one
//! with misses its x for the CPU, which writes back each miss's row. The k experts land
//! summed in routing order, as the CPU sums them (k_xland), and the host still counts every
//! use in layer order: the cache changes as it does with the CPU routing (same experts, same
//! logits, bit for bit). Only lfu: lru2 evicts mid-token, so the map would lag.
//! The host runs a layer behind: layer l + 1's segment is queued before the host takes layer
//! l's flag, and its first kernel (k_xland) waits for the host's go only if l missed.
//! Anything else that waits on the GPU drains the pending layer first.
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;
const Gpu = @import("gpu.zig").Gpu;
const XCache = @import("xcache.zig").XCache;
const Moe = @import("moe.zig").Moe;

/// Off until measured on the real model. ZINC_XROUTE=2 (any value but 0 or 1) turns it on as
/// designed, the host a layer behind; =1 on with each flag taken at once; =0 the CPU routes.
pub var on = false;
pub var pipe = true;
const stride = 32; // u32 words of a layer's log: ids 8 | wts 8 | hit mask | k
const none = std.math.maxInt(u32);

pub const XRoute = struct {
    gpa: std.mem.Allocator,
    layers: usize,
    experts: usize,
    ring: hal.HostRing = .{}, // flags [L] | go [L] | logs [L][stride]
    rows: hal.HostRing = .{}, // the CPU's rows of a layer's misses, [8][hidden]
    mirror: hal.HostRing = .{}, // the map as last uploaded, [L][E]
    fresh: bool = false, // the device map matches the mirror
    map: hal.DevPtr = 0,
    st: hal.DevPtr = 0, // misses of the last lookup
    k: [2]hal.Func = .{ null, null },
    pend: ?Pend = null, // the layer whose flag the host has not taken yet
    routed: u64 = 0, // layers routed here
    all_hit: u64 = 0, // of them, with nothing for the CPU

    pub const View = struct { ids: []const u32, wts: []const f32, mask: u32 };
    const Pend = struct { li: usize, m: *const Moe };

    pub fn init(gpa: std.mem.Allocator, gpu: *Gpu, layers: usize, experts: usize, hidden: usize) !*XRoute {
        if (experts > 1024) return error.TooManyExperts; // k_xroute's block
        const x = try gpa.create(XRoute);
        x.* = .{ .gpa = gpa, .layers = layers, .experts = experts };
        errdefer x.deinit(gpu);
        x.k = .{ try gpu.func("k_xroute"), try gpu.func("k_xland") };
        x.ring = try B.allocHostRing(layers * (2 + stride) * 4);
        x.mirror = try B.allocHostRing(layers * experts * 4);
        x.rows = try B.allocHostRing(8 * hidden * 4);
        x.map = try gpu.allocF32(layers * experts);
        x.st = try gpu.allocF32(1);
        return x;
    }

    pub fn deinit(x: *XRoute, gpu: *Gpu) void {
        x.release(gpu);
        for ([_]*hal.HostRing{ &x.ring, &x.mirror, &x.rows }) |r| if (r.host_ptr != null) B.freeHostRing(r);
        for ([_]hal.DevPtr{ x.map, x.st }) |p| if (p != 0) gpu.freeDev(p);
        x.gpa.destroy(x);
    }

    fn words(x: *const XRoute) [*]volatile u32 {
        return @ptrCast(@alignCast(x.ring.host_ptr.?));
    }

    /// Flags and gos to 0 (nothing may be waiting on a go).
    pub fn clear(x: *XRoute) void {
        if (x.ring.host_ptr != null) @memset(x.words()[0 .. 2 * x.layers], 0);
    }

    /// After a failed step: every go given, so no kernel waits for a host that left; then idle.
    pub fn release(x: *XRoute, gpu: *Gpu) void {
        gpu.segAbort();
        x.pend = null;
        if (x.ring.host_ptr != null) @memset(x.words()[x.layers .. 2 * x.layers], 1);
        B.syncStream(gpu.stream) catch {};
    }

    /// At the start of a step (the GPU idle): clear the flags; the cache's map goes up if
    /// it changed (fills landed, a resize).
    pub fn begin(x: *XRoute, gpu: *Gpu, xc: *const XCache) !void {
        x.clear();
        x.pend = null;
        const m: [*]u32 = @ptrCast(@alignCast(x.mirror.host_ptr.?));
        var changed = !x.fresh;
        for (0..x.layers * x.experts) |i| {
            const sl = xc.s.slot_of[i];
            const v = if (sl >= 0) xc.phys[@intCast(sl)] else none;
            changed = changed or m[i] != v;
            m[i] = v;
        }
        if (!changed) return;
        try gpu.segEnd();
        x.fresh = false;
        try B.upload(x.map, std.mem.sliceAsBytes(m[0 .. x.layers * x.experts]), gpu.stream);
        x.fresh = true;
    }

    /// Route layer li from its logits (k of them, norm as moe.route) and look the choice
    /// up: the hits into xc's table, the flag set. xin is the layer's MoE input; hx where
    /// its copy goes in mapped memory (n floats).
    pub fn lookup(x: *XRoute, gpu: *Gpu, xc: *const XCache, li: usize, logits: hal.DevPtr, k: usize, norm: bool, xin: hal.DevPtr, hx: hal.DevPtr, n: usize) !void {
        var lg = logits;
        var E: u32 = @intCast(x.experts);
        var kk: u32 = @intCast(k);
        var nm: u32 = @intFromBool(norm);
        var tb = xc.table;
        var w = xc.wts;
        var mp = x.map + li * x.experts * 4;
        var st = x.st;
        var log = x.ring.dev_ptr + (2 * x.layers + li * stride) * 4;
        var xp = xin;
        var hp = hx;
        var nn: u32 = @intCast(n);
        var fl = x.ring.dev_ptr + li * 4;
        var p = [_]?*anyopaque{ &lg, &E, &kk, &nm, &mp, &tb, &w, &st, &log, &xp, &hp, &nn, &fl };
        try gpu.launch(x.k[0], .{ 1, 1, 1 }, .{ 1024, 1, 1 }, 0, &p);
    }

    /// Wait for layer li's flag (its segment launched): its choice and which hit.
    pub fn wait(x: *XRoute, gpu: *Gpu, li: usize) !View {
        const w = x.words();
        try B.waitFlag(&w[li], gpu.stream);
        const log: [*]const u32 = @volatileCast(w + 2 * x.layers + li * stride);
        const k = log[17];
        if (k > 8) return error.XRouteBadLog;
        x.routed += 1;
        x.all_hit += @intFromBool(w[li] == 1);
        return .{ .ids = log[0..k], .wts = @ptrCast(log[8..][0..k]), .mask = log[16] };
    }

    /// Layer li's miss rows are in `rows`: its k_xland may go on.
    pub fn go(x: *XRoute, li: usize) void {
        @atomicStore(u32, @volatileCast(&x.words()[x.layers + li]), 1, .release);
    }

    /// y = layer li's k experts in routing order (its log), as the CPU sums them: the hits'
    /// outputs yk (hit order), the misses' rows from the CPU (once the host says go).
    pub fn land(x: *XRoute, gpu: *Gpu, li: usize, yk: hal.DevPtr, y: hal.DevPtr, n: usize) !void {
        var st = x.st;
        var g0 = x.ring.dev_ptr + (x.layers + li) * 4;
        var log = x.ring.dev_ptr + (2 * x.layers + li * stride) * 4;
        var rw = x.rows.dev_ptr;
        var g = yk;
        var yy = y;
        var nn: u32 = @intCast(n);
        var p = [_]?*anyopaque{ &st, &g0, &log, &rw, &g, &yy, &nn };
        try gpu.launch(x.k[1], .{ @intCast((n + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &p);
    }
};

/// One cached layer's routed experts (devstep: router logits in d.xl[H..], xs the int8 x):
/// route, look up, run the shared expert and the hits (unsummed); the segment goes, then
/// the host takes the previous pending layer (or this one, without pipe). The sum lands in
/// d.y first thing in the next segment.
pub fn layer(d: anytype, c: anytype, st: anytype, r: *XRoute, li: usize, m: *const Moe) !void {
    const gpu = d.gpu;
    const xc = d.xc.?;
    const H = c.hidden_size;
    try r.lookup(gpu, xc, li, d.xl + H * 4, c.top_k, c.norm_topk_prob, d.xl, d.pinned[0].dev_ptr, H);
    try d.shared(c, m, false);
    // x as the CPU's experts quantize it (rotated: R x)
    var xin = try xc.quantIn(d.xl);
    if (m.bp.?.rot) |ro| {
        try xc.rot.?.x(d.xl, ro.gu_seed);
        xc.rot_seed = ro.dn_seed;
        xin = .{ xc.rot.?.xq, xc.rot.?.xs };
    }
    xc.setLayer(m.bp.?);
    xc.note(li, c.top_k); // the routed path skips the host's note()
    try xc.hitsRow(xc.pool, xc.table, xin[0], xin[1], xc.yk, 0);
    try gpu.segEnd();
    try drain(d, c, st, r);
    r.pend = .{ .li = li, .m = m };
    if (!pipe) try drain(d, c, st, r);
    try r.land(gpu, li, xc.yk, d.y, H);
}

/// The pending layer's host part: its flag, every use counted as the CPU's routing counts
/// it, the misses run here and its go given. Before anything that waits on the GPU.
pub fn drain(d: anytype, c: anytype, st: anytype, r: *XRoute) !void {
    const p = r.pend orelse return;
    r.pend = null;
    try d.gpu.segEnd(); // the segment that waits for its go
    const xc = d.xc.?;
    const H = c.hidden_size;
    const tw = Gpu.now();
    const v = try r.wait(d.gpu, p.li);
    st.step_prof.wait += Gpu.now() - tw;
    var cs: [8]u32 = undefined;
    var nc: usize = 0;
    for (v.ids, v.wts, 0..) |e, w, i| {
        const hit = xc.lookupW(p.li, e, w) != null;
        if (hit != (v.mask >> @intCast(i) & 1 != 0)) return error.XRouteMismatch;
        if (hit) continue;
        cs[nc] = e;
        nc += 1;
    }
    if (nc > 0) {
        const t0 = Gpu.now();
        const rows = @import("moe.zig").expertRows(c, st, p.m, d.host_xl[0..H], cs[0..nc]);
        @memcpy(@as([*]f32, @ptrCast(@alignCast(r.rows.host_ptr.?)))[0..rows.len], rows);
        st.step_prof.moe += Gpu.now() - t0;
        r.go(p.li);
        for (cs[0..nc]) |e| try xc.missed(p.li, e, p.m.bp.?);
    }
}
