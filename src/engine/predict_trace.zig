//! ZINC_TRACE_DUMP=DIR: per-decode-token routing traces for tools/predict/ (docs/35-predictor-lab.md).
//! One file per generation (Session.generateStream): <DIR>/trace-<n>.zpt. Little-endian.
//! Header "ZPT1": u16 layers, experts, top_k, hidden, hc_count, flags (1 = MTP records present,
//!   2 = host path: tracing forces the host step, so no record here is device-trunk routing);
//!   u32 vocab, u32 moe_inter, u32 shared_inter, u64 reserved; then each layer's router
//!   [E][H] f16 (quantized routers dequantized), so router-next scores offline exactly.
//! Records (u8 kind, u32 n, payload):
//!   'T' token: n = layers; per layer H f16 MoE input (normed, as routed) then top_k
//!       (u16 expert id, f16 weight), interleaved per layer (not blocked).
//! One record per decoded token, layers in order.
//!   'M' mtp: n = 1; u32 draft token, u32 head pos, then hc*H f16 head streams after its
//!       layer, H f16 head MoE input. Keyed to the draft token (may follow later tokens).
//!   'H' head: n = tokens; [n][hc*H] f16 main-model final streams (for MTP routing offline).
//! Decode only: prefill and batched multi-request calls are not traced. Speculative
//! cutbacks roll the file back (checkpoint/rollback) and the replay rewrites kept rows.
//! Concurrency: the sink is a single global claimed by one thread for the whole
//! generation (see beginGen). A generation that cannot claim it traces nothing
//! (no file) instead of corrupting the owner's. This covers --sessions > 1:
//! the scheduler path never opens a generation at all, and concurrent serial
//! generations on other threads lose cleanly. `zn gen` is the recording path.
const std = @import("std");
const Mat = @import("mat.zig").Mat;
const route_trace = @import("route_trace.zig");
const libc = struct {
    extern "c" fn fflush(f: ?*std.c.FILE) c_int;
    extern "c" fn ftello(f: ?*std.c.FILE) i64;
    extern "c" fn fseeko(f: ?*std.c.FILE, off: i64, whence: c_int) c_int;
};

pub const magic = "ZPT1";
pub const flag_mtp = 1;
pub const flag_host = 2; // host step, not the device trunk (see header)
pub const max_layers = 256;
pub const max_experts = 1024;
pub const max_hidden = 8192;
pub const max_k = 64;

var enabled_v: ?bool = null;
pub fn enabled() bool {
    if (enabled_v) |v| return v;
    const v = (if (std.c.getenv("ZINC_TRACE_DUMP")) |d| d[0] != 0 else false) and !route_trace.on(); // empty: off
    enabled_v = v;
    return v;
}

const Sink = struct {
    f: ?*std.c.FILE = null,
    owner: std.Thread.Id = 0, // generation thread that claimed the sink
    idx: u32 = 0,
    L: usize = 0,
    E: usize = 0,
    K: usize = 0,
    H: usize = 0,
    hc: usize = 0,
    f32_buf: []f32 = &.{},
    h16: []u16 = &.{},
    in_token: bool = false,
    stage: std.ArrayList(u8) = .empty, // burst staging: [tokens][layers][layer bytes]
    stage_tokens: usize = 0,
    h_pending: std.ArrayList(u8) = .empty,
    h_count: u32 = 0,
    saved: Saved = .{},
};
const Saved = struct { pos: i64 = 0, h_len: usize = 0, h_count: u32 = 0, stage_len: usize = 0, stage_tokens: usize = 0, in_token: bool = false };

var sink: Sink = .{};
// The claiming generation's thread, for the hooks below (0 = none).
fn mine() bool {
    return sink.f != null and sink.owner == std.Thread.getCurrentId();
}
// An MTP draft entry in flight (set around the head's layer): its MoE input lands here.
pub var draft_open = false;
pub var draft_x: [max_hidden]f32 = undefined;
pub var draft_x_fresh = false;

/// Test hook: forget the cached env probe (tests setenv around a gen run).
pub fn resetEnabledForTest() void {
    enabled_v = null;
}

fn layerBytes(s: *const Sink) usize {
    return 2 * s.H + 4 * s.K;
}
fn w(f: *std.c.FILE, b: []const u8) void {
    _ = std.c.fwrite(b.ptr, 1, b.len, f);
}
fn wu16(f: *std.c.FILE, v: u16) void {
    var b: [2]u8 = undefined;
    std.mem.writeInt(u16, &b, v, .little);
    w(f, &b);
}
fn wu32(f: *std.c.FILE, v: u32) void {
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, v, .little);
    w(f, &b);
}
fn wu64(f: *std.c.FILE, v: u64) void {
    var b: [8]u8 = undefined;
    std.mem.writeInt(u64, &b, v, .little);
    w(f, &b);
}
fn f16s(f: *std.c.FILE, src: []const f32, scratch: []u16) void {
    for (src, 0..) |v, i| scratch[i] = @bitCast(@as(f16, @floatCast(v)));
    w(f, std.mem.sliceAsBytes(scratch[0..src.len]));
}
fn f16into(dst: []u8, src: []const f32) void {
    const o: [*]u16 = @ptrCast(@alignCast(dst.ptr));
    for (src, 0..) |v, i| o[i] = @bitCast(@as(f16, @floatCast(v)));
}

/// Open this generation's file (header + routers). No-op when off, already
/// open by this thread, or held by another thread's generation: the single
/// global sink can hold only one generation at a time, so a concurrent
/// session (e.g. --sessions > 1 on connection threads) gets no trace rather
/// than records interleaved into the owner's file. Callers gate their hooks
/// on `st.ptrace`, so a refused claim still runs untraced.
pub fn beginGen(gpa: std.mem.Allocator, routers: []const Mat, k: usize, hc: usize, vocab: usize, mie: usize, sie: usize, mtp_on: bool) !void {
    if (!enabled() or sinkOwnerBusy()) return;
    const d = std.c.getenv("ZINC_TRACE_DUMP") orelse return;
    const s = &sink;
    const L = routers.len;
    if (L == 0 or L > max_layers or k == 0 or k > max_k) return;
    const E = routers[0].rows;
    const H = routers[0].cols;
    if (E == 0 or E > max_experts or H == 0 or H > max_hidden) return;
    s.L = L;
    s.E = E;
    s.K = k;
    s.H = H;
    s.hc = hc;
    s.f32_buf = try gpa.alloc(f32, @max(H, hc * H));
    errdefer {
        gpa.free(s.f32_buf);
        s.f32_buf = &.{};
    }
    s.h16 = try gpa.alloc(u16, @max(H, hc * H));
    errdefer {
        gpa.free(s.h16);
        s.h16 = &.{};
    }
    std.Io.Dir.cwd().createDirPath(std.Io.Threaded.global_single_threaded.io(), std.mem.span(d)) catch {};
    var path_buf: [1025]u8 = undefined;
    const plen = (std.fmt.bufPrint(path_buf[0..1024], "{s}/trace-{d}.zpt", .{ std.mem.span(d), s.idx }) catch return).len;
    path_buf[plen] = 0;
    const path: [*:0]const u8 = @ptrCast(&path_buf);
    // a plain return (errdefer only runs on error): free the buffers so a
    // failed open leaks nothing and leaves the sink claimable again
    const f = std.c.fopen(path, "wb") orelse {
        gpa.free(s.f32_buf);
        gpa.free(s.h16);
        s.f32_buf = &.{};
        s.h16 = &.{};
        return;
    };
    s.f = f;
    s.owner = std.Thread.getCurrentId();
    s.idx += 1;
    s.in_token = false;
    s.stage_tokens = 0;
    s.h_pending.clearRetainingCapacity();
    s.h_count = 0;
    w(f, magic);
    wu16(f, @intCast(L));
    wu16(f, @intCast(E));
    wu16(f, @intCast(k));
    wu16(f, @intCast(H));
    wu16(f, @intCast(hc));
    wu16(f, flag_host | @as(u16, if (mtp_on) flag_mtp else 0));
    wu32(f, @intCast(vocab));
    wu32(f, @intCast(mie));
    wu32(f, @intCast(sie));
    wu64(f, 0);
    for (routers) |r| {
        for (0..E) |e| {
            r.row(@intCast(e), s.f32_buf[0..H]);
            f16s(f, s.f32_buf[0..H], s.h16);
        }
    }
}

/// True while another thread's generation holds the sink (or this thread's
/// is open: a nested beginGen must not reopen over it).
fn sinkOwnerBusy() bool {
    return sink.f != null;
}

pub fn endGen(gpa: std.mem.Allocator) void {
    const s = &sink;
    if (s.f == null) return;
    // Only the claiming thread closes it; a refused generation's deferred
    // endGen must not close (or free the buffers of) the owner's file.
    if (s.owner != std.Thread.getCurrentId()) return;
    flushH();
    _ = std.c.fclose(s.f.?);
    s.f = null;
    s.owner = 0;
    gpa.free(s.f32_buf);
    gpa.free(s.h16);
    s.f32_buf = &.{};
    s.h16 = &.{};
    s.stage.deinit(gpa);
    s.stage = .empty;
    s.h_pending.deinit(gpa);
    s.h_pending = .empty;
}

/// Queue main-model final streams (flushed in file order before the next token/draft).
pub fn headRows(gpa: std.mem.Allocator, streams: []const f32, n: usize) void {
    const s = &sink;
    if (!mine() or n == 0) return;
    const wd = s.hc * s.H;
    if (streams.len < n * wd) return;
    const before = s.h_pending.items.len;
    s.h_pending.appendNTimes(gpa, 0, n * wd * 2) catch return;
    f16into(s.h_pending.items[before..], streams[0 .. n * wd]);
    s.h_count += @intCast(n);
}

fn flushH() void {
    const s = &sink;
    if (s.f == null or s.h_count == 0) return;
    w(s.f.?, "H");
    wu32(s.f.?, s.h_count);
    w(s.f.?, s.h_pending.items);
    s.h_pending.clearRetainingCapacity();
    s.h_count = 0;
}

/// One layer of one token (single-token path, taken with layers in order).
pub fn layer(li: usize, x: []const f32, sel: []const u32, wts: []const f32) void {
    const s = &sink;
    if (!mine()) return;
    const f = s.f.?;
    if (li >= s.L or x.len != s.H) return;
    if (li == 0) {
        flushH();
        w(f, "T");
        wu32(f, @intCast(s.L));
        s.in_token = true;
    }
    if (!s.in_token) return;
    f16s(f, x, s.h16);
    for (0..s.K) |j| {
        wu16(f, if (j < sel.len) @intCast(sel[j]) else route_trace.none);
        var b: [2]u8 = undefined;
        const wf: f16 = if (j < wts.len) @floatCast(wts[j]) else 0;
        std.mem.writeInt(u16, &b, @bitCast(wf), .little);
        w(f, &b);
    }
    if (li + 1 == s.L) {
        s.in_token = false;
        _ = libc.fflush(f);
    }
}

/// One layer of a batched burst (verify round): staged, flushed whole at the last layer.
pub fn batchLayer(gpa: std.mem.Allocator, li: usize, xs: []const f32, sel: []const u32, wts: []const f32, n: usize) void {
    const s = &sink;
    if (!mine() or n == 0 or li >= s.L) return;
    const rec = s.L * layerBytes(s);
    if (li == 0) {
        s.stage.clearRetainingCapacity();
        s.stage_tokens = n;
        s.stage.appendNTimes(gpa, 0, n * rec) catch return;
    }
    if (s.stage_tokens != n) return;
    const lb = layerBytes(s);
    for (0..n) |t| {
        const base = t * rec + li * lb;
        const row = xs[t * s.H ..][0..s.H];
        f16into(s.stage.items[base..], row);
        for (0..s.K) |j| {
            const at = base + 2 * s.H + 4 * j;
            const e: u16 = if (j < sel.len) @intCast(sel[t * s.K + j]) else route_trace.none;
            std.mem.writeInt(u16, s.stage.items[at..][0..2], e, .little);
            const wf: f16 = if (j < wts.len) @floatCast(wts[t * s.K + j]) else 0;
            std.mem.writeInt(u16, s.stage.items[at + 2 ..][0..2], @bitCast(wf), .little);
        }
    }
    if (li + 1 == s.L) {
        flushH();
        const f = s.f.?;
        for (0..n) |t| {
            w(f, "T");
            wu32(f, @intCast(s.L));
            w(f, s.stage.items[t * rec ..][0..rec]);
        }
        s.stage_tokens = 0;
        _ = libc.fflush(f);
    }
}

/// An MTP draft: token, head position, head streams (after its layer), head MoE input.
pub fn mtpDraft(token: u32, pos: usize, streams: []const f32, x: ?[]const f32) void {
    const s = &sink;
    if (!mine()) return;
    const f = s.f.?;
    if (s.in_token) return;
    flushH();
    w(f, "M");
    wu32(f, 1);
    wu32(f, token);
    wu32(f, @intCast(pos));
    if (streams.len >= s.hc * s.H) f16s(f, streams[0 .. s.hc * s.H], s.h16) else f16s(f, streams, s.h16);
    if (x) |xv| {
        if (xv.len >= s.H) {
            f16s(f, xv[0..s.H], s.h16);
            return;
        }
    }
    @memset(s.h16[0..s.H], 0);
    w(f, std.mem.sliceAsBytes(s.h16[0..s.H]));
}

/// The head's MoE input of the entry in flight (moe.step hook, only while draft_open).
pub fn noteDraftX(x: []const f32) void {
    if (!draft_open or !mine()) return;
    @memcpy(draft_x[0..@min(x.len, draft_x.len)], x[0..@min(x.len, draft_x.len)]);
    draft_x_fresh = true;
}

pub fn checkpoint() void {
    const s = &sink;
    if (!mine()) return;
    const p = libc.ftello(s.f.?);
    s.saved = .{ .pos = if (p < 0) 0 else p, .h_len = s.h_pending.items.len, .h_count = s.h_count, .stage_len = s.stage.items.len, .stage_tokens = s.stage_tokens, .in_token = s.in_token };
}
pub fn rollback() void {
    const s = &sink;
    if (!mine()) return;
    _ = libc.fseeko(s.f.?, s.saved.pos, 0);
    s.h_pending.items.len = s.saved.h_len;
    s.h_count = s.saved.h_count;
    s.stage.items.len = s.saved.stage_len;
    s.stage_tokens = s.saved.stage_tokens;
    s.in_token = s.saved.in_token;
}

test "predict trace: bounds" {
    try std.testing.expect(max_layers == 256 and max_k == 64);
    try std.testing.expect(enabled() == (std.c.getenv("ZINC_TRACE_DUMP") != null and !route_trace.on()));
}

test "predict trace: a second thread cannot claim or write the sink" {
    // The global sink is one-file-at-a-time: while a generation holds it,
    // another thread's beginGen/layer/endGen must leave it (and its owner
    // generation) untouched. Uses a fake open sink; no file is created.
    const t = std.testing;
    const save_sink = sink;
    const save_v = enabled_v;
    defer {
        sink = save_sink;
        enabled_v = save_v;
    }
    const gpa = t.allocator;
    const data = try gpa.alloc(u8, 8 * 4 * 2);
    defer gpa.free(data);
    @memset(data, 0x3c);
    const router: Mat = .{ .enc = .f32, .rows = 8, .cols = 4, .data = data };
    var routers = [_]Mat{router};
    var fake: [16]u8 align(16) = @splat(0); // FILE stand-in: never written through
    const fake_file: *std.c.FILE = @ptrCast(&fake);
    sink = .{ .f = fake_file, .owner = std.Thread.getCurrentId(), .L = 1, .E = 8, .K = 3, .H = 4, .hc = 2 };
    sink.f32_buf = try gpa.alloc(f32, 4);
    defer gpa.free(sink.f32_buf);
    sink.h16 = try gpa.alloc(u16, 4);
    defer gpa.free(sink.h16);
    enabled_v = true;
    const Other = struct {
        var idx_after: u32 = 999;
        var owner_after: std.Thread.Id = 9;
        var wrote: bool = true;
        fn run(gpa2: std.mem.Allocator, routers2: []Mat) void {
            beginGen(gpa2, routers2, 3, 2, 100, 4, 4, false) catch {};
            idx_after = sink.idx;
            owner_after = sink.owner;
            const before = sink.f;
            layer(0, &.{ 1, 2, 3, 4 }, &.{ 0, 1, 2 }, &.{ 1, 1, 1 });
            wrote = sink.f != before or sink.in_token;
            endGen(gpa2); // must not close the owner's sink
        }
    };
    const th = try std.Thread.spawn(.{}, Other.run, .{ gpa, routers[0..] });
    th.join();
    try t.expectEqual(@as(u32, 0), Other.idx_after);
    try t.expectEqual(std.Thread.getCurrentId(), Other.owner_after);
    try t.expect(!Other.wrote);
    try t.expect(sink.f == fake_file); // owner's sink still open
}
