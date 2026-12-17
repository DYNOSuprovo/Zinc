//! What the head is trained on, from the main model over text: per window of n positions,
//! the next tokens, the main model's final streams (BF16) and the top-k log-probabilities of
//! its next-next token. Position t: streams after token t, token t+1, target for t+2.
const std = @import("std");
const shutdown = @import("../sys/shutdown.zig");
const engine = @import("../engine/model.zig");
const bf = @import("../pack/safetensors.zig");

pub const Header = extern struct {
    magic: [4]u8 = "ZMTD".*,
    version: u32 = 1,
    n: u32, // positions per window
    width: u32, // hidden * hc_count
    vocab: u32,
    k: u32,
    windows: u32, // at the start; readers count whole records instead (appends resume)
    src: u32 = 0, // the token stream's hash: a resume must see the same text
};

/// Bytes of one record (unchecked: use recordBytesChecked on a header read from a file).
pub fn recordBytes(h: Header) usize {
    const n: usize = h.n;
    return n * 4 + n * h.k * 8 + n * @as(usize, h.width) * 2;
}

/// recordBytes for a header read from a file: error.BadData if it overflows or is over 1 TiB.
pub fn recordBytesChecked(h: Header) !usize {
    const n: usize = h.n;
    const nk = std.math.mul(usize, n, h.k) catch return error.BadData;
    const nw = std.math.mul(usize, n, h.width) catch return error.BadData;
    const a = std.math.mul(usize, n, 4) catch return error.BadData;
    const b = std.math.mul(usize, nk, 8) catch return error.BadData;
    const c = std.math.mul(usize, nw, 2) catch return error.BadData;
    const ab = std.math.add(usize, a, b) catch return error.BadData;
    const total = std.math.add(usize, ab, c) catch return error.BadData;
    if (total > 1 << 40) return error.BadData;
    return total;
}

/// One window, decoded: hid[n][width] f32, tok1[n], ids/lq[n][k] (ids[0] the argmax).
pub const Window = struct {
    hid: []f32,
    tok1: []u32,
    ids: []u32,
    lq: []f32,

    pub fn alloc(a: std.mem.Allocator, h: Header) !Window {
        const n: usize = h.n;
        return .{ .hid = try a.alloc(f32, n * h.width), .tok1 = try a.alloc(u32, n), .ids = try a.alloc(u32, n * h.k), .lq = try a.alloc(f32, n * h.k) };
    }
};

pub const Reader = struct {
    file: std.Io.File,
    io: std.Io,
    h: Header,
    buf: []u8,

    pub fn open(io: std.Io, a: std.mem.Allocator, path: []const u8) !Reader {
        const f = try std.Io.Dir.cwd().openFile(io, path, .{});
        errdefer f.close(io);
        var hb: [@sizeOf(Header)]u8 = undefined;
        if (try f.readPositionalAll(io, &hb, 0) != hb.len) return error.BadData;
        const h = std.mem.bytesToValue(Header, &hb);
        if (!std.mem.eql(u8, &h.magic, "ZMTD") or h.version != 1 or h.n == 0 or h.k == 0 or h.k > 256) return error.BadData;
        const rb = try recordBytesChecked(h);
        var hh = h;
        hh.windows = try records(io, f, h);
        return .{ .file = f, .io = io, .h = hh, .buf = try a.alloc(u8, rb) };
    }

    pub fn close(r: *Reader) void {
        r.file.close(r.io);
    }

    pub fn read(r: *Reader, i: usize, w: *Window) !void {
        const off = @sizeOf(Header) + i * r.buf.len;
        if (try r.file.readPositionalAll(r.io, r.buf, off) != r.buf.len) return error.BadData;
        decode(r.h, r.buf, w);
        // a flipped bit must not index past the vocabulary or poison the loss
        for (w.tok1) |t| if (t >= r.h.vocab) return error.BadData;
        for (w.ids) |t| if (t >= r.h.vocab) return error.BadData;
        for (w.lq) |x| if (std.math.isNan(x) or x == std.math.inf(f32)) return error.BadData;
    }
};

/// Whole records in f (a cut-off last one is not counted).
pub fn records(io: std.Io, f: std.Io.File, h: Header) !u32 {
    const size = (try f.stat(io)).size;
    if (size < @sizeOf(Header)) return error.BadData;
    const rb = try recordBytesChecked(h);
    return std.math.cast(u32, (size - @sizeOf(Header)) / rb) orelse error.BadData;
}

/// Held-out windows: every 20th (so each part of a joined text has some), else the last.
pub fn isHeld(nw: usize, i: usize) bool {
    return if (nw < 20) nw >= 2 and i + 1 == nw else i % 20 == 19;
}

/// Up to `most` held-out windows, spread evenly.
pub fn heldList(a: std.mem.Allocator, nw: usize, most: usize) ![]u32 {
    var all: std.ArrayList(u32) = .empty;
    defer all.deinit(a);
    for (0..nw) |i| if (isHeld(nw, i)) try all.append(a, @intCast(i));
    const n = @min(most, all.items.len);
    const out = try a.alloc(u32, n);
    for (out, 0..) |*o, j| o.* = all.items[j * all.items.len / n];
    return out;
}

/// The hash Header.src holds for a token stream.
pub fn srcHash(tokens: []const u32) u32 {
    return @truncate(std.hash.Wyhash.hash(0x6d7470, std.mem.sliceAsBytes(tokens)));
}

fn decode(h: Header, b: []const u8, w: *Window) void {
    const n: usize = h.n;
    const nk = n * h.k;
    @memcpy(std.mem.sliceAsBytes(w.tok1), b[0 .. n * 4]);
    @memcpy(std.mem.sliceAsBytes(w.ids), b[n * 4 ..][0 .. nk * 4]);
    @memcpy(std.mem.sliceAsBytes(w.lq), b[n * 4 + nk * 4 ..][0 .. nk * 4]);
    const hb = b[n * 4 + nk * 8 ..];
    for (w.hid, 0..) |*v, i| v.* = bf.bf16ToF32(std.mem.readInt(u16, hb[i * 2 ..][0..2], .little));
}

test "train data: a header whose record size overflows is BadData" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const h: Header = .{ .n = 0xFFFFFFFF, .width = 0x80000000, .vocab = 1, .k = 1, .windows = 0, .src = 0 };
    var bytes = std.mem.zeroes([@sizeOf(Header) + 4]u8);
    @memcpy(bytes[0..@sizeOf(Header)], std.mem.asBytes(&h));
    try tmp.dir.writeFile(io, .{ .sub_path = "d.bin", .data = &bytes });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.allocPrint(gpa, "{s}/d.bin", .{buf[0..try tmp.dir.realPath(io, &buf)]});
    defer gpa.free(path);
    try std.testing.expectError(error.BadData, Reader.open(io, gpa, path));
}

/// The k largest logits, best first, as log-probabilities.
pub fn topk(z: []const f32, ids: []u32, lq: []f32) void {
    var mx: f32 = -std.math.inf(f32);
    for (z) |v| mx = @max(mx, v);
    var s: f64 = 0;
    for (z) |v| s += @exp(v - mx);
    const lse: f32 = @floatCast(@log(s) + mx);
    var n: usize = 0;
    for (z, 0..) |v, t| {
        if (n == ids.len and !(v > z[ids[n - 1]])) continue;
        var j = @min(n, ids.len - 1);
        while (j > 0 and v > z[ids[j - 1]]) : (j -= 1) ids[j] = ids[j - 1];
        ids[j] = @intCast(t);
        n = @min(n + 1, ids.len);
    }
    for (ids, lq) |t, *q| q.* = z[t] - lse;
}

/// Writes windows of n positions from `tokens` (n + 1 each) as the main model sees them,
/// each from a fresh state. Needs st.dev == null. Returns the windows written.
pub fn collect(gpa: std.mem.Allocator, model: *const engine.Model, st: *engine.State, tokens: []const u32, n: usize, k: usize, w: *std.Io.Writer, progress: ?*std.Io.Writer) !u32 {
    return collectFrom(gpa, model, st, tokens, n, k, w, progress, .{});
}

pub const From = struct {
    start: u32 = 0, // windows already in the file (0: write the header first)
    until_ns: ?u64 = null, // stop after the window that passes this (Gpu.now clock)
};

/// collect from window o.start on (appending to a file that holds those), until o.until_ns.
/// Returns the windows in the file.
pub fn collectFrom(gpa: std.mem.Allocator, model: *const engine.Model, st: *engine.State, tokens: []const u32, n: usize, k: usize, w: *std.Io.Writer, progress: ?*std.Io.Writer, o: From) !u32 {
    const V = model.cfg.vocab_size;
    const W = st.streams.len;
    const windows: u32 = @intCast(tokens.len / (n + 1));
    const h: Header = .{ .n = @intCast(n), .width = @intCast(W), .vocab = @intCast(V), .k = @intCast(k), .windows = windows, .src = srcHash(tokens) };
    if (o.start == 0) try w.writeAll(std.mem.asBytes(&h));
    const now = @import("../engine/gpu.zig").Gpu.now;
    const t0 = now();
    const chunk = 64; // positions a pass: 64 logits rows (64 MB at the real vocabulary)
    const logits = try gpa.alloc(f32, chunk * V);
    defer gpa.free(logits);
    const streams = try gpa.alloc(f32, chunk * W);
    defer gpa.free(streams);
    const ids = try gpa.alloc(u32, n * k);
    defer gpa.free(ids);
    const lq = try gpa.alloc(f32, n * k);
    defer gpa.free(lq);
    const hid = try gpa.alloc(u16, n * W);
    defer gpa.free(hid);
    var done: u32 = o.start;
    for (o.start..windows) |wi| {
        try shutdown.check();
        const toks = tokens[wi * (n + 1) ..][0 .. n + 1];
        st.reset(model);
        var p: usize = 0;
        while (p <= n) : (p += chunk) {
            const m = @min(chunk, n + 1 - p);
            try model.decodeBatchStreams(st, toks[p..][0..m], logits[0 .. m * V], streams[0 .. m * W]);
            for (0..m) |i| {
                const pos = p + i;
                if (pos < n) for (hid[pos * W ..][0..W], streams[i * W ..][0..W]) |*d, v| {
                    d.* = bf.f32ToBf16(v);
                };
                if (pos >= 1) topk(logits[i * V ..][0..V], ids[(pos - 1) * k ..][0..k], lq[(pos - 1) * k ..][0..k]);
            }
        }
        try w.writeAll(std.mem.sliceAsBytes(toks[1..][0..n]));
        try w.writeAll(std.mem.sliceAsBytes(ids));
        try w.writeAll(std.mem.sliceAsBytes(lq));
        try w.writeAll(std.mem.sliceAsBytes(hid));
        try w.flush(); // whole records on disk: an interrupted run resumes after them
        done += 1;
        if (progress) |pw| {
            const s = @as(f64, @floatFromInt(now() - t0)) / 1e9;
            const rate = @as(f64, @floatFromInt((done - o.start) * (n + 1))) / @max(s, 1e-9);
            const left = @as(f64, @floatFromInt((windows - done) * (n + 1))) / @max(rate, 1e-9);
            try pw.print("\rcollect: window {d}/{d}, {d:.0} tok/s, {d:.0} min left   ", .{ done, windows, rate, left / 60 });
            try pw.flush();
        }
        if (o.until_ns) |u| if (now() > u) break;
    }
    try w.flush();
    return done;
}
