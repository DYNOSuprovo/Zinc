//! One conversation's state in a file (conv_store.zig names and budgets them): a Snapshot's
//! KV pages in its codec (BF16, NVFP4 or INT8), index keys, GDN and PLE state, and its tokens.
//! Read back straight into a fresh State; every length is checked before it is used.
const std = @import("std");
const state_zig = @import("state.zig");
const State = state_zig.State;
const KvCodec = state_zig.KvCodec;
const Snapshot = @import("snapshot.zig").Snapshot;
const Rows = @import("../kv/pages.zig").Rows;
const checkGroups = @import("disk_cache.zig").checkGroups;
const shutdown = @import("../sys/shutdown.zig");

pub const version = 2;
const io_buf = 8 << 20; // bytes per read or write call

const Header = extern struct {
    magic: [4]u8 = "ZNCV".*,
    version: u32 = version,
    variant: u64, // model and experts file
    codec: u32,
    pad: u32 = 0,
    kv_row: u64, // bytes of a K row: the codec's and the model's shape
    n_tokens: u64,
    layers: u64,
};

/// The K and V tables of AttnState.tables() a codec uses.
fn kvIdx(codec: KvCodec) [2]usize {
    return switch (codec) {
        .bf16 => .{ 0, 1 },
        .nvfp4 => .{ 4, 5 },
        .int8 => .{ 6, 7 },
    };
}

/// Buffered writes to a file, or to a list (tests).
pub const Sink = struct {
    f: ?std.Io.File = null,
    io: std.Io = undefined,
    list: ?*std.ArrayList(u8) = null,
    a: std.mem.Allocator,
    buf: []u8 = &.{},
    n: usize = 0,
    at: u64 = 0,

    fn put(s: *Sink, bytes: []const u8) !void {
        if (s.list) |l| return l.appendSlice(s.a, bytes);
        var b = bytes;
        while (b.len > 0) {
            if (s.n == 0 and b.len >= s.buf.len) return s.raw(b);
            const k = @min(b.len, s.buf.len - s.n);
            @memcpy(s.buf[s.n..][0..k], b[0..k]);
            s.n += k;
            b = b[k..];
            if (s.n == s.buf.len) try s.flush();
        }
    }
    fn raw(s: *Sink, b: []const u8) !void {
        if (shutdown.overdue()) return error.Interrupted; // a stop's time is nearly up
        try s.f.?.writePositionalAll(s.io, b, s.at);
        s.at += b.len;
    }
    pub fn flush(s: *Sink) !void {
        if (s.n > 0) try s.raw(s.buf[0..s.n]);
        s.n = 0;
    }
    fn int(s: *Sink, v: u64) !void {
        try s.put(std.mem.asBytes(&v));
    }
    fn rows(s: *Sink, r: *const Rows) !void {
        for (0..r.pages.items.len) |i| try s.put(r.used(i));
    }
};

/// Write `snap`, which holds the state after exactly `tokens`.
pub fn write(s: *Sink, snap: *const Snapshot, tokens: []const u32, variant: u64) !void {
    if (snap.pos != tokens.len or snap.spans_len > 0 or snap.kv_f32) return error.Unsupported;
    const ki = kvIdx(snap.codec);
    var kv_row: u64 = 0;
    for (snap.layers) |l| if (l.kv) |kv| {
        kv_row = kv[ki[0]].row_bytes;
        break;
    };
    const h: Header = .{ .variant = variant, .codec = @backingInt(snap.codec), .kv_row = kv_row, .n_tokens = tokens.len, .layers = snap.layers.len };
    try s.put(std.mem.asBytes(&h));
    try s.put(std.mem.sliceAsBytes(tokens));
    for (snap.layers) |*l| {
        try s.put(std.mem.sliceAsBytes(l.gdn_s));
        try s.put(std.mem.sliceAsBytes(l.gdn_hist));
        if (l.kv) |*kv| {
            if (kv[ki[0]].len != tokens.len or kv[ki[1]].len != tokens.len) return error.Unsupported;
            try s.int(tokens.len);
            try s.rows(&kv[ki[0]]);
            try s.rows(&kv[ki[1]]);
            try s.int(kv[8].len);
            try s.rows(&kv[8]);
            try s.put(std.mem.sliceAsBytes(l.tail));
            try s.int(l.tail_n);
        }
        try s.put(std.mem.sliceAsBytes(l.ple_hist));
        try s.put(std.mem.sliceAsBytes(l.ple_ring));
        if (l.ple_ring.len > 0) try s.int(l.ple_next);
    }
    try s.flush();
}

/// Write `snap` to a new file at `path`; returns its size.
pub fn save(io: std.Io, a: std.mem.Allocator, path: []const u8, snap: *const Snapshot, tokens: []const u32, variant: u64) !u64 {
    const f = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true, .permissions = if (@import("builtin").os.tag == .windows) .default_file else .fromMode(0o600) }); // prompts and KV: the owner only
    defer f.close(io);
    const buf = try a.alloc(u8, io_buf);
    defer a.free(buf);
    var s: Sink = .{ .f = f, .io = io, .a = a, .buf = buf };
    try write(&s, snap, tokens, variant);
    return s.at;
}

/// Reads in big sequential calls: from a file through `buf`, or from `b` (tests).
pub const Source = struct {
    f: ?std.Io.File = null,
    io: std.Io = undefined,
    b: []const u8 = &.{},
    buf: []u8 = &.{},
    lo: u64 = 0, // buf holds the file's [lo, hi)
    hi: u64 = 0,
    size: u64,
    at: u64 = 0,

    pub fn get(s: *Source, dst: []u8) !void {
        if (dst.len > s.size - s.at) return error.BadState;
        const f = s.f orelse {
            @memcpy(dst, s.b[@intCast(s.at)..][0..dst.len]);
            s.at += dst.len;
            return;
        };
        var out = dst;
        while (out.len > 0) {
            if (s.at >= s.lo and s.at < s.hi) {
                const k: usize = @intCast(@min(out.len, s.hi - s.at));
                @memcpy(out[0..k], s.buf[@intCast(s.at - s.lo)..][0..k]);
                out = out[k..];
                s.at += k;
            } else if (out.len >= s.buf.len) { // straight into the page
                if (try f.readPositionalAll(s.io, out, s.at) != out.len) return error.BadState;
                s.at += out.len;
                return;
            } else {
                const k: usize = @intCast(@min(s.buf.len, s.size - s.at));
                if (try f.readPositionalAll(s.io, s.buf[0..k], s.at) != k) return error.BadState;
                s.lo = s.at;
                s.hi = s.at + k;
            }
        }
    }
    fn int(s: *Source) !u64 {
        var v: u64 = undefined;
        try s.get(std.mem.asBytes(&v));
        return v;
    }
};

/// The state in the file at `path` into `st` (freshly reset) if `prompt` starts with its
/// tokens and leaves at least one to feed: how many tokens it covers. Null: no use; error: damaged.
pub fn load(io: std.Io, a: std.mem.Allocator, path: []const u8, st: *State, prompt: []const u32, variant: u64) !?usize {
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return null;
    defer f.close(io);
    const size = (try f.stat(io)).size;
    if (@import("builtin").os.tag == .linux) _ = std.os.linux.fadvise(f.handle, 0, 0, std.os.linux.POSIX_FADV.SEQUENTIAL);
    const buf = try a.alloc(u8, io_buf);
    defer a.free(buf);
    var src: Source = .{ .f = f, .io = io, .buf = buf, .size = size };
    return fill(a, st, &src, prompt, variant);
}

pub fn fill(a: std.mem.Allocator, st: *State, in: *Source, prompt: []const u32, variant: u64) !?usize {
    if (st.kv_f32) return null;
    var h: Header = undefined;
    try in.get(std.mem.asBytes(&h));
    if (!std.mem.eql(u8, &h.magic, "ZNCV") or h.version != version or h.variant != variant or h.layers != st.layers.len) return error.BadState;
    if (h.codec != @backingInt(st.kv_codec)) return error.BadState;
    if (h.n_tokens >= prompt.len) return null; // the prompt must add something to sample from
    const n: usize = @intCast(h.n_tokens);
    const toks = try a.alloc(u32, n);
    defer a.free(toks);
    try in.get(std.mem.sliceAsBytes(toks));
    if (!std.mem.eql(u32, toks, prompt[0..n])) return null;
    st.spans.clearRetainingCapacity();
    const ki = kvIdx(st.kv_codec);
    var idx: ?[2]u64 = null; // (index groups, tail_n): every attention layer saw the same tokens
    for (st.layers) |*ls| {
        if (ls.gdn) |*g| {
            try in.get(std.mem.sliceAsBytes(g.s));
            try in.get(std.mem.sliceAsBytes(g.hist));
        }
        if (ls.attn) |*as| {
            const t = as.tables();
            if (t[ki[0]].row_bytes != h.kv_row or try in.int() != n) return error.BadState;
            for ([_]*Rows{ t[ki[0]], t[ki[1]] }) |r| {
                try r.resetTo(st.allocator, n);
                for (0..r.pages.items.len) |i| try in.get(r.fresh(i));
            }
            const gl = try in.int();
            if (gl > n) return error.BadState;
            try as.groups.resetTo(st.allocator, @intCast(gl));
            for (0..as.groups.pages.items.len) |i| try in.get(as.groups.fresh(i));
            try in.get(std.mem.sliceAsBytes(as.tail));
            const tn = try in.int();
            if (idx) |x| {
                if (x[0] != gl or x[1] != tn) return error.BadState;
            } else {
                try checkGroups(st, n, gl, tn);
                idx = .{ gl, tn };
            }
            as.tail_n = @intCast(tn);
            as.tail_pos3 = st.pos3(n - as.tail_n); // text only: no spans
        }
        if (ls.ple) |*pl| {
            try in.get(std.mem.sliceAsBytes(pl.hist));
            try in.get(std.mem.sliceAsBytes(pl.ring));
            const next = try in.int();
            if (next >= pl.ring.len / st.streams.len) return error.BadState; // frames, as ple.zig
            pl.next = @intCast(next);
        }
    }
    if (in.at != in.size) return error.BadState;
    st.pos = n;
    // the host rings just changed: any resident device copies are stale now
    if (st.dev orelse st.trunk) |d| d.pleInvalidate(st);
    return n;
}

test {
    _ = @import("conv_test.zig");
}
