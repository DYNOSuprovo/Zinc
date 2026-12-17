//! Routing for draft selection (spec_pick.zig): Log takes each row's routed experts as a
//! step or round routes them (with whether the VRAM cache had them then); Table remembers
//! the experts a token last routed to, layer by layer, as a guess for a draft's.
//! Read only: nothing here changes what runs.
const std = @import("std");
const XCache = @import("xcache.zig").XCache;

pub const none: u16 = 0xffff;
pub const cached_bit: u16 = 0x8000;

/// The rows of the current step or round ([cap][L][k]; none: routed on the GPU, unseen).
pub const Log = struct {
    L: usize,
    E: usize,
    k: usize,
    cap: usize,
    ex: []u16,
    on: bool = false, // set by Session around a step or round
    xc: ?*const XCache = null,
    rows: usize = 0, // the most rows a layer put since begin

    pub fn init(gpa: std.mem.Allocator, L: usize, E: usize, k: usize, cap: usize) !Log {
        const ex = try gpa.alloc(u16, cap * L * k);
        @memset(ex, none);
        return .{ .L = L, .E = E, .k = k, .cap = cap, .ex = ex };
    }

    pub fn deinit(g: *Log, gpa: std.mem.Allocator) void {
        gpa.free(g.ex);
    }

    pub fn begin(g: *Log, xc: ?*const XCache) void {
        @memset(g.ex[0 .. g.rows * g.L * g.k], none);
        g.rows = 0;
        g.xc = xc;
        g.on = true;
    }

    /// Whether (li, e) runs from VRAM now (a resident layer, a landed cache slot).
    pub fn free(g: *const Log, li: usize, e: usize) bool {
        const x = g.xc orelse return false;
        if (x.resident(li)) return true;
        const so = x.s.slot_of;
        return so.len > 0 and so[li * g.E + e] >= 0;
    }

    /// Layer li routed n rows (row r's k experts at sel[r * k..]).
    pub fn put(g: *Log, li: usize, n: usize, sel: []const u32, k: usize) void {
        if (!g.on or n > g.cap or li >= g.L or k != g.k) return;
        g.rows = @max(g.rows, n);
        for (0..n) |r| for (0..k) |j| {
            const e = sel[r * k + j];
            g.ex[(r * g.L + li) * k + j] = @as(u16, @intCast(e)) | (if (g.free(li, e)) cached_bit else 0);
        };
    }

    pub fn row(g: *const Log, r: usize) []const u16 {
        return g.ex[r * g.L * g.k ..][0 .. g.L * g.k];
    }

    /// Distinct experts the CPU read for rows (not cached when routed).
    pub fn cpuDistinct(g: *const Log, rows: []const usize) usize {
        var n: usize = 0;
        for (0..g.L) |li| {
            var seen: [4]u64 = @splat(0);
            for (rows) |r| for (g.row(r)[li * g.k ..][0..g.k]) |v| {
                if (v == none or v & cached_bit != 0) continue;
                const e = v & ~cached_bit;
                if (e >= 256) continue;
                const bit = @as(u64, 1) << @intCast(e % 64);
                if (seen[e / 64] & bit == 0) n += 1;
                seen[e / 64] |= bit;
            };
        }
        return n;
    }
};

/// Token -> its last routing ([slots][L][k] expert ids, none: unknown), direct mapped.
pub const Table = struct {
    L: usize,
    k: usize,
    mask: usize,
    key: []u32,
    ex: []u16,

    pub const empty: u32 = std.math.maxInt(u32);

    pub fn init(gpa: std.mem.Allocator, L: usize, k: usize, slots_log2: u5) !Table {
        const n = @as(usize, 1) << slots_log2;
        const key = try gpa.alloc(u32, n);
        errdefer gpa.free(key);
        const ex = try gpa.alloc(u16, n * L * k);
        @memset(key, empty);
        @memset(ex, none); // (a pair key can equal `empty`: get() then reads this)
        return .{ .L = L, .k = k, .mask = n - 1, .key = key, .ex = ex };
    }

    pub fn deinit(t: *Table, gpa: std.mem.Allocator) void {
        gpa.free(t.key);
        gpa.free(t.ex);
    }

    fn slot(t: *const Table, key: u32) usize {
        return @as(usize, @truncate((@as(u64, key) *% 0x9e3779b97f4a7c15) >> 32)) & t.mask;
    }

    /// The token's [L][k] experts, if seen (none: that layer not seen).
    pub fn get(t: *const Table, key: u32) ?[]const u16 {
        const s = t.slot(key);
        if (t.key[s] != key) return null;
        return t.ex[s * t.L * t.k ..][0 .. t.L * t.k];
    }

    /// Remember a Log row for key (layers it did not see keep what they had).
    pub fn learn(t: *Table, key: u32, r: []const u16) void {
        const s = t.slot(key);
        const ex = t.ex[s * t.L * t.k ..][0 .. t.L * t.k];
        if (t.key[s] != key) @memset(ex, none);
        t.key[s] = key;
        for (0..t.L) |li| {
            const src = r[li * t.k ..][0..t.k];
            if (src[0] == none) continue;
            for (ex[li * t.k ..][0..t.k], src) |*d, v| d.* = v & ~cached_bit;
        }
    }
};

/// The key of a token after prev (ZINC_SPEC_ROUTE_KEY=pair), else the token's own.
pub fn keyOf(prev: u32, token: u32, pair: bool) u32 {
    if (!pair) return token;
    const h = (@as(u64, prev) << 32 | token) *% 0xff51afd7ed558ccd;
    return @truncate((h >> 29) | 1 << 31);
}

/// Recall stats (ZINC_SPEC_ROUTE_STATS=1): a guess's share of the row's CPU-layer experts.
pub const Recall = struct {
    rows: u64 = 0,
    known: u64 = 0, // rows whose token the table had
    hit: u64 = 0,
    all: u64 = 0, // experts scored (known rows, layers seen both times)

    pub fn score(s: *Recall, guess: ?[]const u16, r: []const u16, k: usize) void {
        s.rows += 1;
        const g = guess orelse return;
        s.known += 1;
        var li: usize = 0;
        while (li * k < r.len) : (li += 1) {
            const a = r[li * k ..][0..k];
            const p = g[li * k ..][0..k];
            if (a[0] == none or p[0] == none) continue;
            for (a) |v| {
                s.all += 1;
                s.hit += @intFromBool(std.mem.indexOfScalar(u16, p, v & ~cached_bit) != null);
            }
        }
    }

    /// The recall, pulled toward 1/2 by 50 experts' weight.
    pub fn estimate(s: Recall) f64 {
        return (@as(f64, @floatFromInt(s.hit)) + 25) / (@as(f64, @floatFromInt(s.all)) + 50);
    }

    pub fn pct(s: Recall) f64 {
        return if (s.all == 0) 0 else 100 * @as(f64, @floatFromInt(s.hit)) / @as(f64, @floatFromInt(s.all));
    }
};

const tt = std.testing;

test "Log rows into a Table; recall and CPU distinct" {
    const gpa = tt.allocator;
    var g = try Log.init(gpa, 2, 16, 2, 3);
    defer g.deinit(gpa);
    g.begin(null);
    g.put(0, 2, &.{ 1, 2, 2, 3 }, 2);
    g.put(1, 1, &.{ 5, 6 }, 2); // row 1 of layer 1 unseen
    try tt.expectEqual(2, g.rows);
    try tt.expectEqual(3 + 2, g.cpuDistinct(&.{ 0, 1 }));
    var t = try Table.init(gpa, 2, 2, 4);
    defer t.deinit(gpa);
    try tt.expect(t.get(7) == null);
    t.learn(7, g.row(0));
    try tt.expectEqualSlices(u16, &.{ 1, 2, 5, 6 }, t.get(7).?);
    t.learn(7, g.row(1)); // layer 1 unseen: kept
    try tt.expectEqualSlices(u16, &.{ 2, 3, 5, 6 }, t.get(7).?);
    var s: Recall = .{};
    s.score(t.get(7), g.row(0), 2); // layer 0: {1,2} vs guess {2,3}
    try tt.expectEqual(4, s.all);
    try tt.expectEqual(3, s.hit);
    g.begin(null); // cleared
    try tt.expectEqual(none, g.row(0)[0]);
    try tt.expect(keyOf(1, 2, true) != keyOf(2, 2, true) and keyOf(1, 2, false) == 2);
    // 256 experts (Qwen4's): the last one is an expert, not "unknown"
    var w = try Log.init(gpa, 1, 256, 2, 1);
    defer w.deinit(gpa);
    w.begin(null);
    w.put(0, 1, &.{ 255, 0 }, 2);
    try tt.expectEqual(2, w.cpuDistinct(&.{0}));
    var u = try Table.init(gpa, 1, 2, 4);
    defer u.deinit(gpa);
    u.learn(9, w.row(0));
    try tt.expectEqualSlices(u16, &.{ 255, 0 }, u.get(9).?);
    var r: Recall = .{};
    r.score(u.get(9), w.row(0), 2);
    try tt.expectEqual(r.all, r.hit);
}

test "a pair key equal to the empty marker reads as unseen, not heap garbage" {
    const gpa = std.testing.allocator;
    var t = try Table.init(gpa, 2, 2, 4);
    defer t.deinit(gpa);
    const ex = t.get(Table.empty) orelse return; // (null: nothing learned, equally fine)
    for (ex) |v| try std.testing.expectEqual(none, v);
}
