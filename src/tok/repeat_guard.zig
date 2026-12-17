//! Zinc's repetition guard (token level): a reply is looping when some n-gram span
//! repeats 3+ times, or the same paragraph is restated 3+ times. Wired into Session,
//! chat and the HTTP layer (harness and /v1 turns) so a looping reply stops cleanly.
//! A tool call's body is not watched (Skip), nor is a grammar-constrained reply (Session).
const std = @import("std");
const bpe = @import("bpe.zig");

pub const max_span = 128;
/// Longest period of a consecutive loop the guard catches beyond the span (3 copies kept).
pub const max_period = 2048;
/// Tokens of exact back-to-back copies before a long loop counts (and at least 4 copies).
pub const long_cover = 1500;
const hist_keep = 4 * max_period;
/// Tokens of one unclosed tool call the guard skips before it watches again.
pub const max_skipped = 4096;

/// Note appended when a reply is stopped for looping (harness-only).
pub const loop_note = "\n\n[Stopped: the reply was repeating itself.]";

/// Note appended once when the agent loop stops a doom-looping turn.
pub const doom_note = "\n\n[Stopped: the same tool call kept failing in a loop. Try a different approach.]";

/// A span the guard does not watch, its open token to its close: a tool call's body
/// (arrays of like objects, repeated edits) is repetitive by nature, and must stay whole.
pub const Skip = struct { open: u32, close: u32 };

/// `<tool_call>` .. `</tool_call>` in `tok`, when it has both as tokens.
pub fn toolSpan(tok: *const bpe.Tokenizer) ?Skip {
    return .{ .open = tok.special_to_id.get("<tool_call>") orelse return null, .close = tok.special_to_id.get("</tool_call>") orelse return null };
}

pub const Guard = struct {
    /// n-gram length watched for a loop (windows of this many tokens).
    n: usize = 16,
    span: std.ArrayList(u32) = .empty,
    grams: std.AutoHashMapUnmanaged(u64, void) = .empty,
    /// Not watched: from `skip.open` through `skip.close`.
    skip: ?Skip = null,
    inside: bool = false,
    skipped: usize = 0,
    /// Recent tokens (3 * max_period at least) and where each n-gram last ended, for loops
    /// whose period is too long for the span: `base` is the absolute index of hist[0].
    hist: std.ArrayList(u32) = .empty,
    base: u64 = 0,
    last: std.AutoHashMapUnmanaged(u64, u64) = .empty,

    pub fn init(alloc: std.mem.Allocator, n: usize) !Guard {
        var g: Guard = .{ .n = if (n == 0) 16 else n };
        try g.span.ensureTotalCapacity(alloc, max_span);
        return g;
    }

    pub fn deinit(g: *Guard, alloc: std.mem.Allocator) void {
        g.span.deinit(alloc);
        g.grams.deinit(alloc);
        g.hist.deinit(alloc);
        g.last.deinit(alloc);
    }

    /// Feed one generated token; true when a span of n tokens has now repeated 3+ times.
    pub fn feed(g: *Guard, alloc: std.mem.Allocator, id: u32) !bool {
        if (g.skip) |s| {
            if (g.inside or id == s.open) {
                g.inside = id != s.close;
                // a body that never closes is not skipped for ever: past the cap, watch again
                g.skipped = if (g.inside) g.skipped + 1 else 0;
                if (g.skipped > max_skipped) {
                    g.inside = false;
                    g.skipped = 0;
                    g.span.clearRetainingCapacity();
                }
                return false;
            }
        }
        if (try g.feedSpan(alloc, id)) return true;
        return g.longLoop(alloc, id);
    }

    /// A runaway block longer than the span can see: the last n tokens were last seen P back
    /// (P past what the span covers), and the tokens before them repeat P back, copy after copy,
    /// for at least `long_cover` tokens and at least 4 copies. Fewer is ordinary code (three
    /// identical test bodies, a config block the user asked to repeat), never cut. Compared
    /// token by token, so a hash collision cannot stop a reply.
    fn longLoop(g: *Guard, alloc: std.mem.Allocator, id: u32) !bool {
        if (g.hist.items.len >= 2 * hist_keep) {
            std.mem.copyForwards(u32, g.hist.items, g.hist.items[hist_keep..]);
            g.hist.shrinkRetainingCapacity(g.hist.items.len - hist_keep);
            g.base += hist_keep;
            g.last.clearRetainingCapacity(); // every entry is a window old: forget them
        }
        try g.hist.append(alloc, id);
        const h = g.hist.items;
        if (h.len < g.n) return false;
        const end = g.base + h.len;
        const gop = try g.last.getOrPut(alloc, hash(h[h.len - g.n ..]));
        const prev = if (gop.found_existing) gop.value_ptr.* else 0;
        gop.value_ptr.* = end;
        if (!gop.found_existing) return false;
        const p: usize = @intCast(end - prev);
        if (p <= (max_span - g.n) / 2 or p > max_period) return false;
        const cover = @max(long_cover, 4 * p);
        if (h.len < cover) return false;
        for (0..cover - p) |j| if (h[h.len - 1 - j] != h[h.len - 1 - j - p]) return false;
        return true;
    }

    fn feedSpan(g: *Guard, alloc: std.mem.Allocator, id: u32) !bool {
        if (g.span.items.len >= max_span) g.span.replaceRangeAssumeCapacity(0, 1, &.{});
        try g.span.append(alloc, id);
        if (g.span.items.len < g.n) return false;
        const h = hash(g.span.items[g.span.items.len - g.n ..]);
        if (g.grams.get(h)) |_| {
            // count occurrences of this gram in the recent span
            const tail = g.span.items[g.span.items.len - g.n ..];
            var seen: usize = 0;
            var i: usize = 0;
            while (i + g.n <= g.span.items.len) : (i += 1) {
                // compare the token windows themselves, not only hashes: a hash
                // collision must not cut repetitive-but-distinct code/JSON
                if (std.mem.eql(u32, g.span.items[i..][0..g.n], tail)) seen += 1;
            }
            if (seen >= 3) return true;
        } else try g.grams.put(alloc, h, {});
        return false;
    }

    fn hash(gram: []const u32) u64 {
        var h: u64 = 0x9e3779b97f4a7c15;
        for (gram) |t| {
            h ^= @as(u64, t) +% 0x9e3779b97f4a7c15 +% (h << 6) +% (h >> 2);
        }
        return h;
    }
};

/// Paragraphs (blank-line separated) of normalized text, repeated 3+ times.
pub fn restatedParagraph(text: []const u8) bool {
    var norm = std.ArrayList(u8).empty;
    defer norm.deinit(std.heap.page_allocator);
    // normalize: lowercase, collapse whitespace
    var prev_space = true;
    for (text) |c| {
        const lc: u8 = if (c >= 'A' and c <= 'Z') c + 32 else c;
        if (lc == ' ' or lc == '\t' or lc == '\r') {
            if (!prev_space) {
                norm.append(std.heap.page_allocator, ' ') catch return false;
                prev_space = true;
            }
        } else {
            norm.append(std.heap.page_allocator, lc) catch return false;
            prev_space = false;
        }
    }
    var paras: std.StringHashMapUnmanaged(usize) = .empty;
    defer paras.deinit(std.heap.page_allocator);
    var it = std.mem.splitSequence(u8, norm.items, "\n\n");
    while (it.next()) |p| {
        const q = std.mem.trim(u8, p, " \n");
        if (q.len < 40) continue;
        const g = paras.getOrPutContext(std.heap.page_allocator, q, std.hash_map.StringContext{}) catch return false;
        if (!g.found_existing) g.value_ptr.* = 0;
        g.value_ptr.* += 1;
        if (g.value_ptr.* >= 3) return true;
    }
    return false;
}

test "span repeats three times trip the guard; ordinary text does not" {
    const a = std.testing.allocator;
    var g = try Guard.init(a, 4);
    defer g.deinit(a);
    const seq = [_]u32{ 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4 };
    var hit = false;
    for (seq) |t| hit = try g.feed(a, t);
    try std.testing.expect(hit);

    var g2 = try Guard.init(a, 4);
    defer g2.deinit(a);
    hit = false;
    for ([_]u32{ 5, 6, 7, 8, 9, 10, 11, 12, 5, 6, 7, 13 }) |t| hit = try g2.feed(a, t);
    try std.testing.expect(!hit);
}

test "hash is wrapping shift, not saturating: same windows still match, distinct windows do not collide by saturation" {
    // a saturating <<| would collapse large hashes; the guard must still find the
    // true token-window repeats (compared as tokens, not hashes) and skip others
    const a = std.testing.allocator;
    var g = try Guard.init(a, 4);
    defer g.deinit(a);
    const seq = [_]u32{ 0xffffffff, 0xfffffffe, 0xfffffffd, 0x12345678, 0xffffffff, 0xfffffffe, 0xfffffffd, 0x12345678, 0xffffffff, 0xfffffffe, 0xfffffffd, 0x12345678 };
    var hit = false;
    for (seq) |t| hit = try g.feed(a, t);
    try std.testing.expect(hit);
}

test "a paragraph restated three times is caught; distinct text is not" {
    const p = "the quick brown fox jumps over the lazy dog repeatedly";
    const text = try std.fmt.allocPrint(std.testing.allocator, "{s}\n\n{s}\n\n{s}\n", .{ p, p, p });
    defer std.testing.allocator.free(text);
    try std.testing.expect(restatedParagraph(text));
    try std.testing.expect(!restatedParagraph("one distinct paragraph of some length here.\n\nanother distinct paragraph follows it.\n"));
}

test "a tool call's body is not watched; the text after it is" {
    const a = std.testing.allocator;
    const open = 900;
    const close = 901;
    var obj: [24]u32 = undefined; // one 24-token object, repeated six times
    for (&obj, 0..) |*t, i| t.* = @intCast(i + 10);
    var g = try Guard.init(a, 0);
    defer g.deinit(a);
    g.skip = .{ .open = open, .close = close };
    try std.testing.expect(!try g.feed(a, open));
    for (0..6) |_| for (obj) |t| try std.testing.expect(!try g.feed(a, t));
    try std.testing.expect(!try g.feed(a, close));
    try std.testing.expect(!g.inside);
    // the same six objects as plain text trip it
    var hit = false;
    for (0..6) |_| for (obj) |t| {
        hit = hit or try g.feed(a, t);
    };
    try std.testing.expect(hit);
    // a guard with no span to skip trips inside a tool call too
    var plain = try Guard.init(a, 0);
    defer plain.deinit(a);
    hit = false;
    for (0..6) |_| for (obj) |t| {
        hit = hit or try plain.feed(a, t);
    };
    try std.testing.expect(hit);
}

fn feedAll(a: std.mem.Allocator, g: *Guard, ids: []const u32) !?usize {
    for (ids, 0..) |t, i| if (try g.feed(a, t)) return i;
    return null;
}

fn blockSeq(a: std.mem.Allocator, len: usize, copies: usize, seq: *std.ArrayList(u32)) !void {
    var block: std.ArrayList(u32) = .empty;
    defer block.deinit(a);
    for (0..len) |i| try block.append(a, @intCast(1000 + (i * 7919) % 4001));
    for (0..copies) |_| try seq.appendSlice(a, block.items);
}

test "a long block repeated back to back: 10 copies of 60 tokens pass, 30 stop" {
    const a = std.testing.allocator;
    for ([_]struct { len: usize, copies: usize, stop: bool }{
        .{ .len = 60, .copies = 10, .stop = false },
        .{ .len = 60, .copies = 30, .stop = true },
        .{ .len = 1000, .copies = 3, .stop = false },
        .{ .len = 400, .copies = 12, .stop = true },
        .{ .len = 300, .copies = 4, .stop = false },
        .{ .len = 300, .copies = 6, .stop = true },
    }) |c| {
        var g = try Guard.init(a, 16);
        defer g.deinit(a);
        var seq: std.ArrayList(u32) = .empty;
        defer seq.deinit(a);
        try blockSeq(a, c.len, c.copies, &seq);
        try std.testing.expectEqual(c.stop, (try feedAll(a, &g, seq.items)) != null);
    }
}

test "a 100K-token reply keeps the guard small" {
    const a = std.testing.allocator;
    var g = try Guard.init(a, 16);
    defer g.deinit(a);
    var rng = std.Random.DefaultPrng.init(3);
    for (0..100_000) |_| _ = try g.feed(a, rng.random().int(u32));
    try std.testing.expect(g.hist.items.len < 3 * hist_keep);
    try std.testing.expect(g.last.count() < 3 * hist_keep);
}

test "real-looking code, a table and a list do not trip the long-loop check" {
    const a = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(5);
    const r = rng.random();
    var g = try Guard.init(a, 16);
    defer g.deinit(a);
    var seq: std.ArrayList(u32) = .empty;
    defer seq.deinit(a);
    // 300 table rows sharing 8 tokens of markup, a list of 200 items that share a 6-token
    // prefix, and 40 functions of one shape (12 shared tokens) with new bodies
    for (0..300) |_| {
        try seq.appendSlice(a, &.{ 1, 2, 3, 4, 5, 6, 7, 8 });
        for (0..12) |_| try seq.append(a, r.uintLessThan(u32, 5000) + 200);
    }
    for (0..200) |_| {
        try seq.appendSlice(a, &.{ 50, 51, 52, 53, 54, 55 });
        for (0..8) |_| try seq.append(a, r.uintLessThan(u32, 5000) + 200);
    }
    for (0..40) |_| {
        try seq.appendSlice(a, &.{ 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71 });
        for (0..60) |_| try seq.append(a, r.uintLessThan(u32, 5000) + 200);
    }
    try std.testing.expectEqual(@as(?usize, null), try feedAll(a, &g, seq.items));
}

test "an unclosed tool call is skipped only so long" {
    const a = std.testing.allocator;
    var g = try Guard.init(a, 4);
    defer g.deinit(a);
    g.skip = .{ .open = 900, .close = 901 };
    var hit = false;
    _ = try g.feed(a, 900);
    for (0..max_skipped + 40) |i| hit = (try g.feed(a, @intCast(1 + i % 4))) or hit;
    try std.testing.expect(hit);
}
