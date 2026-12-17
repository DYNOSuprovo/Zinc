//! What of a page the model gets: sections at headings, the ones most relevant to a query
//! (BM25) within a byte budget, in page order, and an outline of the rest to ask for by number.
const std = @import("std");
const bm25 = @import("bm25.zig");
const reader = @import("reader.zig");

pub const Section = struct { heading: []const u8, body: []const u8, cont: bool = false }; // cont: the rest of the one before

/// Sections at headings; long ones split near `max` bytes at block, then sentence, bounds.
pub fn sections(a: std.mem.Allocator, blocks: []const reader.Block, max: usize) ![]Section {
    var out: std.ArrayList(Section) = .empty;
    var heading: []const u8 = "";
    var body: std.ArrayList(u8) = .empty;
    var cont = false;
    for (blocks) |b| {
        if (b.kind == .heading) {
            if (body.items.len == 0 and heading.len > 0 and heading.len + b.text.len < 120) {
                heading = try std.fmt.allocPrint(a, "{s} \u{203a} {s}", .{ heading, b.text });
                continue;
            }
            try close(a, &out, heading, &body, cont);
            heading = b.text;
            cont = false;
            continue;
        }
        var one: std.ArrayList(u8) = .empty;
        try reader.render(a, &one, b);
        var rest: []const u8 = one.items;
        while (rest.len > 0) {
            if (body.items.len > 0 and body.items.len + rest.len + 1 > max) {
                try close(a, &out, heading, &body, cont);
                cont = true;
            }
            const n = if (rest.len > max) cut(rest, max) else rest.len;
            if (body.items.len > 0) try body.append(a, '\n');
            try body.appendSlice(a, std.mem.trimEnd(u8, rest[0..n], " "));
            rest = std.mem.trimStart(u8, rest[n..], " ");
        }
    }
    if (body.items.len > 0 or heading.len > 0) try close(a, &out, heading, &body, cont);
    return out.items;
}

fn close(a: std.mem.Allocator, out: *std.ArrayList(Section), heading: []const u8, body: *std.ArrayList(u8), cont: bool) !void {
    if (body.items.len == 0 and heading.len == 0) return;
    try out.append(a, .{ .heading = heading, .body = try a.dupe(u8, body.items), .cont = cont });
    body.clearRetainingCapacity();
}

/// Where to cut `s` to at most `max` bytes: after a sentence, else a space, else a UTF-8 bound.
fn cut(s: []const u8, max: usize) usize {
    if (s.len <= max) return s.len;
    const w = s[0..max];
    if (std.mem.lastIndexOf(u8, w, "\n")) |i| if (i > max / 2) return i + 1;
    if (std.mem.lastIndexOf(u8, w, ". ")) |i| if (i > max / 2) return i + 1;
    if (std.mem.lastIndexOfScalar(u8, w, ' ')) |i| if (i > max / 2) return i + 1;
    var n = max;
    while (n > 0 and (s[n] & 0xC0) == 0x80) n -= 1;
    return if (n == 0) max else n; // a run of continuation bytes (not UTF-8): cut anyway, never 0
}

test "cut always makes progress, even on bytes that are not UTF-8 (tools2 #7 #8)" {
    const junk: [2000]u8 = @splat(0x80);
    try std.testing.expectEqual(@as(usize, 1500), cut(&junk, 1500));
}

pub const Pick = struct {
    text: []const u8, // "§n heading\nbody" blocks
    shown: []const usize, // section numbers, from 1
    rest: []const u8 = "", // "§2 Intro, §5 Results, …" of those not shown
    total: usize,
    matched: bool = false, // chosen by the query (else from the top)
};

/// The sections for `query` within `budget` bytes, or those from section `from` (1-based) on.
pub fn pick(a: std.mem.Allocator, secs: []const Section, query: []const u8, from: ?usize, budget: usize) !Pick {
    const take = try a.alloc(usize, secs.len); // bytes of each shown (0: not)
    @memset(take, 0);
    var left = budget;
    var matched = false;
    if (from) |f| {
        const first = @min(f -| 1, secs.len -| 1);
        var i = first;
        while (i < secs.len and left > 0) : (i += 1) {
            if (cost(secs[i]) > left and i != first) break;
            take[i] = @min(cost(secs[i]), left);
            left -|= take[i];
        }
    } else if (sum(secs) <= budget) {
        for (secs, take) |s, *t| t.* = cost(s);
    } else blk: {
        const chunks = try a.alloc(bm25.Chunk, secs.len);
        for (secs, chunks, 0..) |s, *c, i| c.* = .{ .doc = s.heading, .text = try std.fmt.allocPrint(a, "{s}\n{s}", .{ s.heading, s.body }), .line = i };
        const top = if (query.len > 0) try bm25.search(a, chunks, query, secs.len) else chunks[0..0];
        if (top.len == 0) { // no query, or nothing matches: from the top
            for (secs, take) |s, *t| {
                if (left < 200) break;
                t.* = @min(cost(s), left);
                left -= t.*;
            }
            break :blk;
        }
        matched = true;
        if (secs.len > 0) { // the lead, for context
            take[0] = @min(cost(secs[0]), budget / 4);
            left -= take[0];
        }
        for (top) |c| {
            if (left < 200) break;
            const i = c.line;
            if (take[i] > 0) continue;
            const want = cost(secs[i]);
            if (want <= left or nothing(take, 0)) {
                take[i] = @min(want, left);
                left -= take[i];
            }
        }
    }
    var out: std.ArrayList(u8) = .empty;
    var shown: std.ArrayList(usize) = .empty;
    var rest: std.ArrayList(u8) = .empty;
    var listed: usize = 0;
    for (secs, take, 1..) |s, t, n| {
        if (t == 0) {
            if (listed < 12) {
                if (rest.items.len > 0) try rest.appendSlice(a, ", ");
                try rest.print(a, "\u{a7}{d}", .{n});
                if (s.cont) try rest.appendSlice(a, " (cont.)") else if (s.heading.len > 0) {
                    const h = std.mem.trimEnd(u8, s.heading[0..cut(s.heading, 48)], " ,;:(");
                    try rest.print(a, " {s}{s}", .{ h, if (h.len < s.heading.len) "\u{2026}" else "" });
                }
            }
            listed += 1;
            continue;
        }
        try shown.append(a, n);
        if (out.items.len > 0) try out.appendSlice(a, "\n\n");
        try out.print(a, "\u{a7}{d}", .{n});
        if (s.heading.len > 0) try out.print(a, " {s}", .{s.heading});
        if (s.cont) try out.appendSlice(a, " (cont.)");
        try out.append(a, '\n');
        const room = t -| (s.heading.len + 8);
        const n_body = cut(s.body, room);
        try out.appendSlice(a, s.body[0..n_body]);
        if (n_body < s.body.len) try out.appendSlice(a, " \u{2026}");
    }
    if (listed > 12) try rest.print(a, " and {d} more", .{listed - 12});
    return .{ .text = out.items, .shown = shown.items, .rest = rest.items, .total = secs.len, .matched = matched };
}

fn cost(s: Section) usize {
    return s.heading.len + s.body.len + 8;
}

fn sum(secs: []const Section) usize {
    var n: usize = 0;
    for (secs) |s| n += cost(s);
    return n;
}

fn nothing(take: []const usize, except: usize) bool {
    for (take, 0..) |t, i| if (i != except and t > 0) return false;
    return true;
}

test "sections at headings, long text split, the relevant one picked" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var blocks: std.ArrayList(reader.Block) = .empty;
    try blocks.append(a, .{ .kind = .para, .text = "A paper about agents that use computers." });
    for ([_][]const u8{ "Introduction", "Method", "Results", "Related work" }) |h| {
        try blocks.append(a, .{ .kind = .heading, .level = 2, .text = h });
        for (0..12) |_| try blocks.append(a, .{ .kind = .para, .text = "Filler sentence about nothing in particular, repeated to take room." });
        if (std.mem.eql(u8, h, "Results")) try blocks.append(a, .{ .kind = .para, .text = "Success on OSWorld rose to 60.1 percent." });
    }
    const secs = try sections(a, blocks.items, 1200);
    try std.testing.expect(secs.len >= 5);
    try std.testing.expectEqualStrings("", secs[0].heading);
    const p = try pick(a, secs, "OSWorld success rate", null, 1500);
    try std.testing.expectEqual(@as(usize, 1), p.shown[0]); // the lead
    try std.testing.expect(std.mem.indexOf(u8, p.text, "60.1 percent") != null);
    try std.testing.expect(std.mem.indexOf(u8, p.text, "Results") != null);
    try std.testing.expect(std.mem.indexOf(u8, p.rest, "\u{a7}2 Introduction") != null);
    // without a query: from the top; section=N: that one
    const top = try pick(a, secs, "", null, 1500);
    try std.testing.expectEqual(@as(usize, 1), top.shown[0]);
    try std.testing.expect(std.mem.indexOf(u8, top.text, "60.1") == null);
    const s4 = try pick(a, secs, "", 3, 1500);
    try std.testing.expectEqual(@as(usize, 3), s4.shown[0]);
    // a small page comes whole
    const whole = try pick(a, secs[0..1], "x", null, 1500);
    try std.testing.expectEqualStrings("\u{a7}1\nA paper about agents that use computers.", whole.text);
    try std.testing.expectEqual(@as(usize, 7), cut("aaaaaa. bbbbbbbb", 10));
}
