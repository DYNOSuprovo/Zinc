//! PDF text for common files: Flate streams (object streams too), pages in order, the text
//! operators, ToUnicode CMaps found through the fonts' names. Scans, Type3 fonts and other
//! filters give little text: the caller then tries pdftotext.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const zipr = @import("zipr.zig");

const max_stream = 64 << 20;
const max_total = 256 << 20; // all streams of one file, inflated
const max_cmap = 1 << 18; // entries one ToUnicode map writes
const max_cmap_file = 1 << 20; // and all of a file's maps
const max_content = 64 << 20; // content stream bytes parsed per file
const Obj = struct { dict: []const u8, stream: ?[]const u8 = null };
const CMap = struct { width: usize = 1, map: std.AutoHashMapUnmanaged(u32, []const u8) = .empty };
/// Font dicts read and ToUnicode maps parsed (by object number), entries written so far.
const Fonts = struct { read: std.AutoHashMapUnmanaged(u32, void) = .empty, maps: std.AutoHashMapUnmanaged(u32, *CMap) = .empty, work: usize = 0 };

pub fn text(a: std.mem.Allocator, data: []const u8) ![]const u8 {
    return textLimited(a, data, max_total);
}

pub fn textLimited(a: std.mem.Allocator, data: []const u8, limit: usize) ![]const u8 {
    const strict = limit < max_total;
    var objs: std.AutoHashMapUnmanaged(u32, Obj) = .empty;
    try readObjects(a, data, &objs, @min(max_total, limit), strict);
    // fonts by resource name -> their ToUnicode map
    var cmaps: std.StringHashMapUnmanaged(*CMap) = .empty;
    var fonts: Fonts = .{};
    var it = objs.iterator();
    while (it.next()) |kv| try fontNames(a, &objs, kv.value_ptr.dict, &cmaps, &fonts);
    var out: std.ArrayList(u8) = .empty;
    var pages: std.ArrayList(u32) = .empty;
    var seen: std.AutoHashMapUnmanaged(u32, void) = .empty;
    if (rootPages(&objs)) |root| try kids(a, &objs, root, &pages, &seen, 0);
    const content_cap = @min(max_content, limit);
    var spent: usize = 0; // one stream listed many times was parsed each time
    for (pages.items) |p| {
        const d = (objs.get(p) orelse continue).dict;
        const at = std.mem.indexOf(u8, d, "/Contents") orelse continue;
        var refs: std.ArrayList(u32) = .empty;
        try parseRefs(a, d[at + 9 ..], &refs, true);
        for (refs.items) |r| if (objs.get(r)) |o| if (o.stream) |s| {
            spent += s.len;
            if (spent > content_cap) return if (strict) error.TooLarge else out.items;
            try content(a, s, &cmaps, &out, if (strict) limit else max_total);
        };
        try newline(a, &out);
        try out.appendSlice(a, "\n");
        if (strict and out.items.len > limit) return error.TooLarge;
    }
    return out.items;
}

fn readObjects(a: std.mem.Allocator, data: []const u8, objs: *std.AutoHashMapUnmanaged(u32, Obj), total_cap: usize, strict: bool) !void {
    var i: usize = 0;
    var budget: usize = total_cap;
    while (std.mem.indexOfPos(u8, data, i, " obj")) |at| {
        i = at + 4;
        const num = numBefore(data, at) orelse continue;
        const end = std.mem.indexOfPos(u8, data, i, "endobj") orelse data.len;
        const body = data[i..end];
        i = end; // each byte scanned once: unclosed objects were quadratic
        var o: Obj = .{ .dict = body };
        if (std.mem.indexOf(u8, body, "stream")) |s| if (std.mem.lastIndexOf(u8, body, "endstream")) |e| if (e > s) {
            var b = s + 6;
            if (b < body.len and body[b] == '\r') b += 1;
            if (b < body.len and body[b] == '\n') b += 1;
            o.dict = body[0..s];
            o.stream = try decode(a, o.dict, body[b..e], &budget, strict);
        };
        if (o.stream) |s| if (has(o.dict, "/ObjStm")) {
            try objStream(o.dict, s, objs, a);
            continue;
        };
        try objs.put(a, num, o);
    }
}

/// "12 0" before " obj": the object number.
fn numBefore(d: []const u8, at: usize) ?u32 {
    var j = at;
    while (j > 0 and std.ascii.isDigit(d[j - 1])) j -= 1; // generation
    if (j == at or j == 0 or d[j - 1] != ' ') return null;
    const e = j - 1;
    var s = e;
    while (s > 0 and std.ascii.isDigit(d[s - 1])) s -= 1;
    if (s == e) return null;
    return std.fmt.parseInt(u32, d[s..e], 10) catch null;
}

fn has(d: []const u8, s: []const u8) bool {
    return std.mem.indexOf(u8, d, s) != null;
}

fn decode(a: std.mem.Allocator, dict: []const u8, raw: []const u8, budget: *usize, strict: bool) !?[]const u8 {
    if (!has(dict, "/Filter")) return std.mem.trimEnd(u8, raw, "\r\n");
    if (!has(dict, "/FlateDecode") or has(dict, "/DecodeParms")) return null; // predictors: images, xref streams
    const out = zipr.inflate(a, raw, .zlib, @min(max_stream, budget.*)) catch |e| { // untrimmed: the Adler-32 may end in \n or \r
        if (e == error.TooLarge) budget.* -|= @min(max_stream, budget.*); // bombs are charged too
        if (strict and e == error.TooLarge) return error.TooLarge;
        return null;
    };
    budget.* -= out.len;
    return out;
}

fn objStream(dict: []const u8, s: []const u8, objs: *std.AutoHashMapUnmanaged(u32, Obj), a: std.mem.Allocator) !void {
    const n = intAfter(dict, "/N") orelse return;
    const first = intAfter(dict, "/First") orelse return;
    if (first > s.len) return;
    var tok = std.mem.tokenizeAny(u8, s[0..first], " \r\n\t");
    var nums: std.ArrayList([2]usize) = .empty;
    for (0..n) |_| {
        const num = std.fmt.parseInt(u32, tok.next() orelse break, 10) catch break;
        const off = std.fmt.parseInt(usize, tok.next() orelse break, 10) catch break;
        if (off > s.len - first) break; // first + off below cannot overflow
        if (nums.items.len > 0 and off < nums.items[nums.items.len - 1][1]) break; // offsets only grow: slices stay disjoint
        try nums.append(a, .{ num, off });
    }
    for (nums.items, 0..) |x, k| {
        const b = first + x[1];
        const e = if (k + 1 < nums.items.len) first + nums.items[k + 1][1] else s.len;
        if (b <= e and e <= s.len) try objs.put(a, @intCast(x[0]), .{ .dict = s[b..e] });
    }
}

fn intAfter(d: []const u8, key: []const u8) ?usize {
    var i: usize = 0;
    while (std.mem.indexOfPos(u8, d, i, key)) |at| {
        i = at + key.len;
        if (i < d.len and std.ascii.isAlphabetic(d[i])) continue; // /N vs /Names
        const rest = std.mem.trimStart(u8, d[i..], " \r\n\t");
        var e: usize = 0;
        while (e < rest.len and std.ascii.isDigit(rest[e])) e += 1;
        return std.fmt.parseInt(usize, rest[0..e], 10) catch null;
    }
    return null;
}

/// "N 0 R" references at the start of `s` (one, or an array when `array`).
fn parseRefs(a: std.mem.Allocator, s: []const u8, out: *std.ArrayList(u32), array: bool) !void {
    const t = std.mem.trimStart(u8, s, " \r\n\t");
    const in_arr = array and t.len > 0 and t[0] == '[';
    const body = if (in_arr) t[1 .. std.mem.indexOfScalar(u8, t, ']') orelse t.len] else t;
    var tok = std.mem.tokenizeAny(u8, body, " \r\n\t/[]<>");
    while (tok.next()) |x| {
        const n = std.fmt.parseInt(u32, x, 10) catch break;
        _ = tok.next() orelse break;
        const r = tok.next() orelse break;
        if (!std.mem.eql(u8, r, "R")) break;
        try out.append(a, n);
        if (!in_arr) break;
    }
}

fn rootPages(objs: *std.AutoHashMapUnmanaged(u32, Obj)) ?u32 {
    var it = objs.iterator();
    while (it.next()) |kv| {
        const d = kv.value_ptr.dict;
        if (!has(d, "/Catalog")) continue;
        const at = std.mem.indexOf(u8, d, "/Pages") orelse continue;
        var buf: [1]u32 = undefined;
        var l: std.ArrayList(u32) = .initBuffer(&buf);
        parseRefs(undefined, d[at + 6 ..], &l, false) catch {};
        if (l.items.len == 1) return l.items[0];
    }
    return null;
}

fn kids(a: std.mem.Allocator, objs: *std.AutoHashMapUnmanaged(u32, Obj), n: u32, out: *std.ArrayList(u32), seen: *std.AutoHashMapUnmanaged(u32, void), depth: usize) !void {
    if (depth > 32 or seen.contains(n) or out.items.len > 100_000) return;
    try seen.put(a, n, {});
    const d = (objs.get(n) orelse return).dict;
    const at = std.mem.indexOf(u8, d, "/Kids") orelse return out.append(a, n);
    var refs: std.ArrayList(u32) = .empty;
    try parseRefs(a, d[at + 5 ..], &refs, true);
    for (refs.items) |r| try kids(a, objs, r, out, seen, depth + 1);
}

/// "/Font << /F1 5 0 R ... >>" (or "/Font 9 0 R"): each name's ToUnicode map.
fn fontNames(a: std.mem.Allocator, objs: *std.AutoHashMapUnmanaged(u32, Obj), d: []const u8, cmaps: *std.StringHashMapUnmanaged(*CMap), fonts: *Fonts) !void {
    var i: usize = 0;
    while (std.mem.indexOfPos(u8, d, i, "/Font")) |at| {
        i = at + 5;
        var rest = std.mem.trimStart(u8, d[i..], " \r\n\t");
        if (!std.mem.startsWith(u8, rest, "<<")) {
            var one: std.ArrayList(u32) = .empty;
            try parseRefs(a, rest, &one, false);
            if (one.items.len == 0) continue;
            if ((try fonts.read.getOrPut(a, one.items[0])).found_existing) continue; // read once
            rest = std.mem.trimStart(u8, (objs.get(one.items[0]) orelse continue).dict, " \r\n\t");
            if (!std.mem.startsWith(u8, rest, "<<")) continue;
        }
        const close = std.mem.indexOf(u8, rest, ">>") orelse continue;
        var tok = std.mem.tokenizeAny(u8, rest[2..close], " \r\n\t");
        while (tok.next()) |name| {
            if (name.len < 2 or name[0] != '/') break;
            const num = std.fmt.parseInt(u32, tok.next() orelse break, 10) catch break;
            _ = tok.next();
            _ = tok.next();
            if (cmaps.contains(name[1..])) continue;
            const f = (objs.get(num) orelse continue).dict;
            const tu = std.mem.indexOf(u8, f, "/ToUnicode") orelse continue;
            var r: std.ArrayList(u32) = .empty;
            try parseRefs(a, f[tu + 10 ..], &r, false);
            if (r.items.len == 0) continue;
            // one map named by many fonts was parsed for each name
            const got = try fonts.maps.getOrPut(a, r.items[0]);
            if (!got.found_existing) {
                const s = (objs.get(r.items[0]) orelse {
                    _ = fonts.maps.remove(r.items[0]);
                    continue;
                }).stream orelse {
                    _ = fonts.maps.remove(r.items[0]);
                    continue;
                };
                got.value_ptr.* = try a.create(CMap);
                got.value_ptr.*.* = try parseCMap(a, s, &fonts.work);
            }
            try cmaps.put(a, name[1..], got.value_ptr.*);
        }
    }
}

fn hexVal(a: std.mem.Allocator, h: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    var hi: ?u8 = null;
    for (h) |c| {
        const v = std.fmt.charToDigit(c, 16) catch continue;
        if (hi) |x| {
            try out.append(a, x * 16 + v);
            hi = null;
        } else hi = v;
    }
    if (hi) |x| try out.append(a, x * 16);
    return out.items;
}

fn code(b: []const u8) u32 {
    var v: u32 = 0;
    for (b[0..@min(b.len, 4)]) |x| v = v << 8 | x;
    return v;
}

/// UTF-16BE -> UTF-8.
fn utf16(a: std.mem.Allocator, b: []const u8) ![]const u8 {
    var u: std.ArrayList(u16) = .empty;
    var i: usize = 0;
    while (i + 1 < b.len) : (i += 2) try u.append(a, std.mem.readInt(u16, b[i..][0..2], .big));
    return std.unicode.utf16LeToUtf8Alloc(a, u.items) catch "";
}

fn parseCMap(a: std.mem.Allocator, s: []const u8, file_work: *usize) !CMap {
    var m: CMap = .{};
    if (std.mem.indexOf(u8, s, "begincodespacerange")) |at| {
        const lt = std.mem.indexOfScalarPos(u8, s, at, '<') orelse 0;
        const gt = std.mem.indexOfScalarPos(u8, s, lt, '>') orelse lt;
        m.width = @max(1, (gt - lt) / 2);
    }
    var hexes: std.ArrayList([]const u8) = .empty;
    var i: usize = 0;
    var mode: enum { none, char, range } = .none;
    var work: usize = 0; // entries written: ranges of 65536 repeated were a hang
    defer file_work.* += work;
    const cap = @min(max_cmap, max_cmap_file -| file_work.*);
    while (i < s.len and work < cap) : (i += 1) {
        if (std.mem.startsWith(u8, s[i..], "beginbfchar")) mode = .char else if (std.mem.startsWith(u8, s[i..], "beginbfrange")) mode = .range else if (std.mem.startsWith(u8, s[i..], "endbf")) {
            mode = .none;
            hexes.clearRetainingCapacity();
        }
        if (mode == .none or (s[i] != '<' and s[i] != '[')) continue;
        if (s[i] == '[') { // <lo> <hi> [<d> <d> ...]
            const close = std.mem.indexOfScalarPos(u8, s, i, ']') orelse break;
            if (hexes.items.len >= 2) {
                const lo = code(try hexVal(a, hexes.items[0]));
                var k: u32 = 0;
                var j = i;
                while (std.mem.indexOfScalarPos(u8, s[0..close], j, '<')) |o| : ({
                    k +%= 1;
                    work += 1;
                }) {
                    if (work >= cap) break; // one array of millions of <..> was not counted
                    const c = std.mem.indexOfScalarPos(u8, s, o, '>') orelse break;
                    try m.map.put(a, lo +% k, try utf16(a, try hexVal(a, s[o + 1 .. c])));
                    j = c;
                }
            }
            hexes.clearRetainingCapacity();
            i = close;
            continue;
        }
        const c = std.mem.indexOfScalarPos(u8, s, i, '>') orelse break;
        try hexes.append(a, s[i + 1 .. c]);
        i = c;
        if (mode == .char and hexes.items.len == 2) {
            work += 1;
            try m.map.put(a, code(try hexVal(a, hexes.items[0])), try utf16(a, try hexVal(a, hexes.items[1])));
            hexes.clearRetainingCapacity();
        } else if (mode == .range and hexes.items.len == 3) {
            const lo = code(try hexVal(a, hexes.items[0]));
            const hi = code(try hexVal(a, hexes.items[1]));
            var dst = try hexVal(a, hexes.items[2]);
            if (dst.len > 64) { // no real map has such a value; each entry would copy it
                hexes.clearRetainingCapacity();
                continue;
            }
            var k: u32 = 0;
            while (@as(u64, lo) + k <= hi and k < 65536 and work < cap) : ({
                k += 1;
                work += 1 + dst.len / 2;
            }) {
                try m.map.put(a, lo + k, try utf16(a, dst));
                if (dst.len > 0) dst = try a.dupe(u8, dst);
                if (dst.len > 0) dst[dst.len - 1] +%= 1;
            }
            hexes.clearRetainingCapacity();
        }
    }
    return m;
}

const Op = union(enum) { num: f32, str: []const u8, name: []const u8, arr: []const Op };

fn newline(a: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
    if (out.items.len > 0 and out.items[out.items.len - 1] != '\n') try out.append(a, '\n');
}

fn space(a: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
    if (out.items.len > 0 and !std.ascii.isWhitespace(out.items[out.items.len - 1])) try out.append(a, ' ');
}

fn show(a: std.mem.Allocator, b: []const u8, m: ?*CMap, out: *std.ArrayList(u8)) !void {
    if (m) |c| {
        var i: usize = 0;
        while (i + c.width <= b.len) : (i += c.width) if (c.map.get(code(b[i..][0..c.width]))) |u| {
            if (out.items.len > max_total) return error.TooLarge; // one string must not outgrow the file's budget
            try out.appendSlice(a, u);
        };
        return;
    }
    for (b) |x| { // PDFDocEncoding, as Latin-1
        if (x < 0x20) continue;
        var buf: [4]u8 = undefined;
        try out.appendSlice(a, buf[0 .. std.unicode.utf8Encode(x, &buf) catch continue]);
    }
}

/// A literal string's bytes, escapes undone; `i` ends past its ')'.
fn literal(a: std.mem.Allocator, s: []const u8, i: *usize) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    var depth: usize = 1;
    var j = i.* + 1;
    while (j < s.len) : (j += 1) {
        const c = s[j];
        if (c == '\\' and j + 1 < s.len) {
            j += 1;
            const e = s[j];
            if (e >= '0' and e <= '7') {
                var v: u32 = 0;
                var k: usize = 0;
                while (k < 3 and j < s.len and s[j] >= '0' and s[j] <= '7') : ({
                    k += 1;
                    j += 1;
                }) v = v * 8 + (s[j] - '0');
                j -= 1;
                try out.append(a, @truncate(v));
            } else try out.append(a, switch (e) {
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                'b' => 8,
                'f' => 12,
                '\r', '\n' => continue,
                else => e,
            });
        } else if (c == '(') {
            depth += 1;
            try out.append(a, c);
        } else if (c == ')') {
            depth -= 1;
            if (depth == 0) break;
            try out.append(a, c);
        } else try out.append(a, c);
    }
    i.* = j;
    return out.items;
}

fn content(a: std.mem.Allocator, s: []const u8, cmaps: *std.StringHashMapUnmanaged(*CMap), out: *std.ArrayList(u8), out_limit: usize) !void {
    var stack: std.ArrayList(Op) = .empty;
    var marks: std.ArrayList(usize) = .empty;
    const max_ops = 1 << 16;
    const max_marks = 256;
    const push = struct {
        fn f(al: std.mem.Allocator, st: *std.ArrayList(Op), mk: *std.ArrayList(usize), op: Op, mo: usize, mm: usize) !void {
            if (st.items.len >= mo or mk.items.len > mm) {
                st.clearRetainingCapacity();
                mk.clearRetainingCapacity();
            }
            try st.append(al, op);
        }
    }.f;
    var font: ?*CMap = null;
    var i: usize = 0;
    while (i < s.len) : (i += 1) {
        const c = s[i];
        switch (c) {
            ' ', '\r', '\n', '\t', 0, 12 => {},
            '%' => i = std.mem.indexOfScalarPos(u8, s, i, '\n') orelse s.len,
            '(' => try push(a, &stack, &marks, .{ .str = try literal(a, s, &i) }, max_ops, max_marks),
            '<' => if (i + 1 < s.len and s[i + 1] == '<') {
                i += 1;
            } else {
                const e = std.mem.indexOfScalarPos(u8, s, i, '>') orelse s.len;
                try push(a, &stack, &marks, .{ .str = try hexVal(a, s[i + 1 .. e]) }, max_ops, max_marks);
                i = e;
            },
            '>', '{', '}' => {},
            '[' => {
                if (marks.items.len >= max_marks or stack.items.len >= max_ops) {
                    stack.clearRetainingCapacity();
                    marks.clearRetainingCapacity();
                }
                try marks.append(a, stack.items.len);
            },
            ']' => if (marks.pop()) |m| {
                const arr = try a.dupe(Op, stack.items[m..]);
                stack.shrinkRetainingCapacity(m);
                try push(a, &stack, &marks, .{ .arr = arr }, max_ops, max_marks);
            },
            '/' => {
                var e = i + 1;
                while (e < s.len and !isDelim(s[e])) e += 1;
                try push(a, &stack, &marks, .{ .name = s[i + 1 .. e] }, max_ops, max_marks);
                i = e - 1;
            },
            else => {
                var e = i;
                while (e < s.len and !isDelim(s[e])) e += 1;
                if (e == i) e += 1;
                const w = s[i..e];
                i = e - 1;
                if (std.fmt.parseFloat(f32, w)) |v| {
                    try push(a, &stack, &marks, .{ .num = v }, max_ops, max_marks);
                    continue;
                } else |_| {}
                try operator(a, w, stack.items, cmaps, &font, out);
                if (out.items.len > out_limit) return error.TooLarge;
                if (std.mem.eql(u8, w, "BI")) i = (std.mem.indexOfPos(u8, s, i, "EI") orelse s.len) + 1;
                stack.clearRetainingCapacity();
                marks.clearRetainingCapacity();
            },
        }
    }
}

fn isDelim(c: u8) bool {
    return std.ascii.isWhitespace(c) or std.mem.indexOfScalar(u8, "()<>[]{}/%", c) != null or c == 0;
}

fn operator(a: std.mem.Allocator, w: []const u8, ops: []const Op, cmaps: *std.StringHashMapUnmanaged(*CMap), font: *?*CMap, out: *std.ArrayList(u8)) !void {
    const eq = std.mem.eql;
    const last: ?Op = if (ops.len > 0) ops[ops.len - 1] else null;
    if (eq(u8, w, "Tf")) {
        if (ops.len >= 1 and ops[0] == .name) font.* = cmaps.get(ops[0].name);
    } else if (eq(u8, w, "Tj") or eq(u8, w, "'") or eq(u8, w, "\"")) {
        if (!eq(u8, w, "Tj")) try newline(a, out);
        if (last) |l| if (l == .str) try show(a, l.str, font.*, out);
    } else if (eq(u8, w, "TJ")) {
        const l = last orelse return;
        if (l != .arr) return;
        for (l.arr) |x| switch (x) {
            .str => |b| try show(a, b, font.*, out),
            .num => |n| if (n < -180) try space(a, out),
            else => {},
        };
    } else if (eq(u8, w, "Td") or eq(u8, w, "TD")) {
        if (ops.len >= 2 and ops[1] == .num and @abs(ops[1].num) > 0.5) try newline(a, out) else try space(a, out);
    } else if (eq(u8, w, "T*") or eq(u8, w, "Tm")) {
        try newline(a, out);
    } else if (eq(u8, w, "ET")) {
        try space(a, out);
    }
}

test "text from a Flate page with a ToUnicode CMap and an object stream" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const t = try text(arena.allocator(), @embedFile("testdata/sample.pdf"));
    try std.testing.expect(std.mem.indexOf(u8, t, "Hello PDF world") != null);
    try std.testing.expect(std.mem.indexOf(u8, t, "Second line (é)") != null);
    try std.testing.expect(std.mem.indexOf(u8, t, "Mapped: AB") != null);
    try std.testing.expect(std.mem.indexOf(u8, t, "Page two").? > std.mem.indexOf(u8, t, "Hello PDF world").?);
}

test "decode: a zlib stream whose Adler-32 ends in a newline still inflates (tools2 #9)" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var body: [8]u8 = "payload0".*;
    var sum: u32 = 0;
    for (0..256) |i| { // a payload whose checksum low byte is '\n'
        body[7] = @intCast(i);
        sum = std.hash.Adler32.hash(&body);
        if (sum & 0xff == '\n') break;
    }
    var z: std.ArrayList(u8) = .empty;
    try z.appendSlice(a, &.{ 0x78, 0x01, 0x01, 8, 0, 0xF7, 0xFF });
    try z.appendSlice(a, &body);
    try z.appendSlice(a, &.{ @intCast(sum >> 24), @intCast((sum >> 16) & 0xff), @intCast((sum >> 8) & 0xff), @intCast(sum & 0xff) });
    var budget: usize = 1 << 20;
    const out = (try decode(a, "<< /Filter /FlateDecode >>", z.items, &budget, true)).?;
    try std.testing.expectEqualSlices(u8, &body, out);
}

test "hostile PDFs: object stream offsets that go back, and a CMap range with a long value (tools2 #10 #11)" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var objs: std.AutoHashMapUnmanaged(u32, Obj) = .empty;
    const hdr = "1 0 2 100 3 0 4 100 5 0 ";
    const s = try std.mem.concat(a, u8, &.{ hdr, try rep(a, "x", 200) });
    try objStream("<< /N 5 /First 24 >>", s, &objs, a);
    try std.testing.expect(objs.count() <= 2); // stops at the first offset that goes back
    var w: usize = 0;
    const m = try parseCMap(a, try std.mem.concat(a, u8, &.{ "beginbfrange\n<0000> <ffff> <", try rep(a, "0041", 40), ">\nendbfrange" }), &w);
    try std.testing.expectEqual(@as(usize, 0), m.map.count());
}

test "hostile PDFs: cut and mutated copies never crash" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const src = @embedFile("testdata/sample.pdf");
    var prng: std.Random.DefaultPrng = .init(7);
    const r = prng.random();
    var n: usize = 0;
    while (n < 300) : (n += 1) {
        const buf = try a.dupe(u8, src[0 .. r.uintLessThan(usize, src.len) + 1]);
        for (0..r.uintLessThan(usize, 8)) |_| buf[r.uintLessThan(usize, buf.len)] = r.int(u8);
        _ = text(a, buf) catch {};
    }
    // object streams: an offset that would overflow first + off, a number past u32
    var objs: std.AutoHashMapUnmanaged(u32, Obj) = .empty;
    const body = "7 0 8 18446744073709551615 99999999999 0 xxxxxxxx";
    try objStream("/N 3 /First 41", body, &objs, a);
    try std.testing.expectEqual(@as(u32, 1), objs.count());
    try std.testing.expectEqualStrings("xxxxxxxx", objs.get(7).?.dict);
    // a page tree that lists itself
    _ = try text(a, "1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj 2 0 obj << /Kids [2 0 R 2 0 R] >> endobj");
}

test "hostile PDFs: a content stream with no operators does not grow the operand stack without bound" {
    var buf: [16 << 20]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&buf);
    const a = fba.allocator();
    const stream = try rep(a, "0 ", 2 << 20); // 4 MiB
    var cmaps: std.StringHashMapUnmanaged(*CMap) = .empty;
    var out: std.ArrayList(u8) = .empty;
    try content(a, stream, &cmaps, &out, max_total);
}

test "hostile PDFs: one big CMap named by many fonts is parsed once" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var doc: std.ArrayList(u8) = .empty;
    try doc.appendSlice(a, "9 0 obj << /ToUnicode 8 0 R >> endobj 8 0 obj << >> stream\nbeginbfrange\n");
    try doc.appendSlice(a, try rep(a, "<0000> <ffff> <0041>\n", 4));
    try doc.appendSlice(a, "endbfrange\nendstream endobj 7 0 obj << /Font << ");
    for (0..60) |k| try doc.print(a, "/F{d} 9 0 R ", .{k});
    try doc.appendSlice(a, ">> >> endobj");
    _ = try text(a, doc.items);
    try std.testing.expect(arena.queryCapacity() < 256 << 20); // was 2.5 GiB
}

test "hostile PDFs: one range's destination array stops at the map's budget" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w: usize = 0;
    const arr = try std.mem.concat(a, u8, &.{ "beginbfrange\n<0000> <ffff> [", try rep(a, "<0041>", max_cmap + 5000), "]\nendbfrange" });
    try std.testing.expect((try parseCMap(a, arr, &w)).map.count() <= max_cmap and w <= max_cmap);
}

fn rep(a: std.mem.Allocator, s: []const u8, n: usize) ![]const u8 {
    const out = try a.alloc(u8, s.len * n);
    for (0..n) |k| @memcpy(out[k * s.len ..][0..s.len], s);
    return out;
}

test "hostile PDFs finish in linear time (a fetched page holds the model)" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var ts: libc.timespec = undefined;
    _ = libc.clock_gettime(.MONOTONIC, &ts);
    const t0 = ts.sec;
    // many objects, none closed: each scanned to the end was quadratic
    _ = try text(a, try rep(a, "1 0 obj stream ", 60_000));
    // a CMap of many full-width ranges: 65536 entries each
    const cm = try rep(a, "<0000> <ffff> <0041>\n", 4000);
    var w: usize = 0;
    const m = try parseCMap(a, try std.mem.concat(a, u8, &.{ "beginbfrange\n", cm, "endbfrange" }), &w);
    try std.testing.expect(m.map.count() <= 65536);
    _ = libc.clock_gettime(.MONOTONIC, &ts);
    try std.testing.expect(ts.sec - t0 < 4);
    // one big content stream listed by many pages, and many objects naming one big font dict
    var doc: std.ArrayList(u8) = .empty;
    try doc.appendSlice(a, "1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj 2 0 obj << /Kids [3 0 R] >> endobj 3 0 obj << /Contents [");
    try doc.appendSlice(a, try rep(a, "5 0 R ", 200));
    try doc.appendSlice(a, "] >> endobj 5 0 obj << /Length 0 >> stream\n");
    try doc.appendSlice(a, try rep(a, "(ab) Tj\n", 128 << 10)); // 1 MiB
    try doc.appendSlice(a, "endstream endobj 6 0 obj << ");
    try doc.appendSlice(a, try rep(a, "/F 9 0 R ", 50_000));
    try doc.appendSlice(a, ">> endobj ");
    for (10..20_010) |k| try doc.print(a, "{d} 0 obj << /Font 6 0 R >> endobj ", .{k});
    const out = try text(a, doc.items);
    try std.testing.expect(out.len <= max_content / 3); // parsing stopped at the budget
}
