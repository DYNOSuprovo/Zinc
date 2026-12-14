//! ZINC_ROUTE_TRACE=FILE: every routing choice, in call order, for `zn bench xcache`.
//! Header "ZRT1", u16 layers, experts, top_k, 0. A record: u16 layer (bit 15: prefill),
//! u16 rows, then rows x top_k (u16 expert, f16 weight); a shorter row pads with 0xffff.
//! A step starts where the layer does not grow.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;

pub const magic = "ZRT1";
pub const none: u16 = 0xffff;
pub const prefill_bit: u16 = 0x8000;

/// Set by prefill around its layers (its records carry prefill_bit).
pub var prefill = false;
var file: ?*libc.FILE = null;
var tried = false;
var shape: [3]u16 = .{ 0, 0, 0 };

fn open(layers: usize, experts: usize, k: usize) ?*libc.FILE {
    if (tried) return file;
    tried = true;
    const path = libc.getenv("ZINC_ROUTE_TRACE") orelse return null;
    const f = libc.fopen(path, "wb") orelse {
        std.debug.print("ZINC_ROUTE_TRACE: cannot open {s}\n", .{path});
        return null;
    };
    shape = .{ @intCast(layers), @intCast(experts), @intCast(k) };
    var h: [12]u8 = undefined;
    @memcpy(h[0..4], magic);
    for (shape ++ [_]u16{0}, 0..) |v, i| std.mem.writeInt(u16, h[4 + 2 * i ..][0..2], v, .little);
    _ = libc.fwrite(&h, 1, h.len, f);
    file = f;
    return f;
}

pub fn on() bool {
    return file != null or (!tried and libc.getenv("ZINC_ROUTE_TRACE") != null);
}

/// rows of choices of layer li (row r at sel[r * stride..], n used).
pub fn add(layers: usize, experts: usize, k: usize, li: usize, rows: usize, stride: usize, n: usize, sel: []const u32, wts: []const f32) void {
    const f = open(layers, experts, k) orelse return;
    var hd: [4]u8 = undefined;
    std.mem.writeInt(u16, hd[0..2], @as(u16, @intCast(li)) | (if (prefill) prefill_bit else 0), .little);
    std.mem.writeInt(u16, hd[2..4], @intCast(rows), .little);
    _ = libc.fwrite(&hd, 1, 4, f);
    for (0..rows) |r| for (0..k) |j| {
        var b: [4]u8 = undefined;
        const e: u16 = if (j < n) @intCast(sel[r * stride + j]) else none;
        const w: f16 = if (j < n) @floatCast(wts[r * stride + j]) else 0;
        std.mem.writeInt(u16, b[0..2], e, .little);
        std.mem.writeInt(u16, b[2..4], @bitCast(w), .little);
        _ = libc.fwrite(&b, 1, 4, f);
    };
}

pub fn flush() void {
    if (file) |f| _ = libc.fflush(f);
}

/// A whole trace in memory.
pub const Trace = struct {
    layers: usize,
    experts: usize,
    k: usize,
    recs: []Rec,
    ex: []u16, // every record's rows x k experts
    w: []f16,

    pub const Rec = struct { li: u16, rows: u16, prefill: bool, at: u32 };

    pub fn parse(gpa: std.mem.Allocator, b: []const u8) !Trace {
        if (b.len < 12 or !std.mem.eql(u8, b[0..4], magic)) return error.BadTrace;
        const rd = struct {
            fn f(s: []const u8, i: usize) u16 {
                return std.mem.readInt(u16, s[i..][0..2], .little);
            }
        }.f;
        const k: usize = rd(b, 8);
        if (k == 0) return error.BadTrace;
        var recs: std.ArrayList(Rec) = .empty;
        errdefer recs.deinit(gpa);
        var ex: std.ArrayList(u16) = .empty;
        errdefer ex.deinit(gpa);
        var w: std.ArrayList(f16) = .empty;
        errdefer w.deinit(gpa);
        var i: usize = 12;
        while (i + 4 <= b.len) {
            const l = rd(b, i);
            const rows: usize = rd(b, i + 2);
            i += 4;
            if (i + rows * k * 4 > b.len) return error.BadTrace;
            try recs.append(gpa, .{ .li = l & ~prefill_bit, .rows = @intCast(rows), .prefill = l & prefill_bit != 0, .at = @intCast(ex.items.len) });
            for (0..rows * k) |_| {
                try ex.append(gpa, rd(b, i));
                try w.append(gpa, @bitCast(rd(b, i + 2)));
                i += 4;
            }
        }
        return .{ .layers = rd(b, 4), .experts = rd(b, 6), .k = k, .recs = try recs.toOwnedSlice(gpa), .ex = try ex.toOwnedSlice(gpa), .w = try w.toOwnedSlice(gpa) };
    }

    pub fn deinit(t: *Trace, gpa: std.mem.Allocator) void {
        gpa.free(t.recs);
        gpa.free(t.ex);
        gpa.free(t.w);
    }
};

test "a written trace parses back" {
    const gpa = std.testing.allocator;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);
    try buf.appendSlice(gpa, magic);
    for ([_]u16{ 2, 16, 2, 0, 1 | prefill_bit, 1, 3, 0x3800, 5, 0x3400 }) |v| {
        var b: [2]u8 = undefined;
        std.mem.writeInt(u16, &b, v, .little);
        try buf.appendSlice(gpa, &b);
    }
    var t = try Trace.parse(gpa, buf.items);
    defer t.deinit(gpa);
    try std.testing.expect(t.layers == 2 and t.experts == 16 and t.k == 2 and t.recs.len == 1);
    try std.testing.expect(t.recs[0].li == 1 and t.recs[0].prefill);
    try std.testing.expectEqualSlices(u16, &.{ 3, 5 }, t.ex);
    try std.testing.expectEqual(@as(f16, 0.5), t.w[0]);
}
