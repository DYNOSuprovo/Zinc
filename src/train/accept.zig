//! Chained draft acceptance per position on stored windows: at each position the head drafts
//! from the main model's streams, then from its own, while its drafts match the text (as a
//! speculative round accepts them under greedy decoding of that text).
const std = @import("std");
const Mtp = @import("../engine/mtp.zig").Mtp;
const data = @import("data.zig");

pub const depth = 4;

pub const Acc = struct {
    hits: [depth]u64 = @splat(0),
    trials: [depth]u64 = @splat(0),
    top1: u64 = 0, // first drafts that are the main model's own argmax
    n: u64 = 0,

    /// Draft i's acceptance given drafts before it were accepted.
    pub fn p(a: Acc, i: usize) f64 {
        return @as(f64, @floatFromInt(a.hits[i])) / @as(f64, @floatFromInt(@max(1, a.trials[i])));
    }

    pub fn print(a: Acc, w: *std.Io.Writer, label: []const u8) !void {
        try w.print("{s}: {d} positions; draft 1..{d} accepted {d:.1}%", .{ label, a.n, depth, 100 * a.p(0) });
        for (1..depth) |i| try w.print(" / {d:.1}%", .{100 * a.p(i)});
        try w.print(" (each given the ones before); first draft = main top-1 {d:.1}%\n", .{100 * @as(f64, @floatFromInt(a.top1)) / @as(f64, @floatFromInt(@max(1, a.n)))});
    }
};

/// Windows `list` of rd through `mtp` (reset for each).
pub fn measure(mtp: *Mtp, rd: *data.Reader, win: *data.Window, list: []const u32) !Acc {
    var a: Acc = .{};
    const n: usize = rd.h.n;
    const k: usize = rd.h.k;
    const W: usize = rd.h.width;
    for (list) |wi| {
        try rd.read(wi, win);
        mtp.reset();
        for (0..n) |p| {
            const hid = win.hid[p * W ..][0..W];
            if (p + 1 >= n) break; // nothing left to check its draft against
            var d = try mtp.draftNext(hid, win.tok1[p], p);
            a.n += 1;
            a.top1 += @intFromBool(d == win.ids[p * k]);
            var j: usize = 0;
            while (true) {
                a.trials[j] += 1;
                if (d != win.tok1[p + 1 + j]) break;
                a.hits[j] += 1;
                j += 1;
                if (j == depth or p + 1 + j >= n) break;
                d = try mtp.draftNext(try mtp.hidden(), d, p + j);
            }
            try mtp.truncate(p + 1);
        }
    }
    return a;
}
