//! Dates as pages write them -> YYYY-MM-DD: ISO and slashed forms, "Dec 8, 2026",
//! "7th December 2026", RFC 822, epoch seconds or milliseconds.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;

const months = [_][]const u8{ "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec" };

pub fn norm(a: std.mem.Allocator, raw: []const u8) ?[]const u8 {
    const s = std.mem.trim(u8, raw, " \t\r\n\"[]");
    if (s.len == 0) return null;
    const d = parse(s) orelse return null;
    return std.fmt.allocPrint(a, "{d:0>4}-{d:0>2}-{d:0>2}", .{ d.y, d.m, d.d }) catch null;
}

/// Today (UTC) as YYYY-MM-DD.
pub fn today(buf: *[10]u8) []const u8 {
    var ts: libc.timespec = undefined;
    _ = libc.clock_gettime(.REALTIME, &ts);
    const es: std.time.epoch.EpochSeconds = .{ .secs = @intCast(ts.sec) };
    const yd = es.getEpochDay().calculateYearDay();
    const md = yd.calculateMonthDay();
    return std.fmt.bufPrint(buf, "{d:0>4}-{d:0>2}-{d:0>2}", .{ yd.year, md.month.numeric(), md.day_index + 1 }) catch unreachable;
}

const Ymd = struct { y: u16, m: u8, d: u8 };

fn ok(y: u32, m: u32, d: u32) ?Ymd {
    if (y < 1990 or y > 2100 or m < 1 or m > 12 or d < 1 or d > 31) return null;
    return .{ .y = @intCast(y), .m = @intCast(m), .d = @intCast(d) };
}

fn parse(s: []const u8) ?Ymd {
    if (allDigits(s) and (s.len == 10 or s.len == 13)) { // epoch
        const v = std.fmt.parseInt(u64, s, 10) catch return null;
        const es: std.time.epoch.EpochSeconds = .{ .secs = if (s.len == 13) v / 1000 else v };
        const yd = es.getEpochDay().calculateYearDay();
        const md = yd.calculateMonthDay();
        return ok(yd.year, md.month.numeric(), md.day_index + 1);
    }
    // 2026-12-08..., 2026/12/08, 2026.12.08
    if (s.len >= 10 and allDigits(s[0..4]) and (s[4] == '-' or s[4] == '/' or s[4] == '.') and s[7] == s[4] and allDigits(s[5..7]) and allDigits(s[8..10]))
        return ok(num(s[0..4]), num(s[5..7]), num(s[8..10]));
    // words: a month name, a day, a four-digit year in any order
    var y: u32 = 0;
    var m: u32 = 0;
    var d: u32 = 0;
    var it = std.mem.tokenizeAny(u8, s, " ,.-/\t");
    while (it.next()) |w| {
        if (w.len == 4 and allDigits(w)) {
            if (y == 0) y = num(w);
        } else if (std.ascii.isDigit(w[0])) {
            var e: usize = 0;
            while (e < w.len and std.ascii.isDigit(w[e])) e += 1;
            const suffix = w[e..];
            const ordinal = suffix.len == 0 or std.ascii.eqlIgnoreCase(suffix, "st") or std.ascii.eqlIgnoreCase(suffix, "nd") or std.ascii.eqlIgnoreCase(suffix, "rd") or std.ascii.eqlIgnoreCase(suffix, "th");
            if (d == 0 and e <= 2 and ordinal) d = num(w[0..e]);
        } else if (m == 0 and w.len >= 3) {
            for (months, 1..) |mn, i| if (std.ascii.eqlIgnoreCase(w[0..3], mn)) {
                m = @intCast(i);
                break;
            };
        }
    }
    return ok(y, m, d);
}

fn num(s: []const u8) u32 {
    return std.fmt.parseInt(u32, s, 10) catch 0;
}

fn allDigits(s: []const u8) bool {
    for (s) |ch| if (!std.ascii.isDigit(ch)) return false;
    return s.len > 0;
}

test "dates in the forms pages use" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_][2][]const u8{
        .{ "2026-12-08T17:14:00+00:00", "2026-12-08" },    .{ "2026/12/07", "2026-12-07" },
        .{ "Dec 8, 2026 12:14 pm", "2026-12-08" },         .{ "7th December 2026", "2026-12-07" },
        .{ "Mon, 7 Dec 2026 18:59:22 UTC", "2026-12-07" }, .{ "1796687852", "2026-12-07" },
        .{ "[Submitted on 7 Dec 2026]", "2026-12-07" },    .{ "1796687852000", "2026-12-07" },
    };
    for (cases) |c| try std.testing.expectEqualStrings(c[1], norm(a, c[0]) orelse return error.TestUnexpectedResult);
    try std.testing.expect(norm(a, "yesterday") == null);
    try std.testing.expect(norm(a, "Version 2.0") == null);
}
