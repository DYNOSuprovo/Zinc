//! UTF-8 and display-width helpers for the chat REPL.
const std = @import("std");

/// Bytes in the UTF-8 sequence that starts with `b` (1 for a stray continuation byte).
pub fn seqLen(b: u8) usize {
    return std.unicode.utf8ByteSequenceLength(b) catch 1;
}

/// The second byte of U+0080-U+009F (after 0xC2): the C1 controls, CSI and OSC among
/// them, which xterm and VTE obey in UTF-8 too.
pub fn c1(b: u8) bool {
    return b >= 0x80 and b <= 0x9f;
}

/// Text from the model, a tool or a web page, printed as `{f}`: ESC, CR and the other C0
/// controls but \n and \t, DEL, the C1 controls and invalid UTF-8 are dropped, so it cannot
/// drive the terminal (OSC 52 clipboard, title, cursor moves). Every such print goes through
/// here; our own colours are written around it, and the user's typed text is not filtered.
pub const Safe = struct {
    s: []const u8,

    pub fn format(self: Safe, w: *std.Io.Writer) std.Io.Writer.Error!void {
        const s = self.s;
        var i: usize = 0;
        var run: usize = 0; // start of the bytes kept so far
        while (i < s.len) {
            const b = s[i];
            var n: usize = 1;
            var keep = true;
            if (b < 0x80) {
                keep = !((b < 0x20 and b != '\n' and b != '\t') or b == 0x7f);
            } else {
                n = @min(seqLen(b), s.len - i);
                const cp = if (n > 1 and n == seqLen(b)) std.unicode.utf8Decode(s[i..][0..n]) catch null else null;
                keep = cp != null and !(cp.? >= 0x80 and cp.? <= 0x9f);
                if (!keep and cp == null) n = 1;
            }
            if (!keep) {
                try w.writeAll(s[run..i]);
                run = i + n;
            }
            i += n;
        }
        try w.writeAll(s[run..]);
    }
};

pub fn safe(s: []const u8) Safe {
    return .{ .s = s };
}

/// `s` as valid UTF-8: invalid bytes become U+FFFD (a JSON string of binary tool output
/// would else be written as an array of numbers). `s` itself when it is already valid.
pub fn utf8Clean(a: std.mem.Allocator, s: []const u8) ![]const u8 {
    if (std.unicode.utf8ValidateSlice(s)) return s;
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < s.len) {
        const n = @min(seqLen(s[i]), s.len - i);
        if (n > 1 and n == seqLen(s[i]) and std.unicode.utf8ValidateSlice(s[i..][0..n])) {
            try out.appendSlice(a, s[i..][0..n]);
            i += n;
        } else if (s[i] < 0x80) {
            try out.append(a, s[i]);
            i += 1;
        } else {
            try out.appendSlice(a, "\u{fffd}");
            i += 1;
        }
    }
    return out.toOwnedSlice(a);
}

/// Terminal columns for a codepoint: 0 for combining marks, 2 for wide East Asian and emoji.
pub fn cpWidth(cp: u21) usize {
    if (cp < 0x20 or cp == 0x7f) return 0;
    if (cp >= 0x300 and cp < 0x370) return 0;
    if (cp == 0x200b or cp == 0x200d or (cp >= 0xfe00 and cp <= 0xfe0f)) return 0;
    const wide = (cp >= 0x1100 and cp <= 0x115f) or (cp >= 0x2e80 and cp <= 0xa4cf) or
        (cp >= 0xac00 and cp <= 0xd7a3) or (cp >= 0xf900 and cp <= 0xfaff) or
        (cp >= 0xfe30 and cp <= 0xfe4f) or (cp >= 0xff00 and cp <= 0xff60) or
        (cp >= 0xffe0 and cp <= 0xffe6) or (cp >= 0x1f300 and cp <= 0x1faff) or cp >= 0x20000;
    return if (wide or emoji(cp)) 2 else 1;
}

/// The emoji-presentation symbols below U+1F300 (East Asian Width W): ⌚ ✅ ⚡ ❌ ⭐ …
fn emoji(cp: u21) bool {
    if (cp < 0x231a or cp > 0x2b55) return false;
    const ranges = [_][2]u21{
        .{ 0x231a, 0x231b }, .{ 0x23e9, 0x23ec }, .{ 0x23f0, 0x23f0 }, .{ 0x23f3, 0x23f3 },
        .{ 0x25fd, 0x25fe }, .{ 0x2614, 0x2615 }, .{ 0x2648, 0x2653 }, .{ 0x267f, 0x267f },
        .{ 0x2693, 0x2693 }, .{ 0x26a1, 0x26a1 }, .{ 0x26aa, 0x26ab }, .{ 0x26bd, 0x26be },
        .{ 0x26c4, 0x26c5 }, .{ 0x26ce, 0x26ce }, .{ 0x26d4, 0x26d4 }, .{ 0x26ea, 0x26ea },
        .{ 0x26f2, 0x26f3 }, .{ 0x26f5, 0x26f5 }, .{ 0x26fa, 0x26fa }, .{ 0x26fd, 0x26fd },
        .{ 0x2705, 0x2705 }, .{ 0x270a, 0x270b }, .{ 0x2728, 0x2728 }, .{ 0x274c, 0x274c },
        .{ 0x274e, 0x274e }, .{ 0x2753, 0x2755 }, .{ 0x2757, 0x2757 }, .{ 0x2795, 0x2797 },
        .{ 0x27b0, 0x27b0 }, .{ 0x27bf, 0x27bf }, .{ 0x2b1b, 0x2b1c }, .{ 0x2b50, 0x2b50 },
        .{ 0x2b55, 0x2b55 },
    };
    for (ranges) |r| if (cp >= r[0] and cp <= r[1]) return true;
    return false;
}

/// Width of one UTF-8 sequence (invalid bytes count as 1).
pub fn seqWidth(s: []const u8) usize {
    const cp = std.unicode.utf8Decode(s) catch return 1;
    return cpWidth(cp);
}

/// Display width of a UTF-8 string with no escapes in it.
pub fn width(s: []const u8) usize {
    var i: usize = 0;
    var w: usize = 0;
    while (i < s.len) {
        const n = @min(seqLen(s[i]), s.len - i);
        w += seqWidth(s[i..][0..n]);
        i += n;
    }
    return w;
}

/// `s` without a trailing incomplete UTF-8 sequence.
pub fn completePrefix(s: []const u8) []const u8 {
    var i = s.len;
    var back: usize = 0;
    while (i > 0 and back < 4) {
        i -= 1;
        back += 1;
        if (s[i] & 0xc0 != 0x80) {
            return if (seqLen(s[i]) > s.len - i) s[0..i] else s;
        }
    }
    return s;
}

/// Byte index of the codepoint before `i`.
pub fn prev(s: []const u8, i: usize) usize {
    var j = i;
    while (j > 0) {
        j -= 1;
        if (s[j] & 0xc0 != 0x80) break;
    }
    return j;
}

/// Byte index of the codepoint after `i`.
pub fn next(s: []const u8, i: usize) usize {
    if (i >= s.len) return s.len;
    return @min(s.len, i + seqLen(s[i]));
}

test "widths and incomplete tails" {
    try std.testing.expectEqual(@as(usize, 5), width("héllo"));
    try std.testing.expectEqual(@as(usize, 4), width("日本"));
    try std.testing.expectEqual(@as(usize, 6), width("✅⚡❌"));
    try std.testing.expectEqual(@as(usize, 2), width("☺♥")); // text-presentation: narrow
    try std.testing.expectEqual(@as(usize, 1), width("e\u{301}"));
    try std.testing.expectEqualStrings("a", completePrefix("a\xe6\x97"));
    try std.testing.expectEqualStrings("a日", completePrefix("a日"));
    try std.testing.expectEqual(@as(usize, 1), prev("a日", 4));
    try std.testing.expectEqual(@as(usize, 4), next("a日", 1));
}

test "safe drops terminal controls and keeps UTF-8" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    const keep = "a\tb\n héllo 日本 ✅ 👍 e\u{301} \u{200d}";
    try out.writer.print("{f}", .{safe(keep)});
    try std.testing.expectEqualStrings(keep, out.written());
    out.clearRetainingCapacity();
    try out.writer.print("{f}", .{safe("x\x1b]52;c;QUJD\x07y\r\x7f\xc2\x9b2Jz\x9b\xff\xe6\x97")});
    try std.testing.expectEqualStrings("x]52;c;QUJDy2Jz", out.written());
}

test "utf8Clean replaces invalid bytes and leaves valid text alone" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("héllo 日本", try utf8Clean(a, "héllo 日本"));
    const got = try utf8Clean(a, "a\xffb\xe6\x97");
    try std.testing.expectEqualStrings("a\u{fffd}b\u{fffd}\u{fffd}", got);
}
