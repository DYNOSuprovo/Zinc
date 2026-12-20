//! Terminal bytes -> key events: a pure state machine (escape sequences, UTF-8, paste marks).
const std = @import("std");
const text = @import("text.zig");

pub const Key = union(enum) {
    char: struct { b: [4]u8, n: u3 },
    enter,
    newline, // Alt+Enter
    backspace,
    delete,
    left,
    right,
    up,
    down,
    home,
    end,
    word_left,
    word_right,
    kill_end, // Ctrl+K
    kill_start, // Ctrl+U
    kill_word, // Ctrl+W, Alt+Backspace
    clear_screen, // Ctrl+L
    tab,
    newline_ctrl, // Ctrl+J
    history_search, // Ctrl+R
    expand_last, // Ctrl+O
    escape, // lone Esc
    interrupt, // Ctrl+C
    eof, // Ctrl+D
    paste_begin,
    paste_end,

    pub fn bytes(k: *const Key) []const u8 {
        return k.char.b[0..k.char.n];
    }
};

pub const Parser = struct {
    state: enum { ground, esc, csi, ss3, utf8 } = .ground,
    params: [16]u8 = undefined,
    np: usize = 0,
    u: [4]u8 = undefined,
    un: u3 = 0,
    uneed: u3 = 0,

    /// One byte in; a key out once a sequence completes.
    pub fn feed(p: *Parser, b: u8) ?Key {
        switch (p.state) {
            .ground => return p.ground(b),
            .utf8 => {
                if (b & 0xc0 != 0x80) { // broken sequence: drop it, read b afresh
                    p.state = .ground;
                    return p.ground(b);
                }
                p.u[p.un] = b;
                p.un += 1;
                if (p.un < p.uneed) return null;
                p.state = .ground;
                // overlong, surrogate, above U+10FFFF and C1 sequences are not typed characters
                if (!std.unicode.utf8ValidateSlice(p.u[0..p.un]) or (p.un == 2 and p.u[0] == 0xc2 and text.c1(p.u[1]))) return null;
                return .{ .char = .{ .b = p.u, .n = p.un } };
            },
            .esc => {
                p.state = .ground;
                return switch (b) {
                    '[' => blk: {
                        p.state = .csi;
                        p.np = 0;
                        break :blk null;
                    },
                    'O' => blk: {
                        p.state = .ss3;
                        break :blk null;
                    },
                    '\r', '\n' => .newline,
                    'b', 'B' => .word_left,
                    'f', 'F' => .word_right,
                    0x7f, 0x08 => .kill_word,
                    0x1b => blk: {
                        p.state = .esc;
                        break :blk null;
                    },
                    else => null,
                };
            },
            .ss3 => {
                p.state = .ground;
                return final(b, "");
            },
            .csi => {
                if (b >= 0x30 and b <= 0x3f) {
                    if (p.np < p.params.len) {
                        p.params[p.np] = b;
                        p.np += 1;
                    }
                    return null;
                }
                p.state = .ground;
                if (b < 0x40 or b > 0x7e) return null;
                return final(b, p.params[0..p.np]);
            },
        }
    }

    /// A lone ESC in time: the Escape key.
    pub fn timeout(p: *Parser) ?Key {
        if (p.state == .esc) {
            p.state = .ground;
            return .escape;
        }
        if (p.state != .ground) { // Alt+[ / Alt+O or a cut sequence: give up, do not eat the next keys
            p.state = .ground;
            p.np = 0;
        }
        return null;
    }

    pub fn pending(p: *const Parser) bool {
        return p.state != .ground;
    }

    fn ground(p: *Parser, b: u8) ?Key {
        return switch (b) {
            0x1b => blk: {
                p.state = .esc;
                break :blk null;
            },
            '\r' => .enter, // raw Enter; '\n' below is Ctrl+J (ICRNL off in term.Raw)
            0x0a => .newline_ctrl,
            0x7f, 0x08 => .backspace,
            0x01 => .home,
            0x05 => .end,
            0x02 => .left,
            0x06 => .right,
            0x10 => .up,
            0x0e => .down,
            0x0b => .kill_end,
            0x15 => .kill_start,
            0x17 => .kill_word,
            0x0c => .clear_screen,
            '\t' => .tab,
            0x12 => .history_search, // Ctrl+R
            0x0f => .expand_last, // Ctrl+O
            0x03 => .interrupt,
            0x04 => .eof,
            0x00, 0x07, 0x11, 0x13...0x14, 0x16, 0x18...0x1a, 0x1c...0x1f => null,
            0x20...0x7e => .{ .char = .{ .b = .{ b, 0, 0, 0 }, .n = 1 } },
            else => blk: {
                const need = text.seqLen(b);
                if (need < 2 or b & 0xc0 == 0x80) break :blk null;
                p.u[0] = b;
                p.un = 1;
                p.uneed = @intCast(need);
                p.state = .utf8;
                break :blk null;
            },
        };
    }

    fn final(b: u8, params: []const u8) ?Key {
        // a modifier (";5" Ctrl, ";3" Alt) turns arrows into word jumps
        const mod = std.mem.indexOfScalar(u8, params, ';') != null and
            (std.mem.endsWith(u8, params, "5") or std.mem.endsWith(u8, params, "3"));
        // Shift/Ctrl+Enter: CSI 13;2u (kitty, foot, wezterm), CSI 27;2;13~ (xterm modifyOtherKeys)
        if (b == 'u' and std.mem.startsWith(u8, params, "13;")) return .newline;
        if (b == '~' and std.mem.startsWith(u8, params, "27;") and std.mem.endsWith(u8, params, ";13")) return .newline;
        return switch (b) {
            'A' => .up,
            'B' => .down,
            'C' => if (mod) .word_right else .right,
            'D' => if (mod) .word_left else .left,
            'H' => .home,
            'F' => .end,
            '~' => blk: {
                const n = std.fmt.parseInt(u16, params[0 .. std.mem.indexOfScalar(u8, params, ';') orelse params.len], 10) catch break :blk null;
                break :blk switch (n) {
                    1, 7 => .home,
                    4, 8 => .end,
                    3 => .delete,
                    200 => .paste_begin,
                    201 => .paste_end,
                    else => null,
                };
            },
            else => null,
        };
    }
};

fn keysOf(s: []const u8, out: []Key) []Key {
    var p: Parser = .{};
    var n: usize = 0;
    for (s) |b| if (p.feed(b)) |k| {
        out[n] = k;
        n += 1;
    };
    return out[0..n];
}

test "escape sequences, UTF-8 and paste marks" {
    var buf: [16]Key = undefined;
    const ks = keysOf("\x1b[A\x1b[1;5C\x1bOH\x1b[3~\x1b\r\x1b[200~é\x1b[201~\x03", &buf);
    const want = [_]std.meta.Tag(Key){ .up, .word_right, .home, .delete, .newline, .paste_begin, .char, .paste_end, .interrupt };
    try std.testing.expectEqual(want.len, ks.len);
    for (want, ks) |w, k| try std.testing.expectEqual(w, std.meta.activeTag(k));
    try std.testing.expectEqualStrings("é", ks[6].bytes());
    // Shift+Enter in its two encodings is a new line, not a send
    const se = keysOf("\x1b[13;2u\x1b[27;2;13~\r", &buf);
    try std.testing.expectEqual(@as(usize, 3), se.len);
    try std.testing.expect(se[0] == .newline and se[1] == .newline and se[2] == .enter);
    var p: Parser = .{};
    try std.testing.expect(p.feed(0x1b) == null);
    try std.testing.expectEqual(Key.escape, p.timeout().?);
    try std.testing.expectEqualStrings("x", p.feed('x').?.bytes());
    // Ctrl+J / Ctrl+R / Ctrl+O are their own keys, not swallowed
    const extra = keysOf("\n\x12\x0f", &buf);
    try std.testing.expectEqual(@as(usize, 3), extra.len);
    try std.testing.expect(extra[0] == .newline_ctrl and extra[1] == .history_search and extra[2] == .expand_last);
}

test "invalid UTF-8 and C1 sequences are not typed characters; a cut Alt+[ does not eat the next key" {
    var p: Parser = .{};
    for ([_]u8{ 0xe0, 0x80, 0x80 }) |b| try std.testing.expect(p.feed(b) == null); // overlong
    for ([_]u8{ 0xed, 0xa0, 0x80 }) |b| try std.testing.expect(p.feed(b) == null); // surrogate
    for ([_]u8{ 0xc2, 0x9b }) |b| try std.testing.expect(p.feed(b) == null); // C1 CSI
    try std.testing.expect(p.feed('h').? == .char);
    for ([_]u8{ 0xe6, 0x97, 0xa5 }) |b| _ = p.feed(b); // 日 still types
    try std.testing.expect(p.feed(0x1b) == null);
    try std.testing.expect(p.feed('[') == null);
    try std.testing.expect(p.timeout() == null);
    try std.testing.expect(!p.pending());
    try std.testing.expect(p.feed('h').? == .char);
}
