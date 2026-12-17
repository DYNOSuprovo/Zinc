//! The live area before a reply's text: a spinner with what is happening (reading the
//! prompt, thinking) and a dim preview of the latest reasoning. Drawn in place.
const std = @import("std");
const text = @import("text.zig");
const wrap = @import("wrap.zig");
const count = @import("stats.zig").count;
const headline = @import("../../tok/headline.zig");

const spin = [_][]const u8{"⠋"}; // one simple character, no motion beyond it (owner: smooth, not animated)
pub const preview_lines = 0;
/// A headline stays this long (seconds) before the next replaces it.
const dwell = 0.8;

pub const State = struct {
    phase: enum { prompt, thinking, tool } = .prompt,
    /// prompt position and length (total 0: unknown, as from a server)
    done: usize = 0,
    total: usize = 0,
    /// tokens generated so far and when the phase's clock started (for tok/s)
    gen_tokens: usize = 0,
    /// phase seconds at the last frame (for tok/s in meterSuffix)
    gen_secs: f64 = 0,
    /// context meter: tokens used of the limit (0 limit: unknown)
    ctx_used: usize = 0,
    ctx_limit: usize = 0,
    /// one-line tool summary while a call runs (display-owned copy)
    tool_line: [192]u8 = undefined,
    tool_len: usize = 0,
    /// what the model is working on, read off its thinking (tok/headline.zig)
    hl: headline.Headliner = .{},
    shown: [headline.max_len + 8]u8 = undefined,
    sn: usize = 0,
    shown_ver: usize = 0,
    shown_at: f64 = -dwell,

    pub fn addThinking(st: *State, bytes: []const u8) void {
        _ = st.hl.feed(bytes);
    }

    /// The headline now: the newest one once the last has been up for `dwell`.
    pub fn setTool(st: *State, line: []const u8) void {
        const n = @min(line.len, st.tool_line.len);
        for (line[0..n], st.tool_line[0..n]) |b, *o| o.* = if (b < 0x20 or b == 0x7f) ' ' else b; // one line, no control bytes
        st.tool_len = n;
        st.phase = .tool;
    }

    fn current(st: *State, secs: f64) []const u8 {
        if (st.hl.version != st.shown_ver and secs - st.shown_at >= dwell) {
            const c = st.hl.current();
            @memcpy(st.shown[0..c.len], c);
            st.sn = c.len;
            st.shown_ver = st.hl.version;
            st.shown_at = secs;
        }
        return st.shown[0..st.sn];
    }
};

/// The rows `widths` (columns of lines drawn) take at `width` now, once the terminal
/// re-flowed them: what to move up over to redraw.
pub fn rows(widths: []const usize, width: usize) usize {
    var n: usize = 0;
    for (widths) |c| n += @max(1, (c + @max(width, 1) - 1) / @max(width, 1));
    return n;
}

/// Writes the area's one line (overwritten from \r and cleared after, short of the last
/// column), its width in `widths`; returns how many lines (1).
pub fn frame(w: *std.Io.Writer, st: *State, tick: usize, secs: f64, width: usize, widths: *[1 + preview_lines]usize) !usize {
    st.gen_secs = secs;
    var head: [256]u8 = undefined; // a long tool line plus the meters
    var a: [16]u8 = undefined;
    var b: [16]u8 = undefined;
    const label = switch (st.phase) {
        .prompt => blk: {
            var mb: [24]u8 = undefined;
            const meters = meterSuffix(&mb, st);
            if (st.total > 0 and st.done > 0)
                break :blk std.fmt.bufPrint(&head, "reading prompt · {s}/{s} tokens · {d}% · {d:.1}s{s}", .{ count(&a, st.done), count(&b, st.total), st.done * 100 / st.total, secs, meters });
            if (st.total > 0)
                break :blk std.fmt.bufPrint(&head, "reading prompt · {s} tokens · {d:.1}s{s}", .{ count(&a, st.total), secs, meters });
            break :blk std.fmt.bufPrint(&head, "reading prompt · {d:.1}s{s}", .{ secs, meters });
        },
        .tool => blk: {
            var mb: [24]u8 = undefined;
            const meters = meterSuffix(&mb, st);
            var hb: [200]u8 = undefined;
            const room_h = (@max(width, 12) - 3) -| text.width(meters);
            break :blk std.fmt.bufPrint(&head, "{s}{s}", .{ wrap.truncate(&hb, st.tool_line[0..st.tool_len], @max(room_h, 4)), meters });
        },
        .thinking => blk: { // the headline gives way, the timer and meters stay
            var t: [64]u8 = undefined;
            const meters = meterSuffix(&t, st);
            var t2: [24]u8 = undefined;
            const timer = std.fmt.bufPrint(&t2, " · {d:.1}s{s}", .{ secs, meters }) catch meters;
            const h = st.current(secs);
            var hb: [160]u8 = undefined;
            const room_h = (@max(width, 12) - 3) -| text.width(timer);
            break :blk std.fmt.bufPrint(&head, "{s}{s}", .{ wrap.truncate(&hb, if (h.len > 0) h else "thinking", @max(room_h, 4)), timer });
        },
    } catch "";
    var cut: [200]u8 = undefined;
    const room = @max(width, 12) - 3;
    const lab = wrap.truncate(&cut, label, room);
    try w.print("\r\x1b[36m{s}\x1b[0m \x1b[2m{f}\x1b[0m\x1b[K", .{ spin[tick % spin.len], text.safe(lab) });
    widths[0] = 2 + text.width(lab);
    return 1;
}

test "the thinking frame is one clean line that fits, with the headline and the timer" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var st: State = .{ .phase = .thinking };
    // block art, fences, CJK and a long sentence in the thinking
    st.addThinking("████████████ ████████ ██████████████████████████\n```\nlet x = 1;\n```\n");
    st.addThinking("Okay, so let me sketch the characters for 思考は日本語で続きます、とても長い文です。 and then the plot of the story.\n");
    var ws: [1 + preview_lines]usize = undefined;
    for ([_]usize{ 80, 30, 14 }) |width| {
        out.clearRetainingCapacity();
        const n = try frame(&out.writer, &st, 3, 4.24, width, &ws);
        try std.testing.expectEqual(@as(usize, 1), n);
        try std.testing.expect(ws[0] < width);
        var vis: [512]u8 = undefined;
        const got = strip(&vis, out.written());
        try std.testing.expect(std.mem.indexOf(u8, got, "█") == null and std.mem.indexOf(u8, got, "`") == null);
        try std.testing.expect(std.mem.indexOfScalar(u8, out.written(), '\n') == null);
        try std.testing.expect(text.width(got) < width);
        try std.testing.expect(std.mem.indexOf(u8, got, "4.2s") != null); // the timer survives the cut
    }
    out.clearRetainingCapacity();
    _ = try frame(&out.writer, &st, 3, 4.24, 200, &ws);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "Sketching the characters") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "4.2s") != null);
}

test "a headline stays up for the dwell time" {
    var st: State = .{ .phase = .thinking };
    st.addThinking("Wait, I should check the first idea again.\n");
    try std.testing.expectEqualStrings("Checking the first idea again", st.current(0.1));
    st.addThinking("Now let me write the opening line of the story.\n");
    try std.testing.expectEqualStrings("Checking the first idea again", st.current(0.5));
    try std.testing.expectEqualStrings("Writing the opening line of the story", st.current(1.0));
}

test "the prompt frame shows progress when known" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var st: State = .{ .done = 512, .total = 2048 };
    var ws: [1 + preview_lines]usize = undefined;
    try std.testing.expectEqual(@as(usize, 1), try frame(&out.writer, &st, 0, 0.5, 80, &ws));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "reading prompt · 512/2K tokens · 25% · 0.5s") != null);
}

test "one spinner character, a context meter, and a tool phase line" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var st: State = .{ .phase = .thinking, .ctx_used = 1310, .ctx_limit = 32768 };
    st.addThinking("Now let me write the opening line of the story.\n");
    var ws: [1 + preview_lines]usize = undefined;
    _ = try frame(&out.writer, &st, 7, 1.0, 200, &ws);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "ctx 3%") != null);
    // the frame carries only the single spinner glyph, whatever the tick
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "⠋") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "⠙") == null);
    st.setTool("Read src/x.zig");
    out.clearRetainingCapacity();
    _ = try frame(&out.writer, &st, 1, 0.2, 80, &ws);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "Read src/x.zig") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "ctx 3%") != null);
}

test "tok/s shows when tokens have flowed, hidden at zero" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var st: State = .{ .phase = .thinking, .gen_tokens = 0 };
    var ws: [1 + preview_lines]usize = undefined;
    _ = try frame(&out.writer, &st, 0, 2.0, 200, &ws);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "tok/s") == null);
    st.gen_tokens = 101;
    out.clearRetainingCapacity();
    _ = try frame(&out.writer, &st, 0, 2.0, 200, &ws);
    // (101-1)/2.0 = 50 tok/s
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "50 tok/s") != null);
}

/// " · ctx {d}%" when the limit is known, plus " · {d} tok/s" once tokens flow
/// (`secs` is the phase clock; called from `frame` with the phase's secs, so the
/// rate needs secs: stored by the latest frame via `gen_secs`).
fn meterSuffix(buf: []u8, st: *const State) []const u8 {
    var tmp: [96]u8 = undefined;
    var pos: usize = 0;
    if (st.ctx_limit > 0) {
        const pct = @min(st.ctx_used * 100 / st.ctx_limit, 100);
        const s = std.fmt.bufPrint(&tmp, " · ctx {d}%", .{pct}) catch "";
        if (pos + s.len <= buf.len) {
            @memcpy(buf[pos..][0..s.len], s);
            pos += s.len;
        }
    }
    if (st.gen_tokens >= 2 and st.gen_secs > 0) {
        const rate = @as(f64, @floatFromInt(st.gen_tokens - 1)) / st.gen_secs;
        if (rate >= 1) {
            const s = std.fmt.bufPrint(&tmp, " · {d:.0} tok/s", .{rate}) catch "";
            if (pos + s.len <= buf.len) {
                @memcpy(buf[pos..][0..s.len], s);
                pos += s.len;
            }
        }
    }
    return buf[0..pos];
}

/// `s` without its escape sequences and carriage returns (tests).
pub fn strip(buf: []u8, s: []const u8) []const u8 {
    var n: usize = 0;
    var i: usize = 0;
    while (i < s.len) : (i += 1) {
        if (s[i] == 0x1b) {
            i += 1;
            while (i < s.len and !std.ascii.isAlphabetic(s[i])) i += 1;
        } else if (s[i] != '\r' and n < buf.len) {
            buf[n] = s[i];
            n += 1;
        }
    }
    return buf[0..n];
}

test "the live line drops control bytes from a tool call's text" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var st: State = .{};
    st.setTool("Bash x\x1b]52;c;QQ==\x07y");
    st.phase = .tool;
    var ws: [1 + preview_lines]usize = undefined;
    _ = try frame(&out.writer, &st, 0, 1.0, 80, &ws);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "Bash x ]52;c;QQ== y") != null);
    try std.testing.expect(std.mem.indexOfScalar(u8, out.written(), 7) == null);
}

test "a tool line is one line of plain bytes and a long one still shows on a wide terminal" {
    var st: State = .{};
    st.setTool("Bash a\nb\x1b[2J\x07");
    try std.testing.expectEqualStrings("Bash a b [2J ", st.tool_line[0..st.tool_len]);
    var long: [188]u8 = undefined;
    @memset(&long, 'u');
    st.setTool(&long);
    st.ctx_used = 5000;
    st.ctx_limit = 32768;
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var ws: [1 + preview_lines]usize = undefined;
    _ = try frame(&out.writer, &st, 0, 1.0, 400, &ws);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "uuuuuuuuuu") != null);
}
