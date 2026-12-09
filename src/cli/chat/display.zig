//! Where a streamed reply is shown: a live spinner area while the prompt is read and the
//! model thinks (collapsed to one line after, or thinking shown dim), then the answer
//! through the Markdown renderer. Implements turn.Sink.
const std = @import("std");
const Renderer = @import("render.zig").Renderer;
const Sink = @import("turn.zig").Sink;
const live = @import("live.zig");
const term = @import("term.zig");
const text = @import("text.zig");
const wrap = @import("wrap.zig");
const headline = @import("../../tok/headline.zig");

pub const Display = struct {
    out: *std.Io.Writer,
    io: std.Io,
    color: bool,
    width: usize = 80,
    /// stdout is a terminal: the width is asked again each reply and each frame
    tty: bool = false,
    show_thinking: bool = false,
    /// polled once a token: the sink's stop (Ctrl+C) and answer-now (Ctrl+A)
    poll: ?struct { ctx: *anyopaque, f: *const fn (*anyopaque) bool } = null,
    poll_now: ?struct { ctx: *anyopaque, f: *const fn (*anyopaque) bool } = null,

    md: Renderer = undefined,
    dim: Renderer = undefined,
    think: enum { none, live, shown, done } = .none,
    think_start: std.Io.Timestamp = undefined,
    head: [240]u8 = undefined,
    hn: usize = 0,
    started: bool = false,
    hinted: bool = false,

    // the live area: drawn by the ticker thread; `lock` guards it and `out` while it runs
    st: live.State = .{},
    on: bool = false,
    lines: usize = 0,
    widths: [1 + live.preview_lines]usize = undefined,
    tick: usize = 0,
    /// thinking chunks so far (a token each, near enough)
    think_n: usize = 0,
    t0: std.Io.Timestamp = undefined,
    lock: std.Io.Mutex = .init,
    ticker: ?std.Thread = null,

    pub fn sink(d: *Display) Sink {
        return .{ .ctx = d, .thinking = onThinking, .text = onText, .stop = onStop, .progress = onProgress, .answer_now = onNow };
    }

    /// Before the request: the spinner shows at once.
    pub fn begin(d: *Display) void {
        if (d.tty) d.width = term.width(1);
        // a column short of the edge: a full line leaves the cursor in no pending wrap
        d.md = .{ .out = d.out, .color = d.color, .width = d.width -| 1 };
        d.dim = .{ .out = d.out, .color = d.color, .width = d.width -| 1, .markdown = false, .base = "\x1b[2;3m" };
        d.think = .none;
        d.think_n = 0;
        d.hn = 0;
        d.started = false;
        if (!d.color) return;
        d.st = .{};
        d.t0 = std.Io.Timestamp.now(d.io, .awake);
        d.on = true;
        d.lines = 0;
        if (d.poll != null) d.out.writeAll("\x1b[?25l") catch {}; // raw mode: Ctrl+C cannot kill us
        d.draw();
        d.out.flush() catch {};
        d.ticker = std.Thread.spawn(.{}, run, .{d}) catch null;
    }

    /// After the reply (or a failed one): close what is open.
    pub fn end(d: *Display) !void {
        d.stopLive();
        try d.closeThinking();
        try d.md.finish();
        try d.out.flush();
    }

    /// The ticker: wakes every 10 ms (so stopping is quick), redraws every 80 ms.
    fn run(d: *Display) void {
        var n: usize = 0;
        while (true) : (n += 1) {
            const ts: std.c.timespec = .{ .sec = 0, .nsec = 10 * std.time.ns_per_ms };
            _ = std.c.nanosleep(&ts, null);
            d.lock.lockUncancelable(d.io);
            defer d.lock.unlock(d.io);
            if (!d.on) return;
            if (n % 8 != 7) continue;
            d.tick += 1;
            if (d.tty) d.width = term.width(1);
            d.draw();
            d.out.flush() catch {};
        }
    }

    /// Up to the live area's first row: the rows its lines take now (a narrowed terminal
    /// re-flows them).
    fn home(d: *Display) void {
        const up = live.rows(d.widths[0..d.lines], d.width) -| 1;
        if (up > 0) d.out.print("\x1b[{d}A", .{up}) catch {};
    }

    /// Redraw the live area in place (under `lock` once the ticker runs), as one
    /// synchronized update (terminals without it ignore the marks): no flicker.
    fn draw(d: *Display) void {
        d.out.writeAll("\x1b[?2026h") catch {};
        d.home();
        const t = if (d.st.phase == .thinking) d.think_start else d.t0;
        d.lines = live.frame(d.out, &d.st, d.tick, secondsSince(d.io, t), d.width, &d.widths) catch 0;
        d.out.writeAll("\x1b[J\x1b[?2026l") catch {};
    }

    /// Erase the live area and stop the ticker.
    fn stopLive(d: *Display) void {
        d.lock.lockUncancelable(d.io);
        if (d.on) {
            if (d.tty) d.width = term.width(1);
            d.home();
            d.out.writeAll("\r\x1b[J") catch {};
            if (d.poll != null) d.out.writeAll("\x1b[?25h") catch {};
            d.on = false;
            d.lines = 0;
        }
        d.lock.unlock(d.io);
        if (d.ticker) |t| t.join();
        d.ticker = null;
    }

    fn cast(ctx: *anyopaque) *Display {
        return @ptrCast(@alignCast(ctx));
    }

    fn onStop(ctx: *anyopaque) bool {
        const d = cast(ctx);
        const p = d.poll orelse return false;
        return p.f(p.ctx);
    }

    fn onNow(ctx: *anyopaque) bool {
        const d = cast(ctx);
        const p = d.poll_now orelse return false;
        return p.f(p.ctx);
    }

    fn onProgress(ctx: *anyopaque, done: usize, total: usize) void {
        const d = cast(ctx);
        d.lock.lockUncancelable(d.io);
        defer d.lock.unlock(d.io);
        d.st.done = done;
        d.st.total = total;
    }

    fn onThinking(ctx: *anyopaque, bytes: []const u8) !void {
        const d = cast(ctx);
        if (d.think == .none) {
            d.think_start = std.Io.Timestamp.now(d.io, .awake);
            d.think = if (d.show_thinking) .shown else .live;
            if (d.think == .shown) d.stopLive();
        }
        if (d.think == .done) return;
        d.think_n += 1;
        for (bytes) |b| if (d.hn < d.head.len) {
            const c: u8 = if (b < 0x20 or b == 0x7f) ' ' else b;
            if (d.hn > 0 and d.head[d.hn - 1] == 0xc2 and text.c1(c)) { // U+0080-U+009F
                d.head[d.hn - 1] = ' ';
            } else if (!(c == ' ' and (d.hn == 0 or d.head[d.hn - 1] == ' '))) {
                d.head[d.hn] = c;
                d.hn += 1;
            }
        };
        if (d.think == .shown) {
            d.fit();
            try d.dim.feed(bytes);
            try d.out.flush();
            return;
        }
        d.lock.lockUncancelable(d.io);
        defer d.lock.unlock(d.io);
        d.st.phase = .thinking;
        d.st.addThinking(bytes);
    }

    fn onText(ctx: *anyopaque, bytes: []const u8) !void {
        const d = cast(ctx);
        var b = bytes;
        if (!d.started) { // the blank lines after </think>
            b = std.mem.trimStart(u8, b, " \n\r\t");
            if (b.len == 0) return;
            d.started = true;
            d.stopLive();
        }
        try d.closeThinking();
        d.fit();
        try d.md.feed(b);
        try d.out.flush();
    }

    /// A resized terminal: wrap the rest at the new width.
    fn fit(d: *Display) void {
        if (!d.tty) return;
        const w = term.width(1);
        if (w == d.width) return;
        d.width = w;
        d.md.width = w -| 1;
        d.dim.width = w -| 1;
    }

    fn closeThinking(d: *Display) !void {
        var buf: [512]u8 = undefined;
        switch (d.think) {
            .none, .done => return,
            .shown => {
                try d.dim.finish();
                if (d.color) try d.out.writeAll(d.summary(&buf, secondsSince(d.io, d.think_start), false));
            },
            .live => if (d.color) {
                try d.out.writeAll(d.summary(&buf, secondsSince(d.io, d.think_start), true));
                d.hinted = true;
            },
        }
        d.think = .done;
    }

    /// "∴ thought 2.2s · 380 tok · first words of the reasoning…", one dim line (the gist
    /// only when the thinking was not shown).
    fn summary(d: *const Display, buf: []u8, secs: f64, gist_too: bool) []const u8 {
        var pre: [64]u8 = undefined;
        const p = std.fmt.bufPrint(&pre, "∴ thought {d:.1}s · {d} tok", .{ secs, d.think_n }) catch "∴ thought";
        if (!gist_too) return std.fmt.bufPrint(buf, "\x1b[2m{s}\x1b[0m\n", .{p}) catch "";
        const hint = if (d.hinted) "" else " (/think show)";
        const used = text.width(p) + hint.len + 4;
        var gb: [240]u8 = undefined;
        var gist = headline.clean(&gb, text.completePrefix(d.head[0..d.hn])); // no art, fences or marks
        if (std.mem.indexOf(u8, gist, ". ")) |dot| gist = gist[0 .. dot + 1];
        var cut: [256]u8 = undefined;
        const g = if (d.width > used + 8) wrap.truncate(&cut, gist, d.width - used) else "";
        return std.fmt.bufPrint(buf, "\x1b[2m{s}{s}{s}{s}\x1b[0m\n", .{ p, if (g.len > 0) " · " else "", g, hint }) catch "";
    }
};

fn secondsSince(io: std.Io, t: std.Io.Timestamp) f64 {
    const ns = t.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds;
    return @as(f64, @floatFromInt(ns)) / 1e9;
}

test "the collapsed thought fits on one line" {
    var d: Display = .{ .out = undefined, .io = std.testing.io, .color = true, .width = 76, .think_n = 380 };
    const r = "The user has just said \"hello\" — a simple greeting. There's no complex task here.";
    @memcpy(d.head[0..r.len], r);
    d.hn = r.len;
    var buf: [512]u8 = undefined;
    var vis: [512]u8 = undefined;
    const l = live.strip(&vis, d.summary(&buf, 2.2, true));
    try std.testing.expectEqualStrings("∴ thought 2.2s · 380 tok · The user has just said \"hello\"… (/think show)\n", l);
    try std.testing.expect(text.width(l) < 76);
    d.hinted = true;
    d.width = 40;
    try std.testing.expectEqualStrings("∴ thought 2.2s · 380 tok · The user…\n", live.strip(&vis, d.summary(&buf, 2.2, true)));
    try std.testing.expectEqualStrings("∴ thought 2.2s · 380 tok\n", live.strip(&vis, d.summary(&buf, 2.2, false)));
}

fn never(_: *anyopaque) bool {
    return false;
}

test "plain output is the reply alone; a terminal gets the spinner and its cursor back" {
    for ([_]bool{ false, true }) |color| {
        var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
        defer out.deinit();
        var d: Display = .{ .out = &out.writer, .io = std.testing.io, .color = color, .width = 40 };
        var dummy: u8 = 0;
        d.poll = .{ .ctx = &dummy, .f = never };
        d.begin();
        const s = d.sink();
        s.progress.?(s.ctx, 3, 9);
        try s.thinking(s.ctx, "Let me think about this.");
        try s.text(s.ctx, "\n\nHello **there**, a reply long enough to wrap.");
        try d.end();
        const got = out.written();
        if (!color) {
            try std.testing.expectEqualStrings("Hello **there**, a reply long enough to wrap.\n", got);
            continue;
        }
        const hide = std.mem.indexOf(u8, got, "\x1b[?25l").?;
        try std.testing.expect(std.mem.lastIndexOf(u8, got, "\x1b[?25h").? > hide);
        try std.testing.expect(std.mem.indexOf(u8, got, "∴ thought") != null);
        try std.testing.expect(std.mem.indexOf(u8, got, "\x1b[1mthere") != null);
    }
}
