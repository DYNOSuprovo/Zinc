//! Where a streamed reply is shown: a live spinner area while the prompt is read and the
//! model thinks (collapsed to one line after, or thinking shown dim), then the answer
//! through the Markdown renderer. Implements turn.Sink.
const std = @import("std");
const libc = @import("../../sys/pc.zig").c;
const Renderer = @import("render.zig").Renderer;
const Sink = @import("turn.zig").Sink;
const live = @import("live.zig");
const term = @import("term.zig");
const text = @import("text.zig");
const wrap = @import("wrap.zig");
const headline = @import("../../tok/headline.zig");
const tools = @import("tools.zig");
const files = @import("files.zig");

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
    ctx_used: usize = 0,
    ctx_limit: usize = 0,
    /// answer source for approvals: reads one line (echoes, Esc/Ctrl+C cancels).
    /// `out` is stdout in loop; tests inject a fake that records the echo.
    ask: ?struct { ctx: *anyopaque, f: *const fn (*anyopaque, ?*std.Io.Writer) anyerror![]const u8 } = null,
    ask_buf: [256]u8 = undefined,
    /// last tool call in full (Ctrl+O shows it); owned copies, freed on the next
    last_tool: ?[]u8 = null,
    last_tool_out: ?[]u8 = null,
    gpa: std.mem.Allocator = std.heap.page_allocator,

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

    /// Seed the live status meters (context %); called by repl before each reply.
    pub fn seedMeters(d: *Display, used: usize, limit: usize) void {
        d.ctx_used = used;
        d.ctx_limit = limit;
        d.lock.lockUncancelable(d.io);
        defer d.lock.unlock(d.io);
        d.st.ctx_used = used;
        d.st.ctx_limit = limit;
    }

    pub fn sink(d: *Display) Sink {
        return .{ .ctx = d, .thinking = onThinking, .text = onText, .stop = onStop, .progress = onProgress, .answer_now = onNow, .tool_start = onToolStart, .tool = onTool, .approve = if (d.ask != null) onApproveDecision else null };
    }

    /// The live line shows what is running (State.setTool), kept until the tool ends.
    fn onToolStart(ctx: *anyopaque, line: []const u8) anyerror!void {
        const d = cast(ctx);
        d.lock.lockUncancelable(d.io);
        defer d.lock.unlock(d.io);
        d.st.setTool(line);
    }

    fn sinkDecision(ans: []const u8) []const u8 {
        return switch (files.parseAnswer(ans)) {
            .allow => "allow",
            .always => "always",
            .deny => "deny",
        };
    }

    /// Ctrl+O: print the last tool call in full (args, then output/preview).
    pub fn expandLast(d: *Display) !void {
        const call = d.last_tool orelse {
            try d.out.writeAll(if (d.color) "\x1b[2m(no tool call yet)\x1b[0m\n" else "(no tool call yet)\n");
            return d.out.flush();
        };
        try d.out.writeAll(if (d.color) "\x1b[2m" else "");
        try d.out.print("{f}", .{text.safe(call)});
        if (d.color) try d.out.writeAll("\x1b[0m");
        try d.out.writeAll("\n");
        if (d.last_tool_out) |o| {
            try d.out.print("{f}", .{text.safe(o)});
            if (!std.mem.endsWith(u8, o, "\n")) try d.out.writeAll("\n");
        }
        try d.out.flush();
    }

    fn onTool(ctx: *anyopaque, call_json: []const u8, sum: []const u8, output: []const u8, ok: bool, ms: i64) !void {
        const d = cast(ctx);
        d.lock.lockUncancelable(d.io);
        defer d.lock.unlock(d.io);
        d.st.tool_len = 0; // the tool is done: the live line takes the next phase
        var arena_state = std.heap.ArenaAllocator.init(d.gpa);
        defer arena_state.deinit();
        const a = arena_state.allocator();
        if (d.last_tool) |old| d.gpa.free(old);
        d.last_tool = d.gpa.dupe(u8, call_json) catch null;
        if (d.last_tool_out) |old| d.gpa.free(old);
        d.last_tool_out = if (output.len > 0) d.gpa.dupe(u8, output) catch null else null;
        // one-line summary, committed above the reply (scrollback, like Claude Code)
        if (!d.started) {
            d.stopLiveLocked();
            d.started = true;
        }
        try d.closeThinkingLocked();
        var buf: [384]u8 = undefined;
        // remote calls arrive as a ready summary with the tool_end JSON; no JSON parse needed
        var name: []const u8 = "tool";
        var args: []const u8 = call_json;
        if (sum.len == 0) {
            if (std.json.parseFromSliceLeaky(std.json.Value, a, call_json, .{})) |v| {
                if (v == .object) {
                    if (v.object.get("name")) |n| if (n == .string) {
                        name = n.string;
                    };
                    if (v.object.get("arguments")) |a2| {
                        args = std.json.Stringify.valueAlloc(a, a2, .{}) catch call_json;
                    }
                }
            } else |_| {}
        }
        const line = tools.oneLine(a, &buf, name, args, sum, ok, ms);
        if (d.color) try d.out.print("\x1b[36m{f}\x1b[0m\n", .{text.safe(line)}) else try d.out.print("{f}\n", .{text.safe(line)});
        // edit/write results: the diff (+counts on the line, the diff below) when the
        // output carries both an old and a new text; errors keep their first lines.
        if (ok and tools.isEdit(name, args)) {
            if (tools.editDiff(output)) |ed| {
                var cb: [512]u8 = undefined;
                const c = tools.diffCounts(ed.old, ed.new);
                try d.out.print("\x1b[2m+{d} -{d}\x1b[0m\n", .{ c.add, c.del });
                try tools.renderDiff(d.out, ed.old, ed.new, d.color);
                _ = &cb;
            } else if (output.len > 0) {
                try d.out.print("{f}", .{text.safe(output)});
                if (!std.mem.endsWith(u8, output, "\n")) try d.out.writeAll("\n");
            }
        } else if (!ok and output.len > 0) { // errors show their first lines
            var cut: [200]u8 = undefined;
            const first = firstLines(&cut, output, 3);
            try d.out.print("{f}", .{text.safe(first)});
            if (!std.mem.endsWith(u8, first, "\n")) try d.out.writeAll("\n");
        }
        try d.out.flush();
    }

    fn firstLines(buf: []u8, s: []const u8, max: usize) []const u8 {
        var n: usize = 0;
        var i: usize = 0;
        while (i < s.len and n < max) {
            if (s[i] == '\n') n += 1;
            i += 1;
        }
        const take = @min(i, buf.len);
        @memcpy(buf[0..take], s[0..take]);
        return buf[0..take];
    }

    fn onApproveDecision(ctx: *anyopaque, name: []const u8, args: []const u8, conv: []const u8) ![]const u8 {
        _ = conv;
        const d = cast(ctx);
        d.lock.lockUncancelable(d.io);
        defer d.lock.unlock(d.io);
        d.stopLiveLocked();
        var buf: [256]u8 = undefined;
        try d.out.print("{f}", .{text.safe(tools.approvalLine(&buf, name, args, d.width))});
        try d.out.flush();
        const ask = d.ask orelse return error.NoApproval;
        const ans = try ask.f(ask.ctx, d.out);
        return sinkDecision(ans);
    }

    /// kept for callers/tests that only need allow-vs-not
    fn onApprove(ctx: *anyopaque, name: []const u8, args: []const u8, conv: []const u8) !bool {
        return !std.mem.eql(u8, try onApproveDecision(ctx, name, args, conv), "deny");
    }

    /// Parse y/n/always from an answer line (via files.parseAnswer).
    pub fn parseApproval(ans: []const u8) enum { allow, deny, always } {
        return switch (files.parseAnswer(ans)) {
            .allow => .allow,
            .always => .always,
            .deny => .deny,
        };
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
        d.st.ctx_used = d.ctx_used;
        d.st.ctx_limit = d.ctx_limit;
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

    /// Free the kept last tool call (Ctrl+O copy).
    pub fn deinit(d: *Display) void {
        if (d.last_tool) |t| d.gpa.free(t);
        d.last_tool = null;
        if (d.last_tool_out) |t| d.gpa.free(t);
        d.last_tool_out = null;
    }

    /// The ticker: wakes every 10 ms (so stopping is quick), redraws every 80 ms.
    fn run(d: *Display) void {
        var n: usize = 0;
        while (true) : (n += 1) {
            const ts: libc.timespec = .{ .sec = 0, .nsec = 10 * std.time.ns_per_ms };
            _ = libc.nanosleep(&ts, null);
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

    /// Erase the live area and stop the ticker. Caller holds `lock` (Locked) or not.
    fn stopLiveLocked(d: *Display) void {
        if (d.on) {
            if (d.tty) d.width = term.width(1);
            d.home();
            d.out.writeAll("\r\x1b[J") catch {};
            if (d.poll != null) d.out.writeAll("\x1b[?25h") catch {};
            d.on = false;
            d.lines = 0;
        }
    }

    fn stopLive(d: *Display) void {
        d.lock.lockUncancelable(d.io);
        d.stopLiveLocked();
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
        d.st.gen_tokens = d.think_n;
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

    fn closeThinkingLocked(d: *Display) !void {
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

    fn closeThinking(d: *Display) !void {
        return d.closeThinkingLocked();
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
        return std.fmt.bufPrint(buf, "\x1b[2m{s}{s}{f}{s}\x1b[0m\n", .{ p, if (g.len > 0) " · " else "", text.safe(g), hint }) catch "";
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

test "approvals: always allows (not denied), y allows, empty denies" {
    try std.testing.expect(Display.parseApproval("always") == .always);
    try std.testing.expect(Display.parseApproval("y") == .allow);
    try std.testing.expect(Display.parseApproval("") == .deny);
    try std.testing.expectEqualStrings("always", Display.sinkDecision("always"));
    try std.testing.expectEqualStrings("allow", Display.sinkDecision("y"));
    try std.testing.expectEqualStrings("deny", Display.sinkDecision("n"));
}

test "a remote tool_start shows in the live line and tool_end clears it" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var d: Display = .{ .out = &out.writer, .io = std.testing.io, .color = false, .width = 80, .gpa = std.testing.allocator };
    d.begin();
    const s = d.sink();
    try s.tool_start.?(s.ctx, "Bash zig build test");
    try std.testing.expectEqual(@as(usize, 19), d.st.tool_len);
    try s.tool.?(s.ctx, "{}", "Bash zig build test", "ok output", true, 12);
    try std.testing.expectEqual(@as(usize, 0), d.st.tool_len);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "Bash zig build test") != null);
    try d.end();
    d.deinit();
}

test "an edit tool result shows its diff and counts" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var d: Display = .{ .out = &out.writer, .io = std.testing.io, .color = false, .width = 80, .gpa = std.testing.allocator };
    d.begin();
    const s = d.sink();
    try s.tool.?(s.ctx, "{\"name\":\"edit_file\",\"arguments\":{\"path\":\"a.zig\",\"old\":\"x\\n\",\"new\":\"y\\n\"}}", "Edit a.zig", "--- old\nx\n+++ new\ny\n", true, 3);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "Edit a.zig") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "+1 -1") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "- x") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "+ y") != null);
    try d.end();
    d.deinit();
}

test "per-line arena: tool lines do not leak on the GPA" {
    // onTool parses/summarises in a per-line arena freed on return; with the
    // testing allocator any leak of parse/valueAlloc memory fails this test.
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var d: Display = .{ .out = &out.writer, .io = std.testing.io, .color = false, .width = 80, .gpa = std.testing.allocator };
    d.begin();
    const s = d.sink();
    try s.tool.?(s.ctx, "{\"name\":\"read_file\",\"arguments\":{\"path\":\"src/x.zig\"}}", "", "fn main(){}", true, 1);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "Read src/x.zig") != null);
    try d.end();
    d.deinit();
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

test "tool text never reaches the terminal with control bytes; our colours and UTF-8 stay" {
    const evil = "a\x1b]52;c;QUJD\x07b\x1b[2Jc\xc2\x9bd\r e\xe6\x97\xa5 \xf0\x9f\x91\x8d";
    const clean = "a]52;c;QUJDb[2Jcd e日 👍";
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var d: Display = .{ .out = &out.writer, .io = std.testing.io, .color = true, .width = 80, .gpa = std.testing.allocator };
    // the summary line (model-supplied command), a failed result, a non-diff edit result
    try d.sink().tool.?(d.sink().ctx, "{\"name\":\"run_code\",\"arguments\":{\"cmd\":\"" ++ "x\\u001b]0;t\\u0007y" ++ "\"}}", "", evil, false, 5);
    try d.sink().tool.?(d.sink().ctx, "{\"name\":\"write_file\",\"arguments\":{\"path\":\"a\"}}", "Edit a", evil, true, 5);
    try d.expandLast();
    var bad: usize = 0;
    var i: usize = 0;
    const w = out.written();
    while (i < w.len) : (i += 1) {
        if (w[i] == 0x1b) { // only our own SGR colours: ESC [ digits/; m
            var j = i + 1;
            if (j < w.len and w[j] == '[') j += 1 else bad += 1;
            while (j < w.len and (std.ascii.isDigit(w[j]) or w[j] == ';')) j += 1;
            if (j < w.len and w[j] == 'm') i = j else bad += 1;
        } else if (w[i] == 7 or w[i] == '\r') bad += 1;
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
    try std.testing.expect(std.mem.indexOf(u8, w, clean) != null);
    try std.testing.expect(std.mem.indexOf(u8, w, "\x1b[36m") != null);
    try std.testing.expect(std.mem.indexOf(u8, w, "]0;t") != null); // the ESC went, the rest is plain text
    d.deinit();
}

test "the approval question is filtered too" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var d: Display = .{ .out = &out.writer, .io = std.testing.io, .color = false, .width = 100, .gpa = std.testing.allocator };
    const Ask = struct {
        fn f(_: *anyopaque, _: ?*std.Io.Writer) anyerror![]const u8 {
            return "n";
        }
    };
    var dummy: u8 = 0;
    d.ask = .{ .ctx = &dummy, .f = Ask.f };
    _ = try d.sink().approve.?(d.sink().ctx, "run_code", "{\"cmd\":\"ls\\u001b]52;c;QQ==\\u0007\"}", "c");
    try std.testing.expect(std.mem.indexOfScalar(u8, out.written(), 0x1b) == null);
    try std.testing.expect(std.mem.indexOfScalar(u8, out.written(), 7) == null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "ls ]52") != null);
}

test "the collapsed thought's gist drops control bytes" {
    var d: Display = .{ .out = undefined, .io = std.testing.io, .color = true, .width = 76, .think_n = 3 };
    const r = "Plan \x1b]52;c;QQ==\x07it now.";
    @memcpy(d.head[0..r.len], r);
    d.hn = r.len;
    var buf: [512]u8 = undefined;
    const got = d.summary(&buf, 1.0, true);
    try std.testing.expect(std.mem.indexOfScalar(u8, got, 7) == null);
    try std.testing.expect(std.mem.count(u8, got, "\x1b") == 2); // our own dim and reset
}
