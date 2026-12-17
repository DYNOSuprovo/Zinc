//! The input loops: the raw-mode line editor, a plain line reader for dumb terminals, and
//! the one-shot reply.
const std = @import("std");
const term = @import("term.zig");
const cmds = @import("commands.zig");
const text_mod = @import("text.zig");
const ed_zig = @import("editor.zig");
const View = @import("view.zig").View;
const Chat = @import("repl.zig").Chat;
const History = ed_zig.History;
const shutdown = @import("../../sys/shutdown.zig");
const files = @import("files.zig");

pub fn oneShot(c: *Chat, msg: []const u8) !u8 {
    c.send(msg) catch |e| {
        if (e == error.ReplyFailed) return 1;
        return e;
    };
    return 0;
}

pub fn interactive(c: *Chat, hist_path: []const u8) !void {
    var hist = History.init(c.gpa, 1000);
    defer hist.deinit();
    hist.load(c.io, hist_path);
    defer hist.save(c.io, hist_path) catch {};
    // the line editor needs cursor movement, not color: NO_COLOR keeps it, uncolored
    if (!term.editable(0) or !term.editable(1)) return cooked(c, &hist);
    var raw = term.Raw.enter(0, c.disp.out) catch return cooked(c, &hist);
    defer raw.leave();
    // engine diagnostics must not land in the live line: stderr to a file, shown above the prompt
    var fp: [600]u8 = undefined;
    if (std.fmt.bufPrintSentinel(&fp, "{s}/chat_diag.log", .{std.fs.path.dirname(hist_path) orelse "."}, 0)) |p| c.diag.start(p) else |_| {}
    defer c.diag.stop(c.gpa);
    // Ctrl+C is a key here; SIGTERM ends the session like Ctrl+D
    shutdown.install() catch {};
    term.watchResize();
    var poller: term.Poller = .{ .gpa = c.gpa };
    defer poller.typeahead.deinit(c.gpa);
    defer poller.line.deinit(c.gpa);
    c.disp.poll = .{ .ctx = &poller, .f = term.Poller.check };
    c.disp.poll_now = .{ .ctx = &poller, .f = term.Poller.answerNowCheck };
    defer c.disp.poll = null;
    defer c.disp.poll_now = null;
    c.disp.ask = .{ .f = readApproval, .ctx = &poller };
    defer c.disp.ask = null;

    var ed = ed_zig.Editor.init(c.gpa, &hist);
    defer ed.deinit();
    var view: View = .{ .color = c.disp.color };
    var list: std.ArrayList([]const u8) = .empty;
    defer list.deinit(c.gpa);
    const out = c.disp.out;
    while (true) {
        ed.reset();
        c.diag.flush(c.gpa, out, c.disp.color);
        const action = try readLine(c, &ed, &view, &poller, &list);
        switch (action) {
            .eof => {
                try out.writeAll("\n");
                try out.flush();
                return;
            },
            .submit => {
                const line = try c.gpa.dupe(u8, ed.line());
                defer c.gpa.free(line);
                try hist.add(line);
                c.disp.width = term.width(1);
                if (!try c.line(line)) return;
            },
            else => {},
        }
    }
}

/// Read one approval answer (raw bytes): echo, Enter to send, Esc/Ctrl+C cancels
/// (deny), 60 s timeout (deny). Output goes to stdout (the prompt's writer) so the
/// echoed answer sits under the approval line.
fn readApproval(ctx: *anyopaque, out: ?*std.Io.Writer) anyerror![]const u8 {
    const p: *term.Poller = @ptrCast(@alignCast(ctx));
    // what was typed before this prompt appeared (queued, or still unread) is not an
    // answer to it: it goes to the typeahead, for the composer
    // all of it, a long paste too (bounded: 4096 reads of 256 bytes); Ctrl+C typed ahead denies
    if (term.Poller.check(p)) return "";
    var reads: usize = 0;
    while (reads < 4096 and term.moreInput(p.fd)) : (reads += 1) if (term.Poller.check(p)) return "";
    return term.readApprovalLine(p.fd, out, &p.answer); // the answer lives in the Poller, not on this frame
}

/// `before` + "@" + the completed path + `tail`, whatever their length.
fn joinCompleted(gpa: std.mem.Allocator, before: []const u8, done: []const u8, tail: []const u8) ![]u8 {
    return std.fmt.allocPrint(gpa, "{s}@{s}{s}", .{ before, done, tail });
}

/// A key that resolved on the timeout (a lone Esc): Esc clears the line, or ends a Ctrl+R
/// search (then the search header must go too).
fn timedKey(ed: *ed_zig.Editor, view: *View, out: *std.Io.Writer, tk: @import("keys.zig").Key) !void {
    const act = try ed.apply(tk);
    view.searching = ed.searching;
    view.search_query = ed.search_query.items;
    if (act == .escape) try ed.setLine(""); // Esc at the prompt clears the line (like Ctrl+C once)
    if (act == .escape or act == .search or ed.searching) {
        try view.draw(out, ed.line(), ed.cur);
        try out.flush();
    }
}

/// Edit one line; returns .submit, .eof or .cancel.
fn readLine(c: *Chat, ed: *ed_zig.Editor, view: *View, poller: *term.Poller, list: *std.ArrayList([]const u8)) !ed_zig.Action {
    const out = c.disp.out;
    view.width = term.width(1);
    try view.draw(out, ed.line(), ed.cur);
    try out.flush();
    var buf: [1024]u8 = undefined;
    while (true) {
        var chunk: []const u8 = undefined;
        var more = false; // a paste is still arriving: draw once at its end
        if (poller.typeahead.items.len > 0) { // typed during the last reply
            const n = @min(buf.len, poller.typeahead.items.len);
            @memcpy(buf[0..n], poller.typeahead.items[0..n]);
            poller.typeahead.replaceRangeAssumeCapacity(0, n, &.{});
            chunk = buf[0..n];
        } else {
            var eof = false;
            const n = term.readSome(0, &buf, if (ed.parser.pending()) 40 else -1, &eof);
            if (n == 0) {
                if (eof) return .eof;
                if (ed.parser.timeout()) |tk| try timedKey(ed, view, out, tk);
                if (!term.resized()) continue;
                view.width = term.width(1); // SIGWINCH: redraw at the new width now
                try view.draw(out, ed.line(), ed.cur);
                try out.flush();
                continue;
            }
            chunk = buf[0..n];
            more = n == buf.len and term.moreInput(0);
        }
        for (chunk, 0..) |b, i| {
            const was_empty = ed.line().len == 0;
            switch (try ed.feed(b)) {
                .none => {},
                .submit, .eof => |a| {
                    try poller.typeahead.insertSlice(c.gpa, 0, chunk[i + 1 ..]);
                    // drawn first: a line typed ahead during the reply shows before it goes
                    try view.draw(out, ed.line(), ed.cur);
                    try view.finish(out, ed.line());
                    try out.flush(); // Enter shows at once, not with the first token
                    return a;
                },
                .cancel => {
                    try out.writeAll(" \x1b[2m^C\x1b[0m");
                    try view.finish(out, "");
                    // at an empty prompt a second Ctrl+C quits (not a double tap on the one
                    // that just stopped a reply)
                    const now = term.nowMs();
                    if (was_empty and now - poller.cancel_ms < 2000 and now - poller.stopped_ms > 500) return .eof;
                    if (was_empty) {
                        poller.cancel_ms = now;
                        try out.writeAll("\x1b[2m(Ctrl+C again or Ctrl+D to quit)\x1b[0m\n");
                    }
                    try poller.typeahead.insertSlice(c.gpa, 0, chunk[i + 1 ..]);
                    return .cancel;
                },
                .complete => {
                    var cbuf: [256]u8 = undefined;
                    if (files.atWord(ed.line(), ed.cur)) |aw| {
                        const listing = files.gitFiles(c.io, c.gpa, ".") orelse files.listDir(c.io, c.gpa, ".") catch "";
                        defer if (listing.len > 0) c.gpa.free(listing);
                        var fbuf: [512]u8 = undefined;
                        if (try files.completeWord(listing, aw.word, &fbuf, list, c.gpa)) |done| {
                            // the line before the word, the completion, then the tail after the cursor (any length)
                            const full = try joinCompleted(c.gpa, ed.line()[0..aw.start], done, ed.line()[ed.cur..]);
                            defer c.gpa.free(full);
                            try ed.setLine(full);
                        } else if (list.items.len > 1) {
                            try view.finish(out, ed.line());
                            try out.writeAll("\x1b[2m");
                            for (list.items) |n| try out.print("{f}  ", .{text_mod.safe(n)});
                            try out.writeAll("\x1b[0m\n");
                        }
                    } else if (try cmds.complete(ed.line(), &cbuf, list, c.gpa)) |s| {
                        try ed.setLine(s);
                    } else if (list.items.len > 1) {
                        try view.finish(out, ed.line());
                        try out.writeAll("\x1b[2m");
                        for (list.items) |n| try out.print("{f}  ", .{text_mod.safe(n)});
                        try out.writeAll("\x1b[0m\n");
                    }
                },
                .search => {
                    // Ctrl+R: redraw with the match (query shown in the line itself via editor)
                    view.searching = ed.searching;
                    view.search_query = ed.search_query.items;
                },
                .expand => {
                    try view.finish(out, ed.line());
                    try c.disp.expandLast();
                },
                .escape => {
                    try ed.setLine("");
                },
                .clear_screen => {
                    try out.writeAll("\x1b[H\x1b[2J");
                    view.cursor_row = 0;
                },
            }
        }
        if (more) continue;
        view.width = term.width(1);
        try view.draw(out, ed.line(), ed.cur);
        try out.flush();
    }
}

/// TERM=dumb or NO_COLOR: plain lines; a trailing backslash continues the message.
fn cooked(c: *Chat, hist: *History) !void {
    const out = c.disp.out;
    var buf: [64 * 1024]u8 = undefined;
    var r = std.Io.File.stdin().reader(c.io, &buf);
    var msg: std.ArrayList(u8) = .empty;
    defer msg.deinit(c.gpa);
    var lb: std.Io.Writer.Allocating = .init(c.gpa); // a line of any length
    defer lb.deinit();
    while (true) {
        try out.writeAll(if (msg.items.len == 0) "> " else ". ");
        try out.flush();
        lb.clearRetainingCapacity();
        const eof = if (r.interface.streamDelimiter(&lb.writer, '\n')) |_| blk: {
            r.interface.toss(1);
            break :blk false;
        } else |e| if (e == error.EndOfStream) true else return e;
        if (eof and lb.written().len == 0) {
            if (msg.items.len > 0) { // a last line ending in a backslash is still a message
                const m = std.mem.trimEnd(u8, msg.items, "\n");
                try hist.add(m);
                _ = try c.line(m);
            }
            return;
        }
        const t = std.mem.trimEnd(u8, lb.written(), "\r");
        if (std.mem.endsWith(u8, t, "\\")) {
            try msg.appendSlice(c.gpa, t[0 .. t.len - 1]);
            try msg.append(c.gpa, '\n');
            continue;
        }
        try msg.appendSlice(c.gpa, t);
        defer msg.clearRetainingCapacity();
        try hist.add(msg.items);
        if (!try c.line(msg.items) or shutdown.requested()) return;
    }
}

test "typed-ahead text does not answer an approval prompt and is kept for the composer" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // no AF_UNIX socketpair
    const libc = std.c;
    var fds: [2]libc.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds));
    defer _ = libc.close(fds[0]);
    defer _ = libc.close(fds[1]);
    var p: term.Poller = .{ .fd = fds[0], .gpa = std.testing.allocator };
    defer p.typeahead.deinit(std.testing.allocator);
    defer p.line.deinit(std.testing.allocator);
    try p.typeahead.appendSlice(std.testing.allocator, "yes please\ny\n"); // queued during the reply
    _ = libc.write(fds[1], "always\n", 7); // typed after the last poll, before the prompt
    var big: [1000]u8 = undefined; // a long paste, more than one drain read
    @memset(&big, 'y');
    big[big.len - 1] = '\n';
    _ = libc.write(fds[1], &big, big.len);
    const T = struct {
        fn answer(fd: libc.fd_t) void {
            const ts: libc.timespec = .{ .sec = 0, .nsec = 300 * std.time.ns_per_ms };
            _ = libc.nanosleep(&ts, null);
            _ = libc.write(fd, "n\n", 2);
        }
    };
    const th = try std.Thread.spawn(.{}, T.answer, .{fds[1]});
    defer th.join();
    const got = try readApproval(&p, null);
    try std.testing.expectEqualStrings("n", got);
    // the answer is Poller storage, not the dead frame of readApproval
    try std.testing.expect(@intFromPtr(got.ptr) == @intFromPtr(&p.answer));
    try std.testing.expectEqual(@as(usize, "yes please\ny\nalways\n".len + 1000), p.typeahead.items.len);
    try std.testing.expect(std.mem.startsWith(u8, p.typeahead.items, "yes please\ny\nalways\n"));
}

test "Esc out of Ctrl+R takes the search header off the later prompts" {
    var hist = ed_zig.History.init(std.testing.allocator, 10);
    defer hist.deinit();
    try hist.add("older");
    var ed = ed_zig.Editor.init(std.testing.allocator, &hist);
    defer ed.deinit();
    var view: View = .{ .color = false };
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try std.testing.expectEqual(ed_zig.Action.search, try ed.feed(0x12)); // Ctrl+R
    view.searching = ed.searching; // the .search arm of readLine
    try std.testing.expect(view.searching);
    try std.testing.expectEqual(ed_zig.Action.none, try ed.feed(0x1b)); // a lone Esc waits for the timeout
    try timedKey(&ed, &view, &out.writer, ed.parser.timeout().?);
    try std.testing.expect(!view.searching and !ed.searching);
}

test "@-completion keeps the text around the word on long lines" {
    const before: [700]u8 = @splat('b');
    const tail: [700]u8 = @splat('t');
    const got = try joinCompleted(std.testing.allocator, &before, "src/file.zig", &tail);
    defer std.testing.allocator.free(got);
    try std.testing.expectEqual(@as(usize, 700 + 1 + "src/file.zig".len + 700), got.len);
    try std.testing.expect(std.mem.indexOf(u8, got, "file.zigtt") != null and std.mem.indexOf(u8, got, "b@src/file") != null);
}
