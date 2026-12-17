//! `@file` completion over `git ls-files` (fallback: tracked-looking paths in cwd).
const std = @import("std");

/// The word being completed: from `@` at `cur` backwards over path chars; null if none.
pub fn atWord(line: []const u8, cur: usize) ?struct { start: usize, word: []const u8 } {
    var i = @min(cur, line.len);
    while (i > 0) {
        i -= 1;
        const c = line[i];
        if (c == '@') return .{ .start = i, .word = line[i + 1 .. cur] };
        if (!(std.ascii.isAlphanumeric(c) or c == '_' or c == '-' or c == '.' or c == '/')) return null;
    }
    return null;
}

/// Paths (one per line) from `git ls-files` in `dir`; null when git fails/unavailable.
pub fn gitFiles(io: std.Io, a: std.mem.Allocator, dir: []const u8) ?[]u8 {
    const argv = [_][]const u8{ "git", "-C", dir, "ls-files" };
    const r = std.process.run(a, io, .{ .argv = &argv, .stdout_limit = .limited(16 << 20), .stderr_limit = .limited(1 << 16) }) catch return null;
    a.free(r.stderr);
    if (!r.term.success() or r.stdout.len == 0) {
        a.free(r.stdout);
        return null;
    }
    return r.stdout;
}

/// Entries of a directory listing shaped like `git ls-files` output (test fallback).
pub fn listDir(io: std.Io, a: std.mem.Allocator, dir: []const u8) ![]u8 {
    var d = try std.Io.Dir.cwd().openDir(io, if (dir.len > 0) dir else ".", .{ .iterate = true });
    defer d.close(io);
    var out: std.Io.Writer.Allocating = .init(a);
    var it = d.iterate();
    while (try it.next(io)) |e| {
        if (e.name[0] == '.') continue;
        try out.writer.writeAll(e.name);
        try out.writer.writeAll("\n");
    }
    return out.toOwnedSlice();
}

/// Candidates from `listing` matching `word` (prefix, case-sensitive), longest common
/// prefix completion written to `buf`: appended candidates to `list` when ambiguous.
pub fn completeWord(listing: []const u8, word: []const u8, buf: []u8, list: *std.ArrayList([]const u8), a: std.mem.Allocator) !?[]const u8 {
    list.clearRetainingCapacity();
    var it = std.mem.splitScalar(u8, listing, '\n');
    while (it.next()) |p| {
        const path = std.mem.trimEnd(u8, p, "\r");
        if (path.len == 0) continue;
        if (std.mem.startsWith(u8, path, word)) try list.append(a, path);
    }
    if (list.items.len == 0) return null;
    var common = list.items[0];
    for (list.items[1..]) |n| {
        var k: usize = 0;
        while (k < common.len and k < n.len and common[k] == n[k]) k += 1;
        common = common[0..k];
    }
    if (list.items.len > 1 and common.len == word.len) return null;
    if (common.len > buf.len) return null;
    const tail = if (list.items.len == 1) " " else "";
    if (common.len + tail.len > buf.len) return null;
    list.clearRetainingCapacity();
    return try std.fmt.bufPrint(buf, "{s}{s}", .{ common, tail });
}

/// One line of approval input from the raw reader: bytes until y/n/always + Enter,
/// echoed by the caller. `feed` is stateful via `state` (the poller's typeahead).
pub const Answer = enum { allow, deny, always };
pub fn parseAnswer(s: []const u8) Answer {
    const t = std.mem.trim(u8, s, " \t\r\n");
    if (t.len >= 6 and std.ascii.eqlIgnoreCase(t[0..6], "always")) return .always;
    if (t.len > 0 and (t[0] == 'y' or t[0] == 'Y')) return .allow;
    return .deny;
}

test "@word extraction and completion over a listing" {
    const a = std.testing.allocator;
    const w = atWord("look @src/ma", 12).?;
    try std.testing.expectEqualStrings("src/ma", w.word);
    try std.testing.expectEqual(@as(usize, 5), w.start);
    try std.testing.expect(atWord("no at here", 10) == null);
    try std.testing.expect(atWord("a@b c", 3) != null);
    var list: std.ArrayList([]const u8) = .empty;
    defer list.deinit(a);
    var buf: [256]u8 = undefined;
    const listing = "src/main.zig\nsrc/math.zig\ndocs/16-cli-and-config.md\n";
    try std.testing.expectEqualStrings("src/main.zig ", (try completeWord(listing, "src/main.zig", &buf, &list, a)).?);
    try std.testing.expect((try completeWord(listing, "src/ma", &buf, &list, a)) == null);
    try std.testing.expectEqual(@as(usize, 2), list.items.len);
    try std.testing.expectEqualStrings("src/ma", (try completeWord(listing, "src/", &buf, &list, a)).?);
}

test "approval answers parse y/n/always" {
    try std.testing.expectEqual(Answer.allow, parseAnswer("y\n"));
    try std.testing.expectEqual(Answer.allow, parseAnswer("YES"));
    try std.testing.expectEqual(Answer.always, parseAnswer("always"));
    try std.testing.expectEqual(Answer.always, parseAnswer("ALWAYS"));
    try std.testing.expectEqual(Answer.deny, parseAnswer("n"));
    try std.testing.expectEqual(Answer.deny, parseAnswer(""));
    try std.testing.expectEqual(Answer.deny, parseAnswer("\r"));
}

test "gitFiles outside a repository frees what git printed" {
    // the testing allocator reports a leak of git's stderr or stdout
    try std.testing.expect(gitFiles(std.testing.io, std.testing.allocator, "/") == null);
}
