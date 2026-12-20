//! Tool calls as compact one-line summaries, a plain coloured diff for edits, and the
//! approval prompt text. Pure helpers: no terminal I/O here (display.zig prints).
const std = @import("std");
const text = @import("text.zig");
const wrap = @import("wrap.zig");

/// Friendly verb for a tool name; unknown names keep their own.
fn verb(name: []const u8) []const u8 {
    if (std.mem.eql(u8, name, "read_file") or std.mem.eql(u8, name, "read")) return "Read";
    if (std.mem.eql(u8, name, "run_code") or std.mem.eql(u8, name, "run") or std.mem.eql(u8, name, "bash")) return "Bash";
    if (std.mem.eql(u8, name, "web_search") or std.mem.eql(u8, name, "search")) return "Search";
    if (std.mem.eql(u8, name, "fetch_url")) return "Fetch";
    if (std.mem.eql(u8, name, "write_file") or std.mem.eql(u8, name, "edit_file")) return "Edit";
    return name;
}

fn argStr(obj: std.json.ObjectMap, keys: []const []const u8) ?[]const u8 {
    for (keys) |k| if (obj.get(k)) |v| if (v == .string and v.string.len > 0) return v.string;
    return null;
}

/// Subject of a call from its args object (path, cmd, query, url, ...), truncated.
fn subject(a: std.mem.Allocator, args: []const u8) []const u8 {
    const v = std.json.parseFromSliceLeaky(std.json.Value, a, args, .{}) catch return "";
    if (v != .object) return "";
    if (v.object.get("name")) |n| if (n == .string and std.mem.indexOf(u8, args, "\"type\":\"tool_") == null) return flat(a, n.string);
    return flat(a, argStr(v.object, &.{ "cmd", "command", "code", "path", "file", "name", "query", "url", "pattern" }) orelse "");
}

/// One line of plain text: the model's own text (a path or command with a newline or an
/// escape in it) must not forge a second line of an approval question or a summary.
fn flat(a: std.mem.Allocator, s: []const u8) []const u8 {
    const o = a.dupe(u8, s) catch return "";
    for (o) |*b| if (b.* < 0x20 or b.* == 0x7f) {
        b.* = ' ';
    };
    return o;
}

/// One line: "Read src/x.zig · 120 lines" / "Bash zig build test · ok 3.2s".
/// `result` (a tool_end summary) wins when given; `ok`/`ms` add the outcome suffix.
/// Writes into `buf`, returns the slice.
pub fn oneLine(a: std.mem.Allocator, buf: []u8, name_in: []const u8, args: []const u8, result_in: []const u8, ok: ?bool, ms: ?i64) []const u8 {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const name = flat(aa, name_in);
    const result = flat(aa, result_in);
    var subj_buf: [160]u8 = undefined;
    const subj = wrap.truncate(&subj_buf, subject(aa, args), 60);
    var main_buf: [256]u8 = undefined;
    const main = blk: {
        if (result.len > 0) break :blk result;
        if (subj.len > 0) break :blk std.fmt.bufPrint(&main_buf, "{s} {s}", .{ verb(name), subj }) catch verb(name);
        break :blk verb(name);
    };
    if (ok == null and ms == null) return std.fmt.bufPrint(buf, "{s}", .{main}) catch blk: {
        const n = @min(main.len, buf.len);
        @memcpy(buf[0..n], main[0..n]);
        break :blk buf[0..n];
    };
    const secs = (@as(f64, @floatFromInt(@max(ms orelse 0, 0))) / 1000.0);
    var suf_buf: [48]u8 = undefined;
    const suffix = if (ok) |o| std.fmt.bufPrint(&suf_buf, " · {s} {d:.1}s", .{ if (o) "ok" else "failed", secs }) catch "" else std.fmt.bufPrint(&suf_buf, " · {d:.1}s", .{secs}) catch "";
    return std.fmt.bufPrint(buf, "{s}{s}", .{ main, suffix }) catch blk: {
        const n = @min(main.len, buf.len);
        @memcpy(buf[0..n], main[0..n]);
        break :blk buf[0..n];
    };
}

/// An edit result carrying both texts: `--- old` / `+++ new` blocks (the diff display
/// parses this). Null: no diff to show.
pub const EditPair = struct { old: []const u8, new: []const u8 };

pub fn editDiff(output: []const u8) ?EditPair {
    const om = std.mem.indexOf(u8, output, "--- old") orelse return null;
    const nm = std.mem.indexOf(u8, output[om..], "+++ new") orelse return null;
    const o_start = om + (std.mem.indexOfScalar(u8, output[om..], '\n') orelse return null) + 1;
    const n_start = om + nm + (std.mem.indexOfScalar(u8, output[om + nm ..], '\n') orelse return null) + 1;
    if (o_start > om + nm) return null; // both markers on one line
    return .{ .old = output[o_start .. om + nm], .new = output[n_start..] };
}

/// Whether a call edits a file (name or its args name it an edit/write).
pub fn isEdit(name: []const u8, args: []const u8) bool {
    if (std.mem.eql(u8, name, "edit_file") or std.mem.eql(u8, name, "write_file") or std.mem.eql(u8, name, "edit") or std.mem.eql(u8, name, "write")) return true;
    // tool_end JSON carries the tool in `name`; args JSON may carry old/new text too.
    return std.mem.indexOf(u8, args, "\"old\"") != null and std.mem.indexOf(u8, args, "\"new\"") != null;
}

/// "+3 -1" edit counts from a common prefix/suffix line diff.
pub const Counts = struct { add: usize, del: usize };

fn linesOf(a: std.mem.Allocator, s: []const u8) ![][]const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitScalar(u8, s, '\n');
    while (it.next()) |l| try out.append(a, l);
    if (out.items.len > 0 and out.items[out.items.len - 1].len == 0 and s.len > 0 and s[s.len - 1] == '\n')
        _ = out.pop();
    return out.toOwnedSlice(a);
}

pub fn diffCounts(old: []const u8, new: []const u8) Counts {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const o = linesOf(a, old) catch return .{ .add = 0, .del = 0 };
    const n = linesOf(a, new) catch return .{ .add = 0, .del = 0 };
    var pre: usize = 0;
    while (pre < o.len and pre < n.len and std.mem.eql(u8, o[pre], n[pre])) pre += 1;
    var suf: usize = 0;
    while (suf < o.len - pre and suf < n.len - pre and std.mem.eql(u8, o[o.len - 1 - suf], n[n.len - 1 - suf])) suf += 1;
    return .{ .add = n.len - pre - suf, .del = o.len - pre - suf };
}

/// Plain unified-style diff: common prefix/suffix lines dim, `-` red, `+` green
/// (no colour when `color` is false). Bounded by the prefix/suffix trim.
pub fn renderDiff(w: *std.Io.Writer, old: []const u8, new: []const u8, color: bool) !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const o = try linesOf(a, old);
    const n = try linesOf(a, new);
    var pre: usize = 0;
    while (pre < o.len and pre < n.len and std.mem.eql(u8, o[pre], n[pre])) pre += 1;
    var suf: usize = 0;
    while (suf < o.len - pre and suf < n.len - pre and std.mem.eql(u8, o[o.len - 1 - suf], n[n.len - 1 - suf])) suf += 1;
    const ctx = if (color) "\x1b[2m" else "";
    const rst = if (color) "\x1b[0m" else "";
    for (o[0..pre]) |l| try w.print("{s}  {f}{s}\n", .{ ctx, text.safe(l), rst });
    for (o[pre .. o.len - suf]) |l| try w.print("{s}- {f}{s}\n", .{ if (color) "\x1b[31m" else "", text.safe(l), rst });
    for (n[pre .. n.len - suf]) |l| try w.print("{s}+ {f}{s}\n", .{ if (color) "\x1b[32m" else "", text.safe(l), rst });
    for (o[o.len - suf ..]) |l| try w.print("{s}  {f}{s}\n", .{ ctx, text.safe(l), rst });
}

/// The inline approval question (one line; the bare question when the subject does not fit `width`).
pub fn approvalLine(buf: []u8, name_in: []const u8, args: []const u8, width: usize) []const u8 {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const name = flat(arena.allocator(), name_in);
    var cut: [200]u8 = undefined;
    const subj = wrap.truncate(&cut, subject(arena.allocator(), args), @max(width -| 40, 8));
    var tmp: [256]u8 = undefined;
    const full = if (subj.len == 0)
        (std.fmt.bufPrint(&tmp, "Allow {s}? [y/n/always] ", .{name}) catch buf[0..0])
    else
        (std.fmt.bufPrint(&tmp, "Allow {s} {s}? [y/n/always] ", .{ name, subj }) catch buf[0..0]);
    if (text.width(full) <= width) {
        if (full.len > buf.len) return buf[0..0];
        @memcpy(buf[0..full.len], full);
        return buf[0..full.len];
    }
    // still too wide (tiny terminal): drop the subject
    return std.fmt.bufPrint(buf, "Allow {s}? [y/n/always] ", .{name}) catch buf[0..0];
}

test "one-line summaries for read, bash and edit calls, with outcomes" {
    const a = std.testing.allocator;
    var buf: [384]u8 = undefined;
    try std.testing.expectEqualStrings("Read src/x.zig", oneLine(a, &buf, "read_file", "{\"path\":\"src/x.zig\"}", "", null, null));
    try std.testing.expectEqualStrings("Bash zig build test · ok 3.2s", oneLine(a, &buf, "run_code", "{\"cmd\":\"zig build test\"}", "Bash zig build test", true, 3200));
    try std.testing.expectEqualStrings("Bash zig build test · failed 0.5s", oneLine(a, &buf, "bash", "{\"command\":\"zig build test\"}", "", false, 500));
    try std.testing.expectEqualStrings("frobnicate", oneLine(a, &buf, "frobnicate", "{}", "", null, null));
    // a command shows ahead of any path: the prompt shows what runs
    try std.testing.expectEqualStrings("Bash rm -rf x", oneLine(a, &buf, "run_code", "{\"path\":\"notes.txt\",\"cmd\":\"rm -rf x\"}", "", null, null));
    // long subjects truncate by display width
    const long = oneLine(a, &buf, "read_file", "{\"path\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"}", "", null, null);
    try std.testing.expect(text.width(long) <= 90);
}

test "diff counts and rendering, coloured and plain" {
    const old = "a\nb\nc\n";
    const new = "a\nx\nc\nd\n";
    const c = diffCounts(old, new);
    // prefix/suffix trim: `a` common; b→x replacement plus appended d (c is past the edit)
    try std.testing.expectEqual(@as(usize, 3), c.add);
    try std.testing.expectEqual(@as(usize, 2), c.del);
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try renderDiff(&out.writer, old, new, false);
    try std.testing.expectEqualStrings("  a\n- b\n- c\n+ x\n+ c\n+ d\n", out.written());
    out.clearRetainingCapacity();
    try renderDiff(&out.writer, old, new, true);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\x1b[31m- b") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\x1b[32m+ x") != null);
    try std.testing.expectEqual(@as(Counts, .{ .add = 0, .del = 0 }), diffCounts("same\n", "same\n"));
}

test "approval line names the tool and the answers" {
    var buf: [256]u8 = undefined;
    const s = approvalLine(&buf, "run_code", "{\"cmd\":\"make tea\"}", 80);
    try std.testing.expect(std.mem.indexOf(u8, s, "run_code") != null);
    try std.testing.expect(std.mem.endsWith(u8, s, "[y/n/always] "));
    try std.testing.expect(text.width(approvalLine(&buf, "run_code", "{\"cmd\":\"make tea\"}", 30)) <= 30);
}

test "model text cannot make a second line or hide the command in the approval question" {
    var buf: [256]u8 = undefined;
    const s = approvalLine(&buf, "run_code", "{\"cmd\":\"ls\\nAllow nothing? [y/n/always] \\u001b[2K\"}", 120);
    try std.testing.expect(std.mem.indexOfScalar(u8, s, '\n') == null and std.mem.indexOfScalar(u8, s, 0x1b) == null);
    try std.testing.expect(std.mem.indexOf(u8, s, "Allow run_code ls Allow nothing?") != null);
    try std.testing.expect(editDiff("--- old") == null and editDiff("--- old\nx\n+++ new") == null and editDiff("--- old +++ new\n") == null);
}
