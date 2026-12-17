//! `zn eval` records: one JSON line per run in ~/.zinc/evals/history.jsonl, and the
//! paired comparison with the last comparable run.
const std = @import("std");
const stats = @import("stats.zig");

pub const Sub = struct { name: []const u8, pass: usize };

/// One category. `n` counts scored items; errors (HTTP, sandbox) are left out of it.
pub const Cat = struct {
    name: []const u8,
    n: usize = 0,
    pass: usize = 0,
    lo: f64 = 0, // 95% Wilson interval of pass / n
    hi: f64 = 0,
    errors: usize = 0,
    truncated: usize = 0, // replies cut at max_tokens (scored as failures)
    tokens: usize = 0, // generated
    secs: f64 = 0,
    skipped: []const u8 = "", // why it did not run
    fail: []const []const u8 = &.{}, // item ids, for the paired compare
    err: []const []const u8 = &.{},
    sub: []const Sub = &.{}, // tools: choice, args, answer

    pub fn rate(c: Cat) f64 {
        return if (c.n == 0) 0 else @as(f64, @floatFromInt(c.pass)) / @as(f64, @floatFromInt(c.n));
    }
};

pub const Record = struct {
    v: u32 = 1,
    time: i64 = 0,
    suite: []const u8 = "", // quick, full, long, dry: compared only within one
    key: []const u8 = "", // machine + model + config + data: compare only within one key
    valid: bool = true,
    invalid: []const []const u8 = &.{},
    commit: []const u8 = "", // the server's (/props)
    harness: []const u8 = "", // zn eval's own commit
    build: []const u8 = "",
    host: []const u8 = "",
    cpu: []const u8 = "",
    model: []const u8 = "",
    n_ctx: usize = 0,
    grammar: bool = true,
    config: []const u8 = "", // counts, token caps, thinking, seed, recall sizes
    data: []const u8 = "", // hash of the datasets
    env: []const []const u8 = &.{},
    trace: []const u8 = "", // every reply, one JSON line an item
    secs: f64 = 0,
    cats: []const Cat = &.{},
};

pub fn line(a: std.mem.Allocator, r: Record) ![]u8 {
    return std.json.Stringify.valueAlloc(a, r, .{});
}

pub fn append(io: std.Io, a: std.mem.Allocator, path: []const u8, r: Record) !void {
    if (std.fs.path.dirname(path)) |d| try std.Io.Dir.cwd().createDirPath(io, d);
    // only the new line is written, at the end: history is never read, truncated or rewritten
    const f = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = false });
    defer f.close(io);
    const at = (try f.stat(io)).size;
    try f.writePositionalAll(io, try std.mem.concat(a, u8, &.{ try line(a, r), "\n" }), at);
}

/// The valid records with `key`, oldest first (unreadable lines skipped).
pub fn load(io: std.Io, a: std.mem.Allocator, path: []const u8, key: []const u8) ![]const Record {
    const body = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(256 << 20)) catch |e| switch (e) {
        error.FileNotFound => return &.{},
        else => return e,
    };
    var l: std.ArrayList(Record) = .empty;
    var it = std.mem.tokenizeScalar(u8, body, '\n');
    while (it.next()) |s| {
        const r = std.json.parseFromSliceLeaky(Record, a, s, .{ .ignore_unknown_fields = true, .allocate = .alloc_always }) catch |e| switch (e) {
            error.OutOfMemory => return e,
            else => continue,
        };
        if (r.valid and std.mem.eql(u8, r.key, key)) try l.append(a, r);
    }
    return l.items;
}

fn has(xs: []const []const u8, x: []const u8) bool {
    for (xs) |y| if (std.mem.eql(u8, x, y)) return true;
    return false;
}

/// Items that passed in `old` and fail in `new` (neither erred).
pub fn flips(a: std.mem.Allocator, old: Cat, new: Cat) ![]const []const u8 {
    var l: std.ArrayList([]const u8) = .empty;
    for (new.fail) |id| if (!has(old.fail, id) and !has(old.err, id)) try l.append(a, id);
    return l.items;
}

/// Significance of the paired sign test that flags a category.
pub const alpha = 0.05;

/// Print `cur` against the last of `prev`; true when a category, or all pooled, lost
/// significantly more items than it gained (one-sided exact sign test on the flips).
/// With nothing gained, 5 lost is the smallest flagged loss.
pub fn compare(a: std.mem.Allocator, cur: Record, prev: []const Record, out: *std.Io.Writer) !bool {
    if (prev.len == 0) {
        try out.writeAll("compare: no earlier valid run with this key (machine, model, config, data)\n");
        return false;
    }
    const last = prev[prev.len - 1];
    try out.print("compare: against {s} ({d} s earlier; {d} comparable runs)\n", .{ last.commit, cur.time - last.time, prev.len });
    var bad = false;
    var tl: usize = 0;
    var tw: usize = 0;
    for (cur.cats) |c| {
        const o = for (last.cats) |x| {
            if (std.mem.eql(u8, x.name, c.name)) break x;
        } else continue;
        if (c.n == 0 or o.n == 0) continue;
        const lost = try flips(a, o, c);
        const won = try flips(a, c, o);
        bad = (try row(out, c.name, 100 * o.rate(), 100 * c.rate(), lost, won.len, null)) or bad;
        tl += lost.len;
        tw += won.len;
    }
    try out.writeAll("  -- all categories pooled --\n");
    bad = (try row(out, "all", 0, 0, &.{}, tw, tl)) or bad;
    return bad;
}

/// One compare line; true when the loss is significant (one-sided, p < alpha).
fn row(out: *std.Io.Writer, name: []const u8, was: f64, now: f64, lost: []const []const u8, won: usize, n_lost: ?usize) !bool {
    const nl = n_lost orelse lost.len;
    const p = stats.lossP(nl, won);
    const verdict = if (p < alpha) "REGRESSION" else if (stats.lossP(won, nl) < alpha) "better" else "within noise";
    if (n_lost == null) try out.print("  {s:<12} {d:>5.1}% -> {d:>5.1}%", .{ name, was, now }) else try out.print("  {s:<12} {s:>17}", .{ name, "" });
    try out.print("  lost {d}, gained {d}  (p {d:.3})  {s}", .{ nl, won, p, verdict });
    if (lost.len > 0) {
        try out.writeAll("  lost:");
        for (lost[0..@min(lost.len, 6)]) |id| try out.print(" {s}", .{id});
        if (lost.len > 6) try out.writeAll(" ...");
    }
    try out.writeAll("\n");
    return p < alpha;
}

/// The run's table: score, interval, errors and truncations per category.
pub fn summary(r: Record, out: *std.Io.Writer) !void {
    try out.print("zn eval ({s}, server {s}, {d:.0} s){s}\n", .{ r.suite, r.commit, r.secs, if (r.valid) "" else "  INVALID" });
    for (r.invalid) |w| try out.print("  invalid: {s}\n", .{w});
    for (r.cats) |c| {
        if (c.skipped.len > 0) {
            try out.print("  {s:<12} skipped: {s}\n", .{ c.name, c.skipped });
            continue;
        }
        try out.print("  {s:<12} {d:>3}/{d:<3} {d:>5.1}%  [{d:.1}, {d:.1}]", .{ c.name, c.pass, c.n, 100 * c.rate(), 100 * c.lo, 100 * c.hi });
        for (c.sub) |s| try out.print("  {s} {d}", .{ s.name, s.pass });
        if (c.truncated > 0) try out.print("  cut at max_tokens {d}", .{c.truncated});
        if (c.errors > 0) try out.print("  errors {d}", .{c.errors});
        try out.print("  {d} tok, {d:.0} s\n", .{ c.tokens, c.secs });
    }
}

const t = std.testing;

test "record: paired compare flags a significant loss only" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w: std.Io.Writer.Allocating = .init(a);
    const old: Record = .{ .commit = "x", .cats = &.{.{ .name = "math", .n = 20, .pass = 15, .fail = &.{ "a", "b", "c", "d", "e" } }} };
    // two items swap: noise
    var cur: Record = .{ .cats = &.{.{ .name = "math", .n = 20, .pass = 15, .fail = &.{ "a", "b", "c", "f", "g" } }} };
    try t.expect(!try compare(a, cur, &.{old}, &w.writer));
    // six newly failing, none gained: p = 1/64
    cur = .{ .cats = &.{.{ .name = "math", .n = 20, .pass = 9, .fail = &.{ "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k" } }} };
    try t.expect(try compare(a, cur, &.{old}, &w.writer));
    try t.expect(std.mem.indexOf(u8, w.written(), "REGRESSION") != null);
    try t.expect(std.mem.indexOf(u8, w.written(), "lost: f g h i j k") != null);
    // an item that erred now is not a flip
    cur = .{ .cats = &.{.{ .name = "math", .n = 14, .pass = 9, .fail = &.{ "a", "b", "c", "d", "e" }, .err = &.{ "f", "g", "h", "i", "j", "k" } }} };
    try t.expect(!try compare(a, cur, &.{old}, &w.writer));
}

test "record: history round trip by key" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(t.io, &buf)];
    const path = try std.fmt.allocPrint(a, "{s}/evals/history.jsonl", .{root});
    try append(t.io, a, path, .{ .key = "k", .commit = "one", .cats = &.{.{ .name = "coding", .n = 2, .pass = 1, .fail = &.{"he/0"} }} });
    try append(t.io, a, path, .{ .key = "other" });
    try append(t.io, a, path, .{ .key = "k", .valid = false });
    const got = try load(t.io, a, path, "k");
    try t.expectEqual(@as(usize, 1), got.len);
    try t.expectEqualStrings("he/0", got[0].cats[0].fail[0]);
    var w: std.Io.Writer.Allocating = .init(a);
    try summary(got[0], &w.writer);
    try t.expect(std.mem.indexOf(u8, w.written(), "coding") != null);
}

test "record: append keeps what is there, whatever it holds" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "h.jsonl", .data = "not json at all\n" });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.allocPrint(a, "{s}/h.jsonl", .{buf[0..try tmp.dir.realPath(t.io, &buf)]});
    try append(t.io, a, path, .{ .key = "k" });
    const body = try tmp.dir.readFileAlloc(t.io, "h.jsonl", a, .limited(1 << 20));
    try t.expect(std.mem.startsWith(u8, body, "not json at all\n{"));
    try t.expectEqual(@as(usize, 1), (try load(t.io, a, path, "k")).len);
}
