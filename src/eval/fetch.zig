//! `zn eval fetch`: download every manifest dataset into DIR/data with curl, check its
//! sha256, then split LiveCodeBench per problem and write the KL texts (kltext.zig).
const std = @import("std");
const man = @import("manifest.zig");
const kltext = @import("kltext.zig");

/// Download what is missing or wrong. False when a file could not be had or checked.
pub fn all(io: std.Io, a: std.mem.Allocator, m: man.Manifest, dir: []const u8, out: *std.Io.Writer) !bool {
    var ok = true;
    var total: u64 = 0;
    for (m.datasets) |d| if (!man.safe(d)) {
        try out.print("  {s}: refused: its file must stay under data/, its URL be https, its sha256 64 hex\n", .{d.name});
        return false;
    };
    for (m.datasets) |d| {
        const p = try man.path(a, dir, d);
        total +|= d.bytes;
        if (man.check(io, p, d) == .ok) {
            try out.print("  ok       {s} ({d} KB)\n", .{ d.file, d.bytes >> 10 });
            continue;
        }
        try out.print("  fetching {s} ({d} KB) from {s}\n", .{ d.file, d.bytes >> 10, d.url });
        try out.flush();
        if (!try one(io, a, d, p, out)) ok = false;
    }
    try out.print("  {d} datasets, {d:.1} MB in {s}/data\n", .{ m.datasets.len, @as(f64, @floatFromInt(total)) / 1e6, dir });
    if (!ok) return false;
    if (m.dataset("livecodebench_v6")) |d| try splitLines(io, a, try man.path(a, dir, d), try std.fs.path.join(a, &.{ dir, "data", "lcb", "items" }), "question_id");
    return try kltext.writeAll(io, a, m, dir, out);
}

/// curl into FILE.part, check, rename. A bad hash leaves nothing behind.
fn one(io: std.Io, a: std.mem.Allocator, d: man.Dataset, p: []const u8, out: *std.Io.Writer) !bool {
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, std.fs.path.dirname(p).?);
    const part = try std.fmt.allocPrint(a, "{s}.part", .{p});
    defer cwd.deleteFile(io, part) catch {};
    // https only, redirects included; no bigger than the manifest says (0: unknown)
    const cap = try std.fmt.allocPrint(a, "{d}", .{if (d.bytes > 0) d.bytes +| 4096 else 4 << 30});
    const r = std.process.run(a, io, .{ .argv = &.{ "curl", "-fsSL", "--retry", "3", "--proto", "=https", "--proto-redir", "=https", "--max-filesize", cap, "-o", part, d.url } }) catch |e| {
        try out.print("  {s}: curl failed to start: {s}\n", .{ d.name, @errorName(e) });
        return false;
    };
    if (r.term != .exited or r.term.exited != 0) {
        try out.print("  {s}: curl failed: {s}\n", .{ d.name, std.mem.trim(u8, r.stderr, "\n") });
        return false;
    }
    if (man.check(io, part, d) != .ok) {
        const got = try man.sha256File(io, part);
        try out.print("  {s}: sha256 {s}, the manifest says {s}: not kept\n", .{ d.name, &got, d.sha256 });
        return false;
    }
    try cwd.rename(part, cwd, p, io);
    return true;
}

/// One file per JSON line, named by the line's string field `key` (skipped when present).
pub fn splitLines(io: std.Io, a: std.mem.Allocator, src: []const u8, dst: []const u8, key: []const u8) !void {
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, dst);
    var d = try cwd.openDir(io, dst, .{});
    defer d.close(io);
    const body = try cwd.readFileAlloc(io, src, a, .limited(1 << 30));
    defer a.free(body);
    var it = std.mem.tokenizeScalar(u8, body, '\n');
    while (it.next()) |l| {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const v = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), l, .{});
        const id = if (v == .object) v.object.get(key) orelse return error.BadDataset else return error.BadDataset;
        if (id != .string or !safeName(id.string)) return error.BadDataset;
        const name = try std.fmt.allocPrint(arena.allocator(), "{s}.json", .{id.string});
        d.access(io, name, .{}) catch try d.writeFile(io, .{ .sub_path = name, .data = l });
    }
}

pub fn safeName(s: []const u8) bool {
    if (s.len == 0 or s.len > 128 or s[0] == '.') return false;
    for (s) |c| if (!(std.ascii.isAlphanumeric(c) or c == '_' or c == '-' or c == '.')) return false;
    return true;
}

test "fetch: split lines by id, safe names only" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, "{s}/{s}", .{ t.TmpDir.parent_dir_path, tmp.sub_path });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "x.jsonl", .data = "{\"question_id\":\"abc1_a\",\"n\":1}\n{\"question_id\":\"3000\",\"n\":2}\n" });
    try splitLines(t.io, a, try std.fs.path.join(a, &.{ root, "x.jsonl" }), try std.fs.path.join(a, &.{ root, "items" }), "question_id");
    const got = try tmp.dir.readFileAlloc(t.io, "items/3000.json", a, .limited(100));
    try t.expectEqualStrings("{\"question_id\":\"3000\",\"n\":2}", got);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "y.jsonl", .data = "{\"question_id\":\"../evil\"}\n" });
    try t.expectError(error.BadDataset, splitLines(t.io, a, try std.fs.path.join(a, &.{ root, "y.jsonl" }), try std.fs.path.join(a, &.{ root, "items" }), "question_id"));
    try t.expect(!safeName("") and !safeName("a/b") and safeName("HumanEval_3"));
}
