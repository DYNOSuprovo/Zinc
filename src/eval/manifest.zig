//! evals/manifest.json: the datasets (url, version, sha256) and each suite's item ids.
const std = @import("std");

pub const Dataset = struct { name: []const u8, version: []const u8 = "", license: []const u8 = "", file: []const u8, bytes: u64 = 0, sha256: []const u8, url: []const u8 };
pub const Suite = struct {
    data: []const u8 = "",
    rule: []const u8 = "",
    quick: std.json.Value = .null, // a count, or per length (ruler)
    ids: []const []const u8 = &.{},
    lengths: []const usize = &.{},
    full: []const usize = &.{},
};
pub const Domain = struct { name: []const u8, from: []const u8, what: []const u8 = "" };
pub const Kl = struct { rule: []const u8 = "", tokens: usize = 0, domains: []const Domain = &.{} };

pub const Manifest = struct {
    v: u32 = 1,
    seed: u64 = 0,
    note: []const u8 = "",
    datasets: []const Dataset = &.{},
    suites: std.json.ArrayHashMap(Suite) = .{},
    kl: Kl = .{},
    hash: u64 = 0, // of the file: results compare only under one manifest

    pub fn dataset(m: Manifest, name: []const u8) ?Dataset {
        for (m.datasets) |d| if (std.mem.eql(u8, d.name, name)) return d;
        return null;
    }

    pub fn suite(m: Manifest, name: []const u8) ?Suite {
        return m.suites.map.get(name);
    }
};

pub fn parse(a: std.mem.Allocator, body: []const u8) !Manifest {
    var m = try std.json.parseFromSliceLeaky(Manifest, a, body, .{ .ignore_unknown_fields = true, .allocate = .alloc_always });
    m.hash = std.hash.Wyhash.hash(0, body);
    return m;
}

/// What `zn eval fetch` downloads. The manifest may come from the current directory
/// (`evals/`): its files stay under DIR/data, its URLs are https (curl gets them as
/// arguments) and its hashes are hashes.
pub fn safe(d: Dataset) bool {
    if (!safeFile(d.file) or !std.mem.startsWith(u8, d.url, "https://")) return false;
    if (d.sha256.len != 64) return false;
    for (d.sha256) |c| if (!std.ascii.isHex(c)) return false;
    for (d.url) |c| if (c <= ' ' or c == 0x7f) return false;
    return true;
}

/// A relative file name that stays under data/.
fn safeFile(file: []const u8) bool {
    if (file.len == 0 or file[0] == '/') return false;
    var it = std.mem.splitScalar(u8, file, '/');
    while (it.next()) |part| {
        if (part.len == 0 or part[0] == '.') return false;
        for (part) |c| if (!(std.ascii.isAlphanumeric(c) or c == '_' or c == '-' or c == '.')) return false;
    }
    return true;
}

pub fn load(io: std.Io, a: std.mem.Allocator, file: []const u8) !Manifest {
    return parse(a, try std.Io.Dir.cwd().readFileAlloc(io, file, a, .limited(16 << 20)));
}

/// DIR/data/FILE, where `zn eval fetch` puts a dataset.
pub fn path(a: std.mem.Allocator, dir: []const u8, d: Dataset) ![]u8 {
    if (!safeFile(d.file)) return error.BadDataset; // a file that leaves data/ is never opened
    return std.fs.path.join(a, &.{ dir, "data", d.file });
}

/// The lowercase hex sha256 of a file, read in 1 MB pieces.
pub fn sha256File(io: std.Io, p: []const u8) ![64]u8 {
    const f = try std.Io.Dir.cwd().openFile(io, p, .{});
    defer f.close(io);
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [1 << 20]u8 = undefined;
    var off: u64 = 0;
    while (true) {
        const n = try f.readPositional(io, &.{&buf}, off);
        if (n == 0) break;
        h.update(buf[0..n]);
        off += n;
    }
    return std.fmt.bytesToHex(h.finalResult(), .lower);
}

pub const State = enum { ok, missing, bad };

/// Whether the file at `p` is the dataset: its sha256 matches.
pub fn check(io: std.Io, p: []const u8, d: Dataset) State {
    const got = sha256File(io, p) catch return .missing;
    return if (std.ascii.eqlIgnoreCase(&got, d.sha256)) .ok else .bad;
}

/// The first `n` ids (all when n is 0 or more than there are).
pub fn prefix(ids: []const []const u8, n: usize) []const []const u8 {
    return if (n == 0 or n >= ids.len) ids else ids[0..n];
}

const t = std.testing;

test "manifest: parse, lookups, sha256" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const m = try parse(a,
        \\{"v":1,"seed":7,"datasets":[{"name":"x","file":"x/a.txt","sha256":"2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824","url":"u"}],
        \\"suites":{"s":{"data":"x","quick":2,"ids":["a","b","c"]}},"kl":{"tokens":5,"domains":[{"name":"w","from":"x"}]}}
    );
    try t.expectEqual(@as(u64, 7), m.seed);
    try t.expectEqualStrings("x/a.txt", m.dataset("x").?.file);
    try t.expect(m.dataset("y") == null);
    try t.expectEqual(@as(usize, 2), prefix(m.suite("s").?.ids, @intCast(m.suite("s").?.quick.integer)).len);
    try t.expectEqual(@as(usize, 3), prefix(m.suite("s").?.ids, 0).len);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "a.txt", .data = "hello" });
    const p = try std.fmt.allocPrint(a, "{s}/{s}/a.txt", .{ t.TmpDir.parent_dir_path, tmp.sub_path });
    try t.expectEqual(State.ok, check(t.io, p, m.dataset("x").?));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "a.txt", .data = "hellO" });
    try t.expectEqual(State.bad, check(t.io, p, m.dataset("x").?));
    try t.expectEqual(State.missing, check(t.io, "/nonexistent/zz", m.dataset("x").?));
}

test "manifest: fetch takes files under data/, https URLs and real hashes only" {
    const h = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824";
    const ok: Dataset = .{ .name = "x", .file = "bfcl/answers/a.json", .sha256 = h, .url = "https://h/x" };
    try t.expect(safe(ok));
    // an evals/manifest.json in the current directory must not write ~/.bashrc
    for ([_][]const u8{ "../../.bashrc", "/etc/x", "a/../../b", "a//b", ".hidden", "a/.." }) |f| {
        var d = ok;
        d.file = f;
        try t.expect(!safe(d));
    }
    for ([_][]const u8{ "http://h/x", "file:///etc/passwd", "-o/tmp/x", "https://h/x -o y" }) |u| {
        var d = ok;
        d.url = u;
        try t.expect(!safe(d));
    }
    var d = ok;
    d.sha256 = "x";
    try t.expect(!safe(d));
}

test "manifest: the checked-in evals/manifest.json parses and is complete" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const m = load(t.io, a, "evals/manifest.json") catch |e| switch (e) {
        error.FileNotFound => return error.SkipZigTest,
        else => return e,
    };
    try t.expect(m.seed != 0);
    for (m.datasets) |d| try t.expect(safe(d));
    var it = m.suites.map.iterator();
    while (it.next()) |e| if (e.value_ptr.data.len > 0) try t.expect(m.dataset(e.value_ptr.data) != null);
    for (m.kl.domains) |d| {
        var w = std.mem.tokenizeScalar(u8, d.from, ' ');
        while (w.next()) |n| try t.expect(m.dataset(n) != null);
    }
}

test "manifest: a dataset file that leaves data/ has no path" {
    const d: Dataset = .{ .name = "x", .file = "../../../../dev/zero", .sha256 = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824", .url = "https://h/x" };
    try t.expectError(error.BadDataset, path(t.allocator, "evals", d));
}
