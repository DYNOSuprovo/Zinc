//! `zn pull --mtp`: only the MTP head's tensors from the base model (1.7 GB of the 9.8 GB of
//! the shards that hold them), by HTTP range requests, into one safetensors file for
//! `zn mtp-accept --mtp`.
const std = @import("std");

const base_repo = "Qwen/Qwen4-35B-A3B";

/// A file name that is safe inside a shell command: letters, digits, '.', '_' and '-' only.
fn shellSafe(name: []const u8) bool {
    if (name.len == 0 or name.len > 255 or std.mem.indexOf(u8, name, "..") != null) return false;
    for (name) |c| if (!(std.ascii.isAlphanumeric(c) or c == '.' or c == '_' or c == '-')) return false;
    return true;
}

const J = std.json.Value;

fn obj(v: ?J) !std.json.ObjectMap {
    const x = v orelse return error.BadIndex;
    return if (x == .object) x.object else error.BadIndex;
}

fn int(v: ?J) !u64 {
    const x = v orelse return error.BadIndex;
    return if (x == .integer and x.integer >= 0) @intCast(x.integer) else error.BadIndex;
}

fn str(v: ?J) ![]const u8 {
    const x = v orelse return error.BadIndex;
    return if (x == .string) x.string else error.BadIndex;
}

/// One tensor to copy: where it is in its shard and where it goes in the new file.
pub const Piece = struct { name: []const u8, shard: []const u8, from: u64, len: u64, to: u64 };

/// From shard headers (shard name -> header JSON and its data start), the tensors whose name
/// starts with "mtp.", laid out back to back; returns the new header (padded to 8 bytes).
pub fn plan(a: std.mem.Allocator, shards: []const []const u8, headers: []const []const u8, starts: []const u64, pieces: *std.ArrayList(Piece)) ![]u8 {
    var hdr: std.ArrayList(u8) = .empty;
    try hdr.append(a, '{');
    var at: u64 = 0;
    for (shards, headers, starts) |shard, hj, start| {
        const v = try std.json.parseFromSliceLeaky(std.json.Value, a, hj, .{});
        var it = (obj(v) catch return error.BadIndex).iterator();
        while (it.next()) |kv| {
            const name = kv.key_ptr.*;
            if (!std.mem.startsWith(u8, name, "mtp.")) continue;
            const t = obj(kv.value_ptr.*) catch return error.BadIndex;
            const offs = t.get("data_offsets") orelse return error.BadIndex;
            if (offs != .array or offs.array.items.len != 2) return error.BadIndex;
            const o0 = try int(offs.array.items[0]);
            const o1 = try int(offs.array.items[1]);
            if (o1 < o0) return error.BadIndex;
            if (std.mem.indexOfAny(u8, name, "\"\\") != null) return error.BadIndex; // it goes into JSON as is
            const len = o1 - o0;
            const end = std.math.add(u64, at, len) catch return error.BadIndex;
            const from = std.math.add(u64, start, o0) catch return error.BadIndex;
            const dtype = str(t.get("dtype")) catch return error.BadIndex;
            if (pieces.items.len > 0) try hdr.append(a, ',');
            try hdr.print(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ name, dtype });
            const shape = t.get("shape") orelse return error.BadIndex;
            if (shape != .array) return error.BadIndex;
            for (shape.array.items, 0..) |d, i| try hdr.print(a, "{s}{d}", .{ if (i > 0) "," else "", try int(d) });
            try hdr.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ at, end });
            try pieces.append(a, .{ .name = name, .shard = shard, .from = from, .len = len, .to = at });
            at = end;
        }
    }
    try hdr.append(a, '}');
    while (hdr.items.len % 8 != 0) try hdr.append(a, ' ');
    return hdr.toOwnedSlice(a);
}

extern "c" fn system(cmd: [*:0]const u8) c_int;

/// curl one file of the base repo (or bytes `range` of it) into `dest`. Names are checked
/// first: they go into a shell command.
fn curl(a: std.mem.Allocator, file: []const u8, range: ?[2]u64, dest: []const u8) !void {
    if (!shellSafe(file) or std.mem.indexOfScalar(u8, dest, '\'') != null) return error.UnsafeName;
    const cmd = try curlCmd(a, file, range, dest);
    if (system(cmd.ptr) != 0) return error.DownloadFailed;
}

/// The curl line; a silent connection ends after the stall bounds instead of hanging pull.
fn curlCmd(a: std.mem.Allocator, file: []const u8, range: ?[2]u64, dest: []const u8) ![:0]const u8 {
    const r = if (range) |g| try std.fmt.allocPrint(a, "-r {d}-{d}", .{ g[0], g[0] + g[1] -| 1 }) else "";
    return std.fmt.allocPrintSentinel(a, "curl -fsL --connect-timeout 30 --speed-limit 1024 --speed-time 120 {s} 'https://huggingface.co/{s}/resolve/main/{s}' -o '{s}'", .{ r, base_repo, file, dest }, 0);
}

/// A range download must be exactly `want` bytes: a server that ignores the range sends 200
/// and the whole file, a cut-off transfer sends less.
fn expectSize(io: std.Io, dir: std.Io.Dir, path: []const u8, want: u64) !void {
    const st = try dir.statFile(io, path, .{});
    if (st.size != want) return if (st.size < want) error.ShortDownload else error.WrongLength;
}

/// curl a byte range of `file` into `scratch` and check its length.
fn fetchRange(io: std.Io, a: std.mem.Allocator, file: []const u8, from: u64, len: u64, scratch: []const u8) !void {
    try curl(a, file, .{ from, len }, scratch);
    try expectSize(io, std.Io.Dir.cwd(), scratch, len);
}

/// Assembled in `dest`.tmp and renamed into place at the end; nothing is left on failure.
pub fn pull(io: std.Io, a: std.mem.Allocator, dest: []const u8, out: *std.Io.Writer) !void {
    const cwd = std.Io.Dir.cwd();
    if (std.fs.path.dirname(dest)) |d| try cwd.createDirPath(io, d);
    const tmp = try std.fmt.allocPrint(a, "{s}.part", .{dest});
    const asm_path = try std.fmt.allocPrint(a, "{s}.tmp", .{dest});
    defer cwd.deleteFile(io, tmp) catch {};
    errdefer cwd.deleteFile(io, asm_path) catch {};
    try curl(a, "model.safetensors.index.json", null, tmp);
    const index = try cwd.readFileAlloc(io, tmp, a, .limited(64 << 20));
    const iv = try obj(try std.json.parseFromSliceLeaky(std.json.Value, a, index, .{}));
    var shard_set: std.StringArrayHashMapUnmanaged(void) = .empty;
    var wm = (try obj(iv.get("weight_map"))).iterator();
    while (wm.next()) |kv| if (std.mem.startsWith(u8, kv.key_ptr.*, "mtp.")) try shard_set.put(a, try str(kv.value_ptr.*), {});
    if (shard_set.count() == 0) return error.NoMtpTensors;
    const shards = shard_set.keys();
    const headers = try a.alloc([]const u8, shards.len);
    const starts = try a.alloc(u64, shards.len);
    for (shards, headers, starts) |sh, *h, *st| {
        try fetchRange(io, a, sh, 0, 8, tmp);
        var n8: [8]u8 = undefined;
        _ = try cwd.readFile(io, tmp, &n8);
        const n = std.mem.readInt(u64, &n8, .little);
        if (n == 0 or n > 100 << 20) return error.BadHeader; // safetensors caps headers at 100 MB
        try fetchRange(io, a, sh, 8, n, tmp);
        h.* = try cwd.readFileAlloc(io, tmp, a, .limited(@intCast(n + 1))); // exactly n: size checked above
        st.* = 8 + n;
    }
    var pieces: std.ArrayList(Piece) = .empty;
    const hdr = try plan(a, shards, headers, starts, &pieces);
    if (pieces.items.len == 0) return error.NoMtpTensors; // do not write a header-only file over dest
    var total: u64 = 0;
    for (pieces.items) |p| total += p.len;
    try out.print("zn pull --mtp: {d} tensors, {d:.2} GB from {d} shards of {s}\n", .{ pieces.items.len, @as(f64, @floatFromInt(total)) / 1e9, shards.len, base_repo });
    try out.flush();
    {
        // header, then each tensor fetched to the side and copied into place
        const f = try cwd.createFile(io, asm_path, .{ .truncate = true });
        defer f.close(io);
        var len8: [8]u8 = undefined;
        std.mem.writeInt(u64, &len8, hdr.len, .little);
        try f.writePositionalAll(io, &len8, 0);
        try f.writePositionalAll(io, hdr, 8);
        const data0 = 8 + hdr.len;
        const buf = try a.alloc(u8, 16 << 20);
        for (pieces.items, 1..) |p, i| {
            try out.print("  [{d}/{d}] {s} ({d:.1} MB)\n", .{ i, pieces.items.len, p.name, @as(f64, @floatFromInt(p.len)) / 1e6 });
            try out.flush();
            if (p.len == 0) continue; // nothing to fetch (a range would be reversed)
            try fetchRange(io, a, p.shard, p.from, p.len, tmp);
            const src = try cwd.openFile(io, tmp, .{});
            defer src.close(io);
            var done: u64 = 0;
            while (done < p.len) {
                const n = try src.readPositionalAll(io, buf[0..@intCast(@min(buf.len, p.len - done))], done);
                if (n == 0) return error.ShortDownload;
                try f.writePositionalAll(io, buf[0..n], data0 + p.to + done);
                done += n;
            }
        }
        if ((try f.stat(io)).size != data0 + total) return error.ShortDownload;
        try f.sync(io); // the rename below must not publish a file whose data is still in the cache
    }
    try cwd.rename(asm_path, cwd, dest, io);
    try out.print("zn pull --mtp: wrote {s}\n", .{dest});
}

test "range downloads must have the exact length" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "r", .data = "12345678" });
    try expectSize(io, tmp.dir, "r", 8);
    try std.testing.expectError(error.ShortDownload, expectSize(io, tmp.dir, "r", 9));
    try std.testing.expectError(error.WrongLength, expectSize(io, tmp.dir, "r", 4));
    // .limited(n) rejects a file of exactly n bytes: pull() reads headers with n + 1
    try std.testing.expectError(error.StreamTooLong, tmp.dir.readFileAlloc(io, "r", std.testing.allocator, .limited(8)));
    const h = try tmp.dir.readFileAlloc(io, "r", std.testing.allocator, .limited(9));
    defer std.testing.allocator.free(h);
    try std.testing.expectEqual(@as(usize, 8), h.len);
}

test "curl line has stall bounds and a zero-length range is not reversed" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const c = try curlCmd(arena.allocator(), "f.safetensors", .{ 0, 0 }, "d");
    try std.testing.expect(std.mem.indexOf(u8, c, "--speed-time 120") != null and std.mem.indexOf(u8, c, "-r 0-0 ") != null);
}

test "shell-safe names" {
    try std.testing.expect(shellSafe("model-00031-of-00033.safetensors"));
    try std.testing.expect(!shellSafe("a'; rm -rf ~ '"));
    try std.testing.expect(!shellSafe("../x"));
}

test "the MTP plan keeps only mtp tensors, back to back, with a padded header" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const h1 = "{\"model.x\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]},\"mtp.a\":{\"dtype\":\"BF16\",\"shape\":[2,3],\"data_offsets\":[4,16]}}";
    const h2 = "{\"__metadata__\":{\"format\":\"pt\"},\"mtp.b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[8,12]}}";
    var pieces: std.ArrayList(Piece) = .empty;
    const hdr = try plan(a, &.{ "s1", "s2" }, &.{ h1, h2 }, &.{ 100, 200 }, &pieces);
    try std.testing.expect(hdr.len % 8 == 0);
    try std.testing.expectEqual(@as(usize, 2), pieces.items.len);
    const p0 = pieces.items[0];
    try std.testing.expectEqualStrings("mtp.a", p0.name);
    try std.testing.expectEqualStrings("s1", p0.shard);
    try std.testing.expectEqual([3]u64{ 104, 12, 0 }, [3]u64{ p0.from, p0.len, p0.to });
    try std.testing.expectEqualStrings("mtp.b", pieces.items[1].name);
    try std.testing.expectEqual(@as(u64, 208), pieces.items[1].from);
    try std.testing.expectEqual(@as(u64, 12), pieces.items[1].to);
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, std.mem.trimEnd(u8, hdr, " "), .{});
    try std.testing.expectEqual(@as(i64, 12), v.object.get("mtp.b").?.object.get("data_offsets").?.array.items[0].integer);
}

test "pull_mtp: a malformed tensor header is an error, not a panic" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const bad = [_][]const u8{
        "{\"mtp.a\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[10,4]}}",
        "{\"mtp.a\":{\"dtype\":\"BF16\",\"shape\":[2]}}",
        "{\"mtp.a\":5}",
        "{\"mtp.a\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0]}}",
        "{\"mtp.a\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[-1,4]}}",
        // three 2^63-1 byte tensors: the running total overflows u64 on the third
        "{\"mtp.a\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,9223372036854775807]},\"mtp.b\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,9223372036854775807]},\"mtp.c\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,9223372036854775807]}}",
    };
    for (bad) |h| {
        var pieces: std.ArrayList(Piece) = .empty;
        try std.testing.expectError(error.BadIndex, plan(a, &.{"s1"}, &.{h}, &.{100}, &pieces));
    }
}
