const std = @import("std");
const testing = std.testing;
const warm = @import("warm.zig");
const model_zig = @import("model.zig");
const tiny = @import("testdata.zig");

/// The copy (mremap) and populate (MADV_POPULATE_READ) are Linux only: elsewhere the
/// experts stay file-mapped and the hook never runs, so holdAtFirstChunk would spin.
fn linuxOnly() !void {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
}

var reached: std.atomic.Value(bool) = .init(false);
var release: std.atomic.Value(bool) = .init(false);

/// Holds the warm thread after its first chunk until the test lets it go.
fn gate() void {
    if (reached.swap(true, .acq_rel)) return;
    while (!release.load(.acquire)) std.Thread.yield() catch {};
}

fn holdAtFirstChunk() void {
    reached.store(false, .release);
    release.store(false, .release);
    warm.after_chunk = gate;
    warm.start();
    while (!reached.load(.acquire)) std.Thread.yield() catch {};
}

fn tmpFile(a: std.mem.Allocator, tmp: *testing.TmpDir, name: []const u8, data: []const u8) ![]u8 {
    try tmp.dir.writeFile(testing.io, .{ .sub_path = name, .data = data });
    return std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/{s}", .{ tmp.sub_path, name });
}

var sum_ok: std.atomic.Value(bool) = .init(true);
var reading: std.atomic.Value(bool) = .init(true);

fn reader(bytes: []const u8, want: u64) void {
    while (reading.load(.acquire)) {
        if (std.hash.Wyhash.hash(0, bytes) != want) sum_ok.store(false, .release);
    }
}

test "warm: a mapped file moves into RAM in place while a reader checks every byte" {
    try linuxOnly();
    const a = testing.allocator;
    defer warm.reset();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const data = try a.alloc(u8, 3 << 20);
    defer a.free(data);
    var prng = std.Random.DefaultPrng.init(7);
    prng.random().bytes(data);
    const path = try tmpFile(a, &tmp, "x.bin", data);
    defer a.free(path);
    var ck = model_zig.Checkpoint.init(a);
    defer ck.deinit();
    const map = try ck.mapFile(testing.io, path);
    const part = map[1000 .. map.len - 5000]; // not page-aligned, as a package's experts
    const want = std.hash.Wyhash.hash(0, part);
    const kc1 = warm.chunk;
    const kt1 = warm.threads;
    defer {
        warm.chunk = kc1;
        warm.threads = kt1;
    }
    warm.chunk = 64 << 10;
    warm.threads = 4;
    warm.plan(part, .copy);
    try testing.expectEqual(@as(u64, part.len), warm.pendingBytes());
    reading.store(true, .release);
    const t = try std.Thread.spawn(.{}, reader, .{ part, want });
    holdAtFirstChunk();
    try testing.expect(warm.busy());
    const j = try warm.json(a);
    defer a.free(j);
    try testing.expect(std.mem.indexOf(u8, j, "\"warming\":{\"phase\":\"experts\"") != null);
    release.store(true, .release);
    warm.wait();
    reading.store(false, .release);
    t.join();
    try testing.expect(sum_ok.load(.acquire));
    try testing.expectEqual(want, std.hash.Wyhash.hash(0, part));
    try testing.expect(!warm.busy());
    try testing.expectEqual(@as(u64, 0), warm.pendingBytes());
    try testing.expectEqual(@as(u64, part.len), warm.done_bytes.load(.acquire));
}

fn greedy(m: *const model_zig.Model, n: usize, out: []u32) !void {
    var st = try model_zig.State.init(testing.allocator, m);
    defer st.deinit();
    var tok: u32 = 7;
    for (out[0..n]) |*o| {
        const logits = (try m.step(&st, tok, true)).?;
        tok = @intCast(std.mem.indexOfMax(f32, logits));
        o.* = tok;
    }
}

test "warm: tokens decoded while the weights move into RAM equal those after" {
    try linuxOnly();
    const a = testing.allocator;
    defer warm.reset();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmpFile(a, &tmp, "model.safetensors", tiny.model);
    defer a.free(path);
    var ck = model_zig.Checkpoint.init(a);
    defer ck.deinit();
    try ck.addFile(testing.io, path);
    var m = try model_zig.Model.init(a, &ck, tiny.config);
    defer m.deinit();
    const n = 12;
    var before: [n]u32 = undefined;
    var during: [n]u32 = undefined;
    var after: [n]u32 = undefined;
    try greedy(&m, n, &before);
    const kc2 = warm.chunk;
    const kt2 = warm.threads;
    defer {
        warm.chunk = kc2;
        warm.threads = kt2;
    }
    warm.chunk = 16 << 10;
    warm.threads = 1;
    warm.plan(ck.mappings.items[0], .copy); // every weight, experts included
    holdAtFirstChunk();
    try greedy(&m, n, &during);
    release.store(true, .release);
    warm.wait();
    try greedy(&m, n, &after);
    try testing.expectEqualSlices(u32, &before, &during);
    try testing.expectEqualSlices(u32, &before, &after);
    try testing.expectEqual(warm.Phase.done, warm.phase.load(.acquire));
}

test "warm: populate faults the pages in and reports done" {
    try linuxOnly();
    const a = testing.allocator;
    defer warm.reset();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmpFile(a, &tmp, "p.bin", tiny.model);
    defer a.free(path);
    var ck = model_zig.Checkpoint.init(a);
    defer ck.deinit();
    const map = try ck.mapFile(testing.io, path);
    warm.plan(map, .populate);
    try testing.expectEqual(@as(u64, 0), warm.pendingBytes());
    warm.start();
    warm.wait();
    try testing.expectEqual(@as(u64, map.len), warm.done_bytes.load(.acquire));
    try testing.expectEqualSlices(u8, tiny.model, map);
}

var cancel_flag: std.atomic.Value(bool) = .init(false);
var chunks_seen: usize = 0;

var cancel_at: usize = 2;

fn cancelAfterTwo() void {
    chunks_seen += 1;
    if (chunks_seen == cancel_at) cancel_flag.store(true, .release);
}

test "warm: a set cancel flag ends swapIn at the next chunk" {
    try linuxOnly();
    const a = testing.allocator;
    warm.reset(); // (an earlier test's stop())
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const data = try a.alloc(u8, 3 << 20);
    defer a.free(data);
    @memset(data, 5);
    const path = try tmpFile(a, &tmp, "c.bin", data);
    defer a.free(path);
    var ck = model_zig.Checkpoint.init(a);
    defer ck.deinit();
    const map = try ck.mapFile(testing.io, path);
    const kc, const kt = .{ warm.chunk, warm.threads };
    defer {
        warm.chunk = kc;
        warm.threads = kt;
        warm.after_chunk = null;
        warm.cancel.store(null, .release);
    }
    warm.chunk = 64 << 10;
    warm.threads = 1;
    chunks_seen = 0;
    cancel_flag.store(false, .release);
    warm.cancel.store(&cancel_flag, .release);
    warm.after_chunk = cancelAfterTwo;
    try testing.expect(!warm.swapIn(map));
    try testing.expectEqual(@as(usize, 2), chunks_seen);
    // a cancel that lands on the last chunk still leaves a whole copy: reported done
    cancel_at = std.math.maxInt(usize);
    chunks_seen = 0;
    cancel_flag.store(false, .release);
    try testing.expect(warm.swapIn(map));
    cancel_at = chunks_seen;
    chunks_seen = 0;
    cancel_flag.store(false, .release);
    try testing.expect(warm.swapIn(map));
    try testing.expect(cancel_flag.load(.acquire));
    cancel_at = 2;
}
