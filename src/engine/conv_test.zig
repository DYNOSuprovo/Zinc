//! Saved conversations on the tiny model: restore == re-prefill, damaged files, budget,
//! two conversations at once.
const std = @import("std");
const testing = std.testing;
const model_zig = @import("model.zig");
const State = model_zig.State;
const KvCodec = @import("state.zig").KvCodec;
const Snapshot = @import("snapshot.zig").Snapshot;
const conv_file = @import("conv_file.zig");
const store_zig = @import("conv_store.zig");
const Store = store_zig.Store;
const Entry = store_zig.Entry;

const T = struct {
    ckpt: model_zig.Checkpoint,
    model: model_zig.Model,
    tmp: testing.TmpDir,
    dir: []u8,

    fn init(t: *T) !void {
        t.ckpt = model_zig.Checkpoint.init(testing.allocator);
        try t.ckpt.addSafetensors(model_zig.testdata.model);
        t.model = try model_zig.Model.init(testing.allocator, &t.ckpt, model_zig.testdata.config);
        t.tmp = testing.tmpDir(.{});
        t.dir = try std.fmt.allocPrint(testing.allocator, ".zig-cache/tmp/{s}", .{t.tmp.sub_path});
    }
    fn deinit(t: *T) void {
        testing.allocator.free(t.dir);
        t.tmp.cleanup();
        t.model.deinit();
        t.ckpt.deinit();
    }
    fn state(t: *T, codec: KvCodec) !State {
        var st = try State.init(testing.allocator, &t.model);
        st.kv_codec = codec;
        return st;
    }
    fn store(t: *T) Store {
        var s = Store.init(testing.io, testing.allocator, t.dir, 7, 1 << 40);
        s.min_tokens = 1;
        return s;
    }
};

fn tokens(comptime n: usize, salt: u32) [n]u32 {
    var x: [n]u32 = undefined;
    for (&x, 0..) |*v, i| v.* = @intCast((i * 7 + salt) % 50 + 1);
    return x;
}

/// Prefill `all[0..n]`, save, then the rest: the logits a restored state gives for the rest.
fn saveAndRef(t: *T, s: *Store, codec: KvCodec, all: []const u32, n: usize) ![]f32 {
    var a = try t.state(codec);
    defer a.deinit();
    _ = try t.model.prefill(&a, all[0..n], false, null);
    var sn = try Snapshot.init(testing.allocator, &a);
    defer sn.deinit();
    try sn.save(&a);
    try s.save(&sn, all[0..n]);
    return testing.allocator.dupe(f32, (try t.model.prefill(&a, all[n..], true, null)).?);
}

fn restored(t: *T, s: *Store, codec: KvCodec, all: []const u32, n: usize) ![]f32 {
    var b = try t.state(codec);
    defer b.deinit();
    const e = s.match(all, codec) orelse return error.NoMatch;
    try testing.expectEqual(@as(u64, n), e.n);
    try testing.expectEqual(@as(?usize, n), s.load(&b, all, e));
    return testing.allocator.dupe(f32, (try t.model.prefill(&b, all[n..], true, null)).?);
}

test "conv: logits after restore equal logits after re-prefill, bit for bit" {
    var t: T = undefined;
    try t.init();
    defer t.deinit();
    for ([_]KvCodec{ .bf16, .nvfp4, .int8 }) |codec| {
        var s = t.store();
        const all = tokens(53, @backingInt(codec));
        const ref = try saveAndRef(&t, &s, codec, &all, 40);
        defer testing.allocator.free(ref);
        const got = try restored(&t, &s, codec, &all, 40);
        defer testing.allocator.free(got);
        try testing.expectEqualSlices(f32, ref, got);
        // the other codec's states never match; a prompt that does not extend it neither
        try testing.expect(s.match(&all, if (codec == .bf16) .nvfp4 else .bf16) == null);
        try testing.expect(s.match(all[0..40], codec) == null);
        var other = all;
        other[3] +%= 1;
        try testing.expect(s.match(&other, codec) == null);
    }
}

test "conv: a save supersedes the conversation's shorter file; the budget drops the oldest" {
    var t: T = undefined;
    try t.init();
    defer t.deinit();
    var s = t.store();
    const all = tokens(60, 0);
    testing.allocator.free(try saveAndRef(&t, &s, .bf16, &all, 20));
    testing.allocator.free(try saveAndRef(&t, &s, .bf16, &all, 40));
    try testing.expectEqual(@as(usize, 1), try count(&t));
    try testing.expectEqual(@as(u64, 40), s.match(&all, .bf16).?.n);
    // a second conversation over a budget of one file: the first goes
    s.budget = try fileSize(&t);
    const b = tokens(60, 9);
    testing.allocator.free(try saveAndRef(&t, &s, .bf16, &b, 40));
    try testing.expectEqual(@as(usize, 1), try count(&t));
    try testing.expect(s.match(&all, .bf16) == null);
    try testing.expect(s.match(&b, .bf16) != null);
}

test "conv: victims go oldest first, never the file just saved while others remain" {
    var files = [_]Entry{
        .{ .hash = 1, .n = 1, .size = 10, .mtime = 30 },
        .{ .hash = 2, .n = 1, .size = 10, .mtime = 10 },
        .{ .hash = 3, .n = 1, .size = 10, .mtime = 5 }, // just saved (an old clock)
        .{ .hash = 4, .n = 1, .size = 10, .mtime = 20 },
    };
    const v = try store_zig.victims(testing.allocator, &files, 20, files[2]);
    defer testing.allocator.free(v);
    try testing.expectEqual(@as(usize, 2), v.len);
    try testing.expectEqual(@as(u64, 2), v[0].hash);
    try testing.expectEqual(@as(u64, 4), v[1].hash);
    const none = try store_zig.victims(testing.allocator, &files, 40, files[0]);
    defer testing.allocator.free(none);
    try testing.expectEqual(@as(usize, 0), none.len);
    try testing.expectEqual(@as(?Entry, null), store_zig.parseName("0123-4.conv"));
    var buf: [64]u8 = undefined;
    const e = store_zig.parseName(store_zig.nameOf(&buf, .{ .hash = 0xabc, .n = 99 })).?;
    try testing.expectEqual(@as(u64, 0xabc), e.hash);
    try testing.expectEqual(@as(u64, 99), e.n);
}

fn count(t: *T) !usize {
    var d = try std.Io.Dir.cwd().openDir(testing.io, t.dir, .{ .iterate = true });
    defer d.close(testing.io);
    var it = d.iterate();
    var n: usize = 0;
    while (try it.next(testing.io)) |e| n += @intFromBool(std.mem.endsWith(u8, e.name, ".conv"));
    return n;
}

fn fileSize(t: *T) !u64 {
    var d = try std.Io.Dir.cwd().openDir(testing.io, t.dir, .{ .iterate = true });
    defer d.close(testing.io);
    var it = d.iterate();
    while (try it.next(testing.io)) |e| return (try d.statFile(testing.io, e.name, .{})).size;
    return 0;
}

/// A file's bytes for a state after `all[0..n]`.
fn fileBytes(t: *T, codec: KvCodec, all: []const u32, n: usize) ![]u8 {
    var a = try t.state(codec);
    defer a.deinit();
    _ = try t.model.prefill(&a, all[0..n], false, null);
    var sn = try Snapshot.init(testing.allocator, &a);
    defer sn.deinit();
    try sn.save(&a);
    var list: std.ArrayList(u8) = .empty;
    errdefer list.deinit(testing.allocator);
    var sink: conv_file.Sink = .{ .list = &list, .a = testing.allocator };
    try conv_file.write(&sink, &sn, all[0..n], 7);
    return list.toOwnedSlice(testing.allocator);
}

fn fill(st: *State, b: []const u8, prompt: []const u32, variant: u64) !?usize {
    var src: conv_file.Source = .{ .b = b, .size = b.len };
    return conv_file.fill(testing.allocator, st, &src, prompt, variant);
}

test "conv: damaged or mismatched files are refused" {
    var t: T = undefined;
    try t.init();
    defer t.deinit();
    const all = tokens(30, 1);
    const good = try fileBytes(&t, .bf16, &all, 20);
    defer testing.allocator.free(good);
    var st = try t.state(.bf16);
    defer st.deinit();
    try testing.expectEqual(@as(?usize, 20), try fill(&st, good, &all, 7));
    st.reset(&t.model);
    try testing.expectError(error.BadState, fill(&st, good, &all, 8)); // other weights
    try testing.expectEqual(@as(?usize, null), try fill(&st, good, all[0..20], 7)); // nothing to feed
    var other = all;
    other[5] +%= 1;
    try testing.expectEqual(@as(?usize, null), try fill(&st, good, &other, 7));
    var nv = try t.state(.nvfp4);
    defer nv.deinit();
    try testing.expectError(error.BadState, fill(&nv, good, &all, 7)); // other codec
    // header fields: version, codec, K row size, layers; then truncation and a stray byte
    const bad = try testing.allocator.dupe(u8, good);
    defer testing.allocator.free(bad);
    for ([_]usize{ 0, 4, 16, 24, 40 }) |off| {
        @memcpy(bad, good);
        bad[off] +%= 1;
        st.reset(&t.model);
        try testing.expectError(error.BadState, fill(&st, bad, &all, 7));
    }
    st.reset(&t.model);
    try testing.expectError(error.BadState, fill(&st, good[0 .. good.len - 1], &all, 7));
    const long = try std.mem.concat(testing.allocator, u8, &.{ good, "x" });
    defer testing.allocator.free(long);
    st.reset(&t.model);
    try testing.expectError(error.BadState, fill(&st, long, &all, 7));
}

const FuzzCtx = struct { model: *const model_zig.Model, st: *State, prompt: []const u32 };

fn fuzzOne(c: FuzzCtx, _: std.mem.Allocator, in: []const u8) !void {
    c.st.reset(c.model);
    _ = fill(c.st, in, c.prompt, 7) catch return;
}

test "fuzz: conversation state files" {
    var t: T = undefined;
    try t.init();
    defer t.deinit();
    const all = tokens(16, 2);
    const good = try fileBytes(&t, .bf16, &all, 10);
    defer testing.allocator.free(good);
    var st = try t.state(.bf16);
    defer st.deinit();
    try @import("../fuzz.zig").run("conv_file", &.{good}, .{}, FuzzCtx{ .model = &t.model, .st = &st, .prompt = &all }, fuzzOne);
}

const Job = struct {
    t: *T,
    s: *Store,
    salt: u32,
    err: ?anyerror = null,
    fn run(j: *Job) void {
        j.go() catch |e| {
            j.err = e;
        };
    }
    fn go(j: *Job) !void {
        const all = tokens(50, j.salt);
        const ref = try saveAndRef(j.t, j.s, .bf16, &all, 36);
        defer testing.allocator.free(ref);
        const got = try restored(j.t, j.s, .bf16, &all, 36);
        defer testing.allocator.free(got);
        try testing.expectEqualSlices(f32, ref, got);
    }
};

test "conv: two conversations saved and restored at once keep their own states" {
    var t: T = undefined;
    try t.init();
    defer t.deinit();
    var s = t.store();
    var jobs = [_]Job{ .{ .t = &t, .s = &s, .salt = 3 }, .{ .t = &t, .s = &s, .salt = 11 } };
    var th: [2]std.Thread = undefined;
    for (&th, &jobs) |*x, *j| x.* = try std.Thread.spawn(.{}, Job.run, .{j});
    for (th) |x| x.join();
    for (jobs) |j| if (j.err) |e| return e;
    try testing.expectEqual(@as(usize, 2), try count(&t));
}

test "conv: a save stops when a stop's time is nearly up and leaves no file" {
    const shutdown = @import("../sys/shutdown.zig");
    var t: T = undefined;
    try t.init();
    defer t.deinit();
    var s = t.store();
    const all = tokens(60, 3);
    const keep = shutdown.watchdog_ms;
    defer shutdown.watchdog_ms = keep;
    shutdown.watchdog_ms = shutdown.margin_ms;
    shutdown.onSignalForTest(); // a signal stop arms the watchdog (a quiet request does not)
    defer shutdown.reset();
    try testing.expectError(error.Interrupted, saveAndRef(&t, &s, .bf16, &all, 40));
    var d = try std.Io.Dir.cwd().openDir(testing.io, t.dir, .{ .iterate = true });
    defer d.close(testing.io);
    var it = d.iterate();
    try testing.expect(try it.next(testing.io) == null);
}

test "conv: a state saved under one trunk precision is refused under another" {
    var t: T = undefined;
    try t.init();
    defer t.deinit();
    const prec = model_zig.gpu_prec;
    const was = prec.trunk_q4;
    defer prec.trunk_q4 = was;
    const conv_setup = @import("../cli/conv_setup.zig");
    prec.trunk_q4 = false;
    const v8 = conv_setup.variant(&t.ckpt, &t.model, &.{});
    prec.trunk_q4 = true;
    const v4 = conv_setup.variant(&t.ckpt, &t.model, &.{});
    try testing.expect(v8 != v4);
    var s8 = Store.init(testing.io, testing.allocator, t.dir, v8, 1 << 40);
    s8.min_tokens = 1;
    const all = tokens(53, 1);
    const ref = try saveAndRef(&t, &s8, .bf16, &all, 40);
    defer testing.allocator.free(ref);
    try testing.expect(s8.match(&all, .bf16) != null);
    var s4 = Store.init(testing.io, testing.allocator, t.dir, v4, 1 << 40);
    s4.min_tokens = 1;
    try testing.expect(s4.match(&all, .bf16) == null);
}

test "conv: the saved-state key follows the mix and Q4_KEEP" {
    const prec = model_zig.gpu_prec;
    const pc = @import("../sys/pc.zig");
    const unset = struct {
        extern "c" fn unsetenv(n: [*:0]const u8) c_int;
    }.unsetenv;
    const was = .{ prec.mix, prec.trunk_q4 };
    defer {
        prec.mix, prec.trunk_q4 = was;
        _ = unset("ZINC_TRUNK_Q4_KEEP");
    }
    prec.mix = null;
    prec.trunk_q4 = true;
    const base = prec.tag();
    prec.mix = try prec.parseMix("attn=6");
    const a = prec.tag();
    prec.mix = try prec.parseMix("attn=6,lm_head=6");
    const b = prec.tag();
    prec.mix = null;
    _ = pc.setenv("ZINC_TRUNK_Q4_KEEP", "attn", 1);
    const keep = prec.tag();
    try testing.expect(base != a and a != b and base != keep and a != keep);
    // the tag is stable for the same settings
    try testing.expectEqual(keep, prec.tag());
}

test "conv: a saved file is readable by its owner only" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    var t: T = undefined;
    try t.init();
    defer t.deinit();
    var s = t.store();
    const all = tokens(30, 0);
    testing.allocator.free(try saveAndRef(&t, &s, .bf16, &all, 20));
    var d = try std.Io.Dir.cwd().openDir(testing.io, t.dir, .{ .iterate = true });
    defer d.close(testing.io);
    var it = d.iterate();
    const e = (try it.next(testing.io)).?;
    const mode = (try d.statFile(testing.io, e.name, .{})).permissions.toMode();
    try testing.expectEqual(@as(u32, 0), @as(u32, @intCast(mode)) & 0o077);
}
