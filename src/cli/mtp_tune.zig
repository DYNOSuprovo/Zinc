//! `zn mtp-tune`: fit the MTP head to the checkpoint it drafts for (self-distillation).
//! Collection runs the main model with its experts; training runs after it is unloaded.
const std = @import("std");
const shutdown = @import("../sys/shutdown.zig");
const engine = @import("../engine/model.zig");
const load = @import("load.zig");
const gpu_opt = @import("gpu_opt.zig");
const bpe = @import("../tok/bpe.zig");
const data = @import("../train/data.zig");
const head = @import("../train/head.zig");
const tune = @import("../train/tune.zig");
const write = @import("../train/write.zig");
const accept = @import("../train/accept.zig");
const dv = engine.draft_vocab;

const usage =
    \\usage: zn mtp-tune --model DIR --mtp FILE --out FILE [--text FILE]... [--data FILE]
    \\                   [--minutes M] [--tokens N] [--steps N] [--lr X] [--lora R] [--window N]
    \\                   [--topk K] [--patience N] [--accept-windows N] [--experts FILE|none]
    \\                   [--threads N] [--gpu auto|off|N] [--collect-only]
    \\  --text (any number, joined): run the main model (its experts, the GPU) over the text in
    \\  windows of N positions (default 512) and append the head's inputs and the main model's
    \\  top-K next-next-token log-probabilities (default 64) to --data (default OUT.data, ~16.5
    \\  KB a position) for at most M minutes; a rerun on the same text resumes after the
    \\  windows there. Writes OUT.vocab, the draft vocabulary, from the text's token counts.
    \\  Then (unless --collect-only) train on --data: AdamW on the fusion projections and norms
    \\  (+ rank-R LoRA on attention and the shared expert; default 0), --steps windows (default
    \\  1500), --lr (default 5e-5), the loss and agreement over the draft vocabulary, stopping
    \\  after --patience evaluations (default 4) without a better held-out agreement. Prints
    \\  each draft position's acceptance on held-out windows before and after (default 8).
    \\  Writes the best head in the --mtp file's layout (adapters merged) to OUT, with OUT.vocab.
    \\
;

const Opts = struct {
    model: ?[]const u8 = null,
    mtp: ?[]const u8 = null,
    out: ?[]const u8 = null,
    texts: std.ArrayList([]const u8) = .empty,
    data: ?[]const u8 = null,
    experts: ?[]const u8 = null,
    window: usize = 512,
    topk: usize = 64,
    tokens: usize = std.math.maxInt(usize),
    minutes: ?f64 = null,
    rank: usize = 0,
    threads: usize = 0,
    accept_windows: usize = 8,
    collect_only: bool = false,
    gpu: gpu_opt.Spec = .{},
    t: tune.Opts = .{ .steps = 1500 },
};

fn parse(a: std.mem.Allocator, args: []const []const u8) ?Opts {
    var o: Opts = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const flag = args[i];
        if (std.mem.eql(u8, flag, "--collect-only")) {
            o.collect_only = true;
            continue;
        }
        if (i + 1 >= args.len) return null;
        i += 1;
        const v = args[i];
        const int = struct {
            fn f(s: []const u8) ?usize {
                return std.fmt.parseInt(usize, s, 10) catch null;
            }
        }.f;
        const eq = struct {
            fn f(x: []const u8, y: []const u8) bool {
                return std.mem.eql(u8, x, y);
            }
        }.f;
        if (eq(flag, "--model")) o.model = v else if (eq(flag, "--mtp")) o.mtp = v else if (eq(flag, "--out")) o.out = v else if (eq(flag, "--data")) o.data = v else if (eq(flag, "--experts")) o.experts = v else if (eq(flag, "--text")) {
            o.texts.append(a, v) catch return null;
        } else if (eq(flag, "--steps")) {
            o.t.steps = int(v) orelse return null;
        } else if (eq(flag, "--lr")) {
            o.t.lr = std.fmt.parseFloat(f32, v) catch return null;
            if (!std.math.isFinite(o.t.lr) or o.t.lr <= 0) return null;
        } else if (eq(flag, "--minutes")) {
            o.minutes = std.fmt.parseFloat(f64, v) catch return null;
            if (!(o.minutes.? >= 0 and o.minutes.? <= 1e6)) return null; // NaN fails too; the ns product stays in u64
        } else if (eq(flag, "--patience")) {
            o.t.patience = int(v) orelse return null;
        } else if (eq(flag, "--accept-windows")) {
            o.accept_windows = int(v) orelse return null;
        } else if (eq(flag, "--lora")) {
            o.rank = int(v) orelse return null;
        } else if (eq(flag, "--window")) {
            o.window = int(v) orelse return null;
        } else if (eq(flag, "--topk")) {
            o.topk = int(v) orelse return null;
        } else if (eq(flag, "--tokens")) {
            o.tokens = int(v) orelse return null;
        } else if (eq(flag, "--threads")) {
            o.threads = int(v) orelse return null;
        } else if (eq(flag, "--gpu")) {
            o.gpu = gpu_opt.Spec.parse(v) orelse return null;
        } else return null;
    }
    if (o.model == null or o.out == null or (o.mtp == null and !o.collect_only)) return null;
    if (o.window < 2 or o.topk == 0 or o.topk > 256) return null;
    return o;
}

pub fn run(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    var o = parse(arena, args) orelse return @import("cli_io.zig").badFlagFromArgsKnown(out, "mtp-tune", args, usage, &.{ "--collect-only", "--model", "--mtp", "--out", "--data", "--experts", "--text", "--steps", "--lr", "--minutes", "--patience", "--accept-windows", "--lora", "--window", "--topk", "--tokens", "--threads", "--gpu" });
    const dpath = o.data orelse try std.fmt.allocPrint(arena, "{s}.data", .{o.out.?});
    if (o.threads == 0) o.threads = @max(1, (std.Thread.getCpuCount() catch 2) / 2);
    const pool = try engine.Pool.create(gpa, io, o.threads);
    defer pool.destroy();
    try shutdown.install();
    defer shutdown.uninstall();
    if (o.texts.items.len > 0) collect(io, gpa, arena, o, dpath, pool, out) catch |e| {
        if (e == error.Interrupted) return e; // the windows written stay: a rerun resumes
        try out.print("\nzn mtp-tune: collection failed ({s})\n", .{@errorName(e)});
        try out.flush();
        return 4;
    };
    if (o.collect_only) return 0;
    train(io, gpa, arena, o, dpath, pool, out) catch |e| {
        if (e == error.Interrupted) return e; // nothing written; the .data file stays for a rerun
        try out.print("zn mtp-tune: training failed ({s} {s})\n", .{ @errorName(e), engine.diag.last });
        try out.flush();
        return 4;
    };
    return 0;
}

fn collect(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, o: Opts, dpath: []const u8, pool: *engine.Pool, out: *std.Io.Writer) !void {
    var ckpt: engine.Checkpoint = undefined;
    var model = try load.model(io, gpa, arena, o.model.?, &ckpt, out);
    defer ckpt.deinit();
    defer model.deinit();
    if (o.window > model.cfg.idx_budget) {
        try out.print("zn mtp-tune: --window is at most the indexer budget ({d})\n", .{model.cfg.idx_budget});
        return error.WindowTooLong;
    }
    _ = try load.useExperts(io, arena, &ckpt, &model, o.experts, out);
    const tok_json = load.modelFile(io, arena, o.model.?, &ckpt, &.{ "tokenizer.json", "tokenizer-compat/tokenizer.json" }) orelse return error.NoTokenizer;
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(arena, tok_json);
    var text: std.ArrayList(u8) = .empty;
    for (o.texts.items) |t| {
        try text.appendSlice(arena, try std.Io.Dir.cwd().readFileAlloc(io, t, arena, .limited(256 << 20)));
        try text.appendSlice(arena, "\n\n");
    }
    const ids = try tok.encode(arena, text.items);
    const use = ids[0..@min(ids.len, o.tokens)];
    try writeVocab(io, gpa, arena, &tok, model.cfg.vocab_size, use, o.out.?, out);

    var st = try engine.State.init(gpa, &model);
    defer st.deinit();
    st.pool = pool;
    st.prefetch = true;
    const gpu = try gpu_opt.setup(gpa, &model, o.gpu, out);
    defer if (gpu) |g| g.deinit();
    st.gpu = gpu; // no device step: collection reads every position's streams
    const f = try std.Io.Dir.cwd().createFile(io, dpath, .{ .truncate = false, .read = true });
    defer f.close(io);
    const want = wantHeader(o, st.streams.len, model.cfg.vocab_size, use);
    const start = resumeAt(io, f, want) catch |e| {
        if (e == error.DataMismatch) try out.print("zn mtp-tune: '{s}' holds windows of another text or shape; move it or name another --data\n", .{dpath});
        return e;
    };
    try f.setLength(io, @sizeOf(data.Header) + start * data.recordBytes(want));
    var buf: [1 << 16]u8 = undefined;
    var fw = f.writer(io, &buf);
    if (start > 0) try fw.seekTo(@sizeOf(data.Header) + start * data.recordBytes(want));
    const total = use.len / (o.window + 1);
    try out.print("zn mtp-tune: {d} tokens -> {d} windows of {d} into '{s}'{s}", .{ use.len, total, o.window, dpath, if (start > 0) "" else "\n" });
    if (start > 0) try out.print(" (resuming after {d})\n", .{start});
    try out.flush();
    const until: ?u64 = if (o.minutes) |m| engine.Gpu.now() + @as(u64, @intFromFloat(m * 60e9)) else null;
    const n = try data.collectFrom(gpa, &model, &st, use, o.window, o.topk, &fw.interface, out, .{ .start = start, .until_ns = until });
    try out.print("\nzn mtp-tune: {d} of {d} windows collected{s}\n", .{ n, total, if (n < total) " (the time limit; a rerun goes on)" else "" });
    try out.flush();
}

/// The header a resume must find: collectFrom hashes all of `use`, not just whole windows.
fn wantHeader(o: Opts, width: usize, vocab: usize, use: []const u32) data.Header {
    return .{ .n = @intCast(o.window), .width = @intCast(width), .vocab = @intCast(vocab), .k = @intCast(o.topk), .windows = 0, .src = data.srcHash(use) };
}

/// Windows already in f for this stream (0: a new file); error.DataMismatch if f holds
/// another text's or shape's (never wiped: a changed text is a new --data).
fn resumeAt(io: std.Io, f: std.Io.File, want: data.Header) !u32 {
    var hb: [@sizeOf(data.Header)]u8 = undefined;
    const got = try f.readPositionalAll(io, &hb, 0);
    if (got == 0 or (got == hb.len and std.mem.allEqual(u8, &hb, 0))) return 0; // a kill before the first window left a hole
    const h = std.mem.bytesToValue(data.Header, &hb);
    if (got != hb.len or !std.mem.eql(u8, &h.magic, "ZMTD") or h.n != want.n or h.width != want.width or h.vocab != want.vocab or h.k != want.k or h.src != want.src) return error.DataMismatch;
    return @min(try data.records(io, f, h), h.windows);
}

/// OUT.vocab from the text's token counts and the tokenizer's added tokens.
fn writeVocab(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, tok: *const bpe.Tokenizer, V: usize, ids: []const u32, out_path: []const u8, out: *std.Io.Writer) !void {
    const n = dv.wanted();
    if (n == 0 or n >= V) return;
    const counts = try dv.count(gpa, V, ids);
    defer gpa.free(counts);
    var always: std.ArrayList(u32) = .empty;
    var it = tok.special_to_id.valueIterator();
    while (it.next()) |id| try always.append(arena, id.*);
    const v = try dv.build(gpa, V, n, counts, always.items);
    defer gpa.free(v);
    var inside: u64 = 0;
    const map = try dv.index(gpa, V, v);
    defer gpa.free(map);
    for (ids) |t| inside += @intFromBool(t < V and map[t] != null); // an id past the vocab is the collector's error to name
    const path = try dv.sidePath(arena, out_path);
    try dv.save(io, path, v);
    try out.print("zn mtp-tune: draft vocabulary of {d} in '{s}' covers {d:.2}% of the text's tokens\n", .{ v.len, path, 100 * @as(f64, @floatFromInt(inside)) / @as(f64, @floatFromInt(@max(1, ids.len))) });
}

fn train(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, o: Opts, dpath: []const u8, pool: *engine.Pool, out: *std.Io.Writer) !void {
    // only lm_head and the embedding are read from the main model: no experts, no GPU
    var ckpt: engine.Checkpoint = undefined;
    var model = try load.model(io, gpa, arena, o.model.?, &ckpt, out);
    defer ckpt.deinit();
    defer model.deinit();
    const V = model.cfg.vocab_size;
    var mck = engine.Checkpoint.init(gpa);
    defer mck.deinit();
    try mck.addFile(io, o.mtp.?);
    var mtp = try engine.Mtp.init(gpa, &model, &mck);
    defer mtp.deinit();
    mtp.setPool(pool);
    // the draft vocabulary: OUT.vocab (from collection), else the head's
    const out_vocab = try dv.sidePath(arena, o.out.?);
    // a missing file is no vocabulary; a corrupt one is an error, not a silent other vocabulary
    const vocab = (try dv.load(io, arena, out_vocab, V)) orelse (try dv.load(io, arena, try dv.sidePath(arena, o.mtp.?), V));
    var t = o.t;
    if (vocab) |v| {
        try mtp.setVocab(v);
        t.map = try dv.index(arena, V, v);
    }
    var rd = try data.Reader.open(io, arena, dpath);
    defer rd.close();
    const nw: usize = rd.h.windows;
    const held = try data.heldList(arena, nw, o.accept_windows);
    var win = try data.Window.alloc(arena, rd.h);
    const t0 = engine.Gpu.now();
    const before = try accept.measure(&mtp, &rd, &win, held);
    try before.print(out, "acceptance before (held-out windows)");
    try out.print("({d:.1} s)\n", .{@as(f64, @floatFromInt(engine.Gpu.now() - t0)) / 1e9});
    try out.flush();
    var net = try head.Net.init(gpa, &mtp, o.rank, o.t.seed);
    defer net.deinit();
    const r = try tune.train(gpa, pool, &net, &rd, t, out);
    try write.write(io, gpa, &net, o.mtp.?, o.out.?);
    if (vocab) |v| if (!std.mem.eql(u8, out_vocab, try dv.sidePath(arena, o.mtp.?))) try dv.save(io, out_vocab, v);
    try out.print("zn mtp-tune: held-out KL {d:.4} -> {d:.4}, top-1 agreement {d:.2}% -> {d:.2}%; wrote '{s}'\n", .{ r.before.loss, r.after.loss, 100 * r.before.agree, 100 * r.after.agree, o.out.? });
    try out.flush();
    var tck = engine.Checkpoint.init(gpa);
    defer tck.deinit();
    try tck.addFile(io, o.out.?);
    var tuned = try engine.Mtp.init(gpa, &model, &tck);
    defer tuned.deinit();
    tuned.setPool(pool);
    if (vocab) |v| try tuned.setVocab(v);
    const after = try accept.measure(&tuned, &rd, &win, held);
    try after.print(out, "acceptance after (held-out windows)");
    try out.flush();
}

test "mtp-tune: trains on stored windows from a model dir and writes a loadable head" {
    const tt = @import("../train/test.zig");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var t: tt.Tiny = undefined;
    try t.init(gpa, 1);
    defer t.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var ar = std.heap.ArenaAllocator.init(gpa);
    defer ar.deinit();
    const a = ar.allocator();
    const dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ std.testing.TmpDir.parent_dir_path, tmp.sub_path });
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = t.json });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = engine.testdata.model });
    try tmp.dir.writeFile(io, .{ .sub_path = "mtp.safetensors", .data = try @import("../engine/mtp.zig").tinyMtpFile(a, t.model.cfg) });
    const text = try tt.sample(gpa, &t.model, 4 * 17, 3);
    defer gpa.free(text);
    {
        var st = try engine.State.init(gpa, &t.model);
        defer st.deinit();
        const f = try tmp.dir.createFile(io, "d.bin", .{});
        defer f.close(io);
        var buf: [4096]u8 = undefined;
        var fw = f.writer(io, &buf);
        _ = try data.collect(gpa, &t.model, &st, text, 16, 8, &fw.interface, null);
    }
    const p = struct {
        fn f(al: std.mem.Allocator, d: []const u8, name: []const u8) ![]const u8 {
            return std.fmt.allocPrint(al, "{s}/{s}", .{ d, name });
        }
    }.f;
    // a draft vocabulary of 200 of the 320 ids beside the source head
    var ids: [200]u32 = undefined;
    for (&ids, 0..) |*x, i| x.* = @intCast(i);
    try dv.save(io, try p(a, dir, "mtp.safetensors.vocab"), &ids);
    var sink: std.Io.Writer.Allocating = .init(a);
    const args = [_][]const u8{ "--model", dir, "--mtp", try p(a, dir, "mtp.safetensors"), "--out", try p(a, dir, "tuned.safetensors"), "--data", try p(a, dir, "d.bin"), "--steps", "3", "--lora", "2", "--threads", "2" };
    try std.testing.expectEqual(@as(u8, 0), try run(io, gpa, a, &args, &sink.writer));
    try std.testing.expect(std.mem.indexOf(u8, sink.written(), "acceptance after") != null);
    var ck = engine.Checkpoint.init(gpa);
    defer ck.deinit();
    try ck.addFile(io, try p(a, dir, "tuned.safetensors"));
    var m = try engine.Mtp.init(gpa, &t.model, &ck);
    m.deinit();
    const back = (try dv.load(io, a, try p(a, dir, "tuned.safetensors.vocab"), 320)).?;
    try std.testing.expectEqualSlices(u32, &ids, back);
}

test "mtp-tune: collection resumes after the windows on disk" {
    const tt = @import("../train/test.zig");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var t: tt.Tiny = undefined;
    try t.init(gpa, 1);
    defer t.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const text = try tt.sample(gpa, &t.model, 6 * 9, 4);
    defer gpa.free(text);
    var st = try engine.State.init(gpa, &t.model);
    defer st.deinit();
    const whole = blk: {
        var w: std.Io.Writer.Allocating = .init(gpa);
        _ = try data.collect(gpa, &t.model, &st, text, 8, 4, &w.writer, null);
        break :blk try w.toOwnedSlice();
    };
    defer gpa.free(whole);
    const f = try tmp.dir.createFile(io, "d.bin", .{ .read = true });
    defer f.close(io);
    var buf: [256]u8 = undefined;
    var fw = f.writer(io, &buf);
    try std.testing.expectEqual(@as(u32, 2), try data.collectFrom(gpa, &t.model, &st, text, 8, 4, &fw.interface, null, .{ .until_ns = 0 }) + 1);
    // cut the second record short, as a kill would
    const h = std.mem.bytesToValue(data.Header, whole[0..@sizeOf(data.Header)]);
    try f.setLength(io, @sizeOf(data.Header) + data.recordBytes(h) + 10);
    const start = try resumeAt(io, f, h);
    try std.testing.expectEqual(@as(u32, 1), start);
    var other = h;
    other.src +%= 1;
    try std.testing.expectError(error.DataMismatch, resumeAt(io, f, other));
    try f.setLength(io, @sizeOf(data.Header) + start * data.recordBytes(h));
    var fw2 = f.writer(io, &buf);
    try fw2.seekTo(@sizeOf(data.Header) + start * data.recordBytes(h));
    try std.testing.expectEqual(@as(u32, 6), try data.collectFrom(gpa, &t.model, &st, text, 8, 4, &fw2.interface, null, .{ .start = start }));
    const got = try tmp.dir.readFileAlloc(io, "d.bin", gpa, .unlimited);
    defer gpa.free(got);
    try std.testing.expectEqualSlices(u8, whole, got);
}

test "mtp-tune: resume header matches a text that is not whole windows; bad --lr/--minutes refused" {
    const tt = @import("../train/test.zig");
    const gpa = std.testing.allocator;
    var t: tt.Tiny = undefined;
    try t.init(gpa, 1);
    defer t.deinit();
    const text = try tt.sample(gpa, &t.model, 6 * 9 + 4, 4); // 4 tokens past the last window
    defer gpa.free(text);
    var st = try engine.State.init(gpa, &t.model);
    defer st.deinit();
    var w: std.Io.Writer.Allocating = .init(gpa);
    defer w.deinit();
    _ = try data.collectFrom(gpa, &t.model, &st, text, 8, 4, &w.writer, null, .{ .until_ns = 0 });
    const h = std.mem.bytesToValue(data.Header, w.written()[0..@sizeOf(data.Header)]);
    const o: Opts = .{ .window = 8, .topk = 4 };
    try std.testing.expectEqual(h.src, wantHeader(o, st.streams.len, t.model.cfg.vocab_size, text).src);
    var ar = std.heap.ArenaAllocator.init(gpa);
    defer ar.deinit();
    const base = [_][]const u8{ "--model", "m", "--out", "o", "--collect-only" };
    for ([_][]const []const u8{ &.{ "--lr", "-1" }, &.{ "--lr", "nan" }, &.{ "--lr", "0" }, &.{ "--minutes", "-2" }, &.{ "--minutes", "inf" }, &.{ "--minutes", "nan" } }) |extra| {
        try std.testing.expect(parse(ar.allocator(), &(base ++ extra[0..2].*)) == null);
    }
    try std.testing.expect(parse(ar.allocator(), &(base ++ [_][]const u8{ "--lr", "1e-4", "--minutes", "2.5" })) != null);
}

test "mtp-tune: an unknown flag names the flag, shows usage, exits nonzero" {
    var ar = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer ar.deinit();
    var out: std.Io.Writer.Allocating = .init(ar.allocator());
    defer out.deinit();
    const code = try run(std.testing.io, std.testing.allocator, ar.allocator(), &.{"--bogus"}, &out.writer);
    try std.testing.expectEqual(@as(u8, 1), code);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "zn mtp-tune: unknown flag '--bogus'\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "usage: zn mtp-tune ") != null);
}
