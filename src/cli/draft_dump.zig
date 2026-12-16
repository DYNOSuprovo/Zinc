//! `zn draft-dump`: (target hidden state, next token) pairs for training a tiny dense
//! drafter (docs/39). Runs the target over texts (or greedy generations from prompts)
//! on the host step and writes one binary file:
//!
//!   "ZDD1", u32 header_bytes, header JSON, then per record:
//!     u32 position, u32 token_t (the token consumed at that position),
//!     u32 target_t1 (the target's greedy next token after t),
//!     f32 hidden[w] (the target's final HC streams for position t, w = hidden*hc)
//!
//! The trainer learns P(next token | hidden_t, token_t) and, chained, P(t+2 | y_t, draft1).
//! Host-only by design: decodeBatchStreams carries the streams (the device trunk does not).
const std = @import("std");
const engine = @import("../engine/model.zig");
const load = @import("load.zig");
const bpe = @import("../tok/bpe.zig");
const sampler = @import("../tok/sampler.zig");

const usage_text = "usage: zn draft-dump --model DIR --out FILE (--text FILE [--max-tokens N] | --prompt-file FILE [--prompts FILE] [--max-new N]) [--experts FILE|none] [--threads N]\n";

const Header = struct {
    w: usize,
    h: usize,
    hc: usize,
    vocab: usize,
    eps: f32,
    n: usize,
};

fn writeFile(io: std.Io, path: []const u8, header: Header, toks: []const u32, targets: []const u32, streams: []const f32) !void {
    var buf: [16384]u8 = undefined;
    const f = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer f.close(io);
    var w = f.writer(io, &buf);
    const iw = &w.interface;
    try iw.writeAll("ZDD1");
    var hdr: std.Io.Writer.Allocating = .init(std.heap.page_allocator);
    defer hdr.deinit();
    try hdr.writer.print("{{\"w\":{d},\"h\":{d},\"hc\":{d},\"vocab\":{d},\"eps\":{d},\"n\":{d}}}", .{ header.w, header.h, header.hc, header.vocab, header.eps, header.n });
    var sz: [4]u8 = undefined;
    std.mem.writeInt(u32, &sz, @intCast(hdr.written().len), .little);
    try iw.writeAll(&sz);
    try iw.writeAll(hdr.written());
    const W = header.w;
    for (0..header.n) |i| {
        const h = [3]u32{ @intCast(i), toks[i], targets[i] };
        for (h) |v| {
            std.mem.writeInt(u32, &sz, v, .little);
            try iw.writeAll(&sz);
        }
        try iw.writeAll(std.mem.sliceAsBytes(streams[i * W ..][0..W]));
    }
    try iw.flush();
}

pub const Dump = struct {
    toks: []u32,
    targets: []u32,
    streams: []f32,
    header: Header,
};

/// Collect (hidden, next) pairs by teacher-forcing `all` on the host step.
pub fn collect(model: *const engine.Model, st: *engine.State, all: []const u32, cap: usize) !Dump {
    const c = &model.cfg;
    const W = st.streams.len;
    const n = @min(cap, all.len - 1);
    var streams = try st.allocator.alloc(f32, n * W);
    errdefer st.allocator.free(streams);
    const targets = try st.allocator.alloc(u32, n);
    errdefer st.allocator.free(targets);
    const V = c.vocab_size;
    const chunk = 64;
    const logits = try st.allocator.alloc(f32, chunk * V);
    defer st.allocator.free(logits);
    var p: usize = 0;
    while (p < n) : (p += chunk) {
        const m = @min(chunk, n - p);
        try model.decodeBatchStreams(st, all[p..][0..m], logits[0 .. m * V], streams[p * W ..][0 .. m * W]);
        for (0..m) |r| targets[p + r] = @intCast(sampler.argmax(logits[r * V ..][0..V]));
    }
    return .{ .toks = @constCast(all[0..n]), .targets = targets, .streams = streams, .header = .{ .w = W, .h = c.hidden_size, .hc = c.hc_count, .vocab = V, .eps = c.rms_norm_eps, .n = n } };
}

pub fn run(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer, err: *std.Io.Writer) !u8 {
    var dir: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var text_path: ?[]const u8 = null;
    var prompt_path: ?[]const u8 = null;
    var experts: ?[]const u8 = null;
    var max_tokens: usize = 4096;
    var max_new: usize = 256;
    var threads: usize = @max(1, (std.Thread.getCpuCount() catch 2) / 2);
    var i: usize = 0;
    while (i + 1 < args.len) : (i += 2) {
        const f = args[i];
        const v = args[i + 1];
        const eq = std.mem.eql;
        if (eq(u8, f, "--model")) dir = v else if (eq(u8, f, "--out")) out_path = v else if (eq(u8, f, "--text")) text_path = v else if (eq(u8, f, "--prompt-file")) prompt_path = v else if (eq(u8, f, "--experts")) experts = v else if (eq(u8, f, "--max-tokens")) max_tokens = std.fmt.parseInt(usize, v, 10) catch return usage(err) else if (eq(u8, f, "--max-new")) max_new = std.fmt.parseInt(usize, v, 10) catch return usage(err) else if (eq(u8, f, "--threads")) threads = @max(1, std.fmt.parseInt(usize, v, 10) catch return usage(err)) else return usage(err);
    }
    if (i != args.len or dir == null or out_path == null) return usage(err);
    if ((text_path == null) == (prompt_path == null)) return usage(err);

    var ckpt: engine.Checkpoint = undefined;
    var model = load.model(io, gpa, arena, dir.?, &ckpt, err) catch {
        try err.flush();
        return 4;
    };
    defer ckpt.deinit();
    defer model.deinit();
    _ = try load.useExperts(io, arena, &ckpt, &model, experts, err);
    const tok_json = load.modelFile(io, arena, dir.?, &ckpt, &.{ "tokenizer.json", "tokenizer-compat/tokenizer.json" }) orelse {
        try err.print("zn draft-dump: no tokenizer.json in '{s}'\n", .{dir.?});
        try err.flush();
        return 4;
    };
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(arena, tok_json);
    const pool = try engine.Pool.create(gpa, io, threads);
    defer pool.destroy();
    var st = try engine.State.init(gpa, &model);
    defer st.deinit();
    st.pool = pool;

    if (text_path) |tp| {
        const text = try std.Io.Dir.cwd().readFileAlloc(io, tp, arena, .limited(64 << 20));
        const all = try tok.encode(arena, text);
        if (all.len < 2) {
            try err.writeAll("zn draft-dump: the text must encode to at least 2 tokens\n");
            try err.flush();
            return 4;
        }
        const d = try collect(&model, &st, all, max_tokens);
        defer gpa.free(d.streams);
        defer gpa.free(d.targets);
        try writeFile(io, out_path.?, d.header, d.toks, d.targets, d.streams);
        try out.print("zn draft-dump: {d} records (w={d}) -> {s}\n", .{ d.header.n, d.header.w, out_path.? });
        try out.flush();
        return 0;
    }

    // --prompt-file: one prompt per line; greedy-generate max_new tokens, then dump
    // the whole sequence (prompt positions included) teacher-forced.
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, prompt_path.?, arena, .limited(64 << 20));
    var seqs: std.ArrayList([]u32) = .empty;
    defer seqs.deinit(gpa);
    var line_it = std.mem.splitScalar(u8, raw, '\n');
    while (line_it.next()) |line| {
        const text = std.mem.trim(u8, line, " \t\r");
        if (text.len == 0) continue;
        const ids = try tok.encode(arena, text);
        if (ids.len == 0) continue;
        try seqs.append(gpa, ids);
    }
    if (seqs.items.len == 0) return usage(err);
    // Rebuild each sequence fully (prompt ids + its greedy continuation) and dump.
    var toks_all: std.ArrayList(u32) = .empty;
    defer toks_all.deinit(gpa);
    var streams_all: std.ArrayList(f32) = .empty;
    defer streams_all.deinit(gpa);
    var targets_all: std.ArrayList(u32) = .empty;
    defer targets_all.deinit(gpa);
    const W = st.streams.len;
    for (seqs.items) |ids| {
        st.reset(&model);
        const lg0 = (try model.prefill(&st, ids, true, null)).?;
        var seq: std.ArrayList(u32) = .empty;
        defer seq.deinit(gpa);
        try seq.appendSlice(gpa, ids);
        var cur = lg0;
        for (0..max_new) |_| {
            const t = sampler.argmax(cur);
            try seq.append(gpa, t);
            if (t == model.cfg.eos_token_id) break;
            cur = (try model.step(&st, t, true)).?;
        }
        st.reset(&model);
        const d = try collect(&model, &st, seq.items, seq.items.len);
        defer gpa.free(d.streams);
        defer gpa.free(d.targets);
        try toks_all.appendSlice(gpa, d.toks);
        try targets_all.appendSlice(gpa, d.targets);
        try streams_all.appendSlice(gpa, d.streams);
    }
    try writeFile(io, out_path.?, .{ .w = W, .h = model.cfg.hidden_size, .hc = model.cfg.hc_count, .vocab = model.cfg.vocab_size, .eps = model.cfg.rms_norm_eps, .n = toks_all.items.len }, toks_all.items, targets_all.items, streams_all.items);
    try out.print("zn draft-dump: {d} records (w={d}) from {d} prompts -> {s}\n", .{ toks_all.items.len, W, seqs.items.len, out_path.? });
    try out.flush();
    return 0;
}

fn usage(err: *std.Io.Writer) !u8 {
    try err.writeAll(usage_text);
    try err.flush();
    return 1;
}

test "draft-dump on the tiny model: records carry the target's greedy next token" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    var ar = std.heap.ArenaAllocator.init(gpa);
    defer ar.deinit();
    const a = ar.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = engine.testdata.config });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = engine.testdata.model });
    var tj: std.Io.Writer.Allocating = .init(a);
    try tj.writer.writeAll("{\"model\":{\"vocab\":{\"g\":103");
    for (0..320) |id| if (id != 103) try tj.writer.print(",\"\\u{x:0>4}\":{d}", .{ 0x4e00 + id, id });
    try tj.writer.writeAll("},\"merges\":[]}}");
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = tj.written() });
    try tmp.dir.writeFile(io, .{ .sub_path = "t.txt", .data = "gggggggggggggggggggggggg" });
    try tmp.dir.writeFile(io, .{ .sub_path = "p.txt", .data = "gg\ngggg\n" });
    const dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ testing.TmpDir.parent_dir_path, tmp.sub_path });
    const tp = try std.fmt.allocPrint(a, "{s}/t.txt", .{dir});
    const pp = try std.fmt.allocPrint(a, "{s}/p.txt", .{dir});
    const op = try std.fmt.allocPrint(a, "{s}/out.zdd", .{dir});
    var o: std.Io.Writer.Allocating = .init(a);
    var e: std.Io.Writer.Allocating = .init(a);
    try testing.expectEqual(@as(u8, 0), try run(io, gpa, a, &.{ "--model", dir, "--text", tp, "--out", op, "--experts", "none", "--threads", "1", "--max-tokens", "9999" }, &o.writer, &e.writer));
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, op, a, .limited(1 << 20));
    try testing.expect(std.mem.eql(u8, bytes[0..4], "ZDD1"));
    const hlen = std.mem.readInt(u32, bytes[4..][0..4], .little);
    const hdr = try std.json.parseFromSliceLeaky(Header, a, bytes[8..][0..hlen], .{});
    try testing.expectEqual(@as(usize, 192), hdr.w); // 48 * hc 4
    try testing.expectEqual(@as(usize, 23), hdr.n); // 24 tokens: the last has no next
    const rec = 12 + 4 * hdr.w;
    try testing.expectEqual(bytes.len, 8 + hlen + hdr.n * rec);
    try testing.expectEqual(@as(u32, 103), std.mem.readInt(u32, bytes[8 + hlen + 4 ..][0..4], .little));
    // the prompt-mode path also produces records
    try testing.expectEqual(@as(u8, 0), try run(io, gpa, a, &.{ "--model", dir, "--prompt-file", pp, "--out", op, "--experts", "none", "--threads", "1", "--max-new", "3" }, &o.writer, &e.writer));
    const bytes2 = try std.Io.Dir.cwd().readFileAlloc(io, op, a, .limited(1 << 20));
    try testing.expect(std.mem.eql(u8, bytes2[0..4], "ZDD1"));
}
