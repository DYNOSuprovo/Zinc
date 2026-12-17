//! `zn mtp-accept`: the MTP head's chained draft acceptance per position over a text, as
//! `gen --mtp` drafts (quantized experts, the GPU, the draft vocabulary): at each position
//! drafts are made while they match the text, as a round accepts them when decoding it.
const std = @import("std");
const engine = @import("../engine/model.zig");
const load = @import("load.zig");
const gpu_opt = @import("gpu_opt.zig");
const bpe = @import("../tok/bpe.zig");
const gen = @import("gen.zig");
const cost = @import("../engine/spec_cost.zig");

const usage_text = "usage: zn mtp-accept --model DIR --mtp FILE --text FILE [--tokens N] [--depth D]\n                      [--experts FILE|none] [--gpu auto|off|N] [--threads N]\n";
const max_depth = 8;

pub fn run(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer, err: *std.Io.Writer) !u8 {
    const sc = engine.placement.current;
    const sm = engine.placement.mtp_pending;
    const sa = @import("../engine/attn_dev.zig").max_cap;
    defer {
        engine.placement.current = sc;
        engine.placement.mtp_pending = sm;
        @import("../engine/attn_dev.zig").max_cap = sa;
    }
    var dir: ?[]const u8 = null;
    var mtp_path: ?[]const u8 = null;
    var text_path: ?[]const u8 = null;
    var experts: ?[]const u8 = null;
    var limit: usize = 4096;
    var depth: usize = 4;
    var threads: usize = @max(1, (std.Thread.getCpuCount() catch 2) / 2);
    var gpu_spec: gpu_opt.Spec = .{};
    var i: usize = 0;
    while (i + 1 < args.len) : (i += 2) {
        const f = args[i];
        const v = args[i + 1];
        const eq = std.mem.eql;
        if (eq(u8, f, "--model")) dir = v else if (eq(u8, f, "--mtp")) mtp_path = v else if (eq(u8, f, "--text")) text_path = v else if (eq(u8, f, "--experts")) experts = v else if (eq(u8, f, "--tokens")) {
            limit = std.fmt.parseInt(usize, v, 10) catch return usage(err);
        } else if (eq(u8, f, "--depth")) {
            depth = std.fmt.parseInt(usize, v, 10) catch return usage(err);
        } else if (eq(u8, f, "--threads")) {
            threads = @max(1, std.fmt.parseInt(usize, v, 10) catch return usage(err));
        } else if (eq(u8, f, "--gpu")) {
            gpu_spec = gpu_opt.Spec.parse(v) orelse return usage(err);
        } else return badFlag(err, f);
    }
    if (i != args.len or depth == 0 or depth > max_depth or limit < 3) return usage(err);
    const model_dir = dir orelse return usage(err);
    const mtp_file = mtp_path orelse return usage(err);
    const text_file = text_path orelse return usage(err);

    var ckpt: engine.Checkpoint = undefined;
    var model = load.model(io, gpa, arena, model_dir, &ckpt, err) catch {
        try err.flush();
        return 4;
    };
    defer ckpt.deinit();
    defer model.deinit();
    _ = try load.useExperts(io, arena, &ckpt, &model, experts, err);
    const tok_json = load.modelFile(io, arena, model_dir, &ckpt, &.{ "tokenizer.json", "tokenizer-compat/tokenizer.json" }) orelse {
        try err.print("zn mtp-accept: no tokenizer.json in '{s}'\n", .{model_dir});
        try err.flush();
        return 4;
    };
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(arena, tok_json);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, text_file, arena, .limited(64 << 20));
    const all = try tok.encode(arena, text);
    const toks = all[0..@min(limit, all.len)];
    if (toks.len < 3) {
        try err.writeAll("zn mtp-accept: the text must encode to at least 3 tokens\n");
        try err.flush();
        return 4;
    }
    const pool = try engine.Pool.create(gpa, io, threads);
    defer pool.destroy();
    var st = try engine.State.init(gpa, &model);
    defer st.deinit();
    st.pool = pool;
    st.prefetch = true;
    engine.placement.want.mtp = true; // the plan leaves the head room (else it drafts on the host)
    const gpu = try gpu_opt.setup(gpa, &model, gpu_spec, err);
    defer if (gpu) |g| g.deinit();
    st.gpu = gpu; // batched host steps: every position's streams come back

    // the main model over the text: each position's final streams and its argmax
    const V = model.cfg.vocab_size;
    const W = st.streams.len;
    const streams = try gpa.alloc(f32, toks.len * W);
    defer gpa.free(streams);
    const top = try gpa.alloc(u32, toks.len);
    defer gpa.free(top);
    const chunk = 64;
    const logits = try gpa.alloc(f32, chunk * V);
    defer gpa.free(logits);
    var p: usize = 0;
    while (p < toks.len) : (p += chunk) {
        const m = @min(chunk, toks.len - p);
        try model.decodeBatchStreams(&st, toks[p..][0..m], logits[0 .. m * V], streams[p * W ..][0 .. m * W]);
        for (0..m) |r| top[p + r] = @intCast(@import("../tok/sampler.zig").argmax(logits[r * V ..][0..V]));
    }

    var mtp: gen.Mtp = .{};
    defer mtp.deinit(gpa);
    _ = try mtp.load(io, gpa, &model, pool, gpu, mtp_file, depth, &tok);
    const h = &mtp.head.?;
    var hits: [max_depth]u64 = @splat(0);
    var trials: [max_depth]u64 = @splat(0);
    var first_top: u64 = 0;
    var drafts: u64 = 0;
    const t0 = engine.Gpu.now();
    for (0..toks.len - 2) |t| {
        var d = try h.draftNext(streams[t * W ..][0..W], toks[t + 1], t);
        drafts += 1;
        first_top += @intFromBool(d == top[t + 1]);
        var j: usize = 0;
        while (true) {
            trials[j] += 1;
            if (d != toks[t + 2 + j]) break;
            hits[j] += 1;
            j += 1;
            if (j == depth or t + 2 + j >= toks.len) break;
            d = try h.draftNext(try h.hidden(), d, t + j);
            drafts += 1;
        }
        try h.truncate(t + 1);
    }
    const ms = @as(f64, @floatFromInt(engine.Gpu.now() - t0)) / 1e6;

    var pr: [max_depth]f64 = undefined;
    for (0..depth) |k| pr[k] = @as(f64, @floatFromInt(hits[k])) / @as(f64, @floatFromInt(@max(1, trials[k])));
    try out.print("zn mtp-accept: {d} positions, draft vocabulary {d}\n", .{ toks.len - 2, if (mtp.vocab) |v| v.len else V });
    for (0..depth) |k| {
        if (trials[k] == 0) try out.print("draft {d}: n/a (no position had drafts 1..{d} accepted); tokens a round at depth {d}: {d:.3}\n", .{ k + 1, k, k + 1, cost.chainTokens(pr[0..depth], k + 1) }) else try out.print("draft {d}: {d:.2}% accepted given drafts 1..{d} were ({d}/{d}); tokens a round at depth {d}: {d:.3}\n", .{ k + 1, 100 * pr[k], k, hits[k], trials[k], k + 1, cost.chainTokens(pr[0..depth], k + 1) });
    }
    try out.print("first draft = the main model's argmax: {d:.2}%\n", .{100 * @as(f64, @floatFromInt(first_top)) / @as(f64, @floatFromInt(toks.len - 2))});
    try out.print("head: {d:.2} ms a draft (with the cut backs), {d} drafts{s}\n", .{ ms / @as(f64, @floatFromInt(@max(1, drafts))), drafts, if (h.dev != null) ", its own device step" else ", on the host" });
    try mtp.report(out, 0);
    try out.flush();
    return 0;
}

fn usage(err: *std.Io.Writer) !u8 {
    try err.writeAll(usage_text);
    try err.flush();
    return 1;
}

fn badFlag(err: *std.Io.Writer, flag: []const u8) !u8 {
    return @import("cli_io.zig").badFlag(err, "mtp-accept", flag, usage_text);
}

test "mtp-accept on the tiny model: per-position rates" {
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
    var ck = engine.Checkpoint.init(gpa);
    defer ck.deinit();
    try ck.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(gpa, &ck, engine.testdata.config);
    defer model.deinit();
    try tmp.dir.writeFile(io, .{ .sub_path = "mtp.safetensors", .data = try @import("../engine/mtp.zig").tinyMtpFile(a, model.cfg) });
    try tmp.dir.writeFile(io, .{ .sub_path = "t.txt", .data = "gggggggggggggggggggggggggggggggggggggggg" });
    const dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ testing.TmpDir.parent_dir_path, tmp.sub_path });
    const mp = try std.fmt.allocPrint(a, "{s}/mtp.safetensors", .{dir});
    const tp = try std.fmt.allocPrint(a, "{s}/t.txt", .{dir});
    var o: std.Io.Writer.Allocating = .init(a);
    var e: std.Io.Writer.Allocating = .init(a);
    const args = [_][]const u8{ "--model", dir, "--mtp", mp, "--text", tp, "--gpu", "off", "--experts", "none", "--threads", "1", "--depth", "3" };
    try testing.expectEqual(@as(u8, 0), try run(io, gpa, a, &args, &o.writer, &e.writer));
    try testing.expect(std.mem.indexOf(u8, o.written(), "draft 3: ") != null);
}
