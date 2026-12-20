//! `zn calib-gen`: a calibration corpus written by the model itself, in the chat format it
//! is used with (calib_conv.zig), from a list of seed requests, until --tokens.
const std = @import("std");
const shutdown = @import("../sys/shutdown.zig");
const engine = @import("../engine/model.zig");
const bpe = @import("../tok/bpe.zig");
const chat = @import("../tok/chat.zig");
const load = @import("load.zig");
const gpu_opt = @import("gpu_opt.zig");
const conv = @import("calib_conv.zig");

const usage =
    \\usage: zn calib-gen --model DIR --out FILE [--seeds FILE] [--tokens N] [--experts FILE|none]
    \\                    [--turn-tokens N] [--seed N] [--exclude FILE]... [--threads N] [--gpu auto|off|N]
    \\  Samples conversations (temperature 0.6-1.0, top_p 0.95, top_k 20) from the seed requests
    \\  (JSONL of chat request bodies; default calib/seeds.jsonl) and appends each, rendered with
    \\  the chat template, to FILE until it holds N tokens (default 200000). Seeds that quote
    \\  an --exclude file (default tools/gate/*.txt and ~/.zinc/evals/kl/*.txt, the KL texts) are skipped.
    \\
;

const gate = [_][]const u8{ "tools/gate/code.txt", "tools/gate/math.txt", "tools/gate/prose.txt", "tools/gate/tools.txt" };

/// A seed quotes an excluded text if a message's text over 40 bytes occurs in one.
/// Unusable seeds count as quoting.
fn quotes(a: std.mem.Allocator, body: []const u8, excl: []const []const u8) !bool {
    _ = chat.encode(a, .openai, body, .{}) catch return true;
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, body, .{});
    const msgs = v.object.get("messages") orelse return false;
    if (msgs != .array) return true;
    for (msgs.array.items) |m| {
        const c = if (m == .object) m.object.get("content") orelse continue else continue;
        if (c != .string or c.string.len <= 40) continue;
        for (excl) |x| if (std.mem.indexOf(u8, x, c.string) != null) return true;
    }
    return false;
}

pub fn run(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    var dir: ?[]const u8 = null;
    var path: ?[]const u8 = null;
    var seeds_path: []const u8 = "calib/seeds.jsonl";
    var tokens: usize = 200_000;
    var experts: ?[]const u8 = null;
    var lim: conv.Limits = .{};
    var seed: u64 = 1;
    var excl_paths: std.ArrayList([]const u8) = .empty;
    var threads: usize = @max(1, (std.Thread.getCpuCount() catch 2) / 2);
    var gpu_spec: gpu_opt.Spec = .{};
    var i: usize = 0;
    while (i + 1 < args.len) : (i += 2) {
        const a = args[i];
        const v = args[i + 1];
        const eq = struct {
            fn f(x: []const u8, y: []const u8) bool {
                return std.mem.eql(u8, x, y);
            }
        }.f;
        if (eq(a, "--model")) dir = v else if (eq(a, "--out")) path = v else if (eq(a, "--seeds")) seeds_path = v else if (eq(a, "--experts")) experts = v else if (eq(a, "--exclude")) {
            try excl_paths.append(arena, v);
        } else if (eq(a, "--tokens")) {
            tokens = std.fmt.parseInt(usize, v, 10) catch return bad(out);
        } else if (eq(a, "--turn-tokens")) {
            lim.turn_tokens = std.fmt.parseInt(usize, v, 10) catch return bad(out);
        } else if (eq(a, "--seed")) {
            seed = std.fmt.parseInt(u64, v, 10) catch return bad(out);
        } else if (eq(a, "--threads")) {
            threads = @max(1, std.fmt.parseInt(usize, v, 10) catch return bad(out));
        } else if (eq(a, "--gpu")) {
            gpu_spec = gpu_opt.Spec.parse(v) orelse return bad(out);
        } else return badFlag(out, a);
    }
    if (i != args.len or dir == null or path == null) return bad(out);
    const cwd = std.Io.Dir.cwd();

    // seeds, minus any that quote an excluded text
    var excl: std.ArrayList([]const u8) = .empty;
    var missing_gate: usize = 0;
    for (if (excl_paths.items.len > 0) excl_paths.items else &gate) |p| {
        const t = cwd.readFileAlloc(io, p, arena, .limited(64 << 20)) catch |e| {
            if (excl_paths.items.len == 0 and e == error.FileNotFound) { // the default gate files are optional
                missing_gate += 1;
                continue;
            }
            try out.print("zn calib-gen: cannot read '{s}': {s}\n", .{ p, @errorName(e) });
            return fail(out);
        };
        try excl.append(arena, t);
    }
    if (excl_paths.items.len == 0 and missing_gate == gate.len) try out.writeAll("zn calib-gen: warning: tools/gate/*.txt not found from this directory (run from the repo root, or pass --exclude): seeds are not filtered against the gate texts\n");
    // and the benchmark KL texts (`zn eval fetch`), when there
    if (excl_paths.items.len == 0) try excl.appendSlice(arena, try @import("../eval/kltext.zig").heldOut(io, arena));
    const seed_text = cwd.readFileAlloc(io, seeds_path, arena, .limited(64 << 20)) catch {
        try out.print("zn calib-gen: cannot read '{s}'\n", .{seeds_path});
        return fail(out);
    };
    var seeds: std.ArrayList([]const u8) = .empty;
    var lines = std.mem.splitScalar(u8, seed_text, '\n');
    var skipped: usize = 0;
    while (lines.next()) |l| {
        const t = std.mem.trim(u8, l, " \t\r");
        if (t.len == 0 or t[0] == '#') continue;
        if (try quotes(arena, t, excl.items)) skipped += 1 else try seeds.append(arena, t);
    }
    if (seeds.items.len == 0) {
        try out.writeAll("zn calib-gen: no usable seeds\n");
        return fail(out);
    }

    var ckpt: engine.Checkpoint = undefined;
    var model = load.model(io, gpa, arena, dir.?, &ckpt, out) catch return fail(out);
    defer ckpt.deinit();
    defer model.deinit();
    _ = load.useExperts(io, arena, &ckpt, &model, experts, out) catch return fail(out);
    const tok_json = load.modelFile(io, arena, dir.?, &ckpt, &.{ "tokenizer.json", "tokenizer-compat/tokenizer.json" }) orelse return fail(out);
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(arena, tok_json);
    const pool = try engine.Pool.create(gpa, io, threads);
    defer pool.destroy();
    var session = try engine.Session.init(gpa, &model, pool);
    defer session.deinit();
    session.max_context = 1 << 20;
    const gpu = gpu_opt.setup(gpa, &model, gpu_spec, out) catch return fail(out);
    defer if (gpu) |g| g.deinit();
    session.st.gpu = gpu;
    model.preload(gpu);
    const dev = gpu_opt.devstep(gpa, gpu, &model, out);
    defer if (dev) |d| d.deinit();
    session.st.dev = dev;
    session.st.trunk = dev;

    try out.print("zn calib-gen: {d} seeds ({d} skipped as quoting the excluded texts), {d} tokens -> {s}\n", .{ seeds.items.len, skipped, tokens, path.? });
    try out.flush();
    const f = try cwd.createFile(io, path.?, .{ .truncate = true });
    defer f.close(io);
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const order = try arena.alloc(usize, seeds.items.len);
    for (order, 0..) |*o, k| o.* = k;
    var total: usize = 0;
    var at: usize = 0;
    var n: usize = 0;
    var fails: usize = 0;
    const t0 = std.Io.Timestamp.now(io, .awake);
    try shutdown.install();
    defer shutdown.uninstall();
    while (total < tokens) : (n += 1) {
        if (shutdown.requested()) break;
        // a fresh shuffle each pass over the seeds
        if (n % order.len == 0) rnd.shuffle(usize, order);
        var conv_arena = std.heap.ArenaAllocator.init(gpa);
        defer conv_arena.deinit();
        const temp = 0.6 + 0.4 * rnd.float(f32);
        session.prng = .init(rnd.int(u64));
        var text: std.ArrayList(u8) = .empty;
        const ids = conv.conversation(conv_arena.allocator(), &session, &tok, seeds.items[order[n % order.len]], .{ .temperature = temp, .top_p = 0.95, .top_k = 20 }, lim, &text) catch |e| {
            try out.print("\nzn calib-gen: seed {d} failed ({s}), skipped\n", .{ order[n % order.len] + 1, @errorName(e) });
            fails += 1;
            if (fails == order.len) return fail(out);
            continue;
        };
        fails = 0;
        if (shutdown.requested()) break; // a conversation cut short is not written
        try f.writePositionalAll(io, text.items, at);
        at += text.items.len;
        total += ids.len;
        const s = secs(io, t0);
        try out.print("\r{d} conversations, {d}/{d} tokens, {d:.1} tok/s", .{ n + 1, total, tokens, @as(f64, @floatFromInt(total)) / @max(s, 1e-9) });
        try out.flush();
    }
    try f.sync(io);
    try out.print("\nwrote {s}: {d} conversations, {d} tokens in {d:.0}s{s}\n", .{ path.?, n, total, secs(io, t0), if (shutdown.requested()) " (stopped: whole conversations only)" else "" });
    try out.flush();
    return if (shutdown.requested()) shutdown.forced_code else 0;
}

fn secs(io: std.Io, t0: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e9;
}

fn bad(out: *std.Io.Writer) !u8 {
    try out.writeAll(usage);
    try out.flush();
    return 1;
}

fn badFlag(out: *std.Io.Writer, flag: []const u8) !u8 {
    return @import("cli_io.zig").badFlag(out, "calib-gen", flag, usage);
}

fn fail(out: *std.Io.Writer) !u8 {
    try out.flush();
    return 4;
}

test "the default seeds all render and none quotes the gate texts" {
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cwd = std.Io.Dir.cwd();
    const text = cwd.readFileAlloc(io, "calib/seeds.jsonl", a, .limited(1 << 20)) catch return error.SkipZigTest;
    var excl: [gate.len][]const u8 = undefined;
    for (&excl, gate) |*x, p| x.* = try cwd.readFileAlloc(io, p, a, .limited(1 << 20));
    var n: usize = 0;
    var tools: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |l| {
        if (l.len == 0 or l[0] == '#') continue;
        _ = try chat.encode(a, .openai, l, .{});
        try std.testing.expect(!try quotes(a, l, &excl));
        n += 1;
        if (std.mem.indexOf(u8, l, "\"tools\"") != null) tools += 1;
    }
    try std.testing.expect(n >= 200 and tools >= 30);
}

test "a seed quoting an excluded text is skipped" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const gate_text = "intro <|im_start|>user\nThe invoice totals are off by a cent sometimes. Can you find out why and fix it?<|im_end|>";
    try std.testing.expect(try quotes(a,
        \\{"messages":[{"role":"user","content":"The invoice totals are off by a cent sometimes. Can you find out why and fix it?"}]}
    , &.{gate_text}));
    try std.testing.expect(!try quotes(a,
        \\{"messages":[{"role":"user","content":"Explain how a hash map resolves collisions, with an example."}]}
    , &.{gate_text}));
}
