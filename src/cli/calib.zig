const std = @import("std");
const engine = @import("../engine/model.zig");
const load = @import("load.zig");
const gpu_opt = @import("gpu_opt.zig");
const bpe = @import("../tok/bpe.zig");

const usage =
    \\usage: zn calib --model DIR --out FILE [--text FILE[:W]]... [--tokens N] [--threads N] [--gpu auto|off|N]
    \\  Runs the original weights over the text(s) and saves how strongly each expert input
    \\  column fires, for `zn quant --imatrix FILE`. Do not calibrate on the KL text.
    \\
;

pub fn run(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    var dir: ?[]const u8 = null;
    var path: ?[]const u8 = null;
    var texts: std.ArrayList([]const u8) = .empty;
    var tokens: usize = 4096;
    var threads: usize = @max(1, (std.Thread.getCpuCount() catch 2) / 2);
    var gpu_spec: gpu_opt.Spec = .{};
    var i: usize = 0;
    while (i + 1 < args.len) : (i += 2) {
        const a = args[i];
        const v = args[i + 1];
        if (std.mem.eql(u8, a, "--model")) dir = v else if (std.mem.eql(u8, a, "--out")) path = v else if (std.mem.eql(u8, a, "--text")) {
            try texts.append(arena, v);
        } else if (std.mem.eql(u8, a, "--tokens")) {
            tokens = std.fmt.parseInt(usize, v, 10) catch return bad(out);
        } else if (std.mem.eql(u8, a, "--threads")) {
            threads = @max(1, std.fmt.parseInt(usize, v, 10) catch return bad(out));
        } else if (std.mem.eql(u8, a, "--gpu")) {
            gpu_spec = gpu_opt.Spec.parse(v) orelse return bad(out);
        } else return badFlag(out, a);
    }
    if (i != args.len or dir == null or path == null or texts.items.len == 0) return bad(out);

    var ckpt: engine.Checkpoint = undefined;
    load.ple_exact = true; // calibration sees the exact PLE rows
    var model = load.model(io, gpa, arena, dir.?, &ckpt, out) catch return fail(out);
    defer ckpt.deinit();
    defer model.deinit();
    load.needRaw(&ckpt, "calib", out) catch return fail(out);
    const tok_json = load.readFirst(io, arena, dir.?, &.{ "tokenizer.json", "tokenizer-compat/tokenizer.json" }) orelse {
        try out.writeAll("zn calib: no tokenizer.json in the model dir\n");
        return fail(out);
    };
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(arena, tok_json);

    const ids = try @import("texts.zig").load(io, arena, &tok, texts.items, tokens, "calib", out) orelse return fail(out);
    const n = ids.len;

    const c = &model.cfg;
    var cal = try engine.calib.Calib.init(gpa, c.numLayers(), c.num_experts, c.hidden_size, c.moe_inter);
    defer cal.deinit();
    var st = try engine.State.init(gpa, &model);
    defer st.deinit();
    const pool = try engine.Pool.create(gpa, io, threads);
    defer pool.destroy();
    st.pool = pool;
    st.prefetch = true;
    st.bf16_experts = true;
    st.calib = &cal;
    st.prefill_chunk = 1024;
    const gpu = gpu_opt.setup(gpa, &model, gpu_spec, out) catch return fail(out);
    defer if (gpu) |g| g.deinit();
    st.gpu = gpu;

    // separate windows, so no state runs past the context the model was trained for
    const window = 2048;
    var done: usize = 0;
    const t0 = std.Io.Timestamp.now(io, .awake);
    while (done < n) {
        const end = @min(n, done + window);
        st.reset(&model);
        _ = try model.prefill(&st, ids[done..end], false, null);
        done = end;
        try out.print("\r{d}/{d} tokens", .{ done, n });
        try out.flush();
    }
    try cal.save(io, path.?, engine.xfile.fingerprint(&model));
    const secs = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e9;
    try out.print("\nsaved {s} ({d} tokens in {d:.0}s)\n", .{ path.?, n, secs });
    try out.flush();
    return 0;
}

fn bad(out: *std.Io.Writer) !u8 {
    try out.writeAll(usage);
    try out.flush();
    return 1;
}

fn badFlag(out: *std.Io.Writer, flag: []const u8) !u8 {
    return @import("cli_io.zig").badFlag(out, "calib", flag, usage);
}

fn fail(out: *std.Io.Writer) !u8 {
    try out.flush();
    return 4;
}
