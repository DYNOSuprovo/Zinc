//! `zn vision-check --model DIR --ref DIR [--grid GHxGW] [--gpu]`: the vision tower on the frame
//! from tools/golden/vision_ref.py, compared with transformers' output (--gpu: on GPU 0).
const std = @import("std");
const engine = @import("../engine/model.zig");
const vision = engine.vision;

pub fn run(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    var model_dir: ?[]const u8 = null;
    var ref_dir: ?[]const u8 = null;
    var gh: usize = 8;
    var gw: usize = 12;
    var use_gpu = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--gpu")) {
            use_gpu = true;
            continue;
        }
        if (i + 1 >= args.len) return badFlag(out, args[i]);
        const v = args[i + 1];
        if (std.mem.eql(u8, args[i], "--model")) model_dir = v else if (std.mem.eql(u8, args[i], "--ref")) ref_dir = v else if (std.mem.eql(u8, args[i], "--grid")) {
            var it = std.mem.splitScalar(u8, v, 'x');
            gh = try std.fmt.parseInt(usize, it.first(), 10);
            gw = try std.fmt.parseInt(usize, it.next() orelse return 1, 10);
        } else return badFlag(out, args[i]);
        i += 1;
    }
    const md = model_dir orelse return usage(out);
    const rd = ref_dir orelse return usage(out);

    const cfg_raw = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.allocPrint(arena, "{s}/config.json", .{md}), arena, .limited(1 << 20));
    const root = try std.json.parseFromSliceLeaky(std.json.Value, arena, cfg_raw, .{});
    const vc = vision.VConfig.parse(root) orelse {
        try out.writeAll("zn vision-check: the model has no vision_config\n");
        return 1;
    };
    var ckpt = try engine.Checkpoint.openDir(io, gpa, md);
    defer ckpt.deinit();
    const v = try vision.Vision.init(arena, &ckpt, vc);

    const frame = try readF32(io, arena, try std.fmt.allocPrint(arena, "{s}/frame.bin", .{rd}));
    const want = try readF32(io, arena, try std.fmt.allocPrint(arena, "{s}/out.bin", .{rd}));
    const n = gh * gw;
    if (frame.len != n * vc.patchDim() or want.len != n / 4 * vc.out) {
        try out.print("zn vision-check: ref sizes do not match a {d}x{d} grid\n", .{ gh, gw });
        return 1;
    }
    const got = try arena.alloc(f32, want.len);
    const pool = try engine.Pool.create(gpa, io, @max(1, (std.Thread.getCpuCount() catch 2) / 2));
    defer pool.destroy();
    const gpu: ?*engine.Gpu = if (use_gpu) try engine.Gpu.init(gpa, 0) else null;
    defer if (gpu) |g| g.deinit();
    const t0 = engine.Gpu.now();
    if (gpu) |g| {
        if (!try engine.vision_gpu.encode(&v, arena, g, .{ .pool = pool }, &.{.{ .patches = frame, .gh = gh, .gw = gw, .out = got }})) {
            try out.writeAll("zn vision-check: the GPU tower did not run (see above)\n");
            return 1;
        }
    } else try v.encode(arena, pool, frame, gh, gw, got);
    const ms = @as(f64, @floatFromInt(engine.Gpu.now() - t0)) / 1e6;
    var worst: f32 = 0;
    var norm: f32 = 0;
    var dot: f64 = 0;
    var nw: f64 = 0;
    var ng: f64 = 0;
    for (want, got) |w, g| {
        worst = @max(worst, @abs(w - g));
        norm = @max(norm, @abs(w));
        dot += w * g;
        nw += w * w;
        ng += g * g;
    }
    const cosine = dot / @sqrt(nw * ng);
    try out.print("vision ({s}) {d}x{d} patches in {d:.0} ms: max |diff| {d:.5} (|ref| max {d:.3}), cosine {d:.6}\n", .{ if (gpu != null) "gpu" else "cpu", gh, gw, ms, worst, norm, cosine });
    try out.flush();
    return if (cosine > 0.999) 0 else 1;
}

fn readF32(io: std.Io, a: std.mem.Allocator, path: []const u8) ![]f32 {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 30));
    const f = try a.alloc(f32, raw.len / 4);
    @memcpy(std.mem.sliceAsBytes(f), raw[0 .. f.len * 4]);
    return f;
}

fn usage(out: *std.Io.Writer) !u8 {
    try out.writeAll("usage: zn vision-check --model DIR --ref DIR [--grid GHxGW] [--gpu]\n");
    try out.flush();
    return 1;
}

fn badFlag(out: *std.Io.Writer, flag: []const u8) !u8 {
    return @import("cli_io.zig").badFlag(out, "vision-check", flag, "usage: zn vision-check --model DIR --ref DIR [--grid GHxGW] [--gpu]\n");
}
