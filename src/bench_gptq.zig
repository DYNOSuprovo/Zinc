//! GPTQ time per expert at the real shapes (gate_up 1024 x 2048 3-bit, down 2048 x 512
//! 4-bit, 128 tokens), one expert per pool thread as in `zn quant --gptq`.
//! ZINC_REFINE=N adds N passes of rounding refinement, ZINC_SCALE_TUNE=1 the scale tune.
const std = @import("std");
const libc = @import("sys/pc.zig").c;
const gl = @import("engine/gptq_layer.zig");
const Pool = @import("engine/pool.zig").Pool;
const Format = @import("engine/qmat.zig").Format;

const H = 2048;
const I = 512;
const n = 128;

const Job = struct {
    gpa: std.mem.Allocator,
    w: []const f32,
    x: []const f32,
    act: []const f32,
    avg: [2][]const f32,
    refine: u8,
    stune: bool,
    fn work(p: *anyopaque, _: usize) void {
        const j: *Job = @ptrCast(@alignCast(p));
        j.one() catch @panic("gptq failed");
    }
    fn one(j: *Job) !void {
        for (0..2) |k| {
            const rows: usize = if (k == 0) 2 * I else H;
            const d: usize = if (k == 0) H else I;
            const fmt: Format = if (k == 0) .{ .bits = 3, .levels = 8, .group = 128 } else .{ .bits = 4, .levels = 16, .group = 128 };
            const e = try j.gpa.alloc(f32, rows * d);
            defer j.gpa.free(e);
            const codes = try j.gpa.alloc(u8, rows * d);
            defer j.gpa.free(codes);
            const sc = try j.gpa.alloc(f16, rows * d / 128);
            defer j.gpa.free(sc);
            _ = try gl.quantW(j.gpa, .gptq, fmt, rows, d, j.w[0 .. rows * d], if (k == 0) j.x else j.act, n, j.avg[k], .{ .refine = j.refine, .scale_tune = j.stune }, e, codes, sc);
        }
    }
};

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const gpa = std.heap.c_allocator;
    const threads = @max(1, (std.Thread.getCpuCount() catch 2) / 2);
    const pool = try Pool.create(gpa, io, threads);
    defer pool.destroy();
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    const w = try gpa.alloc(f32, 2 * I * H);
    for (w) |*v| v.* = rnd.floatNorm(f32) * 0.02;
    const x = try gpa.alloc(f32, n * H);
    for (x, 0..) |*v, i| v.* = rnd.floatNorm(f32) * @as(f32, if (i % 97 == 0) 20 else 1);
    const act = try gpa.alloc(f32, n * I);
    for (act) |*v| v.* = rnd.floatNorm(f32);
    const avg = [2][]f32{ try gl.avgRows(gpa, pool, x, H), try gl.avgRows(gpa, pool, act, I) };
    const refine: u8 = if (libc.getenv("ZINC_REFINE")) |v| std.fmt.parseInt(u8, std.mem.span(v), 10) catch 0 else 0;
    const stune = libc.getenv("ZINC_SCALE_TUNE") != null;
    var job: Job = .{ .gpa = gpa, .w = w, .x = x, .act = act, .avg = .{ avg[0], avg[1] }, .refine = refine, .stune = stune };
    const experts = 4 * threads;
    const t0 = std.Io.Timestamp.now(io, .awake);
    pool.run(experts, &job, Job.work);
    const s = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e9;
    const per = s / @as(f64, @floatFromInt(experts));
    std.debug.print("refine {d}, scale tune {}, {d} threads: {d} experts in {d:.2}s, {d:.1} ms/expert; 40 x 256 experts: {d:.1} min\n", .{ refine, stune, threads, experts, s, per * 1e3, per * 40 * 256 / 60 });
}
