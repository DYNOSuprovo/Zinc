//! `zn bench gpu`: the int8 x int8 matvec on random matrices in the decode shapes, timed
//! per call. Needs no model and little RAM, so kernel changes can be compared on their own.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const engine = @import("../engine/model.zig");
const safetensors = @import("../pack/safetensors.zig");
const Mat = @import("../engine/mat.zig").Mat;

const shapes = [_][2]usize{
    .{ 512, 2048 }, .{ 1024, 2048 }, .{ 4096, 2048 }, .{ 8192, 2048 }, .{ 2048, 4096 },
    .{ 2048, 512 }, .{ 8192, 256 },  .{ 256, 8192 },  .{ 4, 8192 },    .{ 32, 2048 },
};

pub fn run(gpa: std.mem.Allocator, out: *std.Io.Writer) !u8 {
    const gpu = engine.Gpu.init(gpa, 0) catch {
        try out.print("zn bench gpu: no GPU ({s})\n", .{engine.diag.last});
        try out.flush();
        return 1;
    };
    defer gpu.deinit();
    gpu.act8 = true;
    // Q4Z_BENCH_FINE=4|5|6: int8 per 2^n with float activations (gpu_prec fine)
    const fine: ?u8 = if (libc.getenv("Q4Z_BENCH_FINE")) |v| std.fmt.parseInt(u8, std.mem.span(v), 10) catch null else null;
    var prng = std.Random.DefaultPrng.init(1);
    const rnd = prng.random();
    try out.writeAll("int8 weights x int8 activations, one token (us a call, GB/s of weights)\n");
    for (shapes) |rc| {
        gpu.dropSlots(); // 8 slots only: each shape's input gets a fresh one
        const rows = rc[0];
        const cols = rc[1];
        // copies to rotate through (32 MB or more), so the 4 MB L2 does not hold the weights
        // as it would not in decode; kept: resident matrices are found by host address
        const copies = @max(1, (32 << 20) / (rows * cols));
        const ms = try gpa.alloc(Mat, copies);
        for (ms) |*m| {
            const raw = try gpa.alloc(u16, rows * cols);
            for (raw) |*v| v.* = safetensors.f32ToBf16(rnd.floatNorm(f32));
            m.* = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
            try gpu.uploadQ8G(m.*, fine orelse 6, fine != null);
        }
        const x = try gpa.alloc(f32, cols);
        defer gpa.free(x);
        for (x) |*v| v.* = rnd.floatNorm(f32);
        const dx = try gpu.allocF32(cols);
        defer gpu.freeDev(dx);
        const dy = try gpu.allocF32(rows);
        defer gpu.freeDev(dy);
        try gpu.put(dx, x);
        try gpu.quantX(dx, cols);
        var y: [1]f32 = undefined;
        for (0..20) |i| try gpu.mvDev(ms[i % copies], dx, dy); // warm up
        try gpu.get(&y, dy);
        const reps = 400;
        const t0 = engine.Gpu.now();
        for (0..reps) |i| try gpu.mvDev(ms[i % copies], dx, dy);
        try gpu.get(&y, dy);
        const us = @as(f64, @floatFromInt(engine.Gpu.now() - t0)) / 1e3 / reps;
        const bytes: f64 = @floatFromInt(rows * (cols + cols / 64 * 2));
        // prefill: the same weights times a chunk of 32 tokens (float activations)
        const nt: usize = if (libc.getenv("ZINC_BENCH_TOKENS")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch 32 else 32;
        const us_b = batched(gpu, ms, copies, nt, rows, cols) catch |e| if (e == error.PtxFuncNotFound) std.math.nan(f64) else return e; // (Metal: no int8 GEMM yet)
        try out.print("  {d:>5} x {d:<5} {d:>7.1} us  {d:>5.0} GB/s   {d} tokens: {d:>8.1} us ({d:.2} us a token)\n", .{ rows, cols, us, bytes / us / 1e3, nt, us_b, us_b / @as(f64, @floatFromInt(nt)) });
        try out.flush();
    }
    return 0;
}

/// us a call of the same weights times a chunk of nt tokens (float activations).
fn batched(gpu: *engine.Gpu, ms: []const Mat, copies: usize, nt: usize, rows: usize, cols: usize) !f64 {
    var y: [1]f32 = undefined;
    const xb = try gpu.allocF32(nt * cols);
    defer gpu.freeDev(xb);
    const yb = try gpu.allocF32(nt * rows);
    defer gpu.freeDev(yb);
    try gpu.mmDev(ms[0], nt, xb, yb);
    try gpu.get(&y, yb);
    const reps_b = 20;
    const t1 = engine.Gpu.now();
    for (0..reps_b) |i| try gpu.mmDev(ms[i % copies], nt, xb, yb);
    try gpu.get(&y, yb);
    return @as(f64, @floatFromInt(engine.Gpu.now() - t1)) / 1e3 / reps_b;
}
