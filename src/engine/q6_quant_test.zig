//! The q6g scale search: never worse than max/31 rounding; -32 codes and negative scales go
//! through the q6 kernels exactly.
const std = @import("std");
const testing = std.testing;
const Mat = @import("mat.zig").Mat;
const gz = @import("gpu.zig");
const Gpu = gz.Gpu;
const hal = @import("../gpu/hal.zig");
const descr = @import("descr.zig");

/// Squared error of rounding `w` with the old rule: scale f16(max|w| / 31), codes -31..31.
fn oldErr(w: []const f32, gs: usize) f64 {
    var e: f64 = 0;
    for (0..w.len / gs) |g| {
        const ws = w[g * gs ..][0..gs];
        var amax: f32 = 0;
        for (ws) |v| amax = @max(amax, @abs(v));
        const sc: f32 = @as(f16, @floatCast(amax / 31.0));
        const inv: f32 = if (sc > 0) 1.0 / sc else 0;
        for (ws) |v| {
            const r = v - std.math.clamp(@round(v * inv), -31.0, 31.0) * sc;
            e += @as(f64, r) * r;
        }
    }
    return e;
}

fn newErr(w: []const f32, row: []const u8, gs: usize, dq: []f32) f64 {
    gz.dequantRowQ6G(row, gs, dq);
    var e: f64 = 0;
    for (w, dq) |a, b| e += (@as(f64, a) - b) * (@as(f64, a) - b);
    return e;
}

const Dist = enum { normal, laplace, heavy, zero, spike, constant, tiny };

fn fill(rnd: std.Random, w: []f32, d: Dist) void {
    for (w, 0..) |*v, i| v.* = switch (d) {
        .normal => rnd.floatNorm(f32),
        .laplace => blk: {
            const u = rnd.float(f32) - 0.5;
            break :blk -std.math.sign(u) * @log(1 - 2 * @abs(u) + 1e-9);
        },
        .heavy => rnd.floatNorm(f32) * std.math.pow(f32, 10, rnd.floatNorm(f32)),
        .zero => 0,
        .spike => if (i % 64 == 5) 40 else 0,
        .constant => 0.3,
        .tiny => rnd.floatNorm(f32) * 1e-7,
    };
}

test "q6q: error is never above the old one; ratio on normal and Laplace" {
    var prng = std.Random.DefaultPrng.init(0x6666);
    const rnd = prng.random();
    const cols = 64 * 64;
    var w: [cols]f32 = undefined;
    var dq: [cols]f32 = undefined;
    const row = try testing.allocator.alloc(u8, gz.q6gRowBytes(cols, 64));
    defer testing.allocator.free(row);
    for (std.enums.values(Dist)) |d| {
        var en: f64 = 0;
        var eo: f64 = 0;
        for (0..40) |_| {
            fill(rnd, &w, d);
            gz.quantRowQ6G(&w, row, 64);
            const x = newErr(&w, row, 64, &dq);
            const y = oldErr(&w, 64);
            try testing.expect(x <= y * (1 + 1e-6) + 1e-30);
            en += x;
            eo += y;
        }
        if (d == .normal or d == .laplace) {
            std.debug.print("q6 mse new/old {s}: {d:.4}\n", .{ @tagName(d), en / eo });
            try testing.expect(en < eo);
        }
    }
}

test "q6q: deterministic, and uses -32 and negative scales" {
    var prng = std.Random.DefaultPrng.init(0x6667);
    const rnd = prng.random();
    const cols = 64 * 256;
    var w: [cols]f32 = undefined;
    const rb = gz.q6gRowBytes(cols, 64);
    const a = try testing.allocator.alloc(u8, rb);
    defer testing.allocator.free(a);
    const b = try testing.allocator.alloc(u8, rb);
    defer testing.allocator.free(b);
    fill(rnd, &w, .normal);
    gz.quantRowQ6G(&w, a, 64);
    gz.quantRowQ6G(&w, b, 64);
    try testing.expectEqualSlices(u8, a, b);
    var codes: [cols]i8 = undefined;
    gz.unpackQ6(a, &codes);
    var neg = false;
    var m32 = false;
    for (0..cols / 64) |g| {
        const sc: f16 = @bitCast(std.mem.readInt(u16, a[cols / 4 * 3 + 2 * g ..][0..2], .little));
        if (sc < 0) neg = true;
    }
    for (codes) |c| if (c == -32) {
        m32 = true;
    };
    try testing.expect(neg and m32);
}

test "q6q: weights with -32 codes and negative scales equal the CPU reference bit for bit" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.metal or hal.hip) return @import("../testkit.zig").skip("CUDA and Vulkan only (q6 kernels)", .{});
    gpu.act8 = true;
    gpu.spec.model = &descr.qwen4_35b_a3b;
    defer {
        gz.q6tc_off = false;
        gz.q6tc_80 = false;
    }
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x6668);
    const rnd = prng.random();
    const bf = @import("../pack/safetensors.zig");
    for ([_][2]usize{ .{ 64, 512 }, .{ 128, 2048 }, .{ 256, 2048 } }) |sh| {
        const rows = sh[0];
        const cols = sh[1];
        // groups of c * 2^-3: c in -32..31 (even groups) or -31..32 (odd: needs the negative scale)
        const raw = try a.alloc(u16, rows * cols);
        const wf = try a.alloc(f32, rows * cols);
        for (0..rows * cols / 64) |g| {
            const lo: i32 = if (g % 2 == 0) -32 else -31;
            for (0..64) |i| {
                const c: i32 = if (i == 0) (if (g % 2 == 0) -32 else 32) else lo + @as(i32, @intCast(rnd.uintLessThan(u32, 64)));
                wf[g * 64 + i] = @as(f32, @floatFromInt(c)) * 0.125;
                raw[g * 64 + i] = bf.f32ToBf16(wf[g * 64 + i]);
            }
        }
        const m6: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
        try gpu.uploadQ6(m6);
        defer gpu.drop(m6);
        for ([_]bool{ false, true }) |direct| { // unpack + int8 GEMM, then the direct Tensor Core GEMM
            gz.q6tc_off = false;
            gz.q6tc_80 = direct;
            for ([_]usize{ 1, 4, 70 }) |n| {
                const xh = try a.alloc(f32, n * cols);
                for (0..n * cols / 64) |g| {
                    for (0..64) |i| xh[g * 64 + i] = if (i == 3) 127 else @floatFromInt(@as(i32, @intCast(rnd.uintLessThan(u32, 255))) - 127);
                }
                const dx = try gpu.allocF32(n * cols);
                defer gpu.freeDev(dx);
                const dy = try gpu.allocF32(n * rows);
                defer gpu.freeDev(dy);
                try gpu.put(dx, xh);
                if (n == 1) {
                    try gpu.quantX(dx, cols);
                    try gpu.mvDev(m6, dx, dy);
                } else try gpu.mmDev(m6, n, dx, dy);
                const got = try a.alloc(f32, n * rows);
                try gpu.get(got, dy);
                for (0..n) |t| for (0..rows) |r| {
                    var s: f64 = 0;
                    for (0..cols) |c| s += @as(f64, wf[r * cols + c]) * xh[t * cols + c];
                    try testing.expectEqual(@as(f32, @floatCast(s)), got[t * rows + r]);
                };
            }
        }
    }
}

test "q6q: an unpack scratch that does not fit shrinks the chunks, then falls to the direct kernel" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.metal or hal.hip) return @import("../testkit.zig").skip("CUDA and Vulkan only (q6 kernels)", .{});
    gpu.act8 = true;
    gpu.spec.model = &descr.qwen4_35b_a3b;
    defer gz.test_q6_room = std.math.maxInt(usize);
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x666a);
    const rnd = prng.random();
    const rows = 512;
    const cols = 512;
    const n = 70;
    const raw = try a.alloc(u16, rows * cols);
    const wf = try a.alloc(f32, rows * cols);
    for (0..rows * cols / 64) |g| for (0..64) |i| {
        const c: i32 = if (i == 0) -32 else @as(i32, @intCast(rnd.uintLessThan(u32, 64))) - 32;
        wf[g * 64 + i] = @as(f32, @floatFromInt(c)) * 0.125;
        raw[g * 64 + i] = @import("../pack/safetensors.zig").f32ToBf16(wf[g * 64 + i]);
    };
    const m6: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
    try gpu.uploadQ6(m6);
    const xh = try a.alloc(f32, n * cols);
    for (0..n * cols / 64) |g| for (0..64) |i| {
        xh[g * 64 + i] = if (i == 3) 127 else @floatFromInt(@as(i32, @intCast(rnd.uintLessThan(u32, 255))) - 127);
    };
    const dx = try gpu.allocF32(n * cols);
    defer gpu.freeDev(dx);
    const dy = try gpu.allocF32(n * rows);
    defer gpu.freeDev(dy);
    try gpu.put(dx, xh);
    const rb8 = @import("mat.zig").q8RowBytes(cols);
    // all fits; half the rows fit; only a quarter of that fits (still chunked); nothing fits
    for ([_]usize{ std.math.maxInt(usize), 256 * rb8 + n * 256 * 4, 64 * rb8 + n * 64 * 4, 0 }) |room| {
        if (room == 0 and gpu.mod80 == null and !(hal.vulkan() and gpu.coop)) continue; // (no direct kernel: the error stands)
        gz.test_q6_room = room;
        gpu.q6_direct_forced = false;
        try gpu.mmDev(m6, n, dx, dy);
        const got = try a.alloc(f32, n * rows);
        try gpu.get(got, dy);
        for (0..n) |t| for (0..rows) |r| {
            var s: f64 = 0;
            for (0..cols) |c| s += @as(f64, wf[r * cols + c]) * xh[t * cols + c];
            try testing.expectEqual(@as(f32, @floatCast(s)), got[t * rows + r]);
        };
        if (!hal.vulkan()) try testing.expectEqual(room == 0, gpu.q6_direct_forced); // (Vulkan's coop GEMM is the default: no scratch)
    }
}
