//! quantRowQ4G: never worse than the old max/7 quantizer, and the -8 codes and negative scales it
//! emits go through the q4 kernels exactly.
const std = @import("std");
const testing = std.testing;
const Mat = @import("mat.zig").Mat;
const gz = @import("gpu.zig");
const Gpu = gz.Gpu;
const hal = @import("../gpu/hal.zig");
const descr = @import("descr.zig");
const prec = @import("gpu_prec.zig");
const offload = @import("offload.zig");
const model_zig = @import("model.zig");
const tiny = @import("testdata.zig");
const setenv = @import("../sys/pc.zig").setenv;
const c_env = struct {
    extern "c" fn unsetenv(n: [*:0]const u8) c_int;
};

fn oldQuant(w: []const f32, out: []u8, gs: usize) void {
    const cols = w.len;
    const at = cols / 2;
    for (0..cols / gs) |g| {
        const ws = w[g * gs ..][0..gs];
        var amax: f32 = 0;
        for (ws) |v| amax = @max(amax, @abs(v));
        const sc: f16 = @floatCast(amax / 7.0);
        const scf: f32 = sc;
        const inv: f32 = if (scf > 0) 1.0 / scf else 0;
        for (0..gs / 2) |i| {
            const a: i32 = @intFromFloat(std.math.clamp(@round(ws[2 * i] * inv), -7.0, 7.0));
            const b: i32 = @intFromFloat(std.math.clamp(@round(ws[2 * i + 1] * inv), -7.0, 7.0));
            out[(g * gs) / 2 + i] = @intCast((a + 8) | ((b + 8) << 4)); // pairs: only the error matters here
        }
        std.mem.writeInt(u16, out[at + 2 * g ..][0..2], @bitCast(sc), .little);
    }
}

/// Squared error of a row quantized by `f`, decoding the layout back (`pair` = old test layout).
fn decodeErr(w: []const f32, row: []const u8, paired: bool) f64 {
    const cols = w.len;
    var e: f64 = 0;
    for (0..cols / 64) |g| {
        const sc: f32 = @as(f16, @bitCast(std.mem.readInt(u16, row[cols / 2 + 2 * g ..][0..2], .little)));
        for (0..64) |i| {
            const idx = g * 64 + i;
            const c: i32 = if (paired) blk: {
                const b = row[idx / 2];
                break :blk @as(i32, if (idx % 2 == 0) b & 15 else b >> 4) - 8;
            } else blk: {
                const j = idx - idx % 8;
                const b = row[j / 2 + idx % 4];
                break :blk @as(i32, if (idx % 8 < 4) b & 15 else b >> 4) - 8;
            };
            const r = w[idx] - @as(f32, @floatFromInt(c)) * sc;
            e += r * r;
        }
    }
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

test "q4q: error is never above the old one; ratio on normal and Laplace" {
    var prng = std.Random.DefaultPrng.init(0x4444);
    const rnd = prng.random();
    const cols = 64 * 64;
    var w: [cols]f32 = undefined;
    const rb = gz.q4gRowBytes(cols, 64);
    const a = try testing.allocator.alloc(u8, rb);
    defer testing.allocator.free(a);
    const b = try testing.allocator.alloc(u8, rb);
    defer testing.allocator.free(b);
    for (std.enums.values(Dist)) |d| {
        var en: f64 = 0;
        var eo: f64 = 0;
        for (0..40) |_| {
            fill(rnd, &w, d);
            gz.quantRowQ4G(&w, a, 64);
            oldQuant(&w, b, 64);
            const x = decodeErr(&w, a, false);
            const y = decodeErr(&w, b, true);
            try testing.expect(x <= y * (1 + 1e-6) + 1e-30);
            en += x;
            eo += y;
        }
        if (d == .normal or d == .laplace) {
            std.debug.print("q4 mse new/old {s}: {d:.4}\n", .{ @tagName(d), en / eo });
            try testing.expect(en < eo);
        }
    }
}

test "q4q: deterministic, and uses -8 and negative scales" {
    var prng = std.Random.DefaultPrng.init(0x4445);
    const rnd = prng.random();
    const cols = 64 * 16;
    var w: [cols]f32 = undefined;
    const rb = gz.q4gRowBytes(cols, 64);
    const a = try testing.allocator.alloc(u8, rb);
    defer testing.allocator.free(a);
    const b = try testing.allocator.alloc(u8, rb);
    defer testing.allocator.free(b);
    fill(rnd, &w, .normal);
    gz.quantRowQ4G(&w, a, 64);
    gz.quantRowQ4G(&w, b, 64);
    try testing.expectEqualSlices(u8, a, b);
    var neg = false;
    var m8 = false;
    for (0..cols / 64) |g| {
        const sc: f16 = @bitCast(std.mem.readInt(u16, a[cols / 2 + 2 * g ..][0..2], .little));
        if (sc < 0) neg = true;
    }
    for (a[0 .. cols / 2]) |x| {
        if (x & 15 == 0 or x >> 4 == 0) m8 = true;
    }
    try testing.expect(neg and m8);
}

test "q4q: speed on 2560x2560" {
    var prng = std.Random.DefaultPrng.init(0x4446);
    const rnd = prng.random();
    const cols = 2560;
    const w = try testing.allocator.alloc(f32, cols);
    defer testing.allocator.free(w);
    const out = try testing.allocator.alloc(u8, gz.q4gRowBytes(cols, 64));
    defer testing.allocator.free(out);
    fill(rnd, w, .normal);
    const t0 = std.Io.Timestamp.now(testing.io, .awake).nanoseconds;
    for (0..2560) |_| gz.quantRowQ4G(w, out, 64);
    const dt = std.Io.Timestamp.now(testing.io, .awake).nanoseconds - t0;
    std.debug.print("q4 quantRow 2560x2560 one thread: {d:.2} s\n", .{@as(f64, @floatFromInt(dt)) / 1e9});
}

test "q4q: weights with -8 codes and negative scales equal the CPU reference bit for bit" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.metal or hal.hip) return @import("../testkit.zig").skip("CUDA and Vulkan only (q4 kernels)", .{});
    gpu.act8 = true;
    gpu.spec.model = &descr.qwen4_35b_a3b;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x4447);
    const rnd = prng.random();
    const bf = @import("../pack/safetensors.zig");
    for ([_][2]usize{ .{ 64, 512 }, .{ 128, 2048 } }) |sh| {
        const rows = sh[0];
        const cols = sh[1];
        // groups of c * 2^-3: c in -8..7 (even groups) or -7..8 (odd: needs the negative scale)
        const raw = try a.alloc(u16, rows * cols);
        const wf = try a.alloc(f32, rows * cols);
        for (0..rows * cols / 64) |g| {
            const lo: i32 = if (g % 2 == 0) -8 else -7;
            for (0..64) |i| {
                const c: i32 = if (i == 0) (if (g % 2 == 0) -8 else 8) else lo + @as(i32, @intCast(rnd.uintLessThan(u32, 16)));
                wf[g * 64 + i] = @as(f32, @floatFromInt(c)) * 0.125;
                raw[g * 64 + i] = bf.f32ToBf16(wf[g * 64 + i]);
            }
        }
        const m4: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
        try gpu.uploadQ4(m4);
        defer gpu.drop(m4);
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
                try gpu.mvDev(m4, dx, dy);
            } else try gpu.mmDev(m4, n, dx, dy);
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

test "q4q: ZINC_TRUNK_Q4_KEEP keeps a class at int8 in the plan and the upload" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.metal or hal.hip) return @import("../testkit.zig").skip("CUDA and Vulkan only (q4 kernels)", .{});
    gpu.act8 = true;
    var ckpt = model_zig.Checkpoint.init(testing.allocator);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(testing.allocator, &ckpt, tiny.config);
    defer model.deinit();
    prec.q6_test_any = true; // (the tiny model has no descriptor)
    prec.trunk_q4 = true;
    defer {
        prec.q6_test_any = false;
        prec.trunk_q4 = false;
        _ = c_env.unsetenv("ZINC_TRUNK_Q4_KEEP");
    }
    const sh = model.layers[0].moe.sh_gate;
    const lm = model.lm_head;
    try testing.expectEqual(Gpu.q8Ok(sh), prec.q4Role(&model, sh));
    const q4_all = offload.classSizes(&model)[@backingInt(prec.Class.shared)].q8;
    _ = setenv("ZINC_TRUNK_Q4_KEEP", "shared", 1);
    try testing.expect(!prec.q4Role(&model, sh) and prec.q4Excluded(&model, sh));
    try testing.expectEqual(Gpu.q8Ok(lm), prec.q4Role(&model, lm));
    const kept = offload.classSizes(&model)[@backingInt(prec.Class.shared)].q8;
    if (Gpu.q8Ok(sh)) try testing.expect(kept > q4_all); // int8 rows are bigger than q4 rows
    _ = try offload.upload(gpu, &model, .{ .q8 = true, .q4 = true, .reserve = 0 });
    try testing.expect(!gpu.residentQ4(sh));
    try testing.expectEqual(Gpu.q8Ok(sh), gpu.residentQ8(sh) orelse false);
    try testing.expectEqual(Gpu.q8Ok(lm), gpu.residentQ4(lm));
}
