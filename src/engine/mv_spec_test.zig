const std = @import("std");
const testing = std.testing;
const Mat = @import("mat.zig").Mat;
const Gpu = @import("gpu.zig").Gpu;
const spec = @import("mv_spec.zig");
const descr = @import("descr.zig");
const sf = @import("../pack/safetensors.zig");

test "every descriptor width has its kernels in both PTX builds" {
    inline for (.{ @embedFile("../gpu/matvec.ptx"), @embedFile("../gpu/matvec_sm61.ptx") }) |ptx| {
        inline for (descr.all) |d| inline for (comptime d.widths()) |w| {
            for ([_]spec.Fmt{ .q8q8, .q8g, .bf16, .q6q8 }) |f| for (spec.choices(f, w)) |t| {
                var buf: [64]u8 = undefined;
                const name = try std.fmt.bufPrint(&buf, ".entry mvs_{s}_{d}_{d}(", .{ @tagName(f), w, t });
                try testing.expect(std.mem.indexOf(u8, ptx, name) != null);
            };
        };
    }
}

/// y for every T of a shape against the generic kernel: bit for bit at the default T.
fn check(gpu: *Gpu, a: std.mem.Allocator, rnd: std.Random, fmt: spec.Fmt, rows: usize, cols: usize) !void {
    const raw = try a.alloc(u16, rows * cols);
    for (raw) |*v| v.* = sf.f32ToBf16(rnd.floatNorm(f32));
    const m: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
    switch (fmt) {
        .q8q8 => try gpu.uploadQ8(m),
        .q8g => try gpu.uploadQ8G(m, 5, true),
        .bf16 => try gpu.upload(m),
        .q6q8 => unreachable, // (q6_dispatch_test)
    }
    const xh = try a.alloc(f32, cols);
    for (xh) |*v| v.* = rnd.floatNorm(f32);
    const x = try gpu.allocF32(cols);
    defer gpu.freeDev(x);
    const y = try gpu.allocF32(rows);
    defer gpu.freeDev(y);
    try gpu.put(x, xh);
    try gpu.quantX(x, cols);
    const want = try a.alloc(f32, rows);
    const got = try a.alloc(f32, rows);
    gpu.spec.off = true;
    try gpu.mvDev(m, x, y);
    try gpu.get(want, y);
    gpu.spec.off = false;
    const k: spec.Key = .{ .fmt = fmt, .rows = @intCast(rows), .cols = @intCast(cols) };
    for (spec.choices(fmt, cols)) |t| {
        try gpu.spec.tuned.put(gpu.gpa, k, t);
        _ = gpu.spec.funcs.remove(k);
        try gpu.mvDev(m, x, y);
        try gpu.get(got, y);
        // another order of the same sums: rounding of a sum of cols unit terms
        const tol = 2e-5 * @sqrt(@as(f32, @floatFromInt(cols)));
        for (want, got) |w, g| {
            if (t == spec.default(fmt, rows, cols)) try testing.expectEqual(w, g) else try testing.expectApproxEqAbs(w, g, tol + 1e-5 * @abs(w));
        }
    }
}

test "specialized matvecs match the generic ones at the model's widths" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (@import("../gpu/hal.zig").vulkan()) return error.SkipZigTest; // (mv_spec.cuh: CUDA's only)
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x5bec);
    gpu.act8 = true;
    gpu.spec.model = &descr.qwen4_35b_a3b;
    defer gpu.dropSlots();
    inline for (comptime descr.qwen4_35b_a3b.widths()) |w| {
        for ([_]usize{ 260, 1030 }) |rows| for ([_]spec.Fmt{ .q8q8, .q8g, .bf16 }) |f| {
            try check(gpu, arena.allocator(), prng.random(), f, rows, w);
        };
    }
}

test "q6q8 takes the T of the int8 matvec: tuned or default, one kernel name" {
    var t: spec.Table = .{};
    defer t.deinit(testing.allocator);
    try t.parse(testing.allocator, "q8q8 2048 4096 128\n");
    t.model = &descr.qwen4_35b_a3b;
    const Ctx = struct {
        fn f(_: @This(), _: [*:0]const u8) !@import("../gpu/hal.zig").Func {
            return null;
        }
    };
    const tuned = (try t.pick(testing.allocator, .{ .fmt = .q6q8, .rows = 2048, .cols = 4096 }, Ctx{}, Ctx.f)).?;
    try testing.expectEqual(@as(u16, 128), tuned.t);
    const dflt = (try t.pick(testing.allocator, .{ .fmt = .q6q8, .rows = 12352, .cols = 2048 }, Ctx{}, Ctx.f)).?;
    try testing.expectEqual(spec.default(.q8q8, 12352, 2048), dflt.t);
    _ = (try t.pick(testing.allocator, .{ .fmt = .q6q8, .rows = 12352, .cols = 2048, .multi = true }, Ctx{}, Ctx.f)).?;
    try testing.expectEqualStrings("mms_q6q8_2048_32", t.names.items[t.names.items.len - 1]);
}
