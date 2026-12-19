//! `zn metal-check`: each MSL kernel on the Apple GPU against a CPU reference, PASS/FAIL a
//! line (docs/32's on-device test). Exit 1 if any fails; on other systems it says so.
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;
const kern = @import("../cpu/kern.zig");
const xmat = @import("../engine/xmat.zig");

pub fn up(comptime T: type, v: []const T) !hal.DevPtr {
    const d = try B.alloc(@max(16, v.len * @sizeOf(T)));
    try B.upload(d, std.mem.sliceAsBytes(v), null);
    return d;
}

pub const Ctx = struct {
    out: *std.Io.Writer,
    mod: hal.Module,
    a: std.mem.Allocator,
    rnd: std.Random,
    fails: usize = 0,

    pub fn down(c: *Ctx, comptime T: type, d: hal.DevPtr, n: usize) ![]T {
        const v = try c.a.alloc(T, n);
        try B.download(std.mem.sliceAsBytes(v), d, null);
        return v;
    }
    pub fn run(c: *Ctx, name: [*:0]const u8, grid: [3]u32, block: [3]u32, smem: u32, args: anytype) !void {
        const f = try B.getFunc(c.mod, name);
        var vals: [args.len]u64 = @splat(0); // each value in 8 bytes, read at its own size
        var ptrs: [args.len]?*anyopaque = undefined;
        inline for (0..args.len) |i| {
            const v = args[i];
            @memcpy(std.mem.asBytes(&vals[i])[0..@sizeOf(@TypeOf(v))], std.mem.asBytes(&v));
            ptrs[i] = &vals[i];
        }
        try B.launch(f, grid, block, smem, null, &ptrs);
        try B.syncStream(null);
    }
    /// Fill an output buffer with NaN bytes before a kernel runs: one that writes nothing must not pass on the last result.
    pub fn poison(c: *Ctx, d: hal.DevPtr, bytes: usize) !void {
        const v = try c.a.alloc(u8, bytes);
        @memset(v, 0xFF);
        try B.upload(d, v, null);
    }
    pub fn report(c: *Ctx, name: []const u8, want: []const f32, got: []const f32, tol: f32) !void {
        const worst = worstError(want, got);
        const ok = worst <= tol and !std.math.isNan(worst);
        if (!ok) c.fails += 1;
        try c.out.print("{s} {s: <22} worst relative error {e:.2}\n", .{ if (ok) "PASS" else "FAIL", name, worst });
        try c.out.flush();
    }
    pub fn randf(c: *Ctx, n: usize) ![]f32 {
        const v = try c.a.alloc(f32, n);
        for (v) |*x| x.* = c.rnd.floatNorm(f32);
        return v;
    }
};

/// The largest relative error; NaN when any element is NaN (@max would drop it).
pub fn worstError(want: []const f32, got: []const f32) f32 {
    var worst: f32 = 0;
    for (want, got) |w, g| {
        const e = @abs(w - g) / (1 + @abs(w));
        if (std.math.isNan(e)) return e;
        worst = @max(worst, e);
    }
    return worst;
}

test "a NaN element fails the check" {
    try std.testing.expect(std.math.isNan(worstError(&.{ 1, 2, 3 }, &.{ 1, std.math.nan(f32), 3 })));
    try std.testing.expectEqual(@as(f32, 0), worstError(&.{ 1, 2 }, &.{ 1, 2 }));
}

/// `zn metal-check [--bench]`: --bench times the expert phase on the GPU and the CPU (metal_bench.zig).
pub fn run(io: std.Io, a: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    for (args) |arg| if (!std.mem.eql(u8, arg, "--bench")) return @import("cli_io.zig").badFlag(out, "metal-check", arg, "usage: zn metal-check [--bench]\n");
    const bench = args.len > 0 and std.mem.eql(u8, args[0], "--bench");
    if (!hal.metal) {
        try out.writeAll("zn metal-check: Metal is only on macOS\n");
        try out.flush();
        return 0;
    }
    if (!B.init(0)) {
        try out.writeAll("zn metal-check: no Metal device\n");
        try out.flush();
        return 1;
    }
    const d = B.info().?;
    const lim = @import("../gpu/metal.zig").Backend.limits();
    try out.print("device {s} (Apple GPU family {d}), working set {d:.1} GiB, largest buffer {d:.1} GiB, unified {}\n", .{ d.nameSlice(), d.cc_major, gib(d.vram_total), gib(lim.max_buffer), lim.unified });
    try out.flush();
    const mod = B.loadPtx(@import("../gpu/metal.zig").source) catch {
        try out.writeAll("FAIL the kernels did not compile (the error is above)\n");
        try out.flush();
        return 1;
    };
    if (bench) {
        try @import("metal_bench.zig").run(io, a, mod, out);
        return 0;
    }
    var prng = std.Random.DefaultPrng.init(1);
    var c: Ctx = .{ .out = out, .mod = mod, .a = a, .rnd = prng.random() };
    const trunk = @import("metal_check_trunk.zig");
    inline for (.{ matvecs, q8s, glue, experts, trunk.hc, trunk.gdnToken }, .{ "matvecs", "q8", "glue", "experts", "hyper-connections", "gdn" }) |f, name| f(&c) catch |e| {
        c.fails += 1;
        try out.print("FAIL {s}: {s}\n", .{ name, @errorName(e) });
    };
    try out.print("{d} failed\n", .{c.fails});
    try out.flush();
    return if (c.fails == 0) 0 else 1;
}

fn gib(b: u64) f64 {
    return @as(f64, @floatFromInt(b)) / (1 << 30);
}

fn matvecs(c: *Ctx) !void {
    const R = 300;
    const C = 256;
    const N = 10; // two token tiles of 8 for mm_*
    const x = try c.randf(N * C);
    const wf = try c.randf(R * C);
    const wb = try c.a.alloc(u16, R * C);
    const wh = try c.a.alloc(f16, R * C);
    for (wb, wf, wh) |*b, *f, *h| {
        b.* = @truncate(@as(u32, @bitCast(f.*)) >> 16);
        f.* = @bitCast(@as(u32, b.*) << 16); // the reference sees the rounded weights
        h.* = @floatCast(f.*);
    }
    const want = try c.a.alloc(f32, N * R);
    for (0..N) |t| for (0..R) |r| {
        var s: f32 = 0;
        for (0..C) |k| s += wf[r * C + k] * x[t * C + k];
        want[t * R + r] = s;
    };
    const dx = try up(f32, x);
    const dy = try B.alloc(N * R * 4);
    const encs = .{ .{ "bf16", std.mem.sliceAsBytes(wb) }, .{ "f16", std.mem.sliceAsBytes(wh) }, .{ "f32", std.mem.sliceAsBytes(wf) } };
    inline for (encs) |e| {
        const dw = try up(u8, e[1]);
        try c.poison(dy, N * R * 4);
        try c.run("mv_warp_" ++ e[0], .{ (R * 32 + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, .{ dw, dx, dy, @as(u32, R), @as(u32, C) });
        try c.report("mv_warp_" ++ e[0], want[0..R], try c.down(f32, dy, R), 1e-4);
        try c.poison(dy, N * R * 4);
        try c.run("mv_block_" ++ e[0], .{ R, 1, 1 }, .{ 256, 1, 1 }, 0, .{ dw, dx, dy, @as(u32, R), @as(u32, C) });
        try c.report("mv_block_" ++ e[0], want[0..R], try c.down(f32, dy, R), 1e-4);
        try c.poison(dy, N * R * 4);
        try c.run("mm_" ++ e[0], .{ (R * 32 + 255) / 256, (N + 7) / 8, 1 }, .{ 256, 1, 1 }, 0, .{ dw, dx, dy, @as(u32, R), @as(u32, C), @as(u32, N) });
        try c.report("mm_" ++ e[0], want, try c.down(f32, dy, N * R), 1e-4);
    }
}

fn q8s(c: *Ctx) !void {
    const R = 100;
    const C = 512;
    const rb = (C + C / 32 + 15) & ~@as(usize, 15);
    const w = try c.a.alloc(u8, R * rb);
    @memset(w, 0);
    const wf = try c.a.alloc(f32, R * C); // what the int8 rows mean
    for (0..R) |r| for (0..C / 64) |g| {
        const s: f16 = @floatCast(0.01 + c.rnd.float(f32) * 0.01);
        std.mem.writeInt(u16, w[r * rb + C + 2 * g ..][0..2], @bitCast(s), .little);
        for (0..64) |i| {
            const q = c.rnd.intRangeAtMost(i8, -127, 127);
            w[r * rb + g * 64 + i] = @bitCast(q);
            wf[r * C + g * 64 + i] = @as(f32, @floatCast(s)) * @as(f32, @floatFromInt(q));
        }
    };
    const x = try c.randf(C);
    const want = try c.a.alloc(f32, R);
    for (0..R) |r| {
        var s: f32 = 0;
        for (0..C) |k| s += wf[r * C + k] * x[k];
        want[r] = s;
    }
    const dw = try up(u8, w);
    const dx = try up(f32, x);
    const dy = try B.alloc(R * 4);
    try c.poison(dy, R * 4);
    try c.run("mv_warp_q8", .{ (R * 32 + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, .{ dw, dx, dy, @as(u32, R), @as(u32, C) });
    try c.report("mv_warp_q8", want, try c.down(f32, dy, R), 1e-4);
    try c.poison(dy, R * 4);
    try c.run("mv_block_q8", .{ R, 1, 1 }, .{ 256, 1, 1 }, 0, .{ dw, dx, dy, @as(u32, R), @as(u32, C) });
    try c.report("mv_block_q8", want, try c.down(f32, dy, R), 1e-4);
    try c.poison(dy, R * 4);
    try c.run("mv_warp_q8g", .{ (R * 32 + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, .{ dw, dx, dy, @as(u32, R), @as(u32, C), @as(u32, 6) });
    try c.report("mv_warp_q8g", want, try c.down(f32, dy, R), 1e-4);
    try c.poison(dy, R * 4);
    try c.run("mv_block_q8g", .{ R, 1, 1 }, .{ 256, 1, 1 }, 0, .{ dw, dx, dy, @as(u32, R), @as(u32, C), @as(u32, 6) });
    try c.report("mv_block_q8g", want, try c.down(f32, dy, R), 1e-4);
    // 10 tokens, two tiles of 8
    const N = 10;
    const xn = try c.randf(N * C);
    const wn = try c.a.alloc(f32, N * R);
    for (0..N) |t| for (0..R) |r| {
        var s: f32 = 0;
        for (0..C) |k| s += wf[r * C + k] * xn[t * C + k];
        wn[t * R + r] = s;
    };
    const dxn = try up(f32, xn);
    const dyn = try B.alloc(N * R * 4);
    try c.poison(dyn, N * R * 4);
    try c.run("mm_q8", .{ (R * 32 + 255) / 256, (N + 7) / 8, 1 }, .{ 256, 1, 1 }, 0, .{ dw, dxn, dyn, @as(u32, R), @as(u32, C), @as(u32, N) });
    try c.report("mm_q8", wn, try c.down(f32, dyn, N * R), 1e-4);
    try c.poison(dyn, N * R * 4);
    try c.run("mm_q8g", .{ (R * 32 + 255) / 256, (N + 7) / 8, 1 }, .{ 256, 1, 1 }, 0, .{ dw, dxn, dyn, @as(u32, R), @as(u32, C), @as(u32, N), @as(u32, 6) });
    try c.report("mm_q8g", wn, try c.down(f32, dyn, N * R), 1e-4);
    // int8 activations: quantize on the GPU, then int8 x int8
    const dq = try B.alloc(C);
    const ds = try B.alloc(C / 64 * 4);
    try c.run("k_quant_x", .{ (C / 64 + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, .{ dx, dq, ds, @as(u32, C) });
    const xs = try c.down(f32, ds, C / 64);
    const xq = try c.down(i8, dq, C);
    var qx: [C]f32 = undefined;
    for (&qx, 0..) |*v, i| v.* = @as(f32, @floatFromInt(xq[i])) * xs[i / 64];
    try c.report("k_quant_x", x, &qx, 1.0 / 127.0 * 4);
    // against the same int8 activations: x's rounding is k_quant_x's line, not this one's
    for (0..R) |r| {
        var s: f32 = 0;
        for (0..C) |k| s += wf[r * C + k] * qx[k];
        want[r] = s;
    }
    try c.run("mv_warp_q8q8", .{ (R * 32 + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, .{ dw, dq, ds, dy, @as(u32, R), @as(u32, C) });
    try c.report("mv_warp_q8q8", want, try c.down(f32, dy, R), 1e-4);
    try c.run("mv_block_q8q8", .{ R, 1, 1 }, .{ 256, 1, 1 }, 0, .{ dw, dq, ds, dy, @as(u32, R), @as(u32, C) });
    try c.report("mv_block_q8q8", want, try c.down(f32, dy, R), 1e-4);
}

fn glue(c: *Ctx) !void {
    const n = 1000;
    const x = try c.randf(n);
    const u = try c.randf(n);
    const dx = try up(f32, x);
    const du = try up(f32, u);
    const want = try c.a.alloc(f32, n);
    for (want, x, u) |*o, g, v| o.* = g / (1 + @exp(-g)) * v;
    try c.run("k_silu_mul", .{ (n + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, .{ dx, du, @as(u32, n) });
    try c.report("k_silu_mul", want, try c.down(f32, dx, n), 1e-5);
    try c.run("k_add", .{ (n + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, .{ dx, du, @as(u32, n) });
    for (want, u) |*o, v| o.* += v;
    try c.report("k_add", want, try c.down(f32, dx, n), 1e-5);
    // RMS norm: 4 groups of 250
    const w = try c.randf(250);
    const dw = try up(f32, w);
    const dout = try B.alloc(n * 4);
    try c.run("k_group_rms", .{ 4, 1, 1 }, .{ 256, 1, 1 }, 0, .{ du, dw, dout, @as(u32, 250), @as(f32, 1e-6), @as(u32, 1) });
    for (0..4) |g| {
        var ss: f32 = 0;
        for (u[g * 250 ..][0..250]) |v| ss += v * v;
        const inv = 1 / @sqrt(ss / 250 + 1e-6);
        for (0..250) |i| want[g * 250 + i] = u[g * 250 + i] * inv * w[i];
    }
    try c.report("k_group_rms", want, try c.down(f32, dout, n), 1e-4);
    // argmax over a vocabulary-sized row, two stages
    const V = 100_000;
    const l = try c.randf(V);
    l[77_777] = 50;
    const dl = try up(f32, l);
    const parts = 16;
    const dp = try B.alloc(parts * 2 * 4);
    const di = try B.alloc(4);
    try c.run("k_argmax", .{ parts, 1, 1 }, .{ 1024, 1, 1 }, 0, .{ dl, @as(u32, V), dp });
    try c.run("k_argmax_fin", .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, .{ dp, @as(u32, parts), di });
    const got = (try c.down(u32, di, 1))[0];
    try c.report("k_argmax", &[_]f32{77_777}, &[_]f32{@floatFromInt(got)}, 0);
}

/// k_mx over each format against the CPU oracle; k_mx_sel over host memory wrapped in place.
fn experts(c: *Ctx) !void {
    const rows = 64;
    const cols = 512;
    const ng = cols / 128;
    const na = cols / 64;
    const x = try c.randf(cols);
    const aq = try c.a.alloc(i8, cols);
    var sum: [na]i32 = undefined;
    var sc: [na]f32 = undefined;
    kern.scalar.act(x.ptr, cols, aq.ptr, &sum, &sc);
    const daq = try up(i8, aq);
    const dsum = try up(i32, &sum);
    const dsc = try up(f32, &sc);
    const dy = try B.alloc(4 * rows * 4);
    for (xmat.Kind.all) |k| {
        const data = try c.a.alloc(u8, rows / 8 * ng * k.tileBytes() + 64);
        c.rnd.bytes(data);
        const s = try c.a.alloc(u16, rows / 8 * ng * 8);
        for (s) |*v| v.* = @bitCast(@as(f16, @floatCast(0.01 + c.rnd.float(f32) * 0.01)));
        const m = xmat.XMat.init(k, rows, cols, data.ptr, s.ptr);
        var want: [rows]f32 = undefined;
        switch (k) {
            .bp2 => kern.scalar.bp2(&m.asBp2(), aq.ptr, &sum, &sc, &want),
            .bp3 => kern.scalar.bp3(&m.asBp3(), aq.ptr, &sum, &sc, &want),
            .q4 => kern.scalar.q4(&m.asQ4(), aq.ptr, &sum, &sc, &want),
            .q8 => kern.scalar.q8(&m.asQ8(), aq.ptr, &sum, &sc, &want),
            .q6, .q8s, .tcq3 => @panic("metal_check: only Kind.all formats have k_mx kernels"),
        }
        const dd = try up(u8, data);
        const ds = try up(u16, s);
        try c.run("k_mx", .{ rows / 8, 1, 1 }, .{ 32, 1, 1 }, 0, .{ dd, ds, daq, dsum, dsc, dy, @as(u32, k.bits()), @as(u32, rows), @as(u32, ng) });
        var name: [16]u8 = undefined;
        try c.report(try std.fmt.bufPrint(&name, "k_mx {s}", .{@tagName(k)}), &want, try c.down(f32, dy, rows), 1e-5);
    }
    // 3 experts back to back in page-aligned host memory, wrapped without a copy; pick 2 of them
    const k: xmat.Kind = .bp3;
    const eb = rows / 8 * ng * k.tileBytes();
    const pg = std.heap.pageSize();
    const host = try c.a.alignedAlloc(u8, .fromByteUnits(16384), std.mem.alignForward(usize, 3 * eb + 64, pg));
    c.rnd.bytes(host);
    const s = try c.a.alloc(u16, 3 * rows / 8 * ng * 8);
    for (s) |*v| v.* = @bitCast(@as(f16, @floatCast(0.01 + c.rnd.float(f32) * 0.01)));
    if (!B.hostRegister(host)) return error.HostRegisterFailed;
    defer B.hostUnregister(host);
    const sel = [_]u32{ 2, 0 };
    const dsel = try up(u32, &sel);
    const ds = try up(u16, s);
    const ss = rows / 8 * ng * 8;
    try c.run("k_mx_sel", .{ rows / 8, 2, 1 }, .{ 32, 1, 1 }, 0, .{ @as(hal.DevPtr, @intFromPtr(host.ptr)), ds, daq, dsum, dsc, dy, dsel, @as(u32, 3), @as(u32, rows), @as(u32, ng), @as(u64, eb), @as(u64, ss), @as(u32, 0) });
    var want: [2 * rows]f32 = undefined;
    for (sel, 0..) |e, i| {
        const m = xmat.XMat.init(k, rows, cols, host.ptr + e * eb, s.ptr + e * ss);
        kern.scalar.bp3(&m.asBp3(), aq.ptr, &sum, &sc, want[i * rows ..].ptr);
    }
    try c.report("k_mx_sel (no-copy)", &want, try c.down(f32, dy, 2 * rows), 1e-5);
}
