//! `zn bench` on aarch64: each kernel table this CPU runs (kern.zig), each format, one
//! thread, a 2048x512 matrix (in cache: compute, not memory), gemv and 8-token gemm.
const std = @import("std");
const kern = @import("kern.zig");
const xmat = @import("../engine/xmat.zig");
const os = @import("../sys/os.zig");

extern "c" fn zinc_pin_thread_cpu(cpu_id: c_int) void;

pub fn run(a: std.mem.Allocator, out: *std.Io.Writer) !void {
    zinc_pin_thread_cpu(0); // macOS: a performance core (QoS)
    const rows = 2048;
    const cols = 512;
    const T = 8;
    var prng = std.Random.DefaultPrng.init(5);
    const rnd = prng.random();
    const na = cols / 64;
    const aq = try a.alignedAlloc(i8, .@"64", T * cols);
    const sum = try a.alloc(i32, T * na);
    const sc = try a.alloc(f32, T * na);
    const x = try a.alloc(f32, cols);
    var ap: [T][*]const i8 = undefined;
    var sp: [T][*]const i32 = undefined;
    var cp: [T][*]const f32 = undefined;
    var yp: [T][*]f32 = undefined;
    const y = try a.alloc(f32, T * rows);
    for (0..T) |i| {
        for (x) |*v| v.* = rnd.floatNorm(f32);
        kern.scalar.act(x.ptr, cols, aq[i * cols ..].ptr, sum[i * na ..].ptr, sc[i * na ..].ptr);
        ap[i] = aq[i * cols ..].ptr;
        sp[i] = sum[i * na ..].ptr;
        cp[i] = sc[i * na ..].ptr;
        yp[i] = y[i * rows ..].ptr;
    }
    var buf: [5]*const kern.Table = undefined;
    // a cold start on the M4 ran the first row at half speed for longer than 100 calls
    const w0 = os.monoNs();
    while (os.monoNs() - w0 < 300 * std.time.ns_per_ms) kern.active().act(x.ptr, cols, aq.ptr, sum.ptr, sc.ptr);
    try out.print("expert kernels, one thread, {d}x{d}, G-MAC/s (gemv / gemm of {d} tokens)\n", .{ rows, cols, T });
    for (xmat.Kind.all) |kd| {
        const data = try a.alignedAlloc(u8, .@"64", rows / 8 * (cols / 128) * kd.tileBytes() + 64);
        rnd.bytes(data);
        const s = try a.alloc(u16, rows * (cols / 128));
        @memset(s, @bitCast(@as(f16, 0.01)));
        const m = xmat.XMat.init(kd, rows, cols, data.ptr, s.ptr);
        try out.print("  {s}:", .{@tagName(kd)});
        for (kern.available(&buf)) |k| {
            const reps: usize = if (k.isa == .scalar) 20 else 400;
            var t0: u64 = 0;
            for (0..reps + reps / 4) |r| { // a quarter more first: the clocks and caches warm
                if (r == reps / 4) t0 = os.monoNs();
                switch (kd) {
                    .bp2 => k.bp2(&m.asBp2(), ap[0], sp[0], cp[0], yp[0]),
                    .bp3 => k.bp3(&m.asBp3(), ap[0], sp[0], cp[0], yp[0]),
                    .q4 => k.q4(&m.asQ4(), ap[0], sp[0], cp[0], yp[0]),
                    .q8 => k.q8(&m.asQ8(), ap[0], sp[0], cp[0], yp[0]),
                    .q6, .q8s, .tcq3 => @panic("kern_bench: only Kind.all formats have table kernels"),
                }
            }
            const g1 = gmac(rows * cols * reps, os.monoNs() - t0);
            var g8: f64 = 0;
            const t1 = os.monoNs();
            for (0..reps / T) |_| switch (kd) {
                .bp2 => if (k.mm_bp2) |f| f(&m.asBp2(), T, &ap, &sp, &cp, &yp),
                .bp3 => if (k.mm_bp3) |f| f(&m.asBp3(), T, &ap, &sp, &cp, &yp),
                .q4 => if (k.mm_q4) |f| f(&m.asQ4(), T, &ap, &sp, &cp, &yp),
                .q8 => if (k.mm_q8) |f| f(&m.asQ8(), T, &ap, &sp, &cp, &yp),
                .q6, .q8s, .tcq3 => @panic("kern_bench: only Kind.all formats have table kernels"),
            };
            if (k.mm_bp3 != null) g8 = gmac(rows * cols * reps, os.monoNs() - t1);
            try out.print("  {s} {d:.1} / {d:.1}", .{ @tagName(k.isa), g1, g8 });
        }
        try out.writeAll("\n");
        try out.flush();
    }
}

fn gmac(macs: usize, ns: u64) f64 {
    return @as(f64, @floatFromInt(macs)) / @as(f64, @floatFromInt(@max(1, ns)));
}
