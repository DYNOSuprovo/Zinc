//! `zn doctor`'s machine section on macOS: the chip, the kernels it runs, unified memory,
//! the Metal device, and the experts budget that fits (placement_mac.zig).
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const os = @import("../sys/os.zig");
const kern = @import("../cpu/kern.zig");
const hal = @import("../gpu/hal.zig");
const pm = @import("../engine/placement_mac.zig");
const qwen4 = @import("../engine/placement.zig").qwen4;

fn gib(b: u64) f64 {
    return @as(f64, @floatFromInt(b)) / (1 << 30);
}

/// r: doctor.zig's Report (line, fix).
pub fn machine(r: anytype) !void {
    var buf: [128]u8 = undefined;
    const chip = os.sysctlStr("machdep.cpu.brand_string", &buf) orelse "unknown chip";
    const p = os.sysctlInt("hw.perflevel0.physicalcpu") orelse 0;
    const e = os.sysctlInt("hw.perflevel1.physicalcpu") orelse 0;
    try r.line(.info, "CPU", "{s}, {d} performance + {d} efficiency cores", .{ chip, p, e });
    const k = kern.active();
    try r.line(if (k.isa == .i8mm or k.isa == .dot) .ok else .warn, "kernels", "expert kernels: {s} (NEON{s})", .{ @tagName(k.isa), switch (k.isa) {
        .i8mm => " + SDOT + SMMLA",
        .dot => " + SDOT",
        else => " only: slower",
    } });
    const m = os.macMem() orelse {
        try r.line(.warn, "RAM", "unknown (sysctl failed)", .{});
        return;
    };
    const pressure = switch (m.pressure) {
        1 => "normal",
        2 => "warning",
        4 => "critical",
        else => "unknown",
    };
    try r.line(if (m.pressure > 1) .warn else .ok, "RAM", "{d:.1} GiB unified, {d:.1} GiB available, pressure {s}", .{ gib(m.total), gib(m.avail), pressure });
    if (m.swap_used > 1 << 30) try r.line(.warn, "swap", "{d:.1} GiB in use: close apps before a long run", .{gib(m.swap_used)});
    var ws: u64 = 0;
    if (hal.metal and hal.Backend.init(0)) {
        const d = hal.Backend.info().?;
        const lim = @import("../gpu/metal.zig").Backend.limits();
        ws = d.vram_total;
        try r.line(.ok, "GPU", "{s} (Apple family {d}), Metal working set {d:.1} GiB, largest buffer {d:.1} GiB", .{ d.nameSlice(), d.cc_major, gib(ws), gib(lim.max_buffer) });
        if (!hal.metalWanted()) try r.fix("the Metal backend is experimental and off: ZINC_GPU=metal (or ZINC_METAL=1) turns it on; `zn metal-check` tests it", .{});
    } else try r.line(.warn, "GPU", "no Metal device: everything runs on the CPU", .{});
    const pl = pm.plan(qwen4, pm.qwen4_weights, .{ .ram = m.total, .working_set = ws }, 8192);
    try r.line(if (pl.cpu_budget >= pl.min_file) .ok else .warn, "experts", "{d:.1} GiB fits beside the int8 trunk ({d:.1}), 8K context and the PLE cache; smallest file {d:.1} GiB", .{ gib(pl.cpu_budget), gib(pl.trunk), gib(pl.min_file) });
    try r.fix("on the Linux box: zn compile --budget-gib {d:.1}, then copy the file here (docs/32)", .{@min(gib(pl.cpu_budget), 15)});
    if (ws > 0 and pl.gpu_budget < pl.min_file) try r.fix("for experts on the GPU: sudo sysctl iogpu.wired_limit_mb=12288 raises Metal's working set", .{});
}
