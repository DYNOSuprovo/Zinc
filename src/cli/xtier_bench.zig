//! `zn bench xtier`: route-trace replay of the three expert tiers (docs/38) -- what
//! fraction of expert uses hit GPU / RAM / SSD for a given budget, and how many SSD
//! reads the layer-ahead prefetch hides. No model, no GPU.
//!   zn bench xtier [--trace FILE | --gen] [--tokens N] [--ram GB | --ram-auto]
//!     [--vram-free 8G --ram-free 13G] [--recall X] [--seed N] [--xbytes N]
//! The prefetch-hidden share is modelled at the predictor's measured top-16 recall
//! (72%, docs/26); everything else is the replay's count. Labelled as such.
const std = @import("std");
const engine = @import("../engine/model.zig");
const x3 = engine.xtier3;
const placement = engine.placement;
const rb = engine.ram_budget;
const rt = @import("../engine/route_trace.zig");

pub fn run(io: std.Io, gpa: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    defer out.flush() catch {};
    var trace_path: ?[]const u8 = null;
    var gen = false;
    var tokens: usize = 8192;
    var vram: ?u64 = 8 * x3.GiB;
    var ram_free: ?u64 = 13 * x3.GiB;
    var budget: ?u64 = null;
    var use_budget = false;
    var recall: f64 = 0.72;
    var seed: u64 = 1;
    var xbytes: u64 = 0;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--gen")) {
            gen = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--ram-auto")) {
            use_budget = true;
            budget = null;
            continue;
        }
        if (i + 1 >= args.len) return usage(out);
        i += 1;
        const v = args[i];
        if (std.mem.eql(u8, a, "--trace")) trace_path = v else if (std.mem.eql(u8, a, "--tokens")) tokens = std.fmt.parseInt(usize, v, 10) catch return usage(out) else if (std.mem.eql(u8, a, "--vram-free")) vram = placement.parseSize(v) else if (std.mem.eql(u8, a, "--ram-free")) ram_free = placement.parseSize(v) else if (std.mem.eql(u8, a, "--ram")) {
            budget = rb.parse(v) orelse return usage(out);
            use_budget = true;
        } else if (std.mem.eql(u8, a, "--recall")) recall = std.fmt.parseFloat(f64, v) catch return usage(out) else if (std.mem.eql(u8, a, "--seed")) seed = std.fmt.parseInt(u64, v, 10) catch return usage(out) else if (std.mem.eql(u8, a, "--xbytes")) xbytes = std.fmt.parseInt(u64, v, 10) catch return usage(out) else return badFlag(out, a);
        if (std.mem.eql(u8, a, "--vram-free") and vram == null) return usage(out);
        if (std.mem.eql(u8, a, "--ram-free") and ram_free == null) return usage(out);
    }
    const bytes: []u8 = blk: {
        if (trace_path) |p| break :blk try std.Io.Dir.cwd().readFileAlloc(io, p, gpa, .unlimited);
        if (!gen) return usage(out);
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try @import("../engine/xsim_gen.zig").write(gpa, .{ .tokens = tokens, .seed = seed }, &aw.writer);
        break :blk try aw.toOwnedSlice();
    };
    defer gpa.free(bytes);
    var tr = try rt.Trace.parse(gpa, bytes);
    defer tr.deinit(gpa);
    const m = x3.machine(vram, ram_free, if (use_budget) budget else null);
    const xb: u64 = if (xbytes > 0) xbytes else @max(1, m.file_bytes / @max(1, tr.layers * tr.experts));
    const st = try x3.replay(gpa, &tr, .{
        .gpu_slots = if (m.gpu_res_layers >= tr.layers) tr.experts else m.gpu_slots,
        .ram_bytes = m.ram_bytes,
        .expert_bytes = xb,
        .recall16 = recall,
        .seed = seed,
    });
    try out.print("three tiers (modelled prefetch; measured tiers): VRAM {d} MB ({d} slots/layer, {d} resident layers), RAM {d:.2} GiB of {d:.2} GiB file\n", .{ m.gpu_mb, m.gpu_slots, m.gpu_res_layers, @as(f64, @floatFromInt(m.ram_bytes)) / x3.GiB, @as(f64, @floatFromInt(m.file_bytes)) / x3.GiB });
    try out.print("replay: {d} steps, {d} expert uses: GPU {d} ({d:.1}%), RAM {d} ({d:.1}%), SSD {d} ({d:.1}%)\n", .{ st.steps, st.uses, st.gpu, x3.Stats.pct(st.gpu, st.uses), st.ram, x3.Stats.pct(st.ram, st.uses), st.ssd, x3.Stats.pct(st.ssd, st.uses) });
    try out.print("prefetch (modelled recall {d:.0}%): {d} of {d} SSD reads hidden, {d:.2} blocking SSD reads/token; tier promotions {d}, demotions {d}\n", .{ 100 * recall, st.ssd_hidden, st.ssd, st.blockingPerToken(), st.promotions, st.demotions });
    return 0;
}

fn usage(out: *std.Io.Writer) !u8 {
    try out.writeAll("usage: zn bench xtier [--trace FILE | --gen [--tokens N]] [--vram-free 8G --ram-free 13G | --ram GB | --ram-auto] [--recall 0.72 --seed N --xbytes N]\n");
    return 2;
}

fn badFlag(out: *std.Io.Writer, flag: []const u8) !u8 {
    return @import("cli_io.zig").badFlag(out, "bench xtier", flag, "usage: zn bench xtier [--trace FILE | --gen [--tokens N]] [--vram-free 8G --ram-free 13G | --ram GB | --ram-auto] [--recall 0.72 --seed N --xbytes N]\n");
}

test {
    _ = @import("xtier_bench_test.zig");
}
