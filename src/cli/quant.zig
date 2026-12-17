const std = @import("std");
const shutdown = @import("../sys/shutdown.zig");
const engine = @import("../engine/model.zig");
const load = @import("load.zig");
const Format = engine.qmat.Format;
const xwrite = engine.xwrite;

const usage =
    \\usage: zn quant [--bitplane [--rotate] [--alloc PLAN]] --model DIR --out FILE [--gate-up F] [--down F] [--imatrix FILE] [--threads N]
    \\       zn quant --model DIR --measure LAYER [--threads N]
    \\  F is t (ternary), 2, 3 or 4 bits, optionally /128 or /256 for the group size (default 3/64)
    \\  --imatrix weights errors by input importance from `zn calib`
    \\  --bitplane writes gate_up 3-bit / down 4-bit for the AVX-512 kernels (ignores --gate-up/--down)
    \\  --rotate (with --bitplane) Hadamard-rotates the experts' inputs first; --imatrix is then ignored
    \\  --alloc (with --bitplane) each layer's formats: a `zn alloc` plan, or "GU,DN" (bp2|bp3|q4|q8)
    \\  --measure prints the weight error of each format on 32 of that layer's experts
    \\  --gptq / --probe LAYER: see `zn quant --gptq` (GPTQ with per-expert Hessians)
    \\
;

/// `zn quant`: write the experts file that `--experts` loads, or compare formats on one layer.
pub fn run(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    const gptq_cmd = @import("quant_gptq.zig");
    if (gptq_cmd.wants(args)) return gptq_cmd.run(io, gpa, arena, args, out);
    var dir: ?[]const u8 = null;
    var path: ?[]const u8 = null;
    var measure: ?usize = null;
    var imatrix: ?[]const u8 = null;
    var alloc: ?[]const u8 = null;
    var bitplane = false;
    var rotate = false;
    var gu: Format = .{ .bits = 3, .levels = 8 };
    var dn: Format = gu;
    var threads: usize = @max(1, (std.Thread.getCpuCount() catch 2) / 2);
    var i: usize = 0;
    var rest: std.ArrayList([]const u8) = .empty;
    for (args) |a| {
        if (std.mem.eql(u8, a, "--bitplane")) bitplane = true else if (std.mem.eql(u8, a, "--rotate")) rotate = true else try rest.append(arena, a);
    }
    if (rotate and !bitplane) return bad(out);
    const argv = rest.items;
    while (i + 1 < argv.len) : (i += 2) {
        const a = argv[i];
        const v = argv[i + 1];
        if (std.mem.eql(u8, a, "--model")) dir = v else if (std.mem.eql(u8, a, "--out")) path = v else if (std.mem.eql(u8, a, "--measure")) {
            measure = std.fmt.parseInt(usize, v, 10) catch return bad(out); // not null: --out would then quantize and replace the file
        } else if (std.mem.eql(u8, a, "--gate-up")) {
            gu = load.parseFormat(v) orelse return bad(out);
        } else if (std.mem.eql(u8, a, "--down")) {
            dn = load.parseFormat(v) orelse return bad(out);
        } else if (std.mem.eql(u8, a, "--threads")) {
            threads = @max(1, std.fmt.parseInt(usize, v, 10) catch return bad(out));
        } else if (std.mem.eql(u8, a, "--imatrix")) {
            imatrix = v;
        } else if (std.mem.eql(u8, a, "--alloc")) {
            alloc = v;
        } else return badFlag(out, a);
    }
    if (i != argv.len or dir == null or (path == null) == (measure == null) or (alloc != null and !bitplane)) return bad(out);

    var ckpt: engine.Checkpoint = undefined;
    load.ple_exact = true; // calibration sees the exact PLE rows
    var model = load.model(io, gpa, arena, dir.?, &ckpt, out) catch {
        try out.flush();
        return 4;
    };
    defer ckpt.deinit();
    defer model.deinit();
    load.needRaw(&ckpt, "quant", out) catch {
        try out.flush();
        return 4;
    };
    const pool = try engine.Pool.create(gpa, io, threads);
    defer pool.destroy();

    if (measure) |li| return measureLayer(gpa, pool, &model, li, out);

    const c = &model.cfg;
    var cal: ?engine.calib.Calib = null;
    defer if (cal) |*cb| cb.deinit();
    if (imatrix) |p| {
        const bytes = ckpt.mapFile(io, p) catch {
            try out.print("zn quant: cannot open '{s}'\n", .{p});
            return fail(out);
        };
        cal = engine.calib.Calib.load(gpa, bytes, c.numLayers(), c.num_experts, c.hidden_size, c.moe_inter, engine.xfile.fingerprint(&model)) catch {
            try out.print("zn quant: '{s}' is not calibration data for this model\n", .{p});
            return fail(out);
        };
    }

    if (bitplane) {
        var plan: engine.bpx.Plan = .{};
        if (alloc) |spec| plan = load.plan(io, arena, spec, c.numLayers(), c.num_experts, out) catch return fail(out);
        return writeBitplane(io, gpa, arena, pool, &model, if (cal) |*cb| cb else null, if (rotate) engine.rot.default_seed else null, &plan, path.?, out);
    }
    const l = engine.xfile.Layout.forModel(&model, gu, dn);
    try out.print("zn quant: gate_up {s}/{d}, down {s}/{d}: {d:.2} GiB -> {s}\n", .{ load.name(gu), gu.group, load.name(dn), dn.group, @as(f64, @floatFromInt(l.fileBytes())) / (1 << 30), path.? });
    try out.flush();
    const tmp = try std.fmt.allocPrint(arena, "{s}.new", .{path.?});
    const cwd = std.Io.Dir.cwd();
    const f = try cwd.createFile(io, tmp, .{ .truncate = true });
    var ok = false;
    defer if (!ok) cwd.deleteFile(io, tmp) catch {};
    try shutdown.install();
    defer shutdown.uninstall();
    shutdown.temp(tmp);
    defer shutdown.temp(null);
    defer f.close(io);
    const Sink = struct {
        f: std.Io.File,
        io: std.Io,
        pub fn put(s: *@This(), at: usize, data: []const u8) !void {
            try s.f.writePositionalAll(s.io, data, at);
        }
    };
    var sink: Sink = .{ .f = f, .io = io };
    const t0 = std.Io.Timestamp.now(io, .awake);
    const tot = try xwrite.fill(gpa, pool, &model, l, .{}, if (cal) |*cb| cb else null, true, &sink, out);
    try f.sync(io);
    try cwd.rename(tmp, cwd, path.?, io);
    ok = true;
    const secs = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e9;
    try out.print("done in {d:.0}s: relative {s}error gate_up {e:.3}, down {e:.3}\n", .{ secs, if (cal != null) "importance-weighted " else "weight ", tot.gate_up.rel(), tot.down.rel() });
    try out.flush();
    return 0;
}

fn fail(out: *std.Io.Writer) !u8 {
    try out.flush();
    return 4;
}

fn bad(out: *std.Io.Writer) !u8 {
    try out.writeAll(usage);
    try out.flush();
    return 1;
}

fn badFlag(out: *std.Io.Writer, flag: []const u8) !u8 {
    return @import("cli_io.zig").badFlag(out, "quant", flag, usage);
}

fn measureLayer(gpa: std.mem.Allocator, pool: *engine.Pool, model: *const engine.Model, li: usize, out: *std.Io.Writer) !u8 {
    if (li >= model.layers.len) return bad(out);
    const c = &model.cfg;
    const m = &model.layers[li].moe;
    const I2 = 2 * c.moe_inter;
    const step = @max(1, c.num_experts / 32);
    const candidates = [_][]const u8{ "t", "t/128", "2", "2/128", "3", "3/128", "4", "4/128" };
    try out.print("layer {d}, experts 0, {d}, {d}, ...: relative weight error (plain rounding in brackets)\n", .{ li, step, 2 * step });
    try out.print("format      bits/w   gate_up              down                 all experts\n", .{});
    try out.flush();
    for (candidates) |s| {
        const f = load.parseFormat(s).?;
        const buf = try gpa.alloc(u8, @max(I2 * f.rowBytes(c.hidden_size), c.hidden_size * f.rowBytes(c.moe_inter)));
        defer gpa.free(buf);
        var res: [2][2]xwrite.Stats = @splat(@splat(.{})); // [fitted, plain][gate_up, down]
        var e: usize = 0;
        while (e < c.num_experts) : (e += step) {
            for ([_]engine.quantize.Options{ .{}, engine.quantize.rtn }, 0..) |o, k| {
                res[k][0].add(xwrite.rows(pool, f, o, m.gate_up, e * I2, I2, buf[0 .. I2 * f.rowBytes(c.hidden_size)]));
                res[k][1].add(xwrite.rows(pool, f, o, m.down, e * c.hidden_size, c.hidden_size, buf[0 .. c.hidden_size * f.rowBytes(c.moe_inter)]));
            }
        }
        const total_w: f64 = @floatFromInt(c.numLayers() * c.num_experts * 3 * c.moe_inter * c.hidden_size);
        try out.print("{s:<7}/{d:<3} {d:>6.3}   {e:.3} ({e:.3})  {e:.3} ({e:.3})  {d:.1} GiB\n", .{
            load.name(f),    f.group,                                     f.bitsPerWeight(),
            res[0][0].rel(), res[1][0].rel(),                             res[0][1].rel(),
            res[1][1].rel(), total_w * f.bitsPerWeight() / 8 / (1 << 30),
        });
        try out.flush();
    }
    return 0;
}

fn writeBitplane(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, pool: *engine.Pool, model: *const engine.Model, cal: ?*const engine.calib.Calib, seed: ?u64, plan: *const engine.bpx.Plan, path: []const u8, out: *std.Io.Writer) !u8 {
    const bpx = engine.bpx;
    var l = bpx.Layout.forModel(model);
    l.plan = plan.*;
    if (!l.ok()) {
        try out.writeAll("zn quant: --bitplane needs hidden and expert sizes that are multiples of 128\n");
        return fail(out);
    }
    if (seed != null and !(engine.rot.ok(l.hidden) and engine.rot.ok(l.inter))) {
        try out.writeAll("zn quant: --rotate needs hidden and expert sizes that are powers of two\n");
        return fail(out);
    }
    if (seed != null and cal != null) try out.writeAll("zn quant: --rotate ignores --imatrix (a diagonal importance is flat after the rotation)\n");
    try out.print("zn quant: bitplane experts ({s}, groups of 128){s}: {d:.2} GiB -> {s}\n", .{ if (plan.legacy(l.layers)) "gate_up 3-bit, down 4-bit" else if (plan.perExpert()) "per-expert formats (CPU only, not VRAM-cacheable)" else "per-layer formats", if (seed != null) ", rotated" else if (cal != null) ", calibrated" else "", @as(f64, @floatFromInt(l.fileBytes())) / (1 << 30), path });
    try out.flush();
    const tmp = try std.fmt.allocPrint(arena, "{s}.new", .{path});
    const cwd = std.Io.Dir.cwd();
    const f = try cwd.createFile(io, tmp, .{ .truncate = true });
    var ok = false;
    defer if (!ok) cwd.deleteFile(io, tmp) catch {};
    try shutdown.install();
    defer shutdown.uninstall();
    shutdown.temp(tmp);
    defer shutdown.temp(null);
    defer f.close(io);
    const Sink = struct {
        f: std.Io.File,
        io: std.Io,
        pub fn put(s: *@This(), at: usize, data: []const u8) !void {
            try s.f.writePositionalAll(s.io, data, at);
        }
    };
    var sink: Sink = .{ .f = f, .io = io };
    const t0 = std.Io.Timestamp.now(io, .awake);
    const tot = try bpx.fillPlan(gpa, pool, model, cal, seed, plan, true, &sink, out);
    try f.sync(io);
    try cwd.rename(tmp, cwd, path, io);
    ok = true;
    const secs = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e9;
    try out.print("done in {d:.0}s: relative error gate_up {e:.3}, down {e:.3}\n", .{ secs, tot.gate_up.rel(), tot.down.rel() });
    try out.flush();
    return 0;
}

test "quant: an unparseable --measure is a usage error before anything is written" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var ar = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer ar.deinit();
    try std.testing.expectEqual(@as(u8, 1), try run(std.testing.io, std.testing.allocator, ar.allocator(), &.{ "--model", "m", "--out", "o", "--measure", "3x" }, &out.writer));
}
