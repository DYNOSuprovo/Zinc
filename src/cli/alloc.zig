//! `zn alloc`: each layer's expert formats under a byte budget (engine/xalloc.zig).
const std = @import("std");
const engine = @import("../engine/model.zig");
const xa = engine.xalloc;
const xerr = engine.xerr;
const Kind = engine.bpx.Kind;

const usage =
    \\usage: zn alloc --errors JSON --budget-gib X [--sens JSON | --base-kl X] [--out PLAN]
    \\                [--gate-up bp2,bp3,q4] [--down bp3,q4,q8] [--any-order] [--per-expert]
    \\  --errors from `zn quant --gptq --bitplane --errors`, --sens from `zn kld --xsens`.
    \\  Without --sens one sensitivity for all (proxy-only); --base-kl (the KL of the
    \\  gate_up bp3 / down q4 file) puts predictions in KL. Down gets more bits than
    \\  gate_up unless --any-order. Per-layer plans only offer cacheable formats
    \\  (bp2/bp3/q4, no q8/tcq3) so slots a layer never shrinks. --per-expert (PARKED,
    \\  CPU-only: such layers are never VRAM-cacheable): one format pair per
    \\  (layer, expert), priced by measured error and routed-token share.
    \\  Writes the plan for `zn quant ... --alloc PLAN`.
    \\
;

pub fn run(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    _ = gpa;
    var errors: ?[]const u8 = null;
    var sens_path: ?[]const u8 = null;
    var plan_path: ?[]const u8 = null;
    var budget: ?f64 = null;
    var base_kl: ?f64 = null;
    var o: xa.Options = .{};
    var rest: std.ArrayList([]const u8) = .empty;
    for (args) |a| {
        if (std.mem.eql(u8, a, "--any-order")) o.down_above = false else if (std.mem.eql(u8, a, "--per-expert")) o.per_expert = true else try rest.append(arena, a);
    }
    const argv = rest.items;
    if (argv.len % 2 != 0) return bad(out);
    var i: usize = 0;
    while (i < argv.len) : (i += 2) {
        const a = argv[i];
        const v = argv[i + 1];
        if (std.mem.eql(u8, a, "--errors")) errors = v else if (std.mem.eql(u8, a, "--sens")) sens_path = v else if (std.mem.eql(u8, a, "--out")) plan_path = v else if (std.mem.eql(u8, a, "--budget-gib")) {
            budget = std.fmt.parseFloat(f64, v) catch return bad(out);
        } else if (std.mem.eql(u8, a, "--base-kl")) {
            base_kl = std.fmt.parseFloat(f64, v) catch return bad(out);
            if (!std.math.isFinite(base_kl.?) or base_kl.? < 0) return bad(out); // a negative KL inverts the plan
        } else if (std.mem.eql(u8, a, "--gate-up")) {
            o.gate_up = kinds(arena, v) catch return bad(out);
            o.cacheable_only = false; // explicit formats (item 2: tcq3 only here)
            if (o.per_expert) o.cacheable_only = true;
        } else if (std.mem.eql(u8, a, "--down")) {
            o.down = kinds(arena, v) catch return bad(out);
            o.cacheable_only = false;
        } else return badFlag(out, a);
    }
    if (errors == null or budget == null or (sens_path != null and base_kl != null)) return bad(out);
    // a usize of bytes: not negative, NaN, infinite or past 2^63
    if (!(budget.? > 0 and budget.? < 1 << 33)) {
        try out.print("zn alloc: --budget-gib must be a positive number of GiB, under 2^33 (got {d})\n", .{budget.?});
        return bad(out);
    }
    const cwd = std.Io.Dir.cwd();
    const text = cwd.readFileAlloc(io, errors.?, arena, .limited(16 << 20)) catch |e| {
        try out.print("zn alloc: cannot read '{s}': {s}\n", .{ errors.?, @errorName(e) });
        return fail(out);
    };
    const t = xerr.parse(arena, text) catch {
        try out.print("zn alloc: '{s}' is not an error table\n", .{errors.?});
        return fail(out);
    };
    var l: engine.bpx.Layout = .{ .layers = t.layers, .experts = t.experts, .hidden = t.hidden, .inter = t.inter };
    if (!l.ok() or t.experts == 0 or t.rows.len != t.layers or (t.per_expert != null and t.per_expert.?.len != t.layers * t.experts)) {
        try out.print("zn alloc: '{s}' has no valid layout ({d} layers, {d} rows, hidden {d}, inter {d}: both multiples of 128)\n", .{ errors.?, t.layers, t.rows.len, t.hidden, t.inter });
        return fail(out);
    }
    var sens: ?xa.Sens = null;
    if (sens_path) |p| sens = std.json.parseFromSliceLeaky(xa.Sens, arena, try cwd.readFileAlloc(io, p, arena, .limited(16 << 20)), .{ .ignore_unknown_fields = true }) catch {
        try out.print("zn alloc: '{s}' is not a sensitivity file\n", .{p});
        return fail(out);
    };
    const pred = xa.predictor(arena, &t, if (sens) |*s| s else null, base_kl) catch {
        try out.writeAll("zn alloc: the sensitivity file does not match the error table\n");
        return fail(out);
    };
    if (o.per_expert and t.per_expert == null) {
        try out.writeAll("zn alloc: --per-expert needs routed-token counts in the error table (re-run zn quant --gptq --bitplane --errors)\n");
        return fail(out);
    }
    if (o.per_expert) try out.writeAll("zn alloc: --per-expert is parked behind this flag (CPU-only: such layers are never VRAM-cacheable)\n");
    // the gain is quoted at the SAME budget (item 8): the best uniform pair
    // whose file fits this budget, not a fixed bp3/q4 baseline of another size.
    const bytes: usize = @intFromFloat(budget.? * (1 << 30));
    // widest slot the plan may force (item 1): the widest cacheable formats in
    // the options (bp3/q4 slots at 4 bits); never wider than that.
    const slot_bits: [2]u8 = blk: {
        var b: [2]u8 = .{ 3, 4 };
        for (o.gate_up) |g| if (g != .q8 and g != .tcq3) {
            b[0] = @max(b[0], g.bits());
        };
        for (o.down) |d| if (d != .q8 and d != .tcq3) {
            b[1] = @max(b[1], d.bits());
        };
        break :blk b;
    };
    l.plan = xa.allocateSlot(arena, &pred, l, bytes, o, slot_bits) catch |e| {
        try out.print("zn alloc: no plan fits {d:.2} GiB ({s})\n", .{ budget.?, @errorName(e) });
        return fail(out);
    };
    var best_uni: engine.bpx.Plan = .uniform(.bp3, .q4);
    var best_uni_kl = std.math.inf(f64);
    for (Kind.all) |g| for (Kind.all) |d| {
        var lay = l;
        lay.plan = .uniform(g, d);
        if (lay.fileBytes() > bytes) continue;
        const k = if (o.per_expert) pred.totalE(&lay.plan, l.layers, l.experts) else pred.total(&lay.plan);
        if (k < best_uni_kl) {
            best_uni_kl = k;
            best_uni = lay.plan;
        }
    };
    const base_plan = best_uni;
    // --per-expert on a table written before per-expert rows existed was refused above
    const kl = if (o.per_expert) pred.totalE(&l.plan, l.layers, l.experts) else pred.total(&l.plan);
    const kl_uni = best_uni_kl;
    const unit = if (pred.calibrated) "KL" else "summed relative error (no sensitivities: proxy units)";
    try out.writeAll("layer  gate_up  down   predicted\n");
    var n: [2][Kind.measured.len]usize = @splat(@splat(0));
    for (0..l.layers) |li| {
        const g = l.plan.gu[li];
        const d = l.plan.dn[li];
        if (o.per_expert) {
            for (0..l.experts) |e| {
                n[0][xerr.index(l.guKind(li, e))] += 1;
                n[1][xerr.index(l.dnKind(li, e))] += 1;
            }
        } else {
            n[0][xerr.index(g)] += 1;
            n[1][xerr.index(d)] += 1;
        }
        try out.print("{d:>5}  {s:<7}  {s:<5}  {e:.3}\n", .{ li, @tagName(g), @tagName(d), pred.layer(li, g, d) });
    }
    try out.writeAll(if (o.per_expert) "experts per format:" else "layers per format:");
    for (Kind.measured, 0..) |k, f| try out.print(" {s} {d}/{d}", .{ @tagName(k), n[0][f], n[1][f] });
    const bpw = @as(f64, @floatFromInt(l.fileBytes() * 8)) / @as(f64, @floatFromInt(3 * l.layers * l.experts * l.inter * l.hidden));
    try out.print(" (gate_up/down)\n{d:.3} GiB, {d:.3} bits a weight; predicted {s}: {e:.4} (best uniform {s}/{s} at the same budget: {e:.4}, gain {d:.1}%)\n", .{ @as(f64, @floatFromInt(l.fileBytes())) / (1 << 30), bpw, unit, kl, @tagName(base_plan.gu[0]), @tagName(base_plan.dn[0]), kl_uni, if (kl_uni > 0 and std.math.isFinite(kl_uni)) 100 * (1 - kl / kl_uni) else 0 });
    if (plan_path) |p| {
        var pf: xa.PlanFile = .{ .gate_up = l.plan.gu[0..l.layers], .down = l.plan.dn[0..l.layers], .bytes = l.fileBytes(), .predicted_kl = if (pred.calibrated) kl else null };
        if (o.per_expert) {
            const ge = try arena.alloc([]const Kind, l.layers);
            const de = try arena.alloc([]const Kind, l.layers);
            for (0..l.layers) |li| {
                ge[li] = l.plan.gu_e[li * l.experts ..][0..l.experts];
                de[li] = l.plan.dn_e[li * l.experts ..][0..l.experts];
            }
            pf.gate_up_e = ge;
            pf.down_e = de;
            pf.experts = l.experts;
        }
        var file = try cwd.createFileAtomic(io, p, .{ .replace = true });
        defer file.deinit(io);
        var buf: [4096]u8 = undefined;
        var w = file.file.writer(io, &buf);
        try std.json.Stringify.value(pf, .{}, &w.interface);
        try w.interface.writeByte('\n');
        try w.interface.flush();
        try file.replace(io);
        try out.print("wrote {s}\n", .{p});
    }
    try out.flush();
    return 0;
}

fn kinds(a: std.mem.Allocator, v: []const u8) ![]const Kind {
    var list: std.ArrayList(Kind) = .empty;
    var it = std.mem.splitScalar(u8, v, ',');
    while (it.next()) |s| try list.append(a, Kind.parse(s) orelse return error.BadFormat);
    return list.items;
}

fn bad(out: *std.Io.Writer) !u8 {
    try out.writeAll(usage);
    try out.flush();
    return 1;
}

fn badFlag(out: *std.Io.Writer, flag: []const u8) !u8 {
    return @import("cli_io.zig").badFlag(out, "alloc", flag, usage);
}

fn fail(out: *std.Io.Writer) !u8 {
    try out.flush();
    return 4;
}

test {
    _ = @import("alloc_test.zig");
}

test "alloc: a malformed table is refused before the predictor, a negative --base-kl is a usage error" {
    const testing = std.testing;
    var ar = std.heap.ArenaAllocator.init(testing.allocator);
    defer ar.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "e.json", .data = "{\"layers\":300,\"experts\":0,\"hidden\":128,\"inter\":128,\"rows\":[]}" });
    const path = try std.fmt.allocPrint(ar.allocator(), "{s}/{s}/e.json", .{ testing.TmpDir.parent_dir_path, tmp.sub_path });
    var out: std.Io.Writer.Allocating = .init(ar.allocator());
    defer out.deinit();
    const code = try run(testing.io, testing.allocator, ar.allocator(), &.{ "--errors", path, "--budget-gib", "10", "--base-kl", "0.1" }, &out.writer);
    try testing.expect(code != 0);
    try testing.expect(std.mem.indexOf(u8, out.written(), "no valid layout") != null or std.mem.indexOf(u8, out.written(), "not an error table") != null);
    out.clearRetainingCapacity();
    try testing.expectEqual(@as(u8, 1), try run(testing.io, testing.allocator, ar.allocator(), &.{ "--errors", path, "--budget-gib", "10", "--base-kl", "-0.5" }, &out.writer));
}

test "alloc: an unknown flag names the flag, shows usage, exits nonzero" {
    const testing = std.testing;
    var ar = std.heap.ArenaAllocator.init(testing.allocator);
    defer ar.deinit();
    var out: std.Io.Writer.Allocating = .init(ar.allocator());
    defer out.deinit();
    const code = try run(testing.io, testing.allocator, ar.allocator(), &.{ "--bogus", "1" }, &out.writer);
    try testing.expectEqual(@as(u8, 1), code);
    try testing.expect(std.mem.indexOf(u8, out.written(), "zn alloc: unknown flag '--bogus'\n") != null);
    try testing.expect(std.mem.indexOf(u8, out.written(), "usage: zn alloc ") != null);
}
