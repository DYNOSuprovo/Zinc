//! The startup plan (placement.zig's rules over this model and machine) and `zn plan`, which
//! prints it for the real model's sizes without loading anything.
const std = @import("std");
const engine = @import("../engine/model.zig");
const attn_dev = @import("../engine/attn_dev.zig");
const xcache = @import("../engine/xcache.zig");
const slots = @import("../server/slots.zig");
const load = @import("load.zig");
const placement = engine.placement;
const prec = engine.gpu_prec;
const os = @import("../sys/os.zig");

/// The model's sizes as the allocators count them.
pub fn sizesOf(model: *const engine.Model, experts_file: u64) placement.Sizes {
    const c = &model.cfg;
    const z = engine.offload.classSizes(model);
    const m = attn_dev.Dims.of(c);
    var n_attn: usize = 0;
    for (model.layers) |l| n_attn += @intFromBool(l.kind == .indexed_attention);
    const int8 = tier(z, prec.default_exact, prec.default_fine);
    const conv = slots.perConversation(model, 0);
    return .{
        .trunk = .{ int8, tier(z, prec.roomy_exact, prec.default_fine), tier(z, "all", "") },
        .mirror_tok = if (m.ok()) n_attn * m.tokBytes() else 0,
        .mirror_align = 8 * m.gsz,
        .mtp_dense = int8 / @max(1, model.layers.len) + 2 * c.hidden_size * c.hidden_size + draftRows(c),
        .mtp_tok = m.tokBytes(),
        // only bitplane experts can be cached or resident
        .slot = if (model.layers.len > 0 and model.layers[0].moe.bp != null) xcache.XCache.slotBytesBits(c.hidden_size, c.moe_inter, @import("../engine/bpx.zig").widest(model)) else 0,
        .layers = model.layers.len,
        .experts = c.num_experts,
        .experts_file = experts_file,
        .conv_tok = slots.perConversation(model, 1) - conv,
        .conv_fixed = conv,
    };
}

/// The MTP head's own lm_head rows (its draft vocabulary as int8; none: it shares the model's).
fn draftRows(c: anytype) u64 {
    const n = engine.draft_vocab.wanted();
    return if (n == 0 or n >= c.vocab_size) 0 else n * @import("../engine/mat.zig").q8RowBytes(c.hidden_size);
}

/// VRAM of the trunk with `exact` classes bf16 and `fine` ones int8 per 32 (as gpu_prec.of).
fn tier(z: anytype, exact: []const u8, fine: []const u8) u64 {
    var n: u64 = 0;
    for (z, 0..) |s, i| {
        const cls: prec.Class = @fromBackingInt(@intCast(i));
        n += if (cls == .router or std.mem.eql(u8, exact, "all") or prec.inList(exact, cls)) s.bf16 else if (prec.inList(fine, cls)) s.fine else s.q8;
    }
    return n;
}

/// Plan this run (free VRAM now, RAM before loading), set the hooks, print the line.
pub fn startup(model: *const engine.Model, free_vram: ?u64, out: *std.Io.Writer) !placement.Plan {
    const p = placement.plan(sizesOf(model, placement.experts_file), free_vram, placement.ram_free, placement.want.fromEnv());
    placement.current = p;
    placement.mtp_pending = p.mtp_bytes + p.dflash_bytes;
    attn_dev.max_cap = if (p.vram != null) p.attn_max else std.math.maxInt(usize);
    try placement.format(p, out);
    try out.flush();
    return p;
}

/// The plan for the real model's sizes: free figures as given, else this machine's.
pub fn dry(io: std.Io, gpa: std.mem.Allocator, w: placement.Want, vram: ?u64, ram: ?u64, gpu: bool, out: *std.Io.Writer) !void {
    if (os.darwin) return macDry(w.ctx, gpu, out);
    const v = vram orelse if (gpu) probeVram(gpa) else null;
    const r = ram orelse nonZero(load.availableRam(io));
    try placement.format(placement.plan(placement.qwen4, v, r, w.fromEnv()), out);
    try @import("../engine/xtier_plan.zig").table(out);
    if (engine.ram_budget.request) |n| if (engine.ram_budget.split(placement.qwen4, n, w.ctx, .{})) |b| try engine.ram_budget.format(b, out) else |_| try engine.ram_budget.refusal(placement.qwen4, n, .{}, out);
    try out.flush();
}

/// One pool on a Mac (placement_mac.zig): its RAM and, with gpu, Metal's working set.
fn macDry(ctx: usize, gpu: bool, out: *std.Io.Writer) !void {
    const hal = @import("../gpu/hal.zig");
    const pm = @import("../engine/placement_mac.zig");
    const ram = if (os.macMem()) |m| m.total else 0;
    const ws = if (gpu and hal.metal and hal.Backend.init(0)) hal.Backend.info().?.vram_total else 0;
    const m: pm.Mac = .{ .ram = ram, .working_set = ws };
    try pm.format(pm.plan(placement.qwen4, pm.qwen4_weights, m, ctx), m, ctx, out);
    try out.flush();
}

fn probeVram(gpa: std.mem.Allocator) ?u64 {
    const g = engine.Gpu.init(gpa, 0) catch return null;
    defer g.deinit();
    return nonZero(g.freeVram());
}

fn nonZero(x: u64) ?u64 {
    return if (x == 0) null else x;
}

/// `zn plan [--vram-free 12G] [--ram-free 50G] [--ctx N] [--sessions N] [--mtp] [--ple 19G] [--cpu]`
pub fn run(io: std.Io, gpa: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    var w: placement.Want = .{ .sessions = 3 };
    var vram: ?u64 = null;
    var ram: ?u64 = null;
    var gpu = true;
    var ctx_set = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--mtp")) {
            w.mtp = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--cpu")) {
            gpu = false;
            continue;
        }
        if (i + 1 >= args.len) return usage(out);
        i += 1;
        const v = args[i];
        if (std.mem.eql(u8, a, "--vram-free")) vram = placement.parseSize(v) orelse return usage(out) else if (std.mem.eql(u8, a, "--ram-free")) ram = placement.parseSize(v) orelse return usage(out) else if (std.mem.eql(u8, a, "--ple")) w.ple = placement.parseSize(v) orelse return usage(out) else if (std.mem.eql(u8, a, "--ctx")) {
            w.ctx = std.fmt.parseInt(usize, v, 10) catch return usage(out);
            ctx_set = true;
        } else if (std.mem.eql(u8, a, "--sessions")) w.sessions = std.fmt.parseInt(usize, v, 10) catch return usage(out) else return usage(out);
    }
    if (os.darwin and !ctx_set) w.ctx = 8192; // 1M tokens of KV do not fit beside the model in 16-24 GB
    try dry(io, gpa, w, vram, ram, gpu, out);
    return 0;
}

fn usage(out: *std.Io.Writer) !u8 {
    try out.writeAll("usage: zn plan [--vram-free 12G] [--ram-free 50G] [--ctx N] [--sessions N] [--mtp] [--ple 19G] [--cpu]\n");
    try out.flush();
    return 2;
}

test "the tiny model's sizes follow the allocators" {
    const gpa = std.testing.allocator;
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(gpa, &ckpt, engine.testdata.config);
    defer model.deinit();
    const z = sizesOf(&model, 1000);
    const c = &model.cfg;
    try std.testing.expect(z.trunk[0] <= z.trunk[1] and z.trunk[1] <= z.trunk[2]);
    try std.testing.expectEqual(engine.offload.needed(&model), z.trunk[2]);
    // 2 attention layers x (K and V of 2 heads x 32 dims, BF16, + 16-dim keys a 4-token group)
    try std.testing.expectEqual(@as(u64, 2 * (4 * 2 * 32 + 4 * 16 / 4)), z.mirror_tok);
    try std.testing.expectEqual(slots.perConversation(&model, 100), 100 * z.conv_tok + z.conv_fixed);
    try std.testing.expectEqual(@as(usize, c.num_experts), z.experts);
}

test "plan arguments" {
    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try std.testing.expectEqual(@as(u8, 2), try run(std.testing.io, std.testing.allocator, &.{"--vram-free"}, &w));
    try std.testing.expectEqual(@as(u8, 2), try run(std.testing.io, std.testing.allocator, &.{ "--vram-free", "x" }, &w));
}

test "the MTP head's draft vocabulary rows count in its VRAM (66 MiB for Qwen4's 32K)" {
    try std.testing.expectEqual(@as(u64, 32768 * 2112), draftRows(.{ .vocab_size = 248320, .hidden_size = 2048 }));
    try std.testing.expectEqual(@as(u64, 0), draftRows(.{ .vocab_size = 320, .hidden_size = 64 }));
}
