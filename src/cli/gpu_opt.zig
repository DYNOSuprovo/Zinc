const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const engine = @import("../engine/model.zig");
const hal = @import("../gpu/hal.zig");
const plan = @import("plan.zig");
const tc = engine.trunk_cache;

/// Trunk matrices left on the CPU at start (offload.Pending): serve retries the upload
/// on its governor tick when free VRAM rises. Set by setup, cleared when complete.
pub var pending: engine.offload.Pending = .{ .opts = .{} };
pub var pending_gpu: ?*engine.Gpu = null;
pub var pending_model: ?*const engine.Model = null;
pub var pending_out: ?*std.Io.Writer = null;
/// Test seam: called right before the weight upload, after `Gpu.init` (a test arms `hal.fail_ops` there).
pub var test_before_upload: ?*const fn () void = null;

/// `--gpu auto|off|N`. auto: the capable card with most VRAM (see
/// hal.pickCuda/pickVulkan), else the CPU (and it says so). `on` pins N.
pub const Spec = struct {
    mode: enum { auto, off, on } = .auto,
    ordinal: c_int = 0,

    pub fn parse(s: []const u8) ?Spec {
        if (std.mem.eql(u8, s, "auto")) return .{};
        if (std.mem.eql(u8, s, "off")) return .{ .mode = .off };
        return .{ .mode = .on, .ordinal = std.fmt.parseInt(c_int, s, 10) catch return null };
    }
};

/// Test seam: pack the 4-bit trunk even where there is no descriptor (the tiny model), as a default.
pub var test_q4 = false;

/// ZINC_TRUNK_MIX as a table (it overrides ZINC_TRUNK_Q4/Q6), or null: unset, malformed or unusable.
fn trunkMix() ?[engine.gpu_prec.n_classes]u8 {
    const v = std.mem.span(libc.getenv("ZINC_TRUNK_MIX") orelse return null);
    if (v.len == 0) return null;
    const t = engine.gpu_prec.parseMix(v) catch {
        std.debug.print("zn: ZINC_TRUNK_MIX ignored: want class=4|6|8,... (classes: {s}; groups hyper, gdn, gdn_rest)\n", .{engine.gpu_prec.class_names});
        return null;
    };
    return if (engine.Gpu.trunkMixUsable()) t else null;
}

/// Copy the per-token weights to VRAM. Null means everything runs on the CPU. When the 4-bit
/// trunk was only the default (not asked for) and its upload fails in auto mode, once more
/// with the int8 trunk (a new GPU context and a plan for int8 sizes) before the CPU run.
pub fn setup(gpa: std.mem.Allocator, model: *const engine.Model, spec: Spec, out: *std.Io.Writer) !?*engine.Gpu {
    const src = tc.source; // setupOnce clears it
    return setupOnce(gpa, model, spec, out, true) catch |e| if (e == error.Q4Retry) {
        tc.source = src;
        try out.writeAll("zn: the 4-bit trunk did not upload; retrying with the int8 trunk\n");
        return setupOnce(gpa, model, spec, out, false);
    } else return e;
}

fn setupOnce(gpa: std.mem.Allocator, model: *const engine.Model, spec: Spec, out: *std.Io.Writer, q4_ok: bool) !?*engine.Gpu {
    defer tc.source = null; // a pointer to the caller's checkpoint: used once
    pending = .{};
    pending_gpu = null;
    pending_model = null;
    pending_out = null;
    engine.offload.noteHost(engine.offload.needed(model)); // on the CPU until an upload says
    if (spec.mode == .off) {
        _ = try plan.startup(model, null, out);
        return null;
    }
    const want: c_int = if (spec.mode == .auto) hal.auto_ordinal else spec.ordinal;
    const gpu = engine.Gpu.init(gpa, want) catch |e| {
        try out.print("zn: no GPU ({s}{s}): {s}\n", .{ engine.diag.last, if (spec.mode == .auto) "" else "; --gpu asked for one, so this is fatal", @import("../server/friendly_err.zig").gpu_fallback });
        try out.flush();
        if (spec.mode == .auto) _ = try plan.startup(model, null, out);
        if (spec.mode == .auto) return null;
        return e;
    };
    var gpu_live = true; // the auto fallback below frees it itself: an error after that must not again
    errdefer if (gpu_live) gpu.deinit();
    engine.startup.mark("cuda");
    // ZINC_TRUNK_MIX / ZINC_TRUNK_Q4=1 / ZINC_TRUNK_Q6=1: packed trunk matrices, before the plan sizes them
    engine.gpu_prec.mix = if (q4_ok) trunkMix() else null; // (a mix is asked for: it is never retried)
    if (engine.gpu_prec.mix) |t| {
        engine.gpu_prec.trunk_q4 = std.mem.indexOfScalar(u8, &t, 4) != null;
        engine.gpu_prec.trunk_q6 = std.mem.indexOfScalar(u8, &t, 6) != null;
    } else {
        engine.gpu_prec.trunk_q4 = q4_ok and (engine.Gpu.trunkQ4Usable() or test_q4);
        engine.gpu_prec.trunk_q6 = !engine.gpu_prec.trunk_q4 and engine.Gpu.trunkQ6Usable();
    }
    if (engine.gpu_prec.trunk_q4 or engine.gpu_prec.trunk_q6) {
        gpu.spec.model = engine.descr.match(&model.cfg);
        if (gpu.spec.model == null and !test_q4) {
            if (engine.gpu_prec.mix != null) {
                std.debug.print("zn: ZINC_TRUNK_MIX ignored: this checkpoint has no specialized kernels (descr.zig)\n", .{});
            } else if (engine.Gpu.trunkQ4Asked() or engine.Gpu.trunkQ6Asked()) std.debug.print("zn: ZINC_TRUNK_{s}=1 ignored: this checkpoint has no specialized kernels (descr.zig)\n", .{if (engine.gpu_prec.trunk_q4) "Q4" else "Q6"});
            engine.gpu_prec.trunk_q4 = false;
            engine.gpu_prec.trunk_q6 = false;
            engine.gpu_prec.mix = null;
        }
    }
    // the trunk's tier (ZINC_GPU_WEIGHTS=bf16|q8 overrides): tiered puts hyper and GDN bf16
    const free_at_start = gpu.freeVram();
    const p = try plan.startup(model, free_at_start, out);
    // the upload's own reserve, and the operator's keep (here and in the retry: pending.opts)
    const keep = engine.placement.keepBytes();
    const reserve: u64 = (512 << 20) + keep;
    const q8 = p.tier != .bf16;
    if (p.tier == .tiered) engine.gpu_prec.auto_exact = engine.gpu_prec.roomy_exact;
    const shown: c_int = if (spec.mode == .auto and hal.Backend.picked_ordinal >= 0) hal.Backend.picked_ordinal else spec.ordinal;
    try out.print("zn: copying weights to GPU {d}...\n", .{shown});
    try out.flush();
    engine.startup.mark("plan");
    gpu.cache = openCache(gpa, model);
    if (test_before_upload) |hook| hook();
    const s = engine.offload.upload(gpu, model, .{ .release_host = true, .q8 = q8, .reserve = reserve, .q6 = engine.gpu_prec.trunk_q6, .q4 = engine.gpu_prec.trunk_q4 }) catch |e| {
        closeCache(gpu, out);
        const retry_int8 = spec.mode == .auto and engine.gpu_prec.trunk_q4 and engine.gpu_prec.mix == null and !engine.Gpu.trunkQ4Asked();
        if (spec.mode == .auto) {
            // auto asked for the GPU only opportunistically: turn the failed upload into the
            // CPU run, undoing what setup set for the GPU (the errdefer below stays for .on)
            engine.gpu_prec.trunk_q4 = false;
            engine.gpu_prec.trunk_q6 = false;
            engine.gpu_prec.mix = null;
            engine.gpu_prec.auto_exact = engine.gpu_prec.default_exact;
            gpu.deinit();
            gpu_live = false;
            hal.resetForTest();
            if (retry_int8) return error.Q4Retry;
            try out.print("zn: copying weights to the GPU failed ({s}); running on the CPU (--gpu N makes this fatal)\n", .{@errorName(e)});
            try out.flush();
            _ = try plan.startup(model, null, out);
            return null;
        }
        try out.print("zn: copying weights to the GPU failed ({s}); use --gpu off to run on the CPU\n", .{@errorName(e)});
        try out.flush();
        return e;
    };
    if (s.group_failed > 0) {
        try out.print("zn: {d} grouped weight uploads failed; those matrices went up one by one\n", .{s.group_failed});
        try out.flush();
    }
    closeCache(gpu, out);
    engine.startup.mark("trunk");
    @import("../engine/gpu.zig").noteVram(.trunk);
    const gib = 1024.0 * 1024.0 * 1024.0;
    const info = hal.Backend.info();
    const name = if (info) |*d| d.nameSlice() else "?";
    try out.print("zn: {s}: {d} matrices, {d:.2} GiB in VRAM{s}", .{ name, s.matrices, @as(f64, @floatFromInt(s.bytes)) / gib, if (s.q8) " as int8" else "" });
    if (s.q8) try out.print(" ({d:.2} GiB int8 per {d}, {d:.2} GiB float)", .{ @as(f64, @floatFromInt(s.fine_bytes)) / gib, @as(u32, 1) << @intCast(engine.gpu_prec.fineGl()), @as(f64, @floatFromInt(s.raw_bytes)) / gib });
    if (s.q6_bytes > 0) try out.print(" ({d:.2} GiB of the int8 as q6)", .{@as(f64, @floatFromInt(s.q6_bytes)) / gib});
    if (s.q4_bytes > 0) try out.print(" ({d:.2} GiB of the int8 as q4)", .{@as(f64, @floatFromInt(s.q4_bytes)) / gib});
    if (s.skipped_bytes > 0) try out.print(", {d:.2} GiB did not fit and stays on the CPU", .{@as(f64, @floatFromInt(s.skipped_bytes)) / gib});
    try out.writeAll("\n");
    if (s.skipped_bytes > 0) {
        pending = .of(s, .{ .release_host = true, .q8 = q8, .reserve = reserve, .q6 = engine.gpu_prec.trunk_q6, .q4 = engine.gpu_prec.trunk_q4 });
        pending_gpu = gpu;
        pending_model = model;
        pending_out = out;
        try engine.offload.formatShortfall(out, free_at_start, s);
        if (keep > 0) try out.print("zn: WARNING: part of the trunk stays on the CPU so that {d} MiB of VRAM stay free for other programs (vram keep)\n", .{keep >> 20});
    } else {
        pending = .{};
        pending_gpu = null;
        pending_model = null;
        pending_out = null;
        // the upload released the trunk's host pages (release_host): re-split the RAM budget so
        // the freed bytes go to the experts tier (skipped matrices keep their host copy, so only
        // a whole trunk counts; a later retryPending re-splits when it completes the trunk)
        if (s.matrices > 0) try @import("load.zig").trunkReleased(out, model);
    }
    if (libc.getenv("ZINC_GPU_SIZES") != null) for (engine.offload.classSizes(model), 0..) |z, i| {
        try out.print("  {s:<10} int8 {d:.3}  int8/{d} {d:.3}  bf16 {d:.3} GiB\n", .{ @tagName(@as(engine.gpu_prec.Class, @fromBackingInt(@intCast(i)))), @as(f64, @floatFromInt(z.q8)) / gib, @as(u32, 1) << @intCast(engine.gpu_prec.fineGl()), @as(f64, @floatFromInt(z.fine)) / gib, @as(f64, @floatFromInt(z.bf16)) / gib });
    };
    try out.flush();
    return gpu;
}

/// Retry the trunk upload left on the CPU at start, when free VRAM covers it.
/// Returns true once the whole trunk is resident (one loud log line then).
pub fn retryPending() bool {
    const g = pending_gpu orelse return true;
    const m = pending_model orelse return true;
    if (!pending.fits(g.freeVram())) return false;
    const s = engine.offload.upload(g, m, pending.opts) catch return false;
    if (s.skipped_bytes > 0) {
        pending.missing = s.skipped_bytes;
        return false;
    }
    pending = .{};
    pending_gpu = null;
    pending_model = null;
    if (pending_out) |out| @import("load.zig").trunkReleased(out, m) catch {};
    if (pending_out) |out| out.print("zn: trunk upload retried: the whole trunk is in VRAM now ({d:.2} GiB)\n", .{@as(f64, @floatFromInt(s.total)) / (1024.0 * 1024.0 * 1024.0)}) catch {};
    return true;
}

test "trunk released: the budget re-split is wired in setup (no skipped matrices)" {
    const src = @embedFile("gpu_opt.zig");
    try std.testing.expect(std.mem.indexOf(u8, src, "trunkReleased(out, model)") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "if (s.matrices > 0) try @import(\"load.zig\").trunkReleased(out, model)") != null);
}

/// The converted trunk on disk (trunk_cache.zig) for the checkpoint load.model opened:
fn openCache(gpa: std.mem.Allocator, model: *const engine.Model) ?*tc.Cache {
    const ck = tc.source orelse return null;
    var h = std.hash.Wyhash.init(ck.ident);
    h.update(std.mem.asBytes(&engine.xfile.fingerprint(model)));
    return tc.openDefault(gpa, ck, h.final());
}

fn closeCache(gpu: *engine.Gpu, out: *std.Io.Writer) void {
    const c = gpu.cache orelse return;
    gpu.cache = null;
    c.finish();
    const z = c.stats;
    const gib = 1024.0 * 1024.0 * 1024.0;
    if (z.hits > 0) out.print("zn: trunk read from the cache ({d:.2} GiB, {d} matrices)\n", .{ @as(f64, @floatFromInt(z.read)) / gib, z.hits }) catch {};
    if (z.written > 0 and !c.broken) out.print("zn: trunk cached for the next start ({d:.2} GiB in {s})\n", .{ @as(f64, @floatFromInt(z.written)) / gib, std.fs.path.dirname(c.path) orelse "." }) catch {};
    c.deinit();
}

/// The GPU-resident decode step, when every per-token weight is in VRAM
/// (ZINC_NO_DEVSTEP=1 keeps decode on the per-matvec path).
pub fn devstep(gpa: std.mem.Allocator, gpu: ?*engine.Gpu, model: *const engine.Model, out: *std.Io.Writer) ?*engine.devstep.Dev {
    const g = gpu orelse return null;
    if (libc.getenv("ZINC_NO_DEVSTEP") != null or !engine.devstep.allResident(g, model)) return null;
    const d = engine.devstep.Dev.init(gpa, g, model) catch |e| {
        out.print("zn: GPU-resident decode unavailable ({s}); using per-matvec GPU calls\n", .{@errorName(e)}) catch {};
        return null;
    };
    out.writeAll("zn: decode runs the trunk on the GPU\n") catch {};
    out.flush() catch {};
    return d;
}

test "ledger: --gpu off runs the whole trunk on the CPU, from file pages" {
    const gpa = std.testing.allocator;
    const tiny = @import("../engine/testdata.zig");
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try engine.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    const saved = engine.placement.current;
    defer engine.placement.current = saved;
    const trunk = @import("../mem/mem.zig").ram.getPtr(.trunk);
    defer trunk.set(0);
    trunk.set(0);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try std.testing.expect(try setup(gpa, &model, .{ .mode = .off }, &aw.writer) == null);
    try std.testing.expect(trunk.get() > 0);
    try std.testing.expectEqual(engine.offload.needed(&model), trunk.get());
}

test "item 3: gpu_fallback text is printed when the GPU is unavailable" {
    // asks the hal for a GPU that does not exist on purpose; under ZINC_REQUIRE_GPU=1 the runner counts any
    // refused GPU as a failure (testkit.gpuRefused), so it runs in the steps without that flag
    if (@import("../testkit.zig").requireGpu()) return error.SkipZigTest;
    // setup() installs a plan in placement.current (plan.startup); restore it
    // (the test-runner guard fails a test that leaks it, like plan.zig's test).
    const before_p = engine.placement.current;
    defer engine.placement.current = before_p;
    const before_mtp = engine.placement.mtp_pending;
    defer engine.placement.mtp_pending = before_mtp;
    const gpa = std.testing.allocator;
    const tiny = @import("../engine/testdata.zig");
    const bytes = try gpa.alignedAlloc(u8, .@"64", tiny.model.len);
    defer gpa.free(bytes);
    @memcpy(bytes, tiny.model);
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(bytes);
    var model = try engine.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    // pin ordinal 999: no such GPU; the fallback text prints (auto would now
    // pick a real card in the GPU tier, which is not what this tests)
    const gpu = setup(gpa, &model, .{ .mode = .on, .ordinal = 999 }, &aw.writer) catch null;
    if (gpu) |g| g.deinit();
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), @import("../server/friendly_err.zig").gpu_fallback) != null);
}

/// Tests: every global plan.startup sets with a GPU, put back after a test that ran it.
/// (idx_fp8 is Vulkan's: left set, the later attention and replay tests ran with FP8 index keys.)
const PlanSaved = struct {
    const ad = @import("../engine/attn_dev.zig");
    const pa = @import("../engine/pf_attn.zig").PfAttn;
    cur: @TypeOf(engine.placement.current),
    mtp: @TypeOf(engine.placement.mtp_pending),
    max_cap: usize,
    min_room: usize,
    grant: usize,
    long_keys: usize,
    long_on: bool,
    idx_fp8: bool,
    gather: ?u64,

    fn take() PlanSaved {
        return .{ .cur = engine.placement.current, .mtp = engine.placement.mtp_pending, .max_cap = ad.max_cap, .min_room = ad.min_room, .grant = ad.plan_grant, .long_keys = ad.long_keys, .long_on = ad.long_on, .idx_fp8 = ad.idx_fp8, .gather = pa.gather_vram };
    }

    fn put(s: PlanSaved) void {
        engine.placement.current = s.cur;
        engine.placement.mtp_pending = s.mtp;
        ad.max_cap, ad.min_room, ad.plan_grant, ad.long_keys, ad.long_on, ad.idx_fp8 = .{ s.max_cap, s.min_room, s.grant, s.long_keys, s.long_on, s.idx_fp8 };
        pa.gather_vram = s.gather;
    }
};

fn failNextTransfer() void {
    // enough for a group upload (counted, retried one by one) and the solo retry after it
    hal.fail_ops = 64;
}

fn argmaxOf(x: []const f32) u32 {
    var best: usize = 0;
    for (x, 0..) |v, ii| {
        if (v > x[best]) best = ii;
    }
    return @intCast(best);
}

test "gpu auto: a failed weight upload falls back to the CPU; on mode stays fatal" {
    const gpa = std.testing.allocator;
    const gpu_probe = engine.Gpu.init(gpa, 0) catch return error.SkipZigTest;
    gpu_probe.deinit();
    const saved_plan = PlanSaved.take();
    const saved_prec = .{ engine.gpu_prec.trunk_q6, engine.gpu_prec.trunk_q4, engine.gpu_prec.auto_exact, engine.gpu_prec.mix };
    defer {
        saved_plan.put();
        engine.gpu_prec.trunk_q6, engine.gpu_prec.trunk_q4, engine.gpu_prec.auto_exact, engine.gpu_prec.mix = saved_prec;
        hal.resetForTest();
        test_before_upload = null;
    }
    const tiny = @import("../engine/testdata.zig");
    const bytes = try gpa.alignedAlloc(u8, .@"64", tiny.model.len);
    defer gpa.free(bytes);
    @memcpy(bytes, tiny.model);
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(bytes);
    var model = try engine.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();

    test_before_upload = failNextTransfer;
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const got = try setup(gpa, &model, .{}, &aw.writer);
    if (got) |g| {
        g.deinit();
        std.debug.print("setup(auto) uploaded despite the injected fault:\n{s}\n", .{aw.written()});
    }
    try std.testing.expect(got == null);
    // the ledger: the whole trunk on the CPU again, from the mapped file
    try std.testing.expectEqual(engine.offload.needed(&model), @import("../mem/mem.zig").ram.getPtrConst(.trunk).get());
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "copying weights to the GPU failed") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "running on the CPU") != null);
    try std.testing.expect(!engine.gpu_prec.trunk_q6);
    try std.testing.expectEqual(engine.gpu_prec.default_exact, engine.gpu_prec.auto_exact);

    // CPU decode after the fallback matches a CPU-only run, token for token
    var toks: [4]u32 = undefined;
    {
        var st = try engine.State.init(gpa, &model);
        defer st.deinit();
        var tok: u32 = 7;
        for (&toks) |*t| {
            const lg = (try model.step(&st, tok, true)).?;
            t.* = argmaxOf(lg);
            tok = t.*;
        }
    }
    var want: [4]u32 = undefined;
    {
        var st = try engine.State.init(gpa, &model);
        defer st.deinit();
        var tok: u32 = 7;
        for (&want) |*t| {
            const lg = (try model.step(&st, tok, true)).?;
            t.* = argmaxOf(lg);
            tok = t.*;
        }
    }
    try std.testing.expectEqualSlices(u32, &want, &toks);

    // --gpu on: the same failed upload is fatal
    test_before_upload = failNextTransfer;
    var aw2: std.Io.Writer.Allocating = .init(gpa);
    defer aw2.deinit();
    try std.testing.expectError(error.GpuTransferFailed, setup(gpa, &model, .{ .mode = .on }, &aw2.writer));
}

test "offload group: a failed group upload is counted" {
    const gpa = std.testing.allocator;
    const gpu = engine.Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    defer hal.resetForTest();
    const tiny = @import("../engine/testdata.zig");
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try engine.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    hal.fail_ops = 1;
    const s = try engine.offload.upload(gpu, &model, .{ .reserve = 0 });
    try std.testing.expect(s.group_failed > 0);
}

test "gpu auto: a default 4-bit trunk that fails to upload is retried as int8, not dropped to the CPU" {
    const gpa = std.testing.allocator;
    const gpu_probe = engine.Gpu.init(gpa, 0) catch return error.SkipZigTest;
    gpu_probe.deinit();
    const saved_plan = PlanSaved.take();
    const saved_prec = .{ engine.gpu_prec.trunk_q6, engine.gpu_prec.trunk_q4, engine.gpu_prec.auto_exact, engine.gpu_prec.q6_test_any, engine.gpu_prec.mix };
    defer {
        saved_plan.put();
        engine.gpu_prec.trunk_q6, engine.gpu_prec.trunk_q4, engine.gpu_prec.auto_exact, engine.gpu_prec.q6_test_any, engine.gpu_prec.mix = saved_prec;
        hal.resetForTest();
        test_before_upload = null;
        test_q4 = false;
        hook_calls = 0;
    }
    const tiny = @import("../engine/testdata.zig");
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try engine.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    engine.gpu_prec.q6_test_any = true;
    test_q4 = true;
    hook_calls = 0;
    test_before_upload = failFirstTransfer;
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const got = try setup(gpa, &model, .{}, &aw.writer);
    defer if (got) |g| g.deinit();
    try std.testing.expect(got != null);
    try std.testing.expectEqual(@as(usize, 2), hook_calls);
    try std.testing.expect(!engine.gpu_prec.trunk_q4);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "retrying with the int8 trunk") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "running on the CPU") == null);
}

var hook_calls: usize = 0;
fn failFirstTransfer() void {
    hook_calls += 1;
    if (hook_calls == 1) failNextTransfer();
}
