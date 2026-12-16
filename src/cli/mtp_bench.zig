//! `zn bench mtp`: the MTP head at the real shapes with random weights (~2.8 GB of RAM,
//! ~0.6 GB of VRAM; no model files): what a draft and a teacher-forced entry cost on the
//! head's device step, where that time goes, and the host head for comparison.
const std = @import("std");
const engine = @import("../engine/model.zig");
const moe = @import("../engine/moe.zig");

/// The real model's text config numbers over the tiny one's layer layout (the head has one
/// layer of its own; the trunk's layout does not matter here).
const real = .{
    .{ "vocab_size", 248320 },         .{ "hidden_size", 2048 },                    .{ "eos_token_id", 248044 },
    .{ "bos_token_id", 248044 },       .{ "hc_lowrank", 256 },                      .{ "num_attention_heads", 16 },
    .{ "head_dim", 256 },              .{ "indexer_n_heads", 4 },                   .{ "indexer_head_dim", 128 },
    .{ "indexer_budget", 2048 },       .{ "num_experts", 256 },                     .{ "num_experts_per_tok", 8 },
    .{ "moe_intermediate_size", 512 }, .{ "shared_expert_intermediate_size", 512 },
};

pub fn run(io: std.Io, gpa: std.mem.Allocator, out: *std.Io.Writer) !u8 {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const gpu = engine.Gpu.init(gpa, 0) catch {
        try out.writeAll("bench mtp: no GPU\n");
        try out.flush();
        return 1;
    };
    defer gpu.deinit();
    var parsed = try std.json.parseFromSlice(std.json.Value, a, engine.testdata.config, .{});
    const tc = parsed.value.object.getPtr("text_config").?;
    inline for (real) |kv| try tc.object.put(a, kv[0], .{ .integer = kv[1] });
    const json = try std.json.Stringify.valueAlloc(a, parsed.value, .{});
    const cfg = try engine.Config.parse(a, json);
    const H = cfg.hidden_size;
    const V = cfg.vocab_size;

    try out.print("bench mtp: making random weights (lm_head {d} x {d}, the head {d} experts)...\n", .{ V, H, cfg.num_experts });
    try out.flush();
    var prng = std.Random.DefaultPrng.init(0x3317);
    const rnd = prng.random();
    const lm = try a.alloc(u16, V * H);
    rnd.bytes(std.mem.sliceAsBytes(lm));
    for (lm) |*w| w.* = (w.* & 0x807f) | 0x3c00; // finite, magnitudes in [2^-7, 2^-6)
    const lm_head: @import("../engine/mat.zig").Mat = .{ .enc = .bf16, .rows = V, .cols = H, .data = std.mem.sliceAsBytes(lm) };
    // ZINC_BENCH_MTP_SMALL=1: only the new draft path (no full lm_head in VRAM: ~0.6 GB less)
    const small = std.c.getenv("ZINC_BENCH_MTP_SMALL") != null;
    if (!small) try gpu.uploadQ8(lm_head);
    var base: engine.Model = undefined;
    base.cfg = cfg;
    base.embed = lm_head; // any [V][H] table
    base.lm_head = lm_head;
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(try @import("../engine/mtp.zig").tinyMtpFile(a, cfg));
    const pool = try engine.Pool.create(gpa, io, @max(1, (std.Thread.getCpuCount() catch 2) / 2));
    defer pool.destroy();

    var dev_head = try engine.Mtp.init(gpa, &base, &ckpt);
    defer dev_head.deinit();
    dev_head.setPool(pool);
    const ids = try a.alloc(u32, engine.draft_vocab.default_n); // (which ids does not change the cost)
    for (ids, 0..) |*t, i| t.* = @intCast(i);
    if (small) {
        try dev_head.setVocab(ids);
        try dev_head.bitplaneExperts(null);
    }
    dev_head.useGpu(gpu);
    if (dev_head.dev == null) {
        try out.writeAll("bench mtp: the head's matrices did not all fit in VRAM\n");
        try out.print("(VRAM free {d} MiB)\n", .{gpu.freeVram() >> 20});
        try out.flush();
        return 1;
    }
    var host_head = try engine.Mtp.init(gpa, &base, &ckpt); // same weights, no device step
    defer host_head.deinit();
    host_head.setPool(pool);
    host_head.state.gpu = gpu;

    const W = dev_head.state.streams.len;
    const hid = try a.alloc(f32, 64 * W);
    for (hid) |*v| v.* = rnd.floatNorm(f32);
    const toks = try a.alloc(u32, 64);
    for (toks) |*t| t.* = rnd.uintLessThan(u32, @intCast(V));
    if (small) {
        // the head arrived holding its experts in VRAM (the plan, or no plan: mtp_x.planned);
        // give them back for the CPU comparison, then take them again
        dev_head.giveExperts();
        try measure(out, &dev_head, "device step, BF16 experts (CPU), 32K draft vocabulary", hid, toks);
        dev_head.takeExperts();
        if (dev_head.expertsHeld()) {
            try measure(out, &dev_head, "device step, experts in VRAM, 32K draft vocabulary", hid, toks);
        } else try out.print("(no VRAM for the head's experts: {d} MiB free)\n", .{gpu.freeVram() >> 20});
        try out.flush();
        return 0;
    }
    try measure(out, &dev_head, "device step, BF16 experts", hid, toks);
    const tq = engine.Gpu.now();
    try dev_head.quantizeExperts();
    try out.print("(4-bit experts made in {d:.1} s)\n", .{ms(engine.Gpu.now() - tq) / 1000});
    try measure(out, &dev_head, "device step, 4-bit experts", hid, toks);
    try measure(out, &host_head, "host, BF16 experts", hid, toks);
    // the draft vocabulary: the first 32K ids' rows
    const full = try a.dupe(f32, try dev_head.draftLogits(hid[0..W], toks[0], dev_head.state.pos));
    try dev_head.truncate(dev_head.state.pos - 1);
    try dev_head.setVocab(ids);
    const sub = try dev_head.draftLogits(hid[0..W], toks[0], dev_head.state.pos);
    var err: f32 = 0;
    for (sub, full[0..ids.len]) |x, y| err = @max(err, @abs(x - y));
    try dev_head.truncate(dev_head.state.pos - 1);
    try out.print("32K draft vocabulary: its logits within {d:.4} of the full head's\n", .{err});
    try measure(out, &dev_head, "device step, 4-bit experts, 32K draft vocabulary", hid, toks);
    try dev_head.bitplaneExperts(null);
    dev_head.takeExperts();
    if (dev_head.expertsHeld()) {
        try measure(out, &dev_head, "device step, experts in VRAM, 32K draft vocabulary", hid, toks);
    } else try out.print("(no VRAM for the head's experts: {d} MiB free)\n", .{gpu.freeVram() >> 20});

    // the parts alone: the BF16 routed experts on the CPU, the lm_head on the GPU
    const st = &dev_head.state;
    const m = &dev_head.decoder.layers[0].moe;
    const x = try a.alloc(f32, H);
    const y = try a.alloc(f32, H);
    for (x) |*v| v.* = rnd.floatNorm(f32);
    var sel: [8]u32 = undefined;
    const wts: [8]f32 = @splat(0.125);
    var t_exp: [2]u64 = .{ 0, 0 };
    for ([_]bool{ true, false }, &t_exp) |bf, *t| {
        st.bf16_experts = bf;
        for (0..20) |i| {
            for (&sel, 0..) |*e, j| e.* = @intCast((i * 37 + j * 31) % cfg.num_experts);
            const t0 = engine.Gpu.now();
            moe.runExperts(&cfg, st, m, x, &sel, &wts, y);
            if (i >= 4) t.* += engine.Gpu.now() - t0;
        }
    }
    st.bf16_experts = false;
    const logits = try a.alloc(f32, V);
    var t_lm: u64 = 0;
    for (0..20) |i| {
        const t0 = engine.Gpu.now();
        _ = gpu.matvec(lm_head, x, logits);
        if (i >= 4) t_lm += engine.Gpu.now() - t0;
    }
    try out.print("parts: 8 routed experts on the CPU, BF16 {d:.2} ms, 4-bit {d:.2} ms; the int8 lm_head on the GPU (a round trip, 1 MB down) {d:.2} ms\n", .{ ms(t_exp[0]) / 16, ms(t_exp[1]) / 16, ms(t_lm) / 16 });
    try out.flush();
    return 0;
}

/// Rounds as a session runs them: two chained drafts, a cut back to the first, one more
/// teacher-forced entry.
fn measure(out: *std.Io.Writer, h: *engine.Mtp, name: []const u8, hid: []const f32, toks: []const u32) !void {
    const W = h.state.streams.len;
    if (h.state.pos == 0) try h.feedBatch(hid[0 .. 48 * W], toks[0..48]); // a prompt, batched
    var draft_ns: u64 = 0;
    var feed_ns: u64 = 0;
    const rounds = 24;
    for (0..rounds + 4) |r| {
        if (r == 4) h.prof = .{};
        const pos = h.state.pos;
        const t0 = engine.Gpu.now();
        const d1 = try h.draftNext(hid[(r % 16) * W ..][0..W], toks[r % 64], pos);
        _ = try h.draftNext(try h.hidden(), d1, pos + 1);
        const t1 = engine.Gpu.now();
        try h.truncate(pos + 1);
        try h.feed(hid[(r % 16 + 1) * W ..][0..W], toks[(r + 1) % 64], pos + 1);
        const t2 = engine.Gpu.now();
        if (r >= 4) {
            draft_ns += t1 - t0;
            feed_ns += t2 - t1;
        }
    }
    try out.print("{s}: a draft {d:.2} ms, a cut back + teacher-forced entry {d:.2} ms\n", .{ name, ms(draft_ns) / (2 * rounds), ms(feed_ns) / rounds });
    if (h.dev != null) {
        const p = h.prof;
        const e: f64 = @floatFromInt(p.entries);
        try out.print("  an entry: wall {d:.2} ms = host norms {d:.2} + routed experts {d:.2} + in GPU calls {d:.2} + rest {d:.2}; {d:.1} trips\n", .{
            ms(p.wall_ns) / e, ms(p.host_ns) / e, ms(p.expert_ns) / e, ms(p.gpu_ns) / e, ms(p.wall_ns -| p.host_ns -| p.expert_ns -| p.gpu_ns) / e, @as(f64, @floatFromInt(p.trips)) / e,
        });
    }
    try out.flush();
}

fn ms(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1e6;
}
