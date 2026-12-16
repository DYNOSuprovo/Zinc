//! Last resort only, opt-in and off by default (docs/38): could a lower-bit copy of just
//! the COLDEST experts stay within KL? `zn bench xtier-kl` quantizes the tiny model
//! whole at BP2/BP2 and at the default BP3/Q4, and prints KL(3.5-bit || 2-bit) per
//! greedy token. The three tiers need none of this (placement is bit-identical); this
//! is the number the night runner would gate any such copy on.
const std = @import("std");
const engine = @import("../engine/model.zig");
const bpx = engine.bpx;

pub fn run(gpa: std.mem.Allocator, out: *std.Io.Writer) !u8 {
    defer out.flush() catch {};
    const rt = @import("../engine/xtier_kl_tiny.zig");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var ck = engine.Checkpoint.init(gpa);
    defer ck.deinit();
    try ck.addSafetensors(try rt.widen(a, gpa));
    var model = try engine.Model.init(gpa, &ck, try rt.wideConfig(a));
    defer model.deinit();
    const logits = try a.alloc(f32, model.cfg.vocab_size * 16);
    const toks = 16;
    _ = try greedy(gpa, &model, logits, toks);
    // the 2-bit copy: whole-model BP2/BP2 (an upper bound for a cold-only copy: every
    // expert lowered, not just the coldest quarter)
    const cold = try a.alloc(f32, model.cfg.vocab_size * toks);
    @memcpy(cold, logits[0 .. model.cfg.vocab_size * toks]);
    var l2 = bpx.Layout.forModel(&model);
    l2.plan = bpx.Plan.uniform(.bp2, .bp2);
    const bytes2 = try a.alignedAlloc(u8, .fromByteUnits(4096), l2.fileBytes());
    var sink: bpx.MemSink = .{ .bytes = bytes2 };
    _ = try bpx.fillPlan(gpa, null, &model, null, null, &l2.plan, false, &sink, null);
    try bpx.attach(&model, bytes2);
    var st2 = try engine.State.init(gpa, &model);
    defer st2.deinit();
    var tok: u32 = 7;
    var sum: f64 = 0;
    var mx: f64 = 0;
    const V = model.cfg.vocab_size;
    for (0..toks) |i| {
        const got = (try model.step(&st2, tok, true)).?;
        @memcpy(cold[i * V ..][0..V], got);
        tok = @intCast(std.mem.indexOfMax(f32, got));
        const k = engine.kld.kl(logits[i * V ..][0..V], got);
        sum += k;
        mx = @max(mx, k);
    }
    try out.print("cold-copy probe (tiny model, whole-model BP2/BP2 vs default BP3/Q4, {d} greedy tokens): mean KL {d:.4}, max {d:.4} nats\n", .{ toks, sum / toks, mx });
    try out.writeAll("the three tiers keep the 3.5-bit bytes bit for bit (KL 0); this KL is an upper bound for a cold-only copy and the number to gate it on\n");
    return 0;
}

fn greedy(gpa: std.mem.Allocator, model: *engine.Model, logits: []f32, toks: usize) !usize {
    const V = model.cfg.vocab_size;
    const l = bpx.Layout.forModel(model);
    const bytes = try gpa.alignedAlloc(u8, .fromByteUnits(4096), l.fileBytes());
    defer gpa.free(bytes);
    var sink: bpx.MemSink = .{ .bytes = bytes };
    _ = try bpx.fillRot(gpa, null, model, null, @import("../engine/rot.zig").default_seed, false, &sink, null);
    try bpx.attach(model, bytes);
    var st = try engine.State.init(gpa, model);
    defer st.deinit();
    var tok: u32 = 7;
    for (0..toks) |i| {
        const got = (try model.step(&st, tok, true)).?;
        @memcpy(logits[i * V ..][0..V], got);
        tok = @intCast(std.mem.indexOfMax(f32, got));
    }
    return toks;
}

test {
    _ = @import("xtier_kl_test.zig");
}
