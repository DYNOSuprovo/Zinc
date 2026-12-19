//! `zn kld ... --xsens OUT`: how much KL each layer's experts add when one projection drops
//! to the next lower format. With the experts file attached, measure KL once, then for every
//! layer and projection requantize that projection of every expert from the BF16 weights by
//! plain rounding (rotated as the file is), measure again and put the old matrices back.
//! Writes the journal after each run; the same command resumes it. Feeds `zn alloc --sens`.
const std = @import("std");
const engine = @import("../engine/model.zig");
const kld = @import("kld.zig");
const bpx = engine.bpx;
const xa = engine.xalloc;
const Kind = bpx.Kind;

/// The next lower format (null for BP2): q8s -> q6 -> q4 -> bp3 -> bp2; the legacy q8 -> q4.
pub fn lower(k: Kind) ?Kind {
    return switch (k) {
        .bp2 => null,
        .bp3, .tcq3 => .bp2,
        .q4 => .bp3,
        .q8 => .q4,
        .q6 => .q4,
        .q8s => .q6,
    };
}

pub fn run(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, model: *engine.Model, st: *engine.State, ref: []const u8, experts: []const u8, fp: u64, batch: usize, path: []const u8, layers: [2]usize, out: *std.Io.Writer) !u8 {
    const L = model.layers.len;
    if (model.layers[0].moe.bp == null) {
        try out.writeAll("zn kld: --xsens needs a bitplane experts file\n");
        return 4;
    }
    // the attached file's formats: a per-expert file has no single layer format, and
    // sens prices whole-layer perturbations, so refuse it rather than misprice
    for (model.layers) |*l| {
        const bp = l.moe.bp.?;
        for (bp.gu, bp.dn) |g, d| {
            if (g.kind != bp.gu[0].kind or d.kind != bp.dn[0].kind) {
                try out.writeAll("zn kld: --xsens needs a per-layer experts file (this one mixes formats per expert)\n");
                return 4;
            }
        }
    }
    var base_gu = try arena.alloc(Kind, L);
    var base_dn = try arena.alloc(Kind, L);
    for (model.layers, 0..) |*l, li| {
        base_gu[li] = l.moe.bp.?.gu[0].kind;
        base_dn[li] = l.moe.bp.?.dn[0].kind;
    }
    const cwd = std.Io.Dir.cwd();
    var entries: std.ArrayList(xa.Sens.Entry) = .empty;
    const ids = kld.refIds(ref, model.cfg.vocab_size, fp).?;
    var s: xa.Sens = .{ .base_kl = -1, .base_gate_up = base_gu, .base_down = base_dn, .rotated = model.layers[0].moe.bp.?.rot != null, .ref_hash = std.hash.Wyhash.hash(kld.prefill_n *% 0x9e3779b97f4a7c15 +% kld.skip, std.mem.sliceAsBytes(ids)), .experts_hash = sample(experts) };
    if (cwd.readFileAlloc(io, path, arena, .limited(16 << 20))) |old| {
        const prev = std.json.parseFromSliceLeaky(xa.Sens, arena, old, .{ .ignore_unknown_fields = true }) catch null;
        // the same file (sampled), formats, rotation and reference tokens: else start over
        if (prev) |p| if (std.mem.eql(Kind, p.base_gate_up, base_gu) and std.mem.eql(Kind, p.base_down, base_dn) and
            p.rotated == s.rotated and p.ref_hash == s.ref_hash and p.experts_hash == s.experts_hash)
        {
            s.base_kl = p.base_kl;
            try entries.appendSlice(arena, p.entries);
            try out.print("zn kld: resuming {s} ({d} runs done)\n", .{ path, p.entries.len });
        };
    } else |_| {}
    if (s.base_kl < 0) {
        s.base_kl = try measure(gpa, model, st, ref, fp, batch);
        try save(io, path, &s, entries.items);
    }
    try out.print("zn kld: base KL {d:.5}\n", .{s.base_kl});
    try out.flush();
    const c = &model.cfg;
    const E = c.num_experts;
    const H = c.hidden_size;
    const I = c.moe_inter;
    const G = 128;
    const data = try gpa.alignedAlloc(u8, .@"64", dataBytes(E, H, I) + 64);
    defer gpa.free(data);
    const scales = try gpa.alloc(u16, E * 2 * I * H / G);
    defer gpa.free(scales);
    const mats = try gpa.alloc(bpx.XMat, E);
    defer gpa.free(mats);
    for (layers[0]..@min(layers[1], L)) |li| for ([_]bool{ false, true }) |down| {
        const bp = &model.layers[li].moe.bp.?;
        const from = if (down) bp.dn[0].kind else bp.gu[0].kind;
        const to = lower(from) orelse continue;
        if (done(entries.items, li, down)) continue;
        const rows = if (down) H else 2 * I;
        const cols = if (down) I else H;
        const pb = rows / 8 * (cols / G) * to.tileBytes();
        const sc = rows * (cols / G);
        const src = if (down) model.layers[li].moe.down else model.layers[li].moe.gate_up;
        const signs: ?[]const f32 = if (bp.rot) |r| (if (down) r.dn else r.gu) else null;
        for (0..E) |e| {
            _ = bpx.quantExpertKind(st.pool, src, e * rows, rows, to, null, signs, data[e * pb ..][0..pb], scales[e * sc ..][0..sc]);
            mats[e] = .init(to, rows, cols, data[e * pb ..].ptr, scales[e * sc ..].ptr);
        }
        src.dontNeed(); // the BF16 experts stream through: keep the RAM for the file
        const saved = if (down) bp.dn else bp.gu;
        if (down) bp.dn = mats else bp.gu = mats;
        const k = measure(gpa, model, st, ref, fp, batch);
        if (down) bp.dn = saved else bp.gu = saved;
        try entries.append(arena, .{ .layer = li, .down = down, .to = to, .kl = try k });
        try save(io, path, &s, entries.items);
        try out.print("layer {d} {s} {s} -> {s}: KL {d:.5} (base {d:.5})\n", .{ li, if (down) "down" else "gate_up", @tagName(from), @tagName(to), entries.getLast().kl, s.base_kl });
        try out.flush();
    };
    try out.print("wrote {s}\n", .{path});
    try out.flush();
    return 0;
}

/// One projection of every expert at the widest format lower() gives (both are 2IH weights).
pub fn dataBytes(E: usize, H: usize, I: usize) usize {
    var tb: usize = 0;
    for (Kind.measured) |k| if (lower(k)) |t| {
        tb = @max(tb, t.tileBytes());
    };
    return E * (2 * I / 8) * (H / 128) * tb;
}

test "dataBytes is the largest lowered projection, not twice it" {
    const E = 8;
    const H = 256;
    const I = 384;
    var most: usize = 0;
    for (Kind.measured) |k| if (lower(k)) |t| for ([_][2]usize{ .{ 2 * I, H }, .{ H, I } }) |rc| {
        most = @max(most, E * rc[0] / 8 * (rc[1] / 128) * t.tileBytes());
    };
    try std.testing.expectEqual(most, dataBytes(E, H, I));
    try std.testing.expectEqual(@as(usize, E * 2 * I * H * 3 / 4), most); // q6 (from q8s): three quarters of a byte a weight
}

/// The header and 64 spans of 4 KiB spread over the file.
fn sample(b: []const u8) u64 {
    var h = std.hash.Wyhash.init(b.len);
    h.update(b[0..@min(b.len, 4096)]);
    for (0..64) |i| {
        const at = (b.len -| 4096) / 63 * i;
        h.update(b[at..][0..@min(4096, b.len - at)]);
    }
    return h.final();
}

fn done(e: []const xa.Sens.Entry, li: usize, down: bool) bool {
    for (e) |x| if (x.layer == li and x.down == down) return true;
    return false;
}

fn measure(gpa: std.mem.Allocator, model: *engine.Model, st: *engine.State, ref: []const u8, fp: u64, batch: usize) !f64 {
    st.reset(model);
    var r = try kld.compareBatched(gpa, model, st, ref, fp, null, batch);
    defer r.deinit(gpa);
    return r.rep.mean();
}

fn save(io: std.Io, path: []const u8, s: *xa.Sens, entries: []const xa.Sens.Entry) !void {
    s.entries = entries;
    var file = try std.Io.Dir.cwd().createFileAtomic(io, path, .{ .replace = true });
    defer file.deinit(io);
    var buf: [8192]u8 = undefined;
    var w = file.file.writer(io, &buf);
    try std.json.Stringify.value(s.*, .{ .whitespace = .indent_1 }, &w.interface);
    try w.interface.writeByte('\n');
    try w.interface.flush();
    try file.replace(io);
}
