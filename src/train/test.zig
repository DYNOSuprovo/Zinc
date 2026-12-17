//! The trainer on the tiny model: forward parity with the engine's head, gradients against
//! finite differences.
const std = @import("std");
const engine = @import("../engine/model.zig");
const nn = @import("nn.zig");
const gemm = @import("gemm.zig");
const head = @import("head.zig");
const loss = @import("loss.zig");
const data = @import("data.zig");
const testing = std.testing;

/// The tiny model with an indexer budget past the windows used here (dense attention) and
/// lm_head scaled by `sharpen` (the random model's next-token odds are nearly flat).
pub const Tiny = struct {
    arena: std.heap.ArenaAllocator,
    base: engine.Checkpoint,
    ckpt: engine.Checkpoint,
    model: engine.Model,
    mtp: engine.Mtp,
    json: []const u8, // its config.json

    pub fn init(t: *Tiny, gpa: std.mem.Allocator, sharpen: f32) !void {
        t.arena = std.heap.ArenaAllocator.init(gpa);
        const a = t.arena.allocator();
        var parsed = try std.json.parseFromSlice(std.json.Value, a, engine.testdata.config, .{});
        try parsed.value.object.getPtr("text_config").?.object.put(a, "indexer_budget", .{ .integer = 64 });
        const json = try std.json.Stringify.valueAlloc(a, parsed.value, .{});
        t.json = json;
        t.base = engine.Checkpoint.init(gpa);
        try t.base.addSafetensors(try a.dupe(u8, engine.testdata.model));
        const bf = @import("../pack/safetensors.zig");
        const lm: []u8 = @constCast(t.base.get("lm_head.weight").?.data);
        for (0..lm.len / 2) |i| {
            const v = bf.bf16ToF32(std.mem.readInt(u16, lm[i * 2 ..][0..2], .little));
            std.mem.writeInt(u16, lm[i * 2 ..][0..2], bf.f32ToBf16(v * sharpen), .little);
        }
        t.model = try engine.Model.init(gpa, &t.base, json);
        t.ckpt = engine.Checkpoint.init(gpa);
        try t.ckpt.addSafetensors(try @import("../engine/mtp.zig").tinyMtpFile(a, t.model.cfg));
        t.mtp = try engine.Mtp.init(gpa, &t.model, &t.ckpt);
    }

    pub fn deinit(t: *Tiny) void {
        t.mtp.deinit();
        t.ckpt.deinit();
        t.model.deinit();
        t.base.deinit();
        t.arena.deinit();
    }
};

/// A window from the main model over `toks` (n + 1 of them), as collect makes it.
fn window(a: std.mem.Allocator, model: *const engine.Model, toks: []const u32, k: usize) !data.Window {
    const n = toks.len - 1;
    var st = try engine.State.init(testing.allocator, model);
    defer st.deinit();
    const W = st.streams.len;
    const w: data.Window = .{ .hid = try a.alloc(f32, n * W), .tok1 = try a.dupe(u32, toks[1..]), .ids = try a.alloc(u32, n * k), .lq = try a.alloc(f32, n * k) };
    for (toks, 0..) |t, p| {
        const z = (try model.step(&st, t, true)).?;
        if (p < n) @memcpy(w.hid[p * W ..][0..W], st.streams);
        if (p >= 1) data.topk(z, w.ids[(p - 1) * k ..][0..k], w.lq[(p - 1) * k ..][0..k]);
    }
    return w;
}

const seq = [_]u32{ 231, 101, 88, 175, 303, 257, 283, 173, 28, 7, 7, 34, 175, 19, 64, 200, 5, 77 };

test "train head: forward matches the engine's draft logits" {
    const gpa = testing.allocator;
    var t: Tiny = undefined;
    try t.init(gpa, 1);
    defer t.deinit();
    var ar = std.heap.ArenaAllocator.init(gpa);
    defer ar.deinit();
    const a = ar.allocator();
    const k = 8;
    const w = try window(a, &t.model, &seq, k);
    const n = seq.len - 1;
    var net = try head.Net.init(gpa, &t.mtp, 0, 1);
    defer net.deinit();
    const c: nn.Ctx = .{ .gpa = gpa, .a = a, .pool = null };
    const H = t.model.cfg.hidden_size;
    const V = t.model.cfg.vocab_size;
    const xf = try a.alloc(f32, n * H);
    _ = try net.forward(c, n, w.hid, w.tok1, xf);
    const z = try a.alloc(f32, n * V);
    try gemm.fwd(gpa, null, net.lm_head, n, xf, z);
    t.mtp.state.kv_f32 = true;
    const W = w.hid.len / n;
    for (0..n) |p| {
        const want = try t.mtp.draftLogits(w.hid[p * W ..][0..W], w.tok1[p], p);
        for (want, z[p * V ..][0..V]) |x, y| try testing.expectApproxEqAbs(x, y, 2e-4);
    }
}

fn lossOf(net: *const head.Net, gpa: std.mem.Allocator, pool: ?*engine.Pool, w: data.Window, n: usize, k: usize, grad: bool) !f64 {
    var ar = std.heap.ArenaAllocator.init(gpa);
    defer ar.deinit();
    const c: nn.Ctx = .{ .gpa = gpa, .a = ar.allocator(), .pool = pool };
    const H = net.cfg.hidden_size;
    const xf = try c.alloc(n * H);
    var f = try net.forward(c, n, w.hid, w.tok1, xf);
    const dxf = try c.zeros(n * H);
    const s = try loss.run(c, net.lm_head, n, k, xf, w.ids, w.lq, 1.0 / @as(f32, @floatFromInt(n)), if (grad) dxf else null);
    if (grad) try net.backward(c, n, &f, dxf);
    return s.loss / @as(f64, @floatFromInt(n));
}

test "train head: gradients match finite differences" {
    const gpa = testing.allocator;
    var t: Tiny = undefined;
    try t.init(gpa, 1);
    defer t.deinit();
    var ar = std.heap.ArenaAllocator.init(gpa);
    defer ar.deinit();
    const k = 8;
    const n = 12;
    const w = try window(ar.allocator(), &t.model, seq[0 .. n + 1], k);
    var net = try head.Net.init(gpa, &t.mtp, 3, 1);
    defer net.deinit();
    var prng = std.Random.DefaultPrng.init(9);
    const rnd = prng.random();
    // adapters with B != 0, so A has a gradient too
    for (net.lins()) |l| for (@constCast(l.b)) |*v| {
        v.* = rnd.floatNorm(f32) * 0.05;
    };
    // the pool (as mtp-tune runs) gives the same loss and gradients as one thread
    const pool = try engine.Pool.create(gpa, testing.io, 4);
    defer pool.destroy();
    const l1 = try lossOf(&net, gpa, pool, w, n, k, true);
    const pooled = try gpa.dupe(f32, net.grad);
    defer gpa.free(pooled);
    @memset(net.grad, 0);
    try testing.expectApproxEqRel(l1, try lossOf(&net, gpa, null, w, n, k, true), 1e-5);
    const grad = try gpa.dupe(f32, net.grad);
    defer gpa.free(grad);
    for (grad, pooled) |x, y| try testing.expectApproxEqAbs(x, y, 1e-5 + 1e-3 * @abs(x));
    // each trained group: fusion matrices, norms, every adapter's A and B
    var groups: std.ArrayList([2]usize) = .empty;
    defer groups.deinit(gpa);
    const H = net.cfg.hidden_size;
    const W = H * net.cfg.hc_count;
    var at: usize = 0;
    for ([_]usize{ H * H, H * H, H, W }) |len| {
        try groups.append(gpa, .{ at, len });
        at += len;
    }
    for (net.lins()) |l| for ([_]usize{ l.a.len, l.b.len }) |len| {
        try groups.append(gpa, .{ at, len });
        at += len;
    };
    try testing.expectEqual(net.theta.len, at);
    const d = try gpa.alloc(f32, net.theta.len);
    defer gpa.free(d);
    var bad: usize = 0;
    for (groups.items) |g| {
        @memset(d, 0);
        var want: f64 = 0;
        var nrm: f64 = 0;
        for (d[g[0]..][0..g[1]]) |*v| {
            v.* = rnd.floatNorm(f32);
            nrm += v.* * v.*;
        }
        for (d[g[0]..][0..g[1]], grad[g[0]..][0..g[1]]) |*v, gv| {
            v.* /= @floatCast(@sqrt(nrm));
            want += v.* * gv;
        }
        const eps: f32 = 1e-2;
        for (net.theta, d) |*p, v| p.* += eps * v;
        const up = try lossOf(&net, gpa, null, w, n, k, false);
        for (net.theta, d) |*p, v| p.* -= 2 * eps * v;
        const dn = try lossOf(&net, gpa, null, w, n, k, false);
        for (net.theta, d) |*p, v| p.* += eps * v;
        const got = (up - dn) / (2 * eps);
        if (@abs(got - want) <= 0.05 * @abs(want) + 2e-7) continue;
        std.debug.print("group at {d} len {d}: fd {d:.9} grad {d:.9}\n", .{ g[0], g[1], got, want });
        bad += 1;
    }
    try testing.expectEqual(@as(usize, 0), bad);
}

/// n tokens sampled from the main model at temperature 0.8.
pub fn sample(gpa: std.mem.Allocator, model: *const engine.Model, n: usize, seed: u64) ![]u32 {
    var st = try engine.State.init(gpa, model);
    defer st.deinit();
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const out = try gpa.alloc(u32, n);
    var t: u32 = @intCast(rnd.uintLessThan(usize, model.cfg.vocab_size));
    for (out) |*o| {
        o.* = t;
        const z = (try model.step(&st, t, true)).?;
        var mx: f32 = -std.math.inf(f32);
        for (z) |v| mx = @max(mx, v);
        var s: f32 = 0;
        for (z) |v| s += @exp((v - mx) / 0.8);
        var u = rnd.float(f32) * s;
        t = @intCast(z.len - 1);
        for (z, 0..) |v, i| {
            u -= @exp((v - mx) / 0.8);
            if (u <= 0) {
                t = @intCast(i);
                break;
            }
        }
    }
    return out;
}

/// Depth-1 drafts over `toks` as mtp-accept runs them: hits on the text's tokens and on the
/// main model's top-1 (from the step after the draft).
fn accept(gpa: std.mem.Allocator, model: *const engine.Model, mtp: *engine.Mtp, toks: []const u32) ![2]usize {
    var st = try engine.State.init(gpa, model);
    defer st.deinit();
    mtp.reset();
    var hits: [2]usize = .{ 0, 0 };
    var next: u32 = 0;
    for (0..toks.len - 2) |t| {
        const z = (try model.step(&st, toks[t], true)).?;
        if (t > 0) hits[1] += @intFromBool(next == @import("../tok/sampler.zig").argmax(z));
        next = try mtp.draftNext(st.streams, toks[t + 1], t);
        hits[0] += @intFromBool(next == toks[t + 2]);
    }
    return hits;
}

test "train head: tuning lowers held-out KL and keeps or raises acceptance of the written file" {
    const gpa = testing.allocator;
    const io = testing.io;
    var t: Tiny = undefined;
    try t.init(gpa, 3);
    defer t.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var ar = std.heap.ArenaAllocator.init(gpa);
    defer ar.deinit();
    const a = ar.allocator();
    const dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ testing.TmpDir.parent_dir_path, tmp.sub_path });
    const src = try std.fmt.allocPrint(a, "{s}/mtp.safetensors", .{dir});
    const dst = try std.fmt.allocPrint(a, "{s}/tuned.safetensors", .{dir});
    const dpath = try std.fmt.allocPrint(a, "{s}/d.bin", .{dir});
    try tmp.dir.writeFile(io, .{ .sub_path = "mtp.safetensors", .data = try @import("../engine/mtp.zig").tinyMtpFile(a, t.model.cfg) });

    const n = 31;
    const text = try sample(gpa, &t.model, 24 * (n + 1), 1);
    defer gpa.free(text);
    {
        var st = try engine.State.init(gpa, &t.model);
        defer st.deinit();
        const f = try tmp.dir.createFile(io, "d.bin", .{});
        defer f.close(io);
        var buf: [4096]u8 = undefined;
        var fw = f.writer(io, &buf);
        try testing.expectEqual(@as(u32, 24), try data.collect(gpa, &t.model, &st, text, n, 16, &fw.interface, null));
    }
    var rd = try data.Reader.open(io, a, dpath);
    defer rd.close();
    var net = try head.Net.init(gpa, &t.mtp, 2, 1);
    defer net.deinit();
    const r = try @import("tune.zig").train(gpa, null, &net, &rd, .{ .steps = 400, .lr = 1e-2, .warmup = 10 }, null);
    try testing.expect(r.after.loss < r.before.loss);
    try @import("write.zig").write(io, gpa, &net, src, dst);
    // --out naming the source (by another path too) is refused, the source untouched
    const again = try std.fmt.allocPrint(a, "{s}/./mtp.safetensors", .{dir});
    try testing.expectError(error.SameFile, @import("write.zig").write(io, gpa, &net, src, again));
    try testing.expect((try tmp.dir.statFile(io, "mtp.safetensors", .{})).size > 0);

    var ck = engine.Checkpoint.init(gpa);
    defer ck.deinit();
    try ck.addFile(io, dst);
    var tuned = try engine.Mtp.init(gpa, &t.model, &ck);
    defer tuned.deinit();
    const held = try sample(gpa, &t.model, 160, 2);
    defer gpa.free(held);
    const before = try accept(gpa, &t.model, &t.mtp, held);
    const after = try accept(gpa, &t.model, &tuned, held);
    // measured: KL 5.70 -> 3.62, text hits 1 -> 4, top-1 hits 2 -> 7 of 158
    try testing.expect(after[0] >= before[0]);
    try testing.expect(after[1] > before[1]);
}

test "train head: a failed write keeps the previous head and leaves no temp file" {
    const gpa = testing.allocator;
    const io = testing.io;
    var t: Tiny = undefined;
    try t.init(gpa, 3);
    defer t.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var ar = std.heap.ArenaAllocator.init(gpa);
    defer ar.deinit();
    const a = ar.allocator();
    const dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ testing.TmpDir.parent_dir_path, tmp.sub_path });
    const src = try std.fmt.allocPrint(a, "{s}/mtp.safetensors", .{dir});
    const dst = try std.fmt.allocPrint(a, "{s}/tuned.safetensors", .{dir});
    // a valid file with none of the head's tensors: the write fails after the copy
    const hdr = "{\"x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    var raw: [8 + hdr.len + 4]u8 = @splat(0);
    std.mem.writeInt(u64, raw[0..8], hdr.len, .little);
    @memcpy(raw[8..][0..hdr.len], hdr);
    try tmp.dir.writeFile(io, .{ .sub_path = "mtp.safetensors", .data = &raw });
    try tmp.dir.writeFile(io, .{ .sub_path = "tuned.safetensors", .data = "OLD HEAD" });
    var net = try head.Net.init(gpa, &t.mtp, 2, 1);
    defer net.deinit();
    try testing.expectError(error.MissingTensor, @import("write.zig").write(io, gpa, &net, src, dst));
    var rb: [16]u8 = undefined;
    try testing.expectEqualStrings("OLD HEAD", try tmp.dir.readFile(io, "tuned.safetensors", &rb));
    try testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "tuned.safetensors.tmp", .{}));
}

test {
    _ = gemm;
    _ = @import("loss.zig");
    _ = @import("rrr.zig");
    _ = @import("qch_test.zig");
    _ = @import("qch_sweep.zig");
    _ = @import("qch_sweep_c.zig");
    _ = @import("eora.zig");
}
