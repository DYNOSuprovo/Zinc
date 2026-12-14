//! `zn qch-train`: fit the quantization correction head (docs/37) to BF16 reference logits.
const std = @import("std");
const shutdown = @import("../sys/shutdown.zig");
const engine = @import("../engine/model.zig");
const qrt = @import("../engine/qch.zig");
const load = @import("load.zig");
const gpu_opt = @import("gpu_opt.zig");
const kld = @import("kld.zig");
const nn = @import("../train/nn.zig");
const data = @import("../train/data.zig");
const fit = @import("../train/qch_fit.zig");
const Net = @import("../train/qch.zig").Net;
const Mat = @import("../engine/mat.zig").Mat;
const dv = engine.draft_vocab;

const usage =
    \\usage: zn qch-train --model DIR --experts FILE --teacher REF --rank R [--out FILE] [--test REF]
    \\       [--act linear|silu] [--k N] [--epochs N] [--lr X] [--vocab N|FILE] [--threads N]
    \\       [--gpu auto|off|N]
    \\  REF: BF16 reference logits from `zn kld --save` (with no --experts). Trains on REF's
    \\  positions (every 10th block of 256 is validation), reports exact KL on --test (another
    \\  text's reference) or the validation blocks. Writes FILE (default: the experts file + .qch),
    \\  which gen, serve and kld then load beside it (ZINC_QCH=0: off). --vocab trains over a
    \\  draft vocabulary's lm_head rows only (N: the ids with the most of the teacher's top-k
    \\  mass; FILE: a .vocab from mtp-tune), the teacher conditioned on it; scoring stays exact.
    \\
;

const Opts = struct {
    model: ?[]const u8 = null,
    experts: ?[]const u8 = null,
    teacher: ?[]const u8 = null,
    testref: ?[]const u8 = null,
    out: ?[]const u8 = null,
    rank: usize = 0,
    act: bool = false, // linear won on the tiny model (docs/37)
    k: usize = 256,
    vocab: ?[]const u8 = null,
    f: fit.Opts = .{},
    threads: usize = 0,
    gpu: gpu_opt.Spec = .{},
};

const block = 256;

fn isVal(pos: usize) bool {
    return (pos / block) % 10 == 9;
}

pub fn run(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    const sc = engine.placement.current;
    const sm = engine.placement.mtp_pending;
    const sa = @import("../engine/attn_dev.zig").max_cap;
    defer {
        engine.placement.current = sc;
        engine.placement.mtp_pending = sm;
        @import("../engine/attn_dev.zig").max_cap = sa;
    }
    var o: Opts = .{ .threads = @max(1, (std.Thread.getCpuCount() catch 2) / 2) };
    var i: usize = 0;
    while (i + 1 < args.len) : (i += 2) {
        const a = args[i];
        const v = args[i + 1];
        const num = struct {
            fn f(s: []const u8) ?usize {
                return std.fmt.parseInt(usize, s, 10) catch null;
            }
        }.f;
        if (std.mem.eql(u8, a, "--model")) o.model = v else if (std.mem.eql(u8, a, "--experts")) o.experts = v else if (std.mem.eql(u8, a, "--teacher")) o.teacher = v else if (std.mem.eql(u8, a, "--test")) o.testref = v else if (std.mem.eql(u8, a, "--out")) o.out = v else if (std.mem.eql(u8, a, "--rank")) {
            o.rank = num(v) orelse return bad(out);
        } else if (std.mem.eql(u8, a, "--k")) {
            o.k = num(v) orelse return bad(out);
        } else if (std.mem.eql(u8, a, "--epochs")) {
            o.f.epochs = num(v) orelse return bad(out);
        } else if (std.mem.eql(u8, a, "--threads")) {
            o.threads = @max(1, num(v) orelse return bad(out));
        } else if (std.mem.eql(u8, a, "--lr")) {
            o.f.lr = std.fmt.parseFloat(f32, v) catch return bad(out);
        } else if (std.mem.eql(u8, a, "--vocab")) {
            o.vocab = v;
        } else if (std.mem.eql(u8, a, "--act")) {
            if (std.mem.eql(u8, v, "silu")) o.act = true else if (std.mem.eql(u8, v, "linear")) o.act = false else return bad(out);
        } else if (std.mem.eql(u8, a, "--gpu")) {
            o.gpu = gpu_opt.Spec.parse(v) orelse return bad(out);
        } else return badFlag(out, a);
    }
    if (i != args.len or o.model == null or o.experts == null or o.teacher == null or o.rank == 0 or o.k == 0 or o.k > 256 or o.f.epochs == 0 or o.f.epochs > 64) return bad(out);
    const dst = o.out orelse try std.fmt.allocPrint(arena, "{s}.qch", .{o.experts.?});

    var ckpt: engine.Checkpoint = undefined;
    load.qch_off = true; // the uncorrected model's inputs
    defer load.qch_off = false;
    var model = load.model(io, gpa, arena, o.model.?, &ckpt, out) catch return fail(out);
    defer ckpt.deinit();
    defer model.deinit();
    const fp = engine.xfile.fingerprint(&model);
    const xbytes = load.useExperts(io, arena, &ckpt, &model, o.experts, out) catch return fail(out);
    const H = model.cfg.hidden_size;
    const V = model.cfg.vocab_size;
    var st = try engine.State.init(gpa, &model);
    defer st.deinit();
    const pool = try engine.Pool.create(gpa, io, o.threads);
    defer pool.destroy();
    st.pool = pool;
    const gpu = gpu_opt.setup(gpa, &model, o.gpu, out) catch return fail(out);
    defer if (gpu) |g| g.deinit();
    st.gpu = gpu;
    try shutdown.install();
    defer shutdown.uninstall();

    const ref = try mapRef(io, &ckpt, o.teacher.?, V, fp, out) orelse return fail(out);
    const t0 = engine.Gpu.now();
    const all = try positions(gpa, arena, &model, &st, ref.ids, out);
    const n = all.len / H;
    var nv: usize = 0;
    for (0..n) |p| nv += @intFromBool(isVal(p));
    if (nv == 0 or nv == n) {
        try out.print("zn qch-train: '{s}' has {d} positions; validation needs at least {d}\n", .{ o.teacher.?, n, 10 * block });
        return fail(out);
    }
    var sets: [2]struct { x: []f32, ids: []u32, lq: []f32, n: usize = 0 } = undefined;
    for (&sets, [_]usize{ n - nv, nv }) |*s, m| s.* = .{ .x = try arena.alloc(f32, m * H), .ids = try arena.alloc(u32, m * o.k), .lq = try arena.alloc(f32, m * o.k) };
    for (0..n) |p| {
        const s = &sets[@intFromBool(isVal(p))];
        @memcpy(s.x[s.n * H ..][0..H], all[p * H ..][0..H]);
        data.topk(ref.row(p), s.ids[s.n * o.k ..][0..o.k], s.lq[s.n * o.k ..][0..o.k]);
        s.n += 1;
    }
    try out.print("zn qch-train: {d} positions ({d} validation), x collected in {d:.1} s\n", .{ n, nv, secs(t0) });
    const set = struct {
        fn f(s: anytype, k: usize) fit.Set {
            return .{ .n = s.n, .k = k, .x = s.x, .ids = s.ids, .lq = s.lq };
        }
    }.f;
    var lm = model.lm_head;
    if (o.vocab) |vs| {
        const ids = try draftVocab(io, arena, vs, V, set(sets[0], o.k)) orelse {
            try out.print("zn qch-train: '{s}' is neither a count nor a draft vocabulary for this model\n", .{vs});
            return fail(out);
        };
        lm = try fit.rowsOf(arena, lm, ids);
        o.f.map = try dv.index(arena, V, ids);
        var in: f64 = 0;
        var mass: f64 = 0;
        for (sets[0].ids, sets[0].lq) |t, q| {
            mass += @exp(q);
            if (o.f.map.?[t] != null) in += @exp(q);
        }
        try out.print("zn qch-train: training over a draft vocabulary of {d} rows, {d:.2}% of the teacher's top-{d} mass\n", .{ ids.len, 100 * in / @max(mass, 1e-30), o.k });
    }
    var net = try Net.init(gpa, H, o.rank, o.act, o.f.seed);
    defer net.deinit();
    const t1 = engine.Gpu.now();
    const r = try fit.train(gpa, pool, &net, lm, set(sets[0], o.k), set(sets[1], o.k), o.f, out);
    try out.print("zn qch-train: validation top-{d} KL {d:.5} -> {d:.5} in {d} epochs ({d:.1} s)\n", .{ o.k, r.before, r.best, r.epochs, secs(t1) });
    // exact KL on another text when given, else on the validation blocks (logits read in place)
    var evs: std.ArrayList(fit.Set) = .empty;
    if (o.testref) |tp| {
        const tr = try mapRef(io, &ckpt, tp, V, fp, out) orelse return fail(out);
        st.reset(&model);
        const tx = try positions(gpa, arena, &model, &st, tr.ids, out);
        try evs.append(arena, .{ .n = tx.len / H, .k = 0, .x = tx, .ids = &.{}, .lq = &.{}, .full = tr.rows(), .next = tr.ids[1..] });
    } else {
        var p: usize = 0;
        while (p < n) : (p += block) if (isVal(p)) {
            const m = @min(block, n - p);
            try evs.append(arena, .{ .n = m, .k = 0, .x = all[p * H ..][0 .. m * H], .ids = &.{}, .lq = &.{}, .full = ref.rows()[p * V ..][0 .. m * V], .next = ref.ids[p + 1 ..][0..m] });
        };
    }
    const before = try score(gpa, pool, null, model.lm_head, evs.items);
    const after = try score(gpa, pool, &net, model.lm_head, evs.items);
    try out.print("zn qch-train: {s} ({d} positions): KL {d:.5} -> {d:.5}, top-1 {d:.2}% -> {d:.2}%, perplexity {d:.3} -> {d:.3} (BF16 {d:.3})\n", .{ if (o.testref != null) "test" else "validation", before.n, before.m.kl, after.m.kl, 100 * before.m.top1, 100 * after.m.top1, before.m.ppl, after.m.ppl, before.m.ppl_teacher });
    const bytes = try qrt.encode(arena, H, o.rank, o.act, qrt.filePrint(xbytes.?), net.a(), net.b());
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = dst, .data = bytes });
    try out.print("zn qch-train: wrote '{s}' ({d} KiB)\n", .{ dst, bytes.len / 1024 });
    try out.flush();
    return 0;
}

/// The draft vocabulary: a count (the ids with the most of the teacher's mass) or a file.
fn draftVocab(io: std.Io, a: std.mem.Allocator, v: []const u8, V: usize, s: fit.Set) !?[]u32 {
    if (std.fmt.parseInt(usize, v, 10) catch null) |n| {
        if (n == 0) return null;
        return try fit.vocabByMass(a, V, n, s);
    }
    return dv.load(io, a, v, V) catch null;
}

/// evalFull over several sets, weighted by their positions.
fn score(gpa: std.mem.Allocator, pool: ?*engine.Pool, net: ?*Net, lm: Mat, sets: []const fit.Set) !struct { m: fit.Metrics, n: usize } {
    var m: fit.Metrics = .{};
    var n: usize = 0;
    for (sets) |s| {
        const e = try fit.evalFull(gpa, pool, net, lm, s);
        const w: f64 = @floatFromInt(s.n);
        m.kl += e.kl * w;
        m.top1 += e.top1 * w;
        m.ppl += @log(e.ppl) * w;
        m.ppl_teacher += @log(e.ppl_teacher) * w;
        n += s.n;
    }
    const nf: f64 = @floatFromInt(@max(n, 1));
    return .{ .m = .{ .kl = m.kl / nf, .top1 = m.top1 / nf, .ppl = @exp(m.ppl / nf), .ppl_teacher = @exp(m.ppl_teacher / nf) }, .n = n };
}

const Ref = struct {
    ids: []const u32,
    logits: []const u8,
    V: usize,

    fn row(r: Ref, p: usize) []const f32 {
        return @alignCast(std.mem.bytesAsSlice(f32, r.logits[p * r.V * 4 ..][0 .. r.V * 4]));
    }
    fn rows(r: Ref) []const f32 {
        return @alignCast(std.mem.bytesAsSlice(f32, r.logits));
    }
};

fn mapRef(io: std.Io, ckpt: *engine.Checkpoint, path: []const u8, V: usize, fp: u64, out: *std.Io.Writer) !?Ref {
    const b = ckpt.mapFile(io, path) catch {
        try out.print("zn qch-train: cannot open '{s}'\n", .{path});
        return null;
    };
    const ids = kld.refIds(b, V, fp) orelse {
        try out.print("zn qch-train: '{s}' is not reference logits for this model\n", .{path});
        return null;
    };
    return .{ .ids = @alignCast(ids), .logits = b[@sizeOf(kld.Header) + ids.len * 4 ..], .V = V };
}

/// The lm_head inputs [n - 1][H] of the attached (uncorrected) model over ids, in chunks.
pub fn positions(gpa: std.mem.Allocator, arena: std.mem.Allocator, model: *const engine.Model, st: *engine.State, ids: []align(1) const u32, out: ?*std.Io.Writer) ![]f32 {
    const H = model.cfg.hidden_size;
    const hc = model.cfg.hc_count;
    const W = H * hc;
    const n = ids.len - 1;
    const x = try arena.alloc(f32, n * H);
    const chunk = 64;
    const s = try gpa.alloc(f32, chunk * W);
    defer gpa.free(s);
    var buf: [chunk]u32 = undefined;
    var p: usize = 0;
    var ar = std.heap.ArenaAllocator.init(gpa);
    defer ar.deinit();
    while (p < n) : (p += chunk) {
        try shutdown.check();
        const m = @min(chunk, n - p);
        for (buf[0..m], 0..) |*b, j| b.* = ids[p + j];
        try model.decodeBatchStreams(st, buf[0..m], null, s[0 .. m * W]);
        _ = ar.reset(.retain_capacity);
        const c: nn.Ctx = .{ .gpa = gpa, .a = ar.allocator(), .pool = st.pool };
        _ = try nn.hcFwd(c, &model.mixer, H, hc, model.cfg.rms_norm_eps, m, s[0 .. m * W], x[p * H ..][0 .. m * H]);
        if (out) |w| {
            try w.print("\rcollect: {d}/{d} positions   ", .{ p + m, n });
            try w.flush();
        }
    }
    if (out) |w| try w.writeAll("\n");
    return x;
}

fn secs(t0: u64) f64 {
    return @as(f64, @floatFromInt(engine.Gpu.now() - t0)) / 1e9;
}

fn bad(out: *std.Io.Writer) !u8 {
    try out.writeAll(usage);
    try out.flush();
    return 1;
}

fn badFlag(out: *std.Io.Writer, flag: []const u8) !u8 {
    return @import("cli_io.zig").badFlag(out, "qch-train", flag, usage);
}

fn fail(out: *std.Io.Writer) !u8 {
    try out.flush();
    return 4;
}

test "qch-train: trains from a reference, writes <experts>.qch, which load then attaches" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const rt = @import("../engine/rot_test.zig");
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var ar = std.heap.ArenaAllocator.init(gpa);
    defer ar.deinit();
    const a = ar.allocator();
    const dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ std.testing.TmpDir.parent_dir_path, tmp.sub_path });
    const cfg = try rt.wideConfig(a);
    const st_bytes = try @import("../engine/determinism_test.zig").widen(a);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = st_bytes });
    var ck = engine.Checkpoint.init(gpa);
    defer ck.deinit();
    try ck.addSafetensors(st_bytes);
    var m = try engine.Model.init(gpa, &ck, cfg);
    defer m.deinit();
    const l = engine.bpx.Layout.forModel(&m);
    const xb = try a.alignedAlloc(u8, .@"64", l.fileBytes());
    @memset(xb, 0);
    var sink: engine.bpx.MemSink = .{ .bytes = xb };
    _ = try engine.bpx.fill(gpa, null, &m, null, false, &sink, null);
    try tmp.dir.writeFile(io, .{ .sub_path = "x.q4zb", .data = xb });
    // BF16 references: a training text and a test text
    const fp = engine.xfile.fingerprint(&m);
    var prng = std.Random.DefaultPrng.init(9);
    for ([_][]const u8{ "t.ref", "u.ref" }, [_]usize{ 2600, 300 }) |name, n| {
        const ids = try a.alloc(u32, n);
        for (ids) |*t| t.* = prng.random().uintLessThan(u32, 320);
        var st = try engine.State.init(gpa, &m);
        defer st.deinit();
        var w: std.Io.Writer.Allocating = .init(a);
        _ = try kld.saveBatched(&m, &st, ids, fp, &w.writer, null, 32);
        try tmp.dir.writeFile(io, .{ .sub_path = name, .data = w.written() });
    }
    const p = struct {
        fn f(al: std.mem.Allocator, d: []const u8, name: []const u8) ![]const u8 {
            return std.fmt.allocPrint(al, "{s}/{s}", .{ d, name });
        }
    }.f;
    var log: std.Io.Writer.Allocating = .init(a);
    const args = [_][]const u8{ "--model", dir, "--experts", try p(a, dir, "x.q4zb"), "--teacher", try p(a, dir, "t.ref"), "--test", try p(a, dir, "u.ref"), "--rank", "4", "--epochs", "3", "--threads", "2", "--gpu", "off" };
    try std.testing.expectEqual(@as(u8, 0), try run(io, gpa, a, &args, &log.writer));
    try std.testing.expect(std.mem.indexOf(u8, log.written(), "test (299 positions)") != null);
    // without --test: scored on the validation blocks (positions 2304..2559)
    const args2 = [_][]const u8{ "--model", dir, "--experts", try p(a, dir, "x.q4zb"), "--teacher", try p(a, dir, "t.ref"), "--rank", "4", "--epochs", "1", "--threads", "2", "--gpu", "off", "--out", try p(a, dir, "v.qch") };
    try std.testing.expectEqual(@as(u8, 0), try run(io, gpa, a, &args2, &log.writer));
    try std.testing.expect(std.mem.indexOf(u8, log.written(), "validation (256 positions)") != null);
    // over a draft vocabulary of 200 of the 320 rows; scored on all of them
    const args3 = [_][]const u8{ "--model", dir, "--experts", try p(a, dir, "x.q4zb"), "--teacher", try p(a, dir, "t.ref"), "--rank", "4", "--epochs", "1", "--vocab", "200", "--threads", "2", "--gpu", "off", "--out", try p(a, dir, "v.qch") };
    try std.testing.expectEqual(@as(u8, 0), try run(io, gpa, a, &args3, &log.writer));
    try std.testing.expect(std.mem.indexOf(u8, log.written(), "draft vocabulary of 200 rows") != null);
    // load attaches it beside the experts; qch_off leaves it out
    var ck2: engine.Checkpoint = undefined;
    var m2 = try load.model(io, gpa, a, dir, &ck2, &log.writer);
    defer ck2.deinit();
    defer m2.deinit();
    _ = try load.experts(io, &ck2, &m2, try p(a, dir, "x.q4zb"), &log.writer);
    try std.testing.expect(m2.qch != null and m2.qch.?.r == 4);
    load.qch_off = true;
    defer load.qch_off = false;
    _ = try load.experts(io, &ck2, &m2, try p(a, dir, "x.q4zb"), &log.writer);
    load.qch_off = false;
    try std.testing.expect(m2.qch == null);
}
