//! zn expert-ladder: a width for each routed expert's gate_up and down, from the formats the
//! bitplane kernels run (BP2, BP3, Q4, Q8, inputs Hadamard-rotated), sized to a byte budget.
//!   ref:    the BF16 model over prose, code and math slices: reference logits and, with
//!           --calib, each expert's routed activations weighted by its routing weight.
//!   quant:  every expert rounded to every format: one uniform experts file per format and
//!           each matrix's relative rounding error (one read of the BF16 experts).
//!   search: every half (an expert's gate_up or its down) starts at BP2; bytes go back where
//!           they cut the predicted error most per byte. Predicted error of a half: the
//!           expert's routed output energy (sum over its tokens of w^2 |down h|^2, diagonal)
//!           times its relative rounding error. Whole-model KL and perplexity checks, built
//!           from the uniform files' matrices, find the budget that passes on all three texts.
//! Every stage resumes from what it wrote. Experts never routed in the calibration text are
//! not tested: they stay at Q8 and are listed as untested.
const std = @import("std");
const engine = @import("../engine/model.zig");
const kld = @import("kld.zig");
const load = @import("load.zig");
const gpu_opt = @import("gpu_opt.zig");
const bpe = @import("../tok/bpe.zig");
const bpx = engine.bpx;
const Kind = bpx.Kind;
const Layout = bpx.Layout;
const Summary = kld.Summary;

const usage =
    \\usage: zn expert-ladder ref    --model DIR --corpus DIR --dir OUT [--tokens 1024] [--skip 0] [--calib] [--chunk 1024]
    \\       zn expert-ladder quant  --model DIR --dir OUT --calib-tag TAG
    \\       zn expert-ladder search --model DIR --dir OUT --calib-tag TAG --ref-tag TAG [--target-gib 9.5]
    \\                               [--checks 7] [--kl 0.02] [--ppl 0.03] [--confirm-tag TAG]
    \\  [--threads N] [--gpu auto|off|N]. A tag is SKIP-TOKENS of a ref run. The corpus holds
    \\  prose.txt, code.txt and math.txt. Every stage resumes; rerun the same command.
    \\
;

const cats = [_][]const u8{ "prose", "code", "math" };
const kinds = Kind.all; // ascending bytes
const nk = kinds.len;
const min_tokens = 4; // fewer routed tokens than this: tested, but thinly

const Opts = struct {
    model: ?[]const u8 = null,
    corpus: ?[]const u8 = null,
    dir: ?[]const u8 = null,
    calib_tag: ?[]const u8 = null,
    ref_tag: ?[]const u8 = null,
    confirm_tag: ?[]const u8 = null,
    tokens: usize = 1024,
    skip: usize = 0,
    chunk: usize = 1024,
    threads: usize = 8,
    gpu: gpu_opt.Spec = .{},
    calib: bool = false,
    target_gib: f64 = 9.5,
    checks: usize = 7,
    kl: f64 = 0.02,
    ppl: f64 = 0.03,
};

pub fn run(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    if (args.len < 1) return help(out);
    var o: Opts = .{ .threads = std.Thread.getCpuCount() catch 8 };
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--calib")) {
            o.calib = true;
            continue;
        }
        if (i + 1 >= args.len) return badFlag(out, a);
        const v = args[i + 1];
        i += 1;
        if (std.mem.eql(u8, a, "--model")) o.model = v else if (std.mem.eql(u8, a, "--corpus")) o.corpus = v else if (std.mem.eql(u8, a, "--dir")) o.dir = v else if (std.mem.eql(u8, a, "--calib-tag")) o.calib_tag = v else if (std.mem.eql(u8, a, "--ref-tag")) o.ref_tag = v else if (std.mem.eql(u8, a, "--confirm-tag")) o.confirm_tag = v else if (std.mem.eql(u8, a, "--gpu")) {
            o.gpu = gpu_opt.Spec.parse(v) orelse return help(out);
        } else {
            var known = false;
            inline for (.{ .{ "--tokens", "tokens" }, .{ "--skip", "skip" }, .{ "--chunk", "chunk" }, .{ "--threads", "threads" }, .{ "--target-gib", "target_gib" }, .{ "--checks", "checks" }, .{ "--kl", "kl" }, .{ "--ppl", "ppl" } }) |f| {
                if (std.mem.eql(u8, a, f[0])) {
                    const T = @TypeOf(@field(o, f[1]));
                    @field(o, f[1]) = (if (T == f64) std.fmt.parseFloat(T, v) else std.fmt.parseInt(T, v, 10)) catch return help(out);
                    known = true;
                }
            }
            if (!known) return badFlag(out, a);
        }
    }
    if (o.model == null or o.dir == null or o.tokens < 2 or o.chunk == 0 or o.threads == 0 or o.checks < 1) return help(out);
    // NaN, infinite and negative limits would panic the size cast or fail every check silently
    if (!(o.target_gib > 0 and o.target_gib < 4096) or !(o.kl >= 0 and std.math.isFinite(o.kl)) or !(o.ppl >= 0 and std.math.isFinite(o.ppl))) return help(out);
    const stage = args[0];
    if (std.mem.eql(u8, stage, "ref")) {
        if (o.corpus == null) return help(out);
        return refStage(io, gpa, arena, o, out);
    }
    if (o.calib_tag == null) return help(out);
    if (std.mem.eql(u8, stage, "quant")) return quantStage(io, gpa, arena, o, out);
    if (std.mem.eql(u8, stage, "search")) {
        if (o.ref_tag == null) return help(out);
        return searchStage(io, gpa, arena, o, out);
    }
    return help(out);
}

fn help(out: *std.Io.Writer) !u8 {
    try out.writeAll(usage);
    try out.flush();
    return 1;
}

fn badFlag(out: *std.Io.Writer, flag: []const u8) !u8 {
    return @import("cli_io.zig").badFlag(out, "expert-ladder", flag, usage);
}

fn path(arena: std.mem.Allocator, dir: []const u8, comptime fmt: []const u8, args: anytype) ![]const u8 {
    return std.fs.path.join(arena, &.{ dir, try std.fmt.allocPrint(arena, fmt, args) });
}

fn seconds(io: std.Io, t0: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(.now(io, .awake)).nanoseconds)) / 1e9;
}

fn exists(io: std.Io, p: []const u8) bool {
    _ = std.Io.Dir.cwd().statFile(io, p, .{}) catch return false;
    return true;
}

const Loaded = struct {
    ckpt: engine.Checkpoint,
    model: engine.Model,
    fp: u64,
};

fn openModel(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, dir: []const u8, out: *std.Io.Writer) !*Loaded {
    const l = try arena.create(Loaded);
    l.model = try load.model(io, gpa, arena, dir, &l.ckpt, out);
    try load.needRaw(&l.ckpt, "expert-ladder", out);
    l.fp = engine.xfile.fingerprint(&l.model);
    return l;
}

// ---- ref ----

fn refStage(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, o: Opts, out: *std.Io.Writer) !u8 {
    const dir = o.dir.?;
    try std.Io.Dir.cwd().createDirPath(io, dir);
    const tag = try std.fmt.allocPrint(arena, "{d}-{d}", .{ o.skip, o.tokens });
    const calib_path = try path(arena, dir, "calib-{s}.q4zc", .{tag});
    const dnw_path = try path(arena, dir, "calib-{s}.dnw", .{tag});
    var refs: [cats.len][]const u8 = undefined;
    var todo = o.calib and !(exists(io, calib_path) and exists(io, dnw_path));
    for (cats, &refs) |c, *r| {
        r.* = try path(arena, dir, "ref-{s}-{s}.kl", .{ tag, c });
        todo = todo or !exists(io, r.*);
    }
    if (!todo) {
        try out.print("expert-ladder ref {s}: done already\n", .{tag});
        try out.flush();
        return 0;
    }

    const lm = try openModel(io, gpa, arena, o.model.?, out);
    defer lm.ckpt.deinit();
    defer lm.model.deinit();
    const model = &lm.model;
    const tok_json = load.readFirst(io, arena, o.model.?, &.{ "tokenizer.json", "tokenizer-compat/tokenizer.json" }) orelse return error.MissingTokenizer;
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(arena, tok_json);

    var st = try engine.State.init(gpa, model);
    defer st.deinit();
    const pool = try engine.Pool.create(gpa, io, o.threads);
    defer pool.destroy();
    st.pool = pool;
    st.prefetch = true;
    st.bf16_experts = true;
    const gpu = try gpu_opt.setup(gpa, model, o.gpu, out);
    defer if (gpu) |g| g.deinit();
    st.gpu = gpu;
    const c = &model.cfg;
    var cal = try engine.calib.Calib.init(gpa, c.numLayers(), c.num_experts, c.hidden_size, c.moe_inter);
    defer cal.deinit();
    if (o.calib) {
        cal.dnw = try gpa.alloc(f32, c.numLayers() * c.num_experts * c.moe_inter);
        @memset(cal.dnw, 0);
        st.calib = &cal;
    }

    const t_all: std.Io.Timestamp = .now(io, .awake);
    for (cats, refs) |cat, ref_path| {
        if (!o.calib and exists(io, ref_path)) continue;
        const text_path = try std.fs.path.join(arena, &.{ o.corpus.?, try std.fmt.allocPrint(arena, "{s}.txt", .{cat}) });
        const text = try std.Io.Dir.cwd().readFileAlloc(io, text_path, arena, .limited(64 << 20));
        const all = try tok.encode(arena, text);
        if (all.len < o.skip + o.tokens + 1) {
            try out.print("expert-ladder: {s} has {d} tokens, need {d}\n", .{ text_path, all.len, o.skip + o.tokens + 1 });
            try out.flush();
            return 1;
        }
        const ids = all[o.skip..][0 .. o.tokens + 1];
        st.reset(model);
        const t0: std.Io.Timestamp = .now(io, .awake);
        const ppl = try saveRef(io, model, &st, ids, lm.fp, o.chunk, ref_path, out);
        try out.print("\n{s}: {d} positions, BF16 perplexity {d:.4}, {d:.1} s\n", .{ cat, o.tokens, ppl, seconds(io, t0) });
        try out.flush();
    }
    if (o.calib) {
        try cal.save(io, calib_path, lm.fp);
        var f = try std.Io.Dir.cwd().createFileAtomic(io, dnw_path, .{ .replace = true });
        defer f.deinit(io);
        try f.file.writePositionalAll(io, std.mem.sliceAsBytes(cal.dnw), 0);
        try f.replace(io);
    }
    try out.print("expert-ladder ref {s}: {d:.1} s{s}\n", .{ tag, seconds(io, t_all), if (o.calib) " (with calibration)" else "" });
    try out.flush();
    return 0;
}

/// Reference logits in zn kld's format, the slice in chunks of `chunk` tokens (each chunk
/// reads every routed expert once). Returns the perplexity.
fn saveRef(io: std.Io, model: *const engine.Model, st: *engine.State, ids: []const u32, fp: u64, chunk: usize, p: []const u8, out: *std.Io.Writer) !f64 {
    const V = model.cfg.vocab_size;
    const n = ids.len - 1;
    const per = @min(chunk, n);
    const logits = try st.allocator.alloc(f32, per * V);
    defer st.allocator.free(logits);
    var file = try std.Io.Dir.cwd().createFileAtomic(io, p, .{ .replace = true });
    defer file.deinit(io);
    var buf: [1 << 16]u8 = undefined;
    var w = file.file.writer(io, &buf);
    const h: kld.Header = .{ .tokens = @intCast(ids.len), .vocab = @intCast(V), .fingerprint = fp };
    try w.interface.writeAll(std.mem.asBytes(&h));
    try w.interface.writeAll(std.mem.sliceAsBytes(ids));
    var nll: f64 = 0;
    var pos: usize = 0;
    const t0: std.Io.Timestamp = .now(io, .awake);
    while (pos < n) {
        const cnt = @min(per, n - pos);
        try model.decodeBatch(st, ids[pos..][0..cnt], logits[0 .. cnt * V]);
        try w.interface.writeAll(std.mem.sliceAsBytes(logits[0 .. cnt * V]));
        for (0..cnt) |t| nll += engine.kld.nll(logits[t * V ..][0..V], ids[pos + t + 1]);
        pos += cnt;
        try out.print("\r  {d}/{d} positions, {d:.1} s   ", .{ pos, n, seconds(io, t0) });
        try out.flush();
    }
    try w.interface.flush();
    try file.replace(io);
    return @exp(nll / @as(f64, @floatFromInt(n)));
}

// ---- quant ----

/// Relative squared rounding error of each expert's matrices at every format, and the
/// expert's routing-weighted output energy, [layer * experts + expert].
const Errors = struct {
    version: u32 = 1,
    fingerprint: u64,
    calib_tag: []const u8,
    layers: usize,
    experts: usize,
    layers_done: usize = 0,
    tokens: []u32,
    energy: []f64,
    gate_up: [][nk]f64,
    down: [][nk]f64,
};

fn uniform(model: *const engine.Model, k: Kind) Layout {
    var l = Layout.forModel(model);
    l.plan = .uniform(k, k);
    return l;
}

fn writeJson(io: std.Io, p: []const u8, value: anytype) !void {
    var file = try std.Io.Dir.cwd().createFileAtomic(io, p, .{ .replace = true });
    defer file.deinit(io);
    var buffer: [1 << 16]u8 = undefined;
    var writer = file.file.writer(io, &buffer);
    try std.json.Stringify.value(value, .{ .whitespace = .indent_1 }, &writer.interface);
    try writer.interface.writeByte('\n');
    try writer.interface.flush();
    try file.replace(io);
}

fn quantStage(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, o: Opts, out: *std.Io.Writer) !u8 {
    const dir = o.dir.?;
    const tag = o.calib_tag.?;
    const err_path = try path(arena, dir, "errors-{s}.json", .{tag});
    const lm = try openModel(io, gpa, arena, o.model.?, out);
    defer lm.ckpt.deinit();
    defer lm.model.deinit();
    const model = &lm.model;
    const c = &model.cfg;
    const L = c.numLayers();
    const E = c.num_experts;
    const H = c.hidden_size;
    const I = c.moe_inter;
    const I2 = 2 * I;
    if (!Layout.forModel(model).ok() or !(engine.rot.ok(H) and engine.rot.ok(I))) {
        try out.writeAll("expert-ladder: the expert sizes do not fit the rotated bitplane formats\n");
        return 4;
    }
    const cal_bytes = try std.Io.Dir.cwd().readFileAlloc(io, try path(arena, dir, "calib-{s}.q4zc", .{tag}), arena, .limited(1 << 30));
    var cal = try engine.calib.Calib.load(gpa, cal_bytes, L, E, H, I, lm.fp);
    defer cal.deinit();
    const dnw_bytes = try std.Io.Dir.cwd().readFileAlloc(io, try path(arena, dir, "calib-{s}.dnw", .{tag}), arena, .limited(1 << 30));
    if (dnw_bytes.len != L * E * I * 4) return error.BadCalib;
    const dnw = try arena.alloc(f32, L * E * I);
    @memcpy(std.mem.sliceAsBytes(dnw), dnw_bytes);

    var errs: Errors = .{
        .fingerprint = lm.fp,
        .calib_tag = tag,
        .layers = L,
        .experts = E,
        .tokens = try arena.alloc(u32, L * E),
        .energy = try arena.alloc(f64, L * E),
        .gate_up = try arena.alloc([nk]f64, L * E),
        .down = try arena.alloc([nk]f64, L * E),
    };
    if (std.Io.Dir.cwd().readFileAlloc(io, err_path, arena, .limited(256 << 20))) |bytes| {
        const prev = try std.json.parseFromSliceLeaky(Errors, arena, bytes, .{});
        if (prev.fingerprint == lm.fp and std.mem.eql(u8, prev.calib_tag, tag) and prev.layers == L and prev.experts == E and prev.tokens.len == L * E) errs = prev;
    } else |_| {}
    @memcpy(errs.tokens, cal.n);

    var files: [nk]std.Io.File = undefined;
    var lay: [nk]Layout = undefined;
    for (kinds, &files, &lay) |k, *f, *l| {
        l.* = uniform(model, k);
        const p = try path(arena, dir, "uniform-{s}.q4zb", .{@tagName(k)});
        f.* = try std.Io.Dir.cwd().createFile(io, p, .{ .truncate = errs.layers_done == 0 });
        if (errs.layers_done == 0) {
            try f.setLength(io, l.fileBytes());
            const h = bpx.Header.make(lm.fp, l.*, engine.rot.default_seed);
            try f.writePositionalAll(io, std.mem.asBytes(&h), 0);
        } else if ((try f.stat(io)).size != l.fileBytes()) return error.UniformFileDamaged;
    }
    defer for (files) |f| f.close(io);

    const pool = try engine.Pool.create(gpa, io, o.threads);
    defer pool.destroy();
    const q8 = uniform(model, .q8);
    const gd = try gpa.alloc(u8, q8.guPlanes(0));
    defer gpa.free(gd);
    const gs = try gpa.alloc(u16, q8.guScales());
    defer gpa.free(gs);
    const dd = try gpa.alloc(u8, q8.dnData(0));
    defer gpa.free(dd);
    const ds = try gpa.alloc(u16, q8.dnScales());
    defer gpa.free(ds);
    const row = try gpa.alloc(f32, I);
    defer gpa.free(row);
    const col = try gpa.alloc(f64, I);
    defer gpa.free(col);

    try out.print("expert-ladder quant: {d} layers x {d} experts, formats bp2 bp3 q4 q8, rotated ({d} done)\n", .{ L, E, errs.layers_done });
    try out.flush();
    const t0: std.Io.Timestamp = .now(io, .awake);
    for (errs.layers_done..L) |li| {
        const tl: std.Io.Timestamp = .now(io, .awake);
        const moe = &model.layers[li].moe;
        const r = try engine.rot.Rot.init(gpa, engine.rot.default_seed, li, H, I);
        defer r.deinit(gpa);
        for (0..E) |e| {
            if (e + 1 < E) {
                moe.gate_up.rowsView((e + 1) * I2, I2).willNeed();
                moe.down.rowsView((e + 1) * H, H).willNeed();
            }
            const u = li * E + e;
            for (kinds, files, lay, 0..) |k, f, l, ki| {
                const g = gd[0..l.guPlanes(li)];
                const d = dd[0..l.dnData(li)];
                errs.gate_up[u][ki] = bpx.quantExpertRot(pool, moe.gate_up, e * I2, I2, k.bits(), null, r.gu, g, gs).rel();
                errs.down[u][ki] = bpx.quantExpertRot(pool, moe.down, e * H, H, k.bits(), null, r.dn, d, ds).rel();
                try f.writePositionalAll(io, g, l.guPlanesAt(li, e));
                try f.writePositionalAll(io, std.mem.sliceAsBytes(gs), l.guScalesAt(li, e));
                try f.writePositionalAll(io, d, l.dnDataAt(li, e));
                try f.writePositionalAll(io, std.mem.sliceAsBytes(ds), l.dnScalesAt(li, e));
            }
            // output energy w^2 |down h|^2 over the routed tokens, diagonal in h
            @memset(col, 0);
            for (0..H) |rr| {
                moe.down.row(e * H + rr, row);
                for (col, row) |*s, v| s.* += @as(f64, v) * v;
            }
            var energy: f64 = 0;
            for (col, dnw[u * I ..][0..I]) |s, w| energy += s * w;
            errs.energy[u] = energy;
            moe.gate_up.rowsView(e * I2, I2).dontNeed();
            moe.down.rowsView(e * H, H).dontNeed();
        }
        for (files) |f| try f.sync(io);
        errs.layers_done = li + 1;
        try writeJson(io, err_path, errs);
        try out.print("layer {d}/{d}: {d:.1} s (total {d:.0} s)\n", .{ li + 1, L, seconds(io, tl), seconds(io, t0) });
        try out.flush();
    }
    try out.print("expert-ladder quant: done in {d:.0} s\n", .{seconds(io, t0)});
    try out.flush();
    return 0;
}

// ---- search ----

/// One half of one expert: 2 * (layer * experts + expert) + (0 gate_up, 1 down).
const Step = struct {
    unit: u32,
    to: u8,
    bytes: usize,
    gain: f64,

    fn better(_: void, a: Step, b: Step) bool {
        if (a.gain != b.gain) return a.gain > b.gain;
        if (a.unit != b.unit) return a.unit < b.unit;
        return a.to < b.to;
    }
};

const Check = struct {
    prefix: usize,
    bytes: usize,
    tag: []const u8,
    passed: bool,
    seconds: f64,
    texts: [cats.len]Summary,
};

const Entry = struct {
    layer: usize,
    expert: usize,
    gate_up: Kind,
    down: Kind,
    tokens: u32,
    status: []const u8,
};

const Ladder = struct {
    version: u32 = 1,
    fingerprint: u64,
    calib_tag: []const u8,
    ref_tag: []const u8,
    target_bytes: usize,
    kl_limit: f64,
    ppl_limit: f64,
    min_bytes: usize = 0,
    max_bytes: usize = 0,
    untested: usize = 0,
    thin: usize = 0,
    checks: []Check = &.{},
    /// The smallest checked size that passed (null: none passed).
    result_prefix: ?usize = null,
    result_bytes: ?usize = null,
    target_passed: ?bool = null,
    confirm: ?Check = null,
    counts_gate_up: [nk]usize = @splat(0),
    counts_down: [nk]usize = @splat(0),
    plan: []Entry = &.{},
};

const Search = struct {
    io: std.Io,
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    model: *engine.Model,
    st: *engine.State,
    fp: u64,
    E: usize,
    mats: [nk][][2][]bpx.XMat,
    cfg: [][2][]bpx.XMat,
    start: []u8,
    steps: []Step,
    sums: []usize, // sums[p]: file bytes with the first p steps taken
    kind: []u8,
    ladder: *Ladder,
    journal: []const u8,
    out: *std.Io.Writer,
    kl: f64,
    ppl: f64,

    fn apply(s: *Search, p: usize) void {
        @memcpy(s.kind, s.start);
        for (s.steps[0..p]) |step| s.kind[step.unit] = step.to;
        for (s.kind, 0..) |k, u| {
            const half = u % 2;
            const li = u / 2 / s.E;
            const e = u / 2 % s.E;
            s.cfg[li][half][e] = s.mats[k][li][half][e];
        }
    }

    fn prefixFor(s: *const Search, bytes: usize) usize {
        var lo: usize = 0;
        var hi: usize = s.sums.len - 1;
        while (lo < hi) {
            const mid = (lo + hi + 1) / 2;
            if (s.sums[mid] <= bytes) lo = mid else hi = mid - 1;
        }
        return lo;
    }

    fn measure(s: *Search, p: usize, tag: []const u8, refs: [cats.len][]const u8) !Check {
        for (s.ladder.checks) |c| if (c.prefix == p and std.mem.eql(u8, c.tag, tag)) return c;
        s.apply(p);
        const t0: std.Io.Timestamp = .now(s.io, .awake);
        var c: Check = .{ .prefix = p, .bytes = s.sums[p], .tag = tag, .passed = true, .seconds = 0, .texts = undefined };
        for (cats, refs, &c.texts) |cat, ref, *sum| {
            s.st.reset(s.model);
            var r = try kld.compareBatched(s.gpa, s.model, s.st, ref, s.fp, null, 256);
            defer r.deinit(s.gpa);
            sum.* = r.summary();
            const ok = sum.nonfinite == 0 and std.math.isFinite(sum.kl_mean) and std.math.isFinite(sum.ppl_got) and
                sum.kl_mean <= s.kl and sum.ppl_got <= (1 + s.ppl) * sum.ppl_ref;
            c.passed = c.passed and ok;
            if (!std.math.isFinite(sum.kl_mean)) sum.kl_mean = std.math.floatMax(f64);
            if (!std.math.isFinite(sum.ppl_got)) sum.ppl_got = std.math.floatMax(f64);
            try s.out.print("  {s}: KL {d:.5} (p99 {d:.4}), perplexity {d:.4} vs {d:.4} BF16 ({d:.2}%), top1 {d:.1}%{s}\n", .{
                cat, sum.kl_mean, sum.kl_p99, sum.ppl_got, sum.ppl_ref, (sum.ppl_got / sum.ppl_ref - 1) * 100, sum.top1 * 100, if (ok) "" else "  FAIL",
            });
            try s.out.flush();
        }
        c.seconds = seconds(s.io, t0);
        try s.out.print("check {s} at {d:.3} GiB: {s} in {d:.1} s\n", .{ tag, gib(c.bytes), if (c.passed) "PASS" else "FAIL", c.seconds });
        try s.out.flush();
        var list: std.ArrayList(Check) = .empty;
        try list.appendSlice(s.arena, s.ladder.checks);
        try list.append(s.arena, c);
        s.ladder.checks = list.items;
        try writeJson(s.io, s.journal, s.ladder.*);
        return c;
    }
};

fn gib(b: usize) f64 {
    return @as(f64, @floatFromInt(b)) / (1 << 30);
}

fn halfBytes(l: Layout, half: usize) usize {
    return if (half == 0) l.guPlanes(0) + 2 * l.guScales() else l.dnData(0) + 2 * l.dnScales();
}

fn mapRefs(io: std.Io, arena: std.mem.Allocator, ckpt: *engine.Checkpoint, dir: []const u8, tag: []const u8, vocab: usize, fp: u64) ![cats.len][]const u8 {
    var refs: [cats.len][]const u8 = undefined;
    for (cats, &refs) |c, *r| {
        r.* = try ckpt.mapFile(io, try path(arena, dir, "ref-{s}-{s}.kl", .{ tag, c }));
        if (kld.refIds(r.*, vocab, fp) == null) return error.BadRef;
    }
    return refs;
}

fn searchStage(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, o: Opts, out: *std.Io.Writer) !u8 {
    const dir = o.dir.?;
    const lm = try openModel(io, gpa, arena, o.model.?, out);
    defer lm.ckpt.deinit();
    defer lm.model.deinit();
    const model = &lm.model;
    const c = &model.cfg;
    const L = c.numLayers();
    const E = c.num_experts;
    const H = c.hidden_size;
    const I = c.moe_inter;
    const errs = try std.json.parseFromSliceLeaky(Errors, arena, try std.Io.Dir.cwd().readFileAlloc(io, try path(arena, dir, "errors-{s}.json", .{o.calib_tag.?}), arena, .limited(256 << 20)), .{});
    if (errs.fingerprint != lm.fp or errs.layers != L or errs.experts != E or errs.layers_done != L) {
        try out.writeAll("expert-ladder search: run quant to the end first (or it was for other weights)\n");
        return 4;
    }

    // the uniform files, each layer's matrices from each
    var mats: [nk][][2][]bpx.XMat = undefined;
    var lay: [nk]Layout = undefined;
    for (kinds, &mats, &lay) |k, *m, *l| {
        l.* = uniform(model, k);
        const bytes = try lm.ckpt.mapFile(io, try path(arena, dir, "uniform-{s}.q4zb", .{@tagName(k)}));
        if (bytes.len != l.fileBytes()) return error.UniformFileDamaged;
        const h = std.mem.bytesToValue(bpx.Header, bytes[0..@sizeOf(bpx.Header)]);
        const want = bpx.Header.make(lm.fp, l.*, engine.rot.default_seed);
        if (!std.mem.eql(u8, std.mem.asBytes(&h), std.mem.asBytes(&want))) return error.UniformFileDamaged;
        m.* = try arena.alloc([2][]bpx.XMat, L);
        for (m.*, 0..) |*x, li| x.* = try bpx.layerMats(arena, l.*, li, bytes);
    }
    const cfg = try arena.alloc([2][]bpx.XMat, L);
    for (cfg, model.layers, 0..) |*x, *layer, li| {
        x.* = .{ try arena.dupe(bpx.XMat, mats[nk - 1][li][0]), try arena.dupe(bpx.XMat, mats[nk - 1][li][1]) };
        layer.moe.bp = .{ .gu = x[0], .dn = x[1], .rot = try engine.rot.Rot.init(arena, engine.rot.default_seed, li, H, I) };
    }

    // halves start at BP2 (untested experts: Q8); the hull steps of each, best gain first
    const U = 2 * L * E;
    const start = try arena.alloc(u8, U);
    var steps: std.ArrayList(Step) = .empty;
    var base: usize = @sizeOf(bpx.Header);
    var untested: usize = 0;
    var thin: usize = 0;
    for (0..L * E) |x| {
        if (errs.tokens[x] == 0) untested += 1 else if (errs.tokens[x] < min_tokens) thin += 1;
        for (0..2) |half| {
            const u = 2 * x + half;
            const rel = if (half == 0) errs.gate_up[x] else errs.down[x];
            if (errs.tokens[x] == 0) {
                start[u] = nk - 1;
                base += halfBytes(lay[nk - 1], half);
                continue;
            }
            start[u] = 0;
            base += halfBytes(lay[0], half);
            var cost: [nk]f64 = undefined;
            for (&cost, rel) |*cc, r| cc.* = errs.energy[x] * r;
            var hull: [nk]u8 = undefined;
            var n: usize = 1;
            hull[0] = 0;
            for (1..nk) |k| {
                if (!(cost[k] < cost[hull[n - 1]])) continue;
                while (n >= 2 and gainOf(cost, lay, half, hull[n - 2], hull[n - 1]) <= gainOf(cost, lay, half, hull[n - 1], @intCast(k))) n -= 1;
                hull[n] = @intCast(k);
                n += 1;
            }
            for (1..n) |j| try steps.append(arena, .{
                .unit = @intCast(u),
                .to = hull[j],
                .bytes = halfBytes(lay[hull[j]], half) - halfBytes(lay[hull[j - 1]], half),
                .gain = gainOf(cost, lay, half, hull[j - 1], hull[j]),
            });
        }
    }
    std.mem.sort(Step, steps.items, {}, Step.better);
    const sums = try arena.alloc(usize, steps.items.len + 1);
    sums[0] = base;
    for (steps.items, 0..) |s, j| sums[j + 1] = sums[j] + s.bytes;

    const target: usize = @intFromFloat(o.target_gib * (1 << 30));
    const journal = try path(arena, dir, "ladder-{s}.json", .{o.ref_tag.?});
    var ladder: Ladder = .{
        .fingerprint = lm.fp,
        .calib_tag = o.calib_tag.?,
        .ref_tag = o.ref_tag.?,
        .target_bytes = target,
        .kl_limit = o.kl,
        .ppl_limit = o.ppl,
        .min_bytes = sums[0],
        .max_bytes = sums[sums.len - 1],
        .untested = untested,
        .thin = thin,
    };
    if (std.Io.Dir.cwd().readFileAlloc(io, journal, arena, .limited(256 << 20))) |bytes| {
        const prev = try std.json.parseFromSliceLeaky(Ladder, arena, bytes, .{});
        if (prev.fingerprint == lm.fp and std.mem.eql(u8, prev.calib_tag, ladder.calib_tag) and prev.target_bytes == target and prev.kl_limit == o.kl and prev.ppl_limit == o.ppl and prev.max_bytes == ladder.max_bytes) {
            ladder.checks = prev.checks;
            try out.print("expert-ladder search: resuming ({d} checks done)\n", .{prev.checks.len});
        }
    } else |_| {}
    try out.print("expert-ladder search: {d} experts ({d} untested, kept Q8; {d} with under {d} tokens), {d} steps, {d:.3} to {d:.3} GiB, target {d:.3} GiB; limits KL {d}, perplexity +{d}%\n", .{
        L * E, untested, thin, min_tokens, steps.items.len, gib(sums[0]), gib(sums[sums.len - 1]), gib(target), o.kl, o.ppl * 100,
    });
    try out.flush();

    var st = try engine.State.init(gpa, model);
    defer st.deinit();
    const pool = try engine.Pool.create(gpa, io, o.threads);
    defer pool.destroy();
    st.pool = pool;
    const gpu = try gpu_opt.setup(gpa, model, o.gpu, out);
    defer if (gpu) |g| g.deinit();
    st.gpu = gpu;
    const refs = try mapRefs(io, arena, &lm.ckpt, dir, o.ref_tag.?, c.vocab_size, lm.fp);

    var s: Search = .{
        .io = io,
        .gpa = gpa,
        .arena = arena,
        .model = model,
        .st = &st,
        .fp = lm.fp,
        .E = E,
        .mats = mats,
        .cfg = cfg,
        .start = start,
        .steps = steps.items,
        .sums = sums,
        .kind = try arena.alloc(u8, U),
        .ladder = &ladder,
        .journal = journal,
        .out = out,
        .kl = o.kl,
        .ppl = o.ppl,
    };
    const tag = o.ref_tag.?;
    var used: usize = 0;
    const top = steps.items.len;
    const at_target = s.prefixFor(target);
    used += 1;
    const first = try s.measure(at_target, tag, refs);
    // prefixFor stops at the all-BP2 plan when the target is below it: that plan is over the target
    const fits = sums[at_target] <= target;
    ladder.target_passed = first.passed and fits;
    var result: ?usize = if (first.passed) at_target else null;
    if (!first.passed and used < o.checks and at_target < top) {
        used += 1;
        if ((try s.measure(top, tag, refs)).passed) {
            var lo = at_target;
            var hi = top;
            // stop once the bracket is under 1/8 GiB
            while (used < o.checks and sums[hi] - sums[lo] > (1 << 27)) {
                const mid = s.prefixFor(sums[lo] + (sums[hi] - sums[lo]) / 2);
                if (mid <= lo or mid >= hi) break;
                used += 1;
                if ((try s.measure(mid, tag, refs)).passed) hi = mid else lo = mid;
            }
            result = hi;
        }
    }
    ladder.result_prefix = result;
    ladder.result_bytes = if (result) |p| sums[p] else null;

    // the plan: the passing size, else the target's
    const chosen = result orelse at_target;
    s.apply(chosen);
    const plan = try arena.alloc(Entry, L * E);
    ladder.counts_gate_up = @splat(0);
    ladder.counts_down = @splat(0);
    for (plan, 0..) |*p, x| {
        const g = s.kind[2 * x];
        const d = s.kind[2 * x + 1];
        ladder.counts_gate_up[g] += 1;
        ladder.counts_down[d] += 1;
        p.* = .{
            .layer = x / E,
            .expert = x % E,
            .gate_up = kinds[g],
            .down = kinds[d],
            .tokens = errs.tokens[x],
            .status = if (errs.tokens[x] == 0) "untested" else if (errs.tokens[x] < min_tokens) "thin" else "tested",
        };
    }
    ladder.plan = plan;
    if (result != null) if (o.confirm_tag) |ct| {
        const crefs = try mapRefs(io, arena, &lm.ckpt, dir, ct, c.vocab_size, lm.fp);
        try out.print("confirming {d:.3} GiB on {s}\n", .{ gib(sums[chosen]), ct });
        try out.flush();
        ladder.confirm = try s.measure(chosen, ct, crefs);
    };
    try writeJson(io, journal, ladder);

    try out.print("\nexpert-ladder: target {d:.3} GiB {s}", .{ gib(target), if (first.passed and fits) "PASSES" else if (first.passed) "is below the smallest plan (checked, over the target)" else "FAILS" });
    if (result) |p| try out.print("; smallest passing size checked {d:.3} GiB", .{gib(sums[p])}) else if (!first.passed) try out.writeAll("; no checked size passes");
    try out.print("\nplan ({s}): gate_up", .{if (result != null) "passing size" else "target size"});
    for (kinds, ladder.counts_gate_up) |k, n| try out.print(" {s} {d}", .{ @tagName(k), n });
    try out.writeAll(", down");
    for (kinds, ladder.counts_down) |k, n| try out.print(" {s} {d}", .{ @tagName(k), n });
    try out.print("\n{d} checks; wrote {s}\n", .{ ladder.checks.len, journal });
    try out.flush();
    return if (first.passed and fits) 0 else if (result != null) 2 else 3;
}

fn gainOf(cost: [nk]f64, lay: [nk]Layout, half: usize, a: u8, b: u8) f64 {
    const db: f64 = @floatFromInt(halfBytes(lay[b], half) - halfBytes(lay[a], half));
    return (cost[a] - cost[b]) / db;
}

test "xladder: a NaN, negative or infinite limit is a usage error" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var ar = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer ar.deinit();
    const base = [_][]const u8{ "search", "--model", "m", "--dir", "d", "--calib-tag", "c", "--ref-tag", "r" };
    for ([_][2][]const u8{ .{ "--target-gib", "-1" }, .{ "--target-gib", "nan" }, .{ "--target-gib", "inf" }, .{ "--kl", "nan" }, .{ "--ppl", "-1" } }) |f| {
        try std.testing.expectEqual(@as(u8, 1), try run(std.testing.io, std.testing.allocator, ar.allocator(), &(base ++ f), &out.writer));
    }
}
