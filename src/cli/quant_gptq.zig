const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const shutdown = @import("../sys/shutdown.zig");
const engine = @import("../engine/model.zig");
const load = @import("load.zig");
const gpu_opt = @import("gpu_opt.zig");
const bpe = @import("../tok/bpe.zig");
const gl = engine.gptq_layer;

pub const usage =
    \\usage: zn quant --gptq [--bitplane [--rotate] [--alloc PLAN] | --gate-up F --down F] --model DIR --out FILE --text FILE... [options]
    \\       zn quant --gptq --bitplane [--rotate] --errors JSON --model DIR --text FILE... [options]
    \\       zn quant --probe LAYER [--rotate] [--formats] --model DIR --text FILE... [--samples N] [--down-bits 4,6,8] [options]
    \\  options: [--tokens N] [--threads N] [--gpu auto|off|N] [--damp X] [--prior X] [--min-tokens N]
    \\           [--refine] [--refine-passes N] [--scale-tune] [--gptaq] [--balance M]
    \\           [--errors JSON] [--err-samples N (32)]
    \\           [--awq] [--autoround matrix|expert|gptq] [--iters N (200)] [--batch N (256)]
    \\  GPTQ with per-expert Hessians from a teacher-forced layer-major walk over the text
    \\  (each layer's inputs come from the original weights). Never calibrate on the KL text.
    \\  --text FILE:W gives that file W shares of --tokens (default 1 each).
    \\  --probe compares imatrix rounding with GPTQ on one layer (held-out output error);
    \\  --formats adds GPTQ on Lloyd-Max LUT levels and the 3-bit trellis (docs/30; down 4-bit).
    \\  --refine: after GPTQ, move codes by a level and refit scales where that lowers the
    \\  output error on the calibration tokens (2 passes, or --refine-passes N).
    \\  --scale-tune: then refit each row's scales jointly, codes fixed (kept where lower).
    \\  --gptaq: down from the quantized gate_up's outputs, original targets (judged on a
    \\  held-back quarter of each expert's tokens; kept where lower).
    \\  --balance M: walk M x --tokens, each expert capped at twice its mean share of
    \\  --tokens (at least hidden_size), so rare experts see more tokens (walk time x M).
    \\  --alloc: each layer's formats, a `zn alloc` plan or "GU,DN" (bp2|bp3|q4|q8|tcq3|q6|q8s) for all
    \\  (tcq3: the 3-bit trellis of docs/30, GPTQ only; --refine and --scale-tune skip it).
    \\  --layers A-B: only layers A..B (0-based, both included) of --out. The file is kept
    \\  between runs (a failed chunk does not delete it) and --out.progress records the plan
    \\  and the layers done, so rerunning a chunk or starting the next one resumes. Run them
    \\  in order with the same options; a rerun redoes at most the chunk. The header is written
    \\  only once every layer is recorded done: until then the loader refuses the file.
    \\  --errors: every format's held-out error per layer, for `zn alloc` (alone: no file).
    \\  --awq: AWQ input scaling of each expert's down_proj, folded into its up rows.
    \\  --autoround: sign-gradient rounding instead of GPTQ: on each matrix's Hessian
    \\  (matrix), on the expert's output (expert), or that from GPTQ's codes (gptq).
    \\  --probe LAYER --methods LIST|all: held-out error of whole experts, comma list of
    \\  gptq,refine,gptaq,awq,ar-matrix,ar,ar-gptq,awq-ar-gptq.
    \\  --stream DIR (default): streamed Hessians, peak RAM independent of --tokens,
    \\  resumable per-layer checkpoint under DIR; --no-stream: the in-memory walk.
    \\  --gptaq/--awq/--autoround/--errors/--probe always use the in-memory walk.
    \\
;

pub fn wants(args: []const []const u8) bool {
    for (args) |a| if (std.mem.eql(u8, a, "--gptq") or std.mem.eql(u8, a, "--probe")) return true;
    return false;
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
    var dir: ?[]const u8 = null;
    var path: ?[]const u8 = null;
    var probe: ?usize = null;
    var bitplane = false;
    var gu: ?engine.qmat.Format = null;
    var dn: ?engine.qmat.Format = null;
    var texts: std.ArrayList([]const u8) = .empty;
    var tokens: usize = 4096;
    var samples: usize = 16;
    var down_bits: std.ArrayList(u8) = .empty;
    var threads: usize = @max(1, (std.Thread.getCpuCount() catch 2) / 2);
    var gpu_spec: gpu_opt.Spec = .{};
    var o: gl.Options = .{ .release = true };
    var alloc: ?[]const u8 = null;
    var errors: ?[]const u8 = null;
    var balance: usize = 1;
    var rest: std.ArrayList([]const u8) = .empty;
    var alt = false;
    var stream_on = true;
    var stream_dir_arg: ?[]const u8 = null;
    const Method = engine.xtune_probe.Method;
    var methods: std.ArrayList(Method) = .empty;
    for (args) |a| {
        if (std.mem.eql(u8, a, "--bitplane")) bitplane = true else if (std.mem.eql(u8, a, "--formats")) alt = true else if (std.mem.eql(u8, a, "--rotate")) {
            o.rot_seed = engine.rot.default_seed;
        } else if (std.mem.eql(u8, a, "--scale-tune")) {
            o.scale_tune = true;
        } else if (std.mem.eql(u8, a, "--gptaq")) {
            o.gptaq = true;
        } else if (std.mem.eql(u8, a, "--awq")) {
            o.awq = true;
        } else if (std.mem.eql(u8, a, "--refine")) {
            if (o.refine == 0) o.refine = 2;
        } else if (std.mem.eql(u8, a, "--no-stream")) {
            stream_on = false;
        } else if (!std.mem.eql(u8, a, "--gptq")) try rest.append(arena, a);
    }
    const argv = rest.items;
    var i: usize = 0;
    while (i + 1 < argv.len) : (i += 2) {
        const a = argv[i];
        const v = argv[i + 1];
        const eq = struct {
            fn f(x: []const u8, y: []const u8) bool {
                return std.mem.eql(u8, x, y);
            }
        }.f;
        if (eq(a, "--model")) dir = v else if (eq(a, "--out")) path = v else if (eq(a, "--text")) {
            try texts.append(arena, v);
        } else if (eq(a, "--probe")) {
            probe = std.fmt.parseInt(usize, v, 10) catch return bad(out);
        } else if (eq(a, "--gate-up")) {
            gu = load.parseFormat(v) orelse return bad(out);
        } else if (eq(a, "--down")) {
            dn = load.parseFormat(v) orelse return bad(out);
        } else if (eq(a, "--tokens")) {
            tokens = std.fmt.parseInt(usize, v, 10) catch return bad(out);
        } else if (eq(a, "--samples")) {
            samples = std.fmt.parseInt(usize, v, 10) catch return bad(out);
        } else if (eq(a, "--down-bits")) {
            var it = std.mem.splitScalar(u8, v, ',');
            while (it.next()) |b| {
                const bits = std.fmt.parseInt(u8, b, 10) catch return bad(out);
                if (bits < 2 or bits > 8 or down_bits.items.len == 4) return bad(out);
                try down_bits.append(arena, bits);
            }
        } else if (eq(a, "--threads")) {
            threads = @max(1, std.fmt.parseInt(usize, v, 10) catch return bad(out));
        } else if (eq(a, "--gpu")) {
            gpu_spec = gpu_opt.Spec.parse(v) orelse return bad(out);
        } else if (eq(a, "--damp")) {
            o.damp = std.fmt.parseFloat(f32, v) catch return bad(out);
        } else if (eq(a, "--prior")) {
            o.prior = std.fmt.parseFloat(f32, v) catch return bad(out);
        } else if (eq(a, "--refine-passes")) {
            o.refine = std.fmt.parseInt(u8, v, 10) catch return bad(out);
        } else if (eq(a, "--min-tokens")) {
            o.min_tokens = std.fmt.parseInt(usize, v, 10) catch return bad(out);
        } else if (eq(a, "--autoround")) {
            o.round = if (eq(v, "matrix")) .ar_matrix else if (eq(v, "expert")) .ar else if (eq(v, "gptq")) .ar_gptq else return bad(out);
        } else if (eq(a, "--iters")) {
            o.iters = std.fmt.parseInt(u16, v, 10) catch return bad(out);
            if (o.iters == 0) return bad(out);
        } else if (eq(a, "--batch")) {
            o.batch = std.fmt.parseInt(u16, v, 10) catch return bad(out);
            if (o.batch == 0) return bad(out);
        } else if (eq(a, "--methods")) {
            if (eq(v, "all")) {
                try methods.appendSlice(arena, std.enums.values(Method));
            } else {
                var it = std.mem.splitScalar(u8, v, ',');
                while (it.next()) |name| try methods.append(arena, std.meta.stringToEnum(Method, name) orelse return bad(out));
            }
            if (methods.items.len > std.enums.values(Method).len) return bad(out); // the method arrays hold one of each
        } else if (eq(a, "--balance")) {
            balance = std.fmt.parseInt(usize, v, 10) catch return bad(out);
        } else if (eq(a, "--alloc")) {
            alloc = v;
        } else if (eq(a, "--layers")) {
            o.layers = parseLayers(v) orelse return bad(out);
        } else if (eq(a, "--errors")) {
            errors = v;
        } else if (eq(a, "--stream")) {
            stream_dir_arg = v;
        } else if (eq(a, "--err-samples")) {
            o.err_samples = @max(1, std.fmt.parseInt(usize, v, 10) catch return bad(out));
        } else return badFlag(out, a);
    }
    const errs_only = errors != null and path == null and probe == null;
    if (i != argv.len or dir == null or texts.items.len == 0 or (!errs_only and (path == null) == (probe == null))) return bad(out);
    if (o.layers != null and (path == null or probe != null or errors != null)) return bad(out);
    if ((alloc != null or errors != null) and (!bitplane or probe != null)) return bad(out);
    if (path != null and !bitplane and (gu == null or dn == null)) return bad(out);
    if (o.rot_seed != null and !bitplane and probe == null) return bad(out);
    if (alt and (probe == null or (down_bits.items.len > 0 and !std.mem.allEqual(u8, down_bits.items, 4)))) return bad(out);
    // the method probe is 3/4-bit only; the error tables measure plain GPTQ
    if (methods.items.len > 0 and (probe == null or alt or down_bits.items.len > 0)) return bad(out);
    if (gl.whole(o) and (errors != null or (probe != null and methods.items.len == 0))) return bad(out);
    if (down_bits.items.len == 0) try down_bits.append(arena, 4);

    var ckpt: engine.Checkpoint = undefined;
    load.ple_exact = true; // calibration sees the exact PLE rows
    var model = load.model(io, gpa, arena, dir.?, &ckpt, out) catch return fail(out);
    defer ckpt.deinit();
    defer model.deinit();
    load.needRaw(&ckpt, "quant", out) catch return fail(out);
    if (probe) |li| if (li >= model.layers.len) return bad(out);
    if (o.layers) |r| if (r[1] > model.layers.len) return bad(out);
    const tok_json = load.readFirst(io, arena, dir.?, &.{ "tokenizer.json", "tokenizer-compat/tokenizer.json" }) orelse return fail(out);
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(arena, tok_json);
    if (balance == 0 or balance > 16) return bad(out);
    // --balance M: M times the tokens, each expert capped at twice its mean share of --tokens
    const ids = try @import("texts.zig").load(io, arena, &tok, texts.items, tokens * balance, "quant", out) orelse return fail(out);
    // (at least hidden_size rows: gate_up's H keeps full rank for the busy experts)
    if (balance > 1) o.cap = @max(2 * tokens * model.cfg.top_k / model.cfg.num_experts, model.cfg.hidden_size);
    const n = ids.len;
    if (n == 0) {
        try out.writeAll("zn quant: no calibration tokens (an empty --text or --tokens 0): every expert would be plain rounding\n");
        return fail(out);
    }
    for (ids) |t| if (t >= model.cfg.vocab_size) {
        try out.print("zn quant: the tokenizer gives id {d}, past the model's {d} embedding rows\n", .{ t, model.cfg.vocab_size });
        return fail(out);
    };
    // the probe reaches rot.fwht without the bitplane layout's check below
    if (o.rot_seed != null and !(engine.rot.ok(model.cfg.hidden_size) and engine.rot.ok(model.cfg.moe_inter))) {
        try out.writeAll("zn quant: --rotate needs hidden and expert sizes that are powers of two\n");
        return fail(out);
    }

    var st = try engine.State.init(gpa, &model);
    defer st.deinit();
    const pool = try engine.Pool.create(gpa, io, threads);
    defer pool.destroy();
    st.pool = pool;
    st.prefetch = true;
    st.bf16_experts = true;
    const gpu = gpu_opt.setup(gpa, &model, gpu_spec, out) catch return fail(out);
    defer if (gpu) |g| g.deinit();
    st.gpu = gpu;
    // the walk's trunk on the GPU when all of it is resident (ZINC_NO_DEVWALK=1: the CPU)
    const dev = if (libc.getenv("ZINC_NO_DEVWALK") == null) gpu_opt.devstep(gpa, gpu, &model, out) else null;
    defer if (dev) |d| d.deinit();
    o.dev = dev;
    const t0 = std.Io.Timestamp.now(io, .awake);
    if (probe) |li| {
        if (o.rot_seed != null and !(engine.rot.ok(model.cfg.hidden_size) and engine.rot.ok(model.cfg.moe_inter))) {
            try out.writeAll("zn quant: --rotate needs hidden and expert sizes that are powers of two\n");
            return fail(out);
        }
        try out.print("zn quant: probe layer {d} over {d} tokens\n", .{ li, n });
        try out.flush();
        if (methods.items.len > 0)
            try engine.xtune_probe.run(gpa, pool, &model, &st, ids, li, o, methods.items, samples, out)
        else
            try engine.gptq_probe.run(gpa, pool, &model, &st, ids, li, o, alt, samples, down_bits.items, out);
        try out.print("{d:.0}s\n", .{secs(io, t0)});
        try out.flush();
        return 0;
    }
    const c = &model.cfg;
    var lay = engine.bpx.Layout.forModel(&model);
    if (alloc) |spec| lay.plan = load.plan(io, arena, spec, lay.layers, lay.experts, out) catch return fail(out);
    const target: gl.Target = if (bitplane) .{ .bpx = lay } else .{ .xfile = engine.xfile.Layout.forModel(&model, gu.?, dn.?) };
    const bytes = switch (target) {
        .bpx => |l| blk: {
            if (!l.ok()) {
                try out.writeAll("zn quant: --bitplane needs hidden and expert sizes that are multiples of 128\n");
                return fail(out);
            }
            if (!gl.tableFits(target)) {
                try out.writeAll("zn quant: a per-expert --alloc plan fits only models with layers x experts <= 2048 (its kind table is limited to 4 KiB)\n");
                return fail(out);
            }
            if (o.rot_seed != null and !(engine.rot.ok(l.hidden) and engine.rot.ok(l.inter))) {
                try out.writeAll("zn quant: --rotate needs hidden and expert sizes that are powers of two\n");
                return fail(out);
            }
            break :blk l.fileBytes();
        },
        .xfile => |l| l.fileBytes(),
    };
    // RAM: streams, the layer's routed inputs and activations, its output, 8 expert workers
    const ram = n * c.hidden_size * c.hc_count * 4 + n * (c.top_k * (c.hidden_size + c.moe_inter) + c.hidden_size) * 4;
    // a --layers chunk keeps the in-memory walk: the streamed one writes every layer and the header
    const use_stream = stream_on and o.layers == null and probe == null and errors == null and !o.gptaq and !gl.whole(o) and !lay.plan.trellis(model.cfg.numLayers(), c.num_experts); // tcq3 needs the in-memory collector
    if (use_stream) {
        const sdir = stream_dir_arg orelse blk: {
            const d = try std.fmt.allocPrint(arena, "{s}.gptq-stream", .{path.?});
            break :blk d;
        };
        o.stream_dir = sdir;
    }
    const ram_stream = streamRam(c, threads);
    var table: engine.xerr.Table = .{ .layers = lay.layers, .experts = lay.experts, .hidden = lay.hidden, .inter = lay.inter, .rotated = o.rot_seed != null, .samples = o.err_samples, .per_expert = try arena.alloc(engine.xerr.PerExpert, lay.layers * lay.experts), .rows = try arena.alloc(engine.xerr.Row, lay.layers) };
    if (errors != null) o.errors = &table;
    if (errs_only) {
        try out.print("zn quant: held-out error of every expert format over {d} tokens, {d} experts a layer -> {s}\n", .{ n, o.err_samples, errors.? });
        try out.flush();
        o.write = false;
        var none: struct {
            pub fn put(_: *@This(), _: usize, _: []const u8) !void {}
        } = .{};
        _ = try gl.fill(gpa, pool, &model, &st, ids, o, target, &none, out);
        try engine.xerr.write(io, errors.?, &table);
        try out.print("done in {d:.0}s\n", .{secs(io, t0)});
        try out.flush();
        return 0;
    }
    try out.print("zn quant: GPTQ experts{s}{s}{s} over {d} tokens: {d:.2} GiB -> {s} ({s})\n", .{ if (bitplane) " (bitplane)" else "", if (o.rot_seed != null) " (rotated)" else "", if (o.awq) " (AWQ)" else if (o.round != .gptq) " (AutoRound)" else if (o.refine > 0) " (refined)" else "", n, @as(f64, @floatFromInt(bytes)) / (1 << 30), path.?, if (use_stream) try std.fmt.allocPrint(arena, "~{d:.1} GiB streamed, checkpoint {s}", .{ @as(f64, @floatFromInt(ram_stream)) / (1 << 30), o.stream_dir.? }) else try std.fmt.allocPrint(arena, "~{d:.1} GiB of activations", .{@as(f64, @floatFromInt(ram)) / (1 << 30)}) });
    try out.flush();
    const cwd = std.Io.Dir.cwd();
    const chunked = o.layers != null;
    var first = if (o.layers) |r| r[0] else 0;
    const last = if (o.layers) |r| r[1] else model.layers.len;
    var progress: ?Progress = null;
    var head: [gl.header_max]u8 = undefined;
    var want: []const u8 = ""; // this run's header: the plan a record names, the file's once finished
    var tmp: ?[]const u8 = null;
    var f: std.Io.File = undefined;
    if (chunked) {
        want = gl.header(o, target, engine.xfile.fingerprint(&model), &head);
        // a chunk writes into the file itself (the checkpoint), not a temp renamed at the end
        var made = false;
        f = cwd.openFile(io, path.?, .{ .mode = .read_write }) catch |err| switch (err) {
            error.FileNotFound => blk: {
                made = true;
                const nf = try cwd.createFile(io, path.?, .{ .truncate = true, .read = true });
                try nf.setLength(io, bytes);
                break :blk nf;
            },
            else => return err,
        };
        var finished = false;
        if (!made) {
            if ((try f.stat(io)).size != bytes) {
                f.close(io);
                try out.writeAll("zn quant: --layers resumes a file of the same layout (its size differs)\n");
                return fail(out);
            }
            // a finished file has its header: the plan and the rotation are this run's
            var have: [gl.header_max]u8 = @splat(0);
            _ = try f.readPositionalAll(io, have[0..want.len], 0);
            finished = std.mem.indexOfNone(u8, have[0..want.len], &.{0}) != null;
            if (finished and !std.mem.eql(u8, have[0..want.len], want)) {
                f.close(io);
                try out.writeAll("zn quant: --out was built with another --alloc plan or rotation (its header differs); remove it and its .progress file\n");
                return fail(out);
            }
        }
        const ppath = try std.fmt.allocPrint(arena, "{s}.progress", .{path.?});
        progress = .{ .path = ppath, .gpa = gpa, .plan = want, .done = try arena.alloc(bool, model.layers.len) };
        const p = &progress.?;
        @memset(p.done, false);
        if (made) {
            // a new file starts a new record: one left by the previous --out would name layers
            // that are not in this file
            try p.save(io);
        } else {
            // the record says which layers are on disk and the plan they were written with
            if (!std.mem.eql(u8, try readProgress(io, arena, ppath, p.done), want)) {
                f.close(io);
                try out.writeAll("zn quant: --out has no .progress file naming this plan (missing, another --alloc plan or rotation, or an older build); remove it and its .progress file\n");
                return fail(out);
            }
            if (finished and !p.allDone()) {
                f.close(io);
                try out.writeAll("zn quant: --out has its header but its .progress file does not list every layer (an older build wrote it after a chunk); remove it and its .progress file\n");
                return fail(out);
            }
        }
        const done = p.done;
        // the first layer of this chunk not done yet (a rerun never skips an undone layer)
        const lo0 = first;
        while (first < last and done[first]) first += 1;
        o.layers = .{ first, last };
        if (first == last) {
            try out.print("zn quant: layers {d}-{d} already done\n", .{ lo0, last -| 1 });
        } else {
            try out.print("zn quant: layers {d}-{d} of {d}{s}\n", .{ first, last - 1, model.layers.len, if (made) "" else " (resuming)" });
        }
        try out.flush();
    } else {
        tmp = try std.fmt.allocPrint(arena, "{s}.new", .{path.?});
        f = try cwd.createFile(io, tmp.?, .{ .truncate = true });
        try shutdown.install();
        shutdown.temp(tmp.?);
    }
    defer if (!chunked) {
        shutdown.temp(null);
        shutdown.uninstall();
    };
    var ok = false;
    defer if (!ok) {
        if (tmp) |t| cwd.deleteFile(io, t) catch {};
    };
    defer f.close(io);
    const Sink = struct {
        f: std.Io.File,
        io: std.Io,
        out: *std.Io.Writer,
        t0: std.Io.Timestamp,
        layers: usize,
        first: usize,
        progress: ?*Progress,
        done: usize = 0,
        pub fn put(s: *@This(), at: usize, data: []const u8) !void {
            try s.f.writePositionalAll(s.io, data, at);
            if (s.done == s.layers) return; // the header of a run without --layers, written last
            try s.f.sync(s.io); // a done layer is on disk before it is recorded
            s.done += 1; // one put a layer: progress and time left
            if (s.progress) |p| {
                p.done[s.first + s.done - 1] = true;
                try p.save(s.io);
            }
            const t = secs(s.io, s.t0);
            const left = t / @as(f64, @floatFromInt(s.done)) * @as(f64, @floatFromInt(s.layers - s.done));
            try s.out.print("[{d}/{d}] {d:.0}s, about {d:.0} min left\n", .{ s.done, s.layers, t, @ceil(left / 60) });
        }
    };
    var sink: Sink = .{ .f = f, .io = io, .out = out, .t0 = std.Io.Timestamp.now(io, .awake), .layers = last - first, .first = first, .progress = if (progress) |*p| p else null };
    // a full-size file even if a layer's tail bytes stay zero
    try f.setLength(io, bytes);
    const tot = try gl.fill(gpa, pool, &model, &st, ids, o, target, &sink, out);
    // the header, the last thing written and only once the record lists every layer: the
    // loader refuses a file without it
    if (progress) |*p| _ = try p.finish(io, f, want);
    if (errors) |e| try engine.xerr.write(io, e, &table);
    try f.sync(io);
    if (tmp) |t| try cwd.rename(t, cwd, path.?, io);
    ok = true;
    try out.print("done in {d:.0}s (walk {d:.0}s, quantizing {d:.0}s): relative output error gate_up {e:.3}, down {e:.3} (calibration tokens)\n", .{ secs(io, t0), @as(f64, @floatFromInt(tot.walk_ns)) / 1e9, @as(f64, @floatFromInt(tot.quant_ns)) / 1e9, tot.gate_up.rel(), tot.down.rel() });
    try out.flush();
    return 0;
}

fn streamRam(c: *const engine.Config, threads: usize) u64 {
    // 65536 spilled-walk head (in RAM; past it the streams spill under --stream DIR)
    // + per-expert Grams [E][H^2 + I^2] + layer average + a bounded 256-row flush
    // scratch, workers' weight/codes/quant buffers, and chunk/state scratch. The
    // streamed peak does not grow with --tokens; the spill file on disk does
    // (~32 KiB/token on the real model: H*hc*4 B, docs/04). Modelled, not measured.
    const head: u64 = 65536 * c.hidden_size * c.hc_count * 4;
    const grams: u64 = @intCast(c.num_experts * (c.hidden_size * c.hidden_size + c.moe_inter * c.moe_inter) * 4);
    const worker: u64 = @intCast(@min(threads, 8) * (8 * c.moe_inter * c.hidden_size * 4 + 4 * c.hidden_size * c.moe_inter));
    return head + grams + c.hidden_size * c.hidden_size * 4 + worker + c.hidden_size * c.hc_count * 1024 + 256 * (c.hidden_size + c.moe_inter) * 4;
}

fn secs(io: std.Io, t0: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e9;
}

/// `A-B` (0-based, both ends included) as the half-open [A, B + 1).
pub fn parseLayers(v: []const u8) ?[2]usize {
    var it = std.mem.splitScalar(u8, v, '-');
    const a = std.fmt.parseInt(usize, it.first(), 10) catch return null;
    const b = std.fmt.parseInt(usize, it.next() orelse return null, 10) catch return null;
    if (it.next() != null or b < a or b == std.math.maxInt(usize)) return null;
    return .{ a, b + 1 };
}

/// Which layers of --out are done, and the plan they were written with: this build's header
/// bytes in hex on the first line, then one layer index a line, rewritten after each layer.
const Progress = struct {
    path: []const u8,
    gpa: std.mem.Allocator,
    /// The file's header once finished: its plan, rotation, weight fingerprint and shape.
    plan: []const u8,
    done: []bool,

    fn allDone(p: *const Progress) bool {
        return std.mem.allEqual(bool, p.done, true);
    }

    /// A new file replaces the old one (a torn write would turn "12" into a done layer 1).
    fn save(p: *const Progress, io: std.Io) !void {
        var w: std.Io.Writer.Allocating = .init(p.gpa);
        defer w.deinit();
        try w.writer.writeAll("plan ");
        for (p.plan) |b| try w.writer.print("{x:0>2}", .{b});
        for (p.done, 0..) |d, li| if (d) try w.writer.print("\n{d}", .{li});
        const tmp = try std.fmt.allocPrint(p.gpa, "{s}.tmp", .{p.path});
        defer p.gpa.free(tmp);
        const cwd = std.Io.Dir.cwd();
        try cwd.writeFile(io, .{ .sub_path = tmp, .data = w.written() });
        try cwd.rename(tmp, cwd, p.path, io);
    }

    /// The header, the last thing written to --out and only once every layer is recorded: a
    /// file without it is an unfinished build, which the loader refuses. Whether it was written.
    fn finish(p: *const Progress, io: std.Io, f: std.Io.File, header: []const u8) !bool {
        if (!p.allDone()) return false;
        try f.writePositionalAll(io, header, 0);
        return true;
    }
};

/// The record at `path`: the plan it names (its header bytes; empty without a record or
/// without a plan line, a build before the plan was recorded) and the layers it lists into `done`.
fn readProgress(io: std.Io, arena: std.mem.Allocator, path: []const u8, done: []bool) ![]const u8 {
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(1 << 20)) catch |err| switch (err) {
        error.FileNotFound => return "",
        else => return err,
    };
    var it = std.mem.splitScalar(u8, text, '\n');
    const first = it.first();
    if (!std.mem.startsWith(u8, first, "plan ")) return "";
    while (it.next()) |line| {
        const li = std.fmt.parseInt(usize, line, 10) catch continue;
        if (li < done.len) done[li] = true;
    }
    const hex = first["plan ".len..];
    return std.fmt.hexToBytes(try arena.alloc(u8, hex.len / 2), hex) catch "";
}

test "--layers parses A-B as a half-open range" {
    try std.testing.expectEqual(@as(?[2]usize, .{ 0, 1 }), parseLayers("0-0"));
    try std.testing.expectEqual(@as(?[2]usize, .{ 5, 10 }), parseLayers("5-9"));
    try std.testing.expectEqual(@as(?[2]usize, null), parseLayers("9-5"));
    try std.testing.expectEqual(@as(?[2]usize, null), parseLayers("1"));
    try std.testing.expectEqual(@as(?[2]usize, null), parseLayers("1-2-3"));
    try std.testing.expectEqual(@as(?[2]usize, null), parseLayers("x-2"));
    try std.testing.expectEqual(@as(?[2]usize, null), parseLayers("0-18446744073709551615"));
}

test "progress file: the plan and the layers done, saved after each layer, read back; missing means nothing done" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var b: [128]u8 = undefined;
    const path = try std.fmt.bufPrint(&b, ".zig-cache/tmp/{s}/experts.q4x.progress", .{tmp.sub_path});
    const plan = "Q4ZX"; // stands in for the header bytes a real record holds
    var p: Progress = .{ .path = path, .gpa = std.testing.allocator, .plan = plan, .done = try arena.alloc(bool, 40) };
    @memset(p.done, false);
    const done = try arena.alloc(bool, 40);
    @memset(done, false);
    try std.testing.expectError(error.FileNotFound, readProgressText(io, arena, path));
    try std.testing.expectEqualStrings("", try readProgress(io, arena, path, done));
    try std.testing.expect(std.mem.allEqual(bool, done, false));

    p.done[0] = true;
    try p.save(io);
    try std.testing.expectEqualStrings("plan 51345a58\n0", try readProgressText(io, arena, path));
    p.done[1] = true;
    try p.save(io); // overwrites, no temporary left behind
    try std.testing.expectEqualStrings("plan 51345a58\n0\n1", try readProgressText(io, arena, path));
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().openFile(io, try std.fmt.allocPrint(arena, "{s}.tmp", .{path}), .{}));
    p.done[39] = true;
    try p.save(io);
    try std.testing.expectEqualStrings(plan, try readProgress(io, arena, path, done));
    for (done, 0..) |d, li| try std.testing.expectEqual(d, li == 0 or li == 1 or li == 39);
    try std.testing.expect(!p.allDone());
    // indices out of range and junk are ignored
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = "plan 51345a58\n0\nx\n999\n" });
    @memset(done, false);
    try std.testing.expectEqualStrings(plan, try readProgress(io, arena, path, done));
    try std.testing.expect(done[0] and !done[1]);
    // a record that names no plan (a build before the plan was recorded) says nothing
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = "0\n1\n" });
    @memset(done, false);
    try std.testing.expectEqualStrings("", try readProgress(io, arena, path, done));
    try std.testing.expect(std.mem.allEqual(bool, done, false));
}

test "a chunked file gets its header only once its record lists every layer: the loader refuses it until then" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(gpa, &ckpt, engine.testdata.config);
    defer model.deinit();
    const fmt: engine.qmat.Format = .{ .bits = 3, .levels = 8 };
    const l = engine.xfile.Layout.forModel(&model, fmt, fmt);
    var hbuf: [gl.header_max]u8 = undefined;
    const head = gl.header(.{}, .{ .xfile = l }, engine.xfile.fingerprint(&model), &hbuf);
    const n = model.layers.len;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var b: [128]u8 = undefined;
    const path = try std.fmt.bufPrint(&b, ".zig-cache/tmp/{s}/experts.q4x", .{tmp.sub_path});
    const f = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true, .read = true });
    defer f.close(io);
    try f.setLength(io, l.fileBytes()); // full size from the start: the layers' room
    const bytes = try arena.alloc(u8, l.fileBytes());
    var p: Progress = .{ .path = try std.fmt.allocPrint(arena, "{s}.progress", .{path}), .gpa = gpa, .plan = head, .done = try arena.alloc(bool, n) };
    @memset(p.done, false);
    try p.save(io);
    // a layer at a time: each is on disk and recorded, but the header waits for the last
    for (0..n) |li| {
        p.done[li] = true;
        try p.save(io);
        const last = li == n - 1;
        try std.testing.expectEqual(last, try p.finish(io, f, head));
        @memset(bytes, 0);
        _ = try f.readPositionalAll(io, bytes, 0);
        if (!last) {
            try std.testing.expect(std.mem.allEqual(u8, bytes[0..head.len], 0));
            try std.testing.expectError(error.BadExpertsFile, engine.xfile.attach(&model, bytes));
        }
    }
    try std.testing.expectEqualSlices(u8, head, bytes[0..head.len]);
    _ = try engine.xfile.attach(&model, bytes);
    // a resumed run finds every layer recorded
    const done = try arena.alloc(bool, n);
    @memset(done, false);
    try std.testing.expectEqualStrings(head, try readProgress(io, arena, p.path, done));
    try std.testing.expect(std.mem.allEqual(bool, done, true));
}

fn readProgressText(io: std.Io, arena: std.mem.Allocator, path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(1 << 20));
}

fn bad(out: *std.Io.Writer) !u8 {
    try out.writeAll(usage);
    try out.flush();
    return 1;
}

fn badFlag(out: *std.Io.Writer, flag: []const u8) !u8 {
    return @import("cli_io.zig").badFlag(out, "quant", flag, usage);
}

fn fail(out: *std.Io.Writer) !u8 {
    try out.flush();
    return 4;
}

test "quant gptq: --methods all after another --methods is a usage error, not an overflow" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var ar = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer ar.deinit();
    const args = [_][]const u8{ "--gptq", "--model", "m", "--text", "t", "--probe", "0", "--methods", "all", "--methods", "gptq" };
    try std.testing.expectEqual(@as(u8, 1), try run(std.testing.io, std.testing.allocator, ar.allocator(), &args, &out.writer));
}
