//! `zn ple-extract`: write the PLE n-gram table once to an uncompressed file in
//! ~/.zinc/cache/ple, which the loader then reads instead of the checkpoint's
//! zstd-compressed copy. The checkpoint is not touched.
const std = @import("std");
const vmem = @import("../sys/vmem.zig");
const libc = @import("../sys/pc.zig").c;
const shutdown = @import("../sys/shutdown.zig");
const config = @import("../config.zig");
const engine = @import("../engine/model.zig");
const load = @import("load.zig");
const bpe = @import("../tok/bpe.zig");
const ple = @import("../engine/ple.zig");
const pf = @import("../engine/ple_file.zig");
const px = @import("../engine/ple_extract.zig");
const po = @import("../engine/ple_out.zig");
const hot_zig = @import("../engine/ple_hot.zig");
const rowq = @import("../quant/rowq.zig");
const calib_text = @import("setup_steps.zig").calib_text;

const usage =
    \\usage: zn ple-extract [--model DIR] [--format q8|bf16|q8g128|q4] [--from FILE.bf16]
    \\                      [--hot N] [--hot-text FILE] [--rows N] [--out FILE]
    \\  q8 (default): int8 rows, 32-value groups; the --hot N rows --hot-text reads most
    \\  stay BF16 (default 1% of rows, ~/.zinc/calib.txt; 0: none; needs the model dir)
    \\  --from: convert a BF16 extract, not the checkpoint's table
    \\  --rows N: only the first N rows (a test; the loader never uses a partial file)
    \\  A stopped run resumes where it was.
    \\
;

pub fn run(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    defer out.flush() catch {};
    const home = std.mem.span(libc.getenv("HOME") orelse "/tmp");
    var dir: []const u8 = try std.fmt.allocPrint(arena, "{s}/{s}/models/raw", .{ home, config.dataDirName(io, home) });
    var codec: ?rowq.Codec = .q8g32;
    var limit: ?usize = null;
    var hot_max: ?usize = null;
    var out_path: ?[]const u8 = null;
    var from: ?[]const u8 = null;
    var hot_text: ?[]const u8 = null;
    var i: usize = 0;
    while (i + 1 < args.len) : (i += 2) {
        const a = args[i];
        const v = args[i + 1];
        if (std.mem.eql(u8, a, "--model")) dir = v else if (std.mem.eql(u8, a, "--out")) out_path = v else if (std.mem.eql(u8, a, "--from")) from = v else if (std.mem.eql(u8, a, "--hot-text")) hot_text = v else if (std.mem.eql(u8, a, "--rows")) {
            limit = std.fmt.parseInt(usize, v, 10) catch return bad(out);
        } else if (std.mem.eql(u8, a, "--hot")) {
            hot_max = std.fmt.parseInt(usize, v, 10) catch return bad(out);
        } else if (std.mem.eql(u8, a, "--format") or std.mem.eql(u8, a, "--codec")) {
            codec = if (std.mem.eql(u8, v, "bf16")) null else rowq.Codec.parse(v) orelse return bad(out);
        } else return badFlag(out, a);
    }
    if (i != args.len) return badFlagFromArgs(out, args);

    // the checkpoint's own table: not load.model, which would point it at an extract
    var ckpt = load.open(io, gpa, dir) catch |e| blk: {
        if (from == null) return e;
        try out.print("zn ple-extract: no model in {s} ({s}): no hot rows, no fingerprint check\n", .{ dir, @errorName(e) });
        break :blk null;
    };
    defer if (ckpt) |*c| c.deinit();
    var model: ?engine.Model = null;
    if (ckpt) |*c| {
        const cfg = load.modelFile(io, arena, dir, c, &.{"config.json"}) orelse return error.FileNotFound;
        model = try engine.Model.init(gpa, c, cfg);
    }
    defer if (model) |*m| m.deinit();
    const p: ?*ple.Ple = if (model) |*m| for (m.layers) |*l| {
        if (l.ple) |*q| break q;
    } else null else null;
    if (model != null and p == null) {
        try out.writeAll("zn ple-extract: the model has no PLE layer\n");
        return 1;
    }

    var src: px.Src = undefined;
    var fp: u64 = undefined;
    if (from) |f| {
        const s = po.bf16Src(arena, try mapFile(io, f)) catch |e| {
            try out.print("zn ple-extract: {s}: {s} (a complete BF16 extract?)\n", .{ f, @errorName(e) });
            return 1;
        };
        src = s.src;
        fp = s.h.fingerprint;
        if (p) |q| if (q.shards.len != 0 and pf.fingerprint(q) != fp) {
            try out.print("zn ple-extract: {s} is for another checkpoint than {s}\n", .{ f, dir });
            return 1;
        };
    } else {
        if (p.?.tables.len != 0) {
            try out.writeAll("zn ple-extract: the PLE rows are already a package's row tables\n");
            return 1;
        }
        src = px.Src.of(p.?);
        fp = pf.fingerprint(p.?);
    }
    const total = src.shards.len * src.rows_per_shard;
    const rows = @min(total, limit orelse total);
    var hot: []const u32 = &.{};
    const n_hot = hot_max orelse total / 100;
    if (codec != null and p != null and n_hot > 0) {
        hot = try hotRows(io, gpa, arena, dir, &ckpt.?, &model.?.cfg, p.?, hot_text, home, n_hot, out);
    }
    defer gpa.free(hot);
    const h = px.headerFor(src, fp, codec, hot);

    const ple_dir = try load.pleDir(io, arena);
    var final = out_path orelse try pf.path(arena, ple_dir, fp, codec);
    if (rows < total and out_path == null) final = try std.fmt.allocPrint(arena, "{s}.partial", .{final});
    const cwd = std.Io.Dir.cwd();
    if (rows == total and out_path == null) if (cwd.access(io, final, .{})) {
        try out.print("zn ple-extract: {s} is there already\n", .{final});
        return 0;
    } else |_| {};
    const parent = std.fs.path.dirname(final) orelse ".";
    try cwd.createDirPath(io, parent);
    {
        const d = try cwd.openDir(io, parent, .{ .iterate = true }); // a real fd (ioctl)
        defer d.close(io);
        if (std.mem.eql(u8, parent, ple_dir)) _ = px.noCompress(d.handle); // new files inherit it
    }

    const need = pf.header_size + rows * h.row_bytes + h.n_hot * 2 * h.row_dim;
    const free = px.freeBytes(try arena.dupeSentinel(u8, parent, 0)) orelse 0;
    if (free < need + (4 << 30)) {
        try out.print("zn ple-extract: needs {d:.1} GiB + 4 GiB spare, {d:.1} GiB free in {s}\n", .{ gib(need), gib(free), parent });
        return 2;
    }
    try out.print("zn ple-extract: {d} of {d} rows as {s}, {d} hot rows BF16, {d:.2} GiB -> {s}\n", .{ rows, total, pf.codecName(codec), hot.len, gib(need), final });
    try out.flush();
    const t0 = std.Io.Clock.awake.now(io);
    progress_total = rows;
    // Ctrl+C stops at a chunk; `.new` keeps what is done (not a shutdown.temp: it resumes)
    try shutdown.install();
    defer shutdown.uninstall();
    const resumed = po.toFile(io, src, h, final, rows, .{ .hot = hot, .progress = &progress }) catch |e| {
        try out.print("zn ple-extract: {s} (run it again to resume)\n", .{@errorName(e)});
        if (e == error.Interrupted) return e;
        return 1;
    };
    const s = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
    if (resumed != 0) try out.print("zn ple-extract: resumed at row {d}\n", .{resumed});
    try out.print("zn ple-extract: done in {d:.0} s\n", .{s});
    try out.flush();
    return 0;
}

/// The rows the calibration text reads most, at most n.
fn hotRows(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, dir: []const u8, ckpt: *engine.Checkpoint, c: *const engine.Config, p: *const ple.Ple, text_path: ?[]const u8, home: []const u8, n: usize, out: *std.Io.Writer) ![]u32 {
    const cwd = std.Io.Dir.cwd();
    const dflt = try std.fmt.allocPrint(arena, "{s}/{s}/calib.txt", .{ home, config.dataDirName(io, home) });
    const name = text_path orelse dflt;
    const text = cwd.readFileAlloc(io, name, arena, .limited(256 << 20)) catch |e| blk: {
        if (text_path != null) return e;
        break :blk calib_text;
    };
    const tj = load.modelFile(io, arena, dir, ckpt, &.{ "tokenizer.json", "tokenizer-compat/tokenizer.json" }) orelse return error.FileNotFound;
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(arena, tj);
    const ids = try tok.encode(arena, text);
    const hot = try hot_zig.pick(gpa, c, p, ids, n);
    try out.print("zn ple-extract: {d} hot rows from {d} tokens of {s}\n", .{ hot.len, ids.len, if (text.ptr == calib_text.ptr) "the built-in calibration text" else name });
    return hot;
}

fn mapFile(io: std.Io, path: []const u8) ![]const u8 {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const len: usize = @intCast((try f.stat(io)).size);
    const m = try vmem.mmap(null, len, .{ .READ = true }, .{ .TYPE = .SHARED }, f.handle, 0);
    vmem.madvise(m.ptr, m.len, vmem.MADV.SEQUENTIAL) catch {};
    return m;
}

var progress_total: usize = 0;

fn progress(done: usize) void {
    std.debug.print("  {d:.1}%\n", .{100 * @as(f64, @floatFromInt(done)) / @as(f64, @floatFromInt(progress_total))});
}

fn gib(b: u64) f64 {
    return @as(f64, @floatFromInt(b)) / (1 << 30);
}

fn bad(out: *std.Io.Writer) !u8 {
    try out.writeAll(usage);
    try out.flush();
    return 1;
}

fn badFlag(out: *std.Io.Writer, flag: []const u8) !u8 {
    return @import("cli_io.zig").badFlag(out, "ple-extract", flag, usage);
}

fn badFlagFromArgs(out: *std.Io.Writer, args: []const []const u8) !u8 {
    return @import("cli_io.zig").badFlagFromArgs(out, "ple-extract", args, usage);
}

test {
    _ = @import("ple_extract_test.zig");
}
