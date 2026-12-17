//! Layer-major walk for GPTQ calibration: every token's HC streams stay in RAM and advance
//! one layer at a time over all tokens (teacher-forced: the original weights). Tokens are
//! cut in windows, each a sequence with its own state, processed in chunks in token order.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const Model = @import("model.zig").Model;
const State = @import("state.zig").State;
const prefill = @import("prefill.zig");

pub const Walk = struct {
    arena: std.heap.ArenaAllocator,
    m: *const Model,
    st: *State,
    ids: []const u32,
    window: usize,
    per: usize,
    streams: []f32, // [n][hidden * hc]
    ch: prefill.Chunk,
    /// Index of the chunk's first token, for collectors.
    base: usize = 0,
    /// The GPU-resident trunk (walk_dev.zig), or null: the CPU path.
    dev: ?*@import("devstep.zig").Dev = null,
    /// Streams on disk past `mem_cap` tokens, else null.
    spill: ?std.Io.File = null,
    /// The spill file's path when it is kept (under a stream dir), else null (unlinked).
    spill_path: ?[]u8 = null,
    /// Where in the spill each token's stream sits (token * H4 * 4).
    spill_base: usize = 0,

    pub fn init(gpa: std.mem.Allocator, m: *const Model, st: *State, ids: []const u32, window: usize, per: usize) !Walk {
        return initCap(gpa, m, st, ids, window, per, 0, null);
    }

    /// `mem_cap` tokens stay in RAM; past it the streams live in a spill file: under
    /// `spill_dir` (kept, deleted on deinit) when given, else unlinked in TMPDIR.
    pub fn initCap(gpa: std.mem.Allocator, m: *const Model, st: *State, ids: []const u32, window: usize, per: usize, mem_cap: usize, spill_dir: ?[]const u8) !Walk {
        if (window == 0 or per == 0) return error.InvalidWindow; // layer() would never advance
        const c = &m.cfg;
        for (ids) |tok| if (tok >= c.vocab_size) return error.TokenOutOfRange; // (Mat.row only asserts)
        const H = c.hidden_size;
        const H4 = H * c.hc_count;
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const keep = if (mem_cap == 0) ids.len else @min(ids.len, mem_cap);
        const streams = try a.alloc(f32, keep * H4);
        const x = try a.alloc(f32, H);
        var spill: ?std.Io.File = null;
        var spill_path: ?[]u8 = null;
        var tmp: ?[]f32 = null; // one scratch row, reused for every spilled token
        errdefer if (spill) |f| f.close(st.io());
        errdefer if (spill_path) |p| std.Io.Dir.cwd().deleteFile(st.io(), p) catch {}; // the kept file: a failed init leaves none
        if (keep < ids.len) {
            tmp = try a.alloc(f32, H4);
            var pb: [std.fs.max_path_bytes]u8 = undefined;
            if (spill_dir) |dir| {
                try std.Io.Dir.cwd().createDirPath(st.io(), dir);
                const path = try std.fmt.bufPrintSentinel(&pb, "{s}/walk-spill-{d}", .{ dir, libc.getpid() }, 0);
                spill_path = try a.dupe(u8, path);
                spill = try std.Io.Dir.cwd().createFile(st.io(), path, .{ .truncate = true, .read = true });
            } else {
                const path = try std.fmt.bufPrintSentinel(&pb, "{s}/zn-walk-{d}", .{ libc.getenv("TMPDIR") orelse "/tmp", libc.getpid() }, 0);
                spill = try std.Io.Dir.cwd().createFile(st.io(), path, .{ .truncate = true, .read = true });
                try std.Io.Dir.cwd().deleteFile(st.io(), path);
            }
        }
        st.reset(m);
        for (ids, 0..) |tok, t| {
            st.embed(m.embed, tok, t % window, x);
            for (0..c.hc_count) |s| if (t < keep) @memcpy(streams[t * H4 + s * H ..][0..H], x);
            if (t >= keep) {
                const io = st.io();
                const row = tmp.?;
                for (0..c.hc_count) |s| @memcpy(row[s * H ..][0..H], x);
                try spill.?.writePositionalAll(io, std.mem.sliceAsBytes(row), @intCast(t * H4 * @sizeOf(f32)));
            }
        }
        const ch = try prefill.Chunk.init(a, m, @min(per, window, ids.len));
        return .{ .arena = arena, .m = m, .st = st, .ids = ids, .window = window, .per = @min(per, window), .streams = streams, .ch = ch, .spill = spill, .spill_path = spill_path, .spill_base = keep };
    }

    pub fn deinit(w: *Walk) void {
        if (w.spill_path) |p| std.Io.Dir.cwd().deleteFile(w.walkIo(), p) catch {}; // p lives in the arena
        if (w.spill) |f| f.close(w.walkIo());
        w.arena.deinit();
    }

    pub fn walkIo(w: *const Walk) std.Io {
        return w.st.io();
    }

    pub fn streamsDim(w: *const Walk) usize {
        return w.m.cfg.hidden_size * w.m.cfg.hc_count;
    }

    /// One chunk's input streams out of memory (or the spill).
    pub fn loadStreams(w: *Walk, k: usize, start: usize) !void {
        const hd4 = w.streamsDim();
        if (w.spill) |f| {
            const io = w.walkIo();
            const mem_tok = @min(k, w.spill_base -| start);
            if (mem_tok > 0) @memcpy(w.ch.streams[0 .. mem_tok * hd4], w.streams[start * hd4 ..][0 .. mem_tok * hd4]);
            const rest = k - mem_tok;
            if (rest > 0) {
                const at: u64 = @intCast((start + mem_tok) * hd4 * @sizeOf(f32));
                const got = try f.readPositionalAll(io, std.mem.sliceAsBytes(w.ch.streams[mem_tok * hd4 ..][0 .. rest * hd4]), at);
                if (got != rest * hd4 * @sizeOf(f32)) return error.UnexpectedEndOfFile;
            }
        } else {
            @memcpy(w.ch.streams[0 .. k * hd4], w.streams[start * hd4 ..][0 .. k * hd4]);
        }
    }

    /// One chunk's output streams into memory (or the spill).
    pub fn storeStreams(w: *Walk, k: usize, start: usize) !void {
        const hd4 = w.streamsDim();
        if (w.spill) |f| {
            const io = w.walkIo();
            const mem_tok = @min(k, w.spill_base -| start);
            if (mem_tok > 0) @memcpy(w.streams[start * hd4 ..][0 .. mem_tok * hd4], w.ch.streams[0 .. mem_tok * hd4]);
            const rest = k - mem_tok;
            if (rest > 0) try f.writePositionalAll(io, std.mem.sliceAsBytes(w.ch.streams[mem_tok * hd4 ..][0 .. rest * hd4]), @intCast((start + mem_tok) * hd4 * @sizeOf(f32)));
        } else {
            @memcpy(w.streams[start * hd4 ..][0 .. k * hd4], w.ch.streams[0 .. k * hd4]);
        }
    }

    /// Streams the collector needs go through here (a single-token row), for tests.
    pub fn streamRow(w: *Walk, t: usize, out: []f32) !void {
        const hd4 = w.streamsDim();
        if (w.spill != null and t >= w.spill_base) {
            const f = w.spill.?;
            const io = w.walkIo();
            const got = try f.readPositionalAll(io, std.mem.sliceAsBytes(out), @intCast(t * hd4 * @sizeOf(f32)));
            if (got != out.len * @sizeOf(f32)) return error.UnexpectedEndOfFile;
        } else {
            @memcpy(out, w.streams[t * hd4 ..][0..hd4]);
        }
    }

    /// Every token through layer li.
    pub fn layer(w: *Walk, li: usize) !void {
        const n = w.ids.len;
        if (w.dev) |d| try d.gpu.segEnd();
        const graphs = if (w.dev) |d| d.gpu.graphs_on else false;
        if (w.dev) |d| d.gpu.graphs_on = false; // chunk sizes vary
        defer if (w.dev) |d| {
            d.gpu.graphs_on = graphs;
        };
        var w0: usize = 0;
        while (w0 < n) : (w0 += w.window) {
            w.st.reset(w.m);
            const end = @min(n, w0 + w.window);
            var p = w0;
            while (p < end) {
                const k = @min(w.per, end - p);
                try w.loadStreams(k, p);
                w.base = p;
                if (w.dev) |d| {
                    try @import("walk_dev.zig").layerOne(w.m, w.st, d, li, &w.ch, w.ids[p..][0..k], p - w0);
                } else try prefill.layerOne(w.m, w.st, li, &w.ch, w.ids[p..][0..k], p - w0);
                try w.storeStreams(k, p);
                p += k;
                w.st.pos = p - w0;
            }
        }
    }
};

test "the layer-major walk gives prefill's final streams" {
    const gpa = std.testing.allocator;
    const mz = @import("model.zig");
    var ckpt = mz.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(mz.testdata.model);
    var model = try mz.Model.init(gpa, &ckpt, mz.testdata.config);
    defer model.deinit();
    var st = try State.init(gpa, &model);
    defer st.deinit();
    var prng = std.Random.DefaultPrng.init(6);
    var ids: [300]u32 = undefined;
    for (&ids) |*t| t.* = prng.random().uintLessThan(u32, @intCast(model.cfg.vocab_size));
    const H4 = model.cfg.hidden_size * model.cfg.hc_count;
    const window = 128;
    const per = 50;
    const want = try gpa.alloc(f32, ids.len * H4);
    defer gpa.free(want);
    var w0: usize = 0;
    while (w0 < ids.len) : (w0 += window) {
        const end = @min(ids.len, w0 + window);
        st.reset(&model);
        try prefill.run(&model, &st, ids[w0..end], per, null, want[w0 * H4 .. end * H4], null);
    }
    try std.testing.expectError(error.InvalidWindow, Walk.init(gpa, &model, &st, &ids, 0, per));
    try std.testing.expectError(error.InvalidWindow, Walk.init(gpa, &model, &st, &ids, window, 0));
    var w = try Walk.init(gpa, &model, &st, &ids, window, per);
    defer w.deinit();
    for (0..model.layers.len) |li| try w.layer(li);
    for (want, w.streams) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-5 * (1 + @abs(a)));
}

test "a kept spill file is deleted on deinit and on a failed init" {
    const gpa = std.testing.allocator;
    const mz = @import("model.zig");
    var ckpt = mz.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(mz.testdata.model);
    var model = try mz.Model.init(gpa, &ckpt, mz.testdata.config);
    defer model.deinit();
    var st = try State.init(gpa, &model);
    defer st.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var db: [128]u8 = undefined;
    const dir = try std.fmt.bufPrint(&db, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var pb: [160]u8 = undefined;
    const spill = try std.fmt.bufPrint(&pb, "{s}/walk-spill-{d}", .{ dir, libc.getpid() });
    const gone = struct {
        fn f(path: []const u8) bool {
            std.Io.Dir.cwd().access(std.testing.io, path, .{}) catch return true;
            return false;
        }
    }.f;
    var ids: [40]u32 = undefined;
    for (&ids, 0..) |*t, i| t.* = @intCast(i % model.cfg.vocab_size);
    var oob = ids;
    oob[7] = @intCast(model.cfg.vocab_size);
    try std.testing.expectError(error.TokenOutOfRange, Walk.initCap(gpa, &model, &st, &oob, 16, 8, 8, dir));
    var w = try Walk.initCap(gpa, &model, &st, &ids, 16, 8, 8, dir);
    try std.testing.expect(!gone(spill));
    w.deinit();
    try std.testing.expect(gone(spill));
    var k: usize = 0; // fail each allocation in turn, the spill exists for the later ones
    while (k < 64) : (k += 1) {
        var fa = std.testing.FailingAllocator.init(gpa, .{ .fail_index = k });
        var w2 = Walk.initCap(fa.allocator(), &model, &st, &ids, 16, 8, 8, dir) catch {
            try std.testing.expect(gone(spill));
            continue;
        };
        w2.deinit();
        break;
    }
    try std.testing.expect(k < 64);
}

test "the walk on the GPU trunk matches the CPU walk" {
    const gpa = std.testing.allocator;
    const mz = @import("model.zig");
    const gpu = mz.Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var ckpt = mz.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(mz.testdata.model);
    var model = try mz.Model.init(gpa, &ckpt, mz.testdata.config);
    defer model.deinit();
    var st = try State.init(gpa, &model);
    defer st.deinit();
    var prng = std.Random.DefaultPrng.init(9);
    var ids: [300]u32 = undefined;
    for (&ids) |*t| t.* = prng.random().uintLessThan(u32, @intCast(model.cfg.vocab_size));
    var cw = try Walk.init(gpa, &model, &st, &ids, 128, 50);
    defer cw.deinit();
    for (0..model.layers.len) |li| try cw.layer(li);
    // bf16 trunk in VRAM (not int8), so the tolerance means rounding only
    const s = mz.offload.upload(gpu, &model, .{ .reserve = 0 }) catch return error.SkipZigTest;
    if (s.skipped_bytes != 0) return error.SkipZigTest;
    const dev = mz.devstep.Dev.init(gpa, gpu, &model) catch return error.SkipZigTest;
    defer dev.deinit();
    var gst = try State.init(gpa, &model);
    defer gst.deinit();
    gst.gpu = gpu;
    var gw = try Walk.init(gpa, &model, &gst, &ids, 128, 50);
    defer gw.deinit();
    gw.dev = dev;
    for (0..model.layers.len) |li| try gw.layer(li);
    // measured: at most 4.9e-4 relative
    for (cw.streams, gw.streams) |a, b| try std.testing.expectApproxEqAbs(a, b, 2e-3 * (1 + @abs(a)));
    try std.testing.expect(!gpu.failed);
}
