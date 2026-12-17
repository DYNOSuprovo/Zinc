//! Measure projection error on live BF16 activations, or substitute a fake-quantized row.
//! Weight groups are checkpoint tensors. Expert views resolve to their parent tensor.
const std = @import("std");
const Mat = @import("mat.zig").Mat;
const state = @import("state.zig");
const qmat = @import("qmat.zig");
const quantize = @import("quantize.zig");
const rowq = @import("../quant/rowq.zig");
const shifter = @import("../quant/shifter.zig");
const nvfp4 = @import("../kv/nvfp4.zig");
const Tensor = @import("checkpoint.zig").Tensor;

/// Fake-quant formats. nvfp4: E2M1 values, one E4M3 scale per 16, one tensor scale. sq4: the
/// repo preset sq4-g8-a1s1-v1 with a per-row BF16 scale only (no H512, no channel scales).
pub const Precision = enum {
    ternary,
    q2,
    q3,
    q4,
    q8,
    nvfp4,
    sq4,

    const sq4_fit = shifter.Fit.init(shifter.Format.sq4_g8a1s1);
    /// Screening error added for a shape a format cannot take: far above any screen threshold.
    const unsupported_error: f64 = 1e30;

    fn format(p: Precision) qmat.Format {
        return switch (p) {
            .ternary => .{ .bits = 2, .levels = 3 },
            .q2 => .{ .bits = 2, .levels = 4 },
            .q3 => .{ .bits = 3, .levels = 8 },
            .q4 => .{ .bits = 4, .levels = 16 },
            .q8, .nvfp4, .sq4 => unreachable,
        };
    }

    fn rowBytes(p: Precision, cols: usize) usize {
        return switch (p) {
            .q8 => rowq.Codec.q8g128.rowBytes(cols),
            .nvfp4 => cols / 2 + cols / nvfp4.blk,
            .sq4 => cols / 2 + cols / shifter.block_elements + 2,
            else => p.format().rowBytes(cols),
        };
    }

    /// Whether the format's blocks divide the row. Unsupported groups are never selected.
    pub fn supports(p: Precision, cols: usize) bool {
        return switch (p) {
            .nvfp4 => cols % nvfp4.blk == 0,
            .sq4 => cols % shifter.block_elements == 0,
            else => true,
        };
    }

    /// Reconstruct one row. scale is the NVFP4 tensor scale; cand and ones are scratch and an
    /// all-ones row of the same length. Only called where supports() holds.
    fn dequantize(p: Precision, original: []const f32, output: []f32, scale: f32, cand: []f32, ones: []const f32) void {
        switch (p) {
            .q8 => {
                var at: usize = 0;
                while (at < original.len) : (at += 128) {
                    const end = @min(at + 128, original.len);
                    var raw: [130]u8 = undefined;
                    const bytes = raw[0 .. end - at + 2];
                    rowq.encodeRow(.q8g128, original[at..end], bytes);
                    rowq.decodeRow(.q8g128, bytes, output[at..end]);
                }
            },
            .nvfp4 => {
                var at: usize = 0;
                while (at < original.len) : (at += nvfp4.blk) {
                    var q: [nvfp4.blk / 2]u8 = undefined;
                    var s: [1]u8 = undefined;
                    nvfp4.encode(original[at..][0..nvfp4.blk], scale, &q, &s);
                    nvfp4.decode(&q, &s, scale, output[at..][0..nvfp4.blk]);
                }
            },
            .sq4 => sq4_fit.row(original, ones[0..original.len], cand[0..original.len], output),
            .ternary, .q2, .q3, .q4 => {
                const fmt = p.format();
                var at: usize = 0;
                while (at < original.len) : (at += fmt.group) {
                    const end = @min(at + fmt.group, original.len);
                    var codes: [64]u8 = undefined;
                    var scales: [1]f16 = undefined;
                    _ = quantize.rowCodes(fmt, quantize.rtn, original[at..end], &codes, &scales);
                    for (output[at..end], codes[0 .. end - at]) |*v, c| {
                        v.* = @as(f32, scales[0]) * quantize.qval(c, fmt.levels);
                    }
                }
            },
        }
    }
};

pub const precisions = std.enums.values(Precision);

pub const Screen = struct {
    signal: f64 = 0,
    errors: [precisions.len]f64 = @splat(0),

    pub fn relative(s: Screen, p: Precision) ?f64 {
        return if (s.signal > 0) @sqrt(s.errors[@backingInt(p)] / s.signal) else null;
    }

    fn add(s: *Screen, other: Screen) void {
        s.signal += other.signal;
        for (&s.errors, other.errors) |*dst, value| dst.* += value;
    }
};

pub const Group = struct {
    name: []const u8,
    tensor: Tensor,

    pub fn bytesSaved(g: Group, p: Precision) usize {
        const cols = g.tensor.shape[g.tensor.shape.len - 1];
        const rows = g.tensor.data.len / (2 * cols);
        return g.tensor.data.len -| rows * p.rowBytes(cols);
    }

    pub fn byName(_: void, a: Group, b: Group) bool {
        return std.mem.lessThan(u8, a.name, b.name);
    }
};

const Range = struct {
    start: usize,
    end: usize,
    group: usize,

    fn less(_: void, a: Range, b: Range) bool {
        return a.start < b.start;
    }
};

pub const Probe = struct {
    ranges: []Range,
    scratch: []f32,
    width: usize,
    tasks: usize,
    scores: []Screen,
    selected: []?Precision,
    screening: bool = false,
    groups: []const Group,
    /// NVFP4 tensor scale per group, NaN until first use.
    scales: []f32,
    ones: []f32,

    pub fn init(a: std.mem.Allocator, groups: []const Group, scores: []Screen, threads: usize) !Probe {
        const ranges = try a.alloc(Range, groups.len);
        var width: usize = 0;
        for (groups, ranges, 0..) |g, *r, i| {
            const start = @intFromPtr(g.tensor.data.ptr);
            r.* = .{ .start = start, .end = start + g.tensor.data.len, .group = i };
            width = @max(width, g.tensor.shape[g.tensor.shape.len - 1]);
        }
        std.mem.sort(Range, ranges, {}, Range.less);
        const selected = try a.alloc(?Precision, groups.len);
        @memset(selected, null);
        const scales = try a.alloc(f32, groups.len);
        @memset(scales, std.math.nan(f32));
        const ones = try a.alloc(f32, width);
        @memset(ones, 1);
        return .{
            .ranges = ranges,
            .scratch = try a.alloc(f32, try std.math.mul(usize, width, 3 * threads)),
            .width = width,
            .tasks = threads,
            .scores = scores,
            .selected = selected,
            .groups = groups,
            .scales = scales,
            .ones = ones,
        };
    }

    /// NVFP4 tensor scale of group i: amax over the whole checkpoint tensor / (6 * 448). Computed
    /// once, on the calling thread, from the mapped BF16 bytes.
    fn scale(p: *Probe, i: usize) f32 {
        if (std.math.isNan(p.scales[i])) {
            const data = p.groups[i].tensor.data;
            var amax: f32 = 0;
            var at: usize = 0;
            while (at + 2 <= data.len) : (at += 2) {
                const bits: u32 = std.mem.readInt(u16, data[at..][0..2], .little);
                const mag = @abs(@as(f32, @bitCast(bits << 16)));
                if (std.math.isFinite(mag)) amax = @max(amax, mag); // an inf would make the scale inf
            }
            p.scales[i] = amax / (6 * 448.0);
        }
        return p.scales[i];
    }

    pub fn hook(p: *Probe) state.WeightProbe {
        return .{ .ctx = p, .project = project, .lookup = lookup };
    }

    fn group(p: *const Probe, m: Mat) ?usize {
        if (m.enc != .bf16) return null;
        const start = @intFromPtr(m.data.ptr);
        var lo: usize = 0;
        var hi = p.ranges.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const r = p.ranges[mid];
            if (start < r.start) {
                hi = mid;
            } else if (start >= r.end) {
                lo = mid + 1;
            } else {
                return if (m.data.len <= r.end - start) r.group else null;
            }
        }
        return null;
    }

    fn project(ctx: *anyopaque, st: *const state.State, m: Mat, n: usize, x: []const f32, y: []f32) bool {
        const p: *Probe = @ptrCast(@alignCast(ctx));
        const i = p.group(m) orelse return false;
        const precision = p.selected[i];
        if (!p.screening and precision == null) return false;
        if (p.screening) st.matmatCpu(m, n, x, y);
        const rows_per_task = @max(1, std.math.divCeil(usize, m.rows, @min(p.tasks, @max(1, m.rows / 16))) catch unreachable);
        // the split can need fewer tasks than asked: 1040 rows over 64 is 62 tasks of 17
        const tasks = @max(1, std.math.divCeil(usize, m.rows, rows_per_task) catch unreachable);
        var sums: [64]Screen = undefined;
        var job: Projection = .{
            .probe = p,
            .m = m,
            .n = n,
            .x = x,
            .y = y,
            .rows_per_task = rows_per_task,
            .sums = sums[0..tasks],
            .precision = precision,
            .scale = p.scale(i),
        };
        if (st.pool) |pool| pool.run(tasks, &job, Projection.run) else for (0..tasks) |t| Projection.run(&job, t);
        if (p.screening) for (job.sums) |s| p.scores[i].add(s);
        return true;
    }

    fn lookup(ctx: *anyopaque, m: Mat, _: usize, y: []f32) void {
        const p: *Probe = @ptrCast(@alignCast(ctx));
        const i = p.group(m) orelse return;
        const output = p.scratch[0..y.len];
        const cand = p.scratch[2 * p.width ..][0..y.len];
        if (p.screening) {
            const s = &p.scores[i];
            for (y) |v| s.signal += square(v);
            for (precisions, &s.errors) |q, *err| {
                if (!q.supports(y.len)) {
                    err.* += Precision.unsupported_error;
                    continue;
                }
                q.dequantize(y, output, p.scale(i), cand, p.ones[0..y.len]);
                for (y, output) |want, got| err.* += square(@as(f64, want) - got);
            }
        } else if (p.selected[i]) |q| {
            q.dequantize(y, output, p.scale(i), cand, p.ones[0..y.len]);
            @memcpy(y, output);
        }
    }
};

fn square(x: f64) f64 {
    return x * x;
}

const Projection = struct {
    probe: *Probe,
    m: Mat,
    n: usize,
    x: []const f32,
    y: []f32,
    rows_per_task: usize,
    sums: []Screen,
    precision: ?Precision,
    scale: f32,

    fn run(ctx: *anyopaque, task: usize) void {
        const job: *Projection = @ptrCast(@alignCast(ctx));
        const m = job.m;
        const workspace = job.probe.scratch[task * 3 * job.probe.width ..];
        const original = workspace[0..m.cols];
        const output = workspace[m.cols..][0..m.cols];
        const cand = workspace[2 * job.probe.width ..][0..m.cols];
        const ones = job.probe.ones[0..m.cols];
        const start = task * job.rows_per_task;
        var s: Screen = .{};
        for (start..@min(m.rows, start + job.rows_per_task)) |r| {
            m.row(r, original);
            if (job.precision) |q| {
                q.dequantize(original, output, job.scale, cand, ones);
                for (0..job.n) |t| job.y[t * m.rows + r] = dot(output, job.x[t * m.cols ..][0..m.cols]);
            } else {
                for (0..job.n) |t| s.signal += square(job.y[t * m.rows + r]);
                for (precisions, &s.errors) |q, *err| {
                    if (!q.supports(m.cols)) {
                        err.* += Precision.unsupported_error;
                        continue;
                    }
                    q.dequantize(original, output, job.scale, cand, ones);
                    for (0..job.n) |t| {
                        const got = dot(output, job.x[t * m.cols ..][0..m.cols]);
                        err.* += square(@as(f64, job.y[t * m.rows + r]) - got);
                    }
                }
            }
        }
        job.sums[task] = s;
    }

    fn dot(x: []const f32, y: []const f32) f32 {
        var sum: @Vector(16, f32) = @splat(0);
        var i: usize = 0;
        while (i + 16 <= x.len) : (i += 16) {
            sum += @as(@Vector(16, f32), x[i..][0..16].*) * @as(@Vector(16, f32), y[i..][0..16].*);
        }
        var result = @reduce(.Add, sum);
        for (x[i..], y[i..]) |a, b| result += a * b;
        return result;
    }
};

test "a substituted projection covers every row when threads leave the last tasks empty" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // 64 tasks of ceil(1040 / 64) = 17 rows need only 62 of them
    const rows = 1040;
    const cols = 16;
    const data = try a.alignedAlloc(u8, .@"64", rows * cols * 2);
    const weights = std.mem.bytesAsSlice(u16, data);
    for (weights, 0..) |*w, i| w.* = @truncate(@as(u32, @bitCast(@as(f32, @floatFromInt(i % 97)) / 16 - 3)) >> 16);
    const groups = [_]Group{.{ .name = "w", .tensor = .{ .dtype = .bf16, .shape = &.{ rows, cols }, .data = data } }};
    var st: state.State = undefined;
    st.pool = null;
    const m: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = data };
    var x: [cols]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) / 8 - 1;
    var want: [rows]f32 = undefined;
    var got: [rows]f32 = undefined;
    for ([_]usize{ 1, 64 }, [_]*[rows]f32{ &want, &got }) |threads, y| {
        var scores = [_]Screen{.{}};
        var p = try Probe.init(a, &groups, &scores, threads);
        p.selected[0] = .q4;
        @memset(y, std.math.nan(f32));
        const h = p.hook();
        try t.expect(h.project(h.ctx, &st, m, 1, &x, y));
    }
    try t.expectEqualSlices(f32, &want, &got);
    for (got) |v| try t.expect(std.math.isFinite(v));
}
