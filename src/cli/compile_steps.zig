//! `zn compile`'s step runner: each step is a zn command with its input and output files.
//! A step is skipped when its stamp matches the hash of its arguments and inputs (size and
//! mtime) and its outputs exist; a rerun upstream changes its outputs, so what follows
//! reruns too. Progress goes to the terminal and, as JSON lines, to a status file.
const std = @import("std");

pub const Step = struct {
    name: []const u8,
    argv: []const []const u8,
    inputs: []const []const u8 = &.{},
    outputs: []const []const u8 = &.{},
    /// Expected minutes on the reference machine, for the time left.
    minutes: f64 = 1,
    /// A failure is reported and the rest still runs (nothing is stamped).
    optional: bool = false,
};

/// Runs `zn argv...`; true on success.
pub const Runner = struct {
    ctx: *anyopaque,
    run: *const fn (ctx: *anyopaque, argv: []const []const u8) bool,
};

fn stat(io: std.Io, path: []const u8) ?std.Io.File.Stat {
    return std.Io.Dir.cwd().statFile(io, path, .{}) catch null;
}

pub fn key(io: std.Io, s: Step) u64 {
    var h = std.hash.Wyhash.init(1);
    h.update(s.name);
    for (s.argv) |a| {
        h.update(a);
        h.update("\x00");
    }
    for (s.inputs) |p| {
        h.update(p);
        const st = stat(io, p) orelse {
            h.update("missing");
            continue;
        };
        h.update(std.mem.asBytes(&st.size));
        h.update(std.mem.asBytes(&st.mtime.nanoseconds));
    }
    return h.final();
}

fn stampPath(a: std.mem.Allocator, dir: []const u8, s: Step) ![]const u8 {
    return std.fmt.allocPrint(a, "{s}/stamps/{s}", .{ dir, s.name });
}

/// Whether the step's result is already there.
pub fn done(io: std.Io, a: std.mem.Allocator, dir: []const u8, s: Step) bool {
    for (s.outputs) |p| if (stat(io, p) == null) return false;
    var buf: [32]u8 = undefined;
    const have = std.Io.Dir.cwd().readFile(io, stampPath(a, dir, s) catch return false, &buf) catch return false;
    var want: [16]u8 = undefined;
    return std.mem.eql(u8, have, std.fmt.bufPrint(&want, "{x:0>16}", .{key(io, s)}) catch return false);
}

fn mark(io: std.Io, a: std.mem.Allocator, dir: []const u8, s: Step) !void {
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, try std.fmt.allocPrint(a, "{s}/stamps", .{dir}));
    var buf: [16]u8 = undefined;
    try cwd.writeFile(io, .{ .sub_path = try stampPath(a, dir, s), .data = try std.fmt.bufPrint(&buf, "{x:0>16}", .{key(io, s)}) });
}

/// Progress: a line on the terminal and a JSON line in the status file (if any).
pub const Status = struct {
    io: std.Io,
    out: *std.Io.Writer,
    file: ?std.Io.File = null,
    t0: std.Io.Timestamp,

    pub fn elapsed(s: *const Status) f64 {
        return @as(f64, @floatFromInt(s.t0.durationTo(std.Io.Timestamp.now(s.io, .awake)).nanoseconds)) / 1e9;
    }

    /// state: start, skip, done, fail, or a final word (switched, kept, ...).
    pub fn event(s: *Status, step: []const u8, i: usize, n: usize, state: []const u8, left_s: f64, note: []const u8) void {
        const t = s.elapsed();
        s.out.print("[{d}/{d}] {s}: {s}{s}{s} ({d:.0} s in, about {d:.0} min left)\n", .{ i, n, step, state, if (note.len > 0) " - " else "", note, t, @ceil(left_s / 60) }) catch {};
        s.out.flush() catch {};
        const f = s.file orelse return;
        var buf: [1024]u8 = undefined;
        var w = f.writerStreaming(s.io, &buf);
        std.json.Stringify.value(.{ .step = step, .i = i, .n = n, .state = state, .elapsed_s = t, .left_s = left_s, .note = note }, .{}, &w.interface) catch return;
        w.interface.writeByte('\n') catch return;
        w.interface.flush() catch {};
    }
};

/// Run the steps in order, skipping finished ones. False at the first failure.
fn readsAny(s: Step, paths: []const []const u8) bool {
    for (s.inputs) |p| for (paths) |q| if (std.mem.eql(u8, p, q)) return true;
    return false;
}

pub fn runAll(io: std.Io, a: std.mem.Allocator, dir: []const u8, steps: []const Step, r: Runner, st: *Status) !bool {
    var left: f64 = 0;
    for (steps) |s| left += s.minutes * 60;
    var scale: f64 = 1; // measured / expected time of the steps run so far
    var exp_run: f64 = 0;
    var got_run: f64 = 0;
    // outputs written by this run: a step reading one runs again even if its stamp matches
    // (a coarse file clock, as on Windows, can leave a rewritten file's size and mtime as
    // they were, so the stamp alone cannot tell)
    var fresh: std.ArrayList([]const u8) = .empty;
    defer fresh.deinit(a);
    for (steps, 1..) |s, i| {
        left -= s.minutes * 60;
        if (!readsAny(s, fresh.items) and done(io, a, dir, s)) {
            st.event(s.name, i, steps.len, "skip", left * scale, "already done");
            continue;
        }
        st.event(s.name, i, steps.len, "start", (left + s.minutes * 60) * scale, "");
        const t = st.elapsed();
        // no stale result from an earlier run may stand in for this one
        for (s.outputs) |p| std.Io.Dir.cwd().deleteFile(io, p) catch {};
        if (!r.run(r.ctx, s.argv)) {
            st.event(s.name, i, steps.len, "fail", left * scale, if (s.optional) "optional: going on" else "");
            if (s.optional) continue;
            return false;
        }
        try mark(io, a, dir, s);
        try fresh.appendSlice(a, s.outputs);
        exp_run += s.minutes * 60;
        got_run += st.elapsed() - t;
        scale = std.math.clamp(got_run / exp_run, 0.1, 10);
        st.event(s.name, i, steps.len, "done", left * scale, "");
    }
    return true;
}

test {
    _ = @import("compile_test.zig");
}
