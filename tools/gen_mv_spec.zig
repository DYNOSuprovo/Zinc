//! gen-mvspec: writes src/gpu/mv_spec_instances.inc from the model descriptors.
//! --check re-renders in memory and exits 1 with the diff when the committed file is stale.
const std = @import("std");
const mvspec = @import("mvspec");
const mv_gen = mvspec.mv_gen;
const descr = mvspec.descr;

const path = "src/gpu/mv_spec_instances.inc";

pub fn main(init: std.process.Init) !void {
    const gpa = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(gpa);
    const cwd = std.Io.Dir.cwd();
    const want = mv_gen.render(&descr.all);
    if (args.len > 1 and std.mem.eql(u8, args[1], "--check")) {
        const got: []const u8 = cwd.readFileAlloc(io, path, gpa, .limited(1 << 20)) catch "";
        if (std.mem.eql(u8, got, want.slice())) return;
        diff(got, want.slice());
        std.process.exit(1);
    }
    if (std.fs.path.dirname(path)) |dir| cwd.createDirPath(io, dir) catch {};
    try cwd.writeFile(io, .{ .sub_path = path, .data = want.slice() });
}

/// The lines that differ, as path:line with the committed (-) and rendered (+) text.
fn diff(got: []const u8, want: []const u8) void {
    var a = std.mem.splitScalar(u8, got, '\n');
    var b = std.mem.splitScalar(u8, want, '\n');
    var line: usize = 1;
    while (true) : (line += 1) {
        const x = a.next();
        const y = b.next();
        if (x == null and y == null) return;
        if (x != null and y != null and std.mem.eql(u8, x.?, y.?)) continue;
        std.debug.print("{s}:{d}:\n- {s}\n+ {s}\n", .{ path, line, x orelse "<eof>", y orelse "<eof>" });
    }
}
