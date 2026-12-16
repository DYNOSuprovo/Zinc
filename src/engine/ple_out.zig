//! An extract written to its file: through `<file>.new` (resumed when a stopped run of
//! the same file left one), renamed when complete. And a BF16 extract as rows to convert.
const std = @import("std");
const linux = std.os.linux;
const pf = @import("ple_file.zig");
const px = @import("ple_extract.zig");
const Mat = @import("mat.zig").Mat;

/// Write h's file at `final` (first `rows` rows). Returns the rows a stopped run had done.
/// A failed or stopped run leaves `final`.new to resume from.
pub fn toFile(io: std.Io, src: px.Src, h: pf.Header, final: []const u8, rows: usize, opts: px.Opts) !usize {
    var o = opts;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp = try std.fmt.bufPrint(&buf, "{s}.new", .{final});
    const cwd = std.Io.Dir.cwd();
    const f = try cwd.createFile(io, tmp, .{ .read = true, .truncate = false });
    defer f.close(io);
    o.from = @min(rows, px.resumeAt(f.handle, h));
    if (o.from == 0) {
        if (@import("builtin").os.tag == .windows) f.setLength(io, 0) catch return error.WriteFailed else if (linux.errno(linux.ftruncate(f.handle, 0)) != .SUCCESS) return error.WriteFailed;
        _ = px.noCompress(f.handle);
    }
    try px.write(src, h, f.handle, rows, o);
    try cwd.rename(tmp, cwd, final, io);
    return o.from;
}

/// A complete BF16 extract (mapped) as rows to convert: its header and shards.
pub fn bf16Src(a: std.mem.Allocator, bytes: []const u8) !struct { h: pf.Header, src: px.Src } {
    const h = pf.read(bytes) orelse return error.NotAnExtract;
    if (h.codec != 0 or h.pending != 0 or h.n_hot != 0 or bytes.len != h.fileBytes()) return error.NotAnExtract;
    const enc = std.enums.fromInt(Mat.Enc, h.enc) orelse return error.NotAnExtract;
    const per = h.rows_per_shard * h.row_bytes;
    const shards = try a.alloc(Mat, h.n_shards);
    for (shards, 0..) |*m, s| m.* = .{ .enc = enc, .rows = h.rows_per_shard, .cols = h.row_dim, .data = bytes[pf.header_size + s * per ..][0..per] };
    if (shards.len == 0 or shards[0].rowBytes() != h.row_bytes) return error.NotAnExtract;
    return .{ .h = h, .src = .{ .shards = shards, .rows_per_shard = h.rows_per_shard, .row_dim = h.row_dim } };
}
