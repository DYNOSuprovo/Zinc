//! Windows: a file under a directory, opened one component at a time without following
//! links (reparse points: symlinks, junctions); "..", "." and drive or stream names are
//! refused. Creating checks then opens, so a link swapped in between is not caught.
const std = @import("std");
const Dir = std.Io.Dir;
const File = std.Io.File;

fn bad(part: []const u8) bool {
    return part.len == 0 or std.mem.eql(u8, part, ".") or std.mem.eql(u8, part, "..") or
        std.mem.indexOfAny(u8, part, ":\\") != null;
}

fn isLink(io: std.Io, h: std.posix.fd_t) bool {
    const f: File = .{ .handle = h, .flags = .{ .nonblocking = false } };
    const st = f.stat(io) catch return true;
    return st.kind == .sym_link;
}

/// The parent directory of `rel` (made when `mk`); the caller closes it unless it is `root`.
fn parent(io: std.Io, root: Dir, rel: []const u8, mk: bool) !struct { dir: Dir, name: []const u8 } {
    var dir = root;
    errdefer if (dir.handle != root.handle) dir.close(io);
    var it = std.mem.splitScalar(u8, rel, '/');
    var part = it.first();
    while (it.next()) |next| : (part = next) {
        if (bad(part)) return error.AccessDenied;
        if (mk) dir.createDir(io, part, .default_dir) catch |e| if (e != error.PathAlreadyExists) return e;
        const sub = try dir.openDir(io, part, .{ .follow_symlinks = false });
        if (dir.handle != root.handle) dir.close(io);
        dir = sub;
        if (isLink(io, dir.handle)) return error.AccessDenied;
    }
    if (bad(part)) return error.AccessDenied;
    return .{ .dir = dir, .name = part };
}

/// An existing regular file, read-only.
pub fn openRead(io: std.Io, root: Dir, rel: []const u8) !File {
    const p = try parent(io, root, rel, false);
    defer if (p.dir.handle != root.handle) p.dir.close(io);
    const f = try p.dir.openFile(io, p.name, .{ .follow_symlinks = false });
    errdefer f.close(io);
    const st = try f.stat(io);
    if (st.kind == .sym_link) return error.AccessDenied;
    if (st.kind == .directory) return error.IsDir;
    if (st.kind != .file) return error.NotAFile;
    return f;
}

/// Create or truncate `rel`, making its parents, never through a link.
pub fn create(io: std.Io, root: Dir, rel: []const u8) !File {
    const p = try parent(io, root, rel, true);
    defer if (p.dir.handle != root.handle) p.dir.close(io);
    if (p.dir.openFile(io, p.name, .{ .follow_symlinks = false })) |f| {
        defer f.close(io);
        const st = try f.stat(io);
        if (st.kind != .file) return error.AccessDenied;
    } else |e| if (e != error.FileNotFound) return e;
    return p.dir.createFile(io, p.name, .{ .truncate = true });
}
