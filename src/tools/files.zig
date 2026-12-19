//! The files store (docs/29): uploads under <root>/files/<id>/ (data, text.txt, meta.json),
//! conversation workspaces under <root>/workspaces/<conversation>/.
const std = @import("std");
const extract = @import("extract.zig");
const zipr = @import("zipr.zig");
const beneath = @import("beneath.zig");
pub const Kind = extract.Kind;

pub const Info = struct { id: []const u8, name: []const u8, kind: Kind, bytes: usize, tokens: usize };

/// Test hook: when set, counts `Store.read` calls (uploads read back from disk).
pub var data_reads: ?*usize = null;

pub const Store = struct {
    root: []const u8,
    io: std.Io,
    /// Documents up to this go into the context whole; bigger ones are searched.
    max_doc_tokens: usize = 24_000,
    max_unpack: usize = 256 << 20,
    max_entries: usize = 4000,

    fn path(s: *const Store, a: std.mem.Allocator, parts: []const []const u8) ![]const u8 {
        var all: std.ArrayList([]const u8) = .empty;
        try all.append(a, s.root);
        try all.appendSlice(a, parts);
        return std.fs.path.join(a, all.items);
    }

    fn cwd() std.Io.Dir {
        return std.Io.Dir.cwd();
    }

    pub fn save(s: *const Store, a: std.mem.Allocator, name_in: []const u8, data: []const u8) !Info {
        var idb: [8]u8 = undefined;
        s.io.random(&idb);
        const id = try std.fmt.allocPrint(a, "{x}", .{&idb});
        // a folder upload sends each file with its relative path: keep it
        const name = cleanPath(a, name_in) catch try cleanName(a, name_in);
        const dir = try s.path(a, &.{ "files", id });
        try cwd().createDirPath(s.io, dir);
        errdefer cwd().deleteTree(s.io, dir) catch {}; // no half-written upload left unlisted
        const data_path = try std.fs.path.join(a, &.{ dir, "data" });
        try cwd().writeFile(s.io, .{ .sub_path = data_path, .data = data });
        const kind = extract.kindOf(name);
        const t = extract.text(a, s.io, name, data, data_path) catch "";
        if (t.len > 0) try cwd().writeFile(s.io, .{ .sub_path = try std.fs.path.join(a, &.{ dir, "text.txt" }), .data = t });
        const info_v: Info = .{ .id = id, .name = name, .kind = kind, .bytes = data.len, .tokens = (t.len + 3) / 4 };
        try cwd().writeFile(s.io, .{ .sub_path = try std.fs.path.join(a, &.{ dir, "meta.json" }), .data = try std.json.Stringify.valueAlloc(a, info_v, .{}) });
        return info_v;
    }

    pub fn info(s: *const Store, a: std.mem.Allocator, id: []const u8) !Info {
        try checkId(id);
        const raw = try cwd().readFileAlloc(s.io, try s.path(a, &.{ "files", id, "meta.json" }), a, .limited(1 << 16));
        return std.json.parseFromSliceLeaky(Info, a, raw, .{ .ignore_unknown_fields = true });
    }

    pub fn read(s: *const Store, a: std.mem.Allocator, id: []const u8) ![]const u8 {
        return s.readLimited(a, id, 1 << 30);
    }

    pub fn readLimited(s: *const Store, a: std.mem.Allocator, id: []const u8, limit: usize) ![]const u8 {
        if (data_reads) |p| p.* += 1;
        try checkId(id);
        return cwd().readFileAlloc(s.io, try s.path(a, &.{ "files", id, "data" }), a, .limited(limit)) catch |e| switch (e) {
            error.StreamTooLong => error.TooLarge,
            else => e,
        };
    }

    pub fn text(s: *const Store, a: std.mem.Allocator, id: []const u8) ![]const u8 {
        return s.textLimited(a, id, 1 << 30);
    }

    pub fn textLimited(s: *const Store, a: std.mem.Allocator, id: []const u8, limit: usize) ![]const u8 {
        try checkId(id);
        return cwd().readFileAlloc(s.io, try s.path(a, &.{ "files", id, "text.txt" }), a, .limited(limit)) catch |e| switch (e) {
            error.FileNotFound => "",
            error.StreamTooLong => error.TooLarge,
            else => e,
        };
    }

    /// The conversation's workspace path without creating any directories.
    pub fn workspacePath(s: *const Store, a: std.mem.Allocator, conv: []const u8) ![]const u8 {
        try checkConv(conv);
        return s.path(a, &.{ "workspaces", conv });
    }

    /// The conversation's workspace, made if new.
    pub fn workspace(s: *const Store, a: std.mem.Allocator, conv: []const u8) ![]const u8 {
        const p = try s.workspacePath(a, conv);
        try cwd().createDirPath(s.io, p);
        return p;
    }

    /// A workspace file by relative path: no "..", no absolute paths, no way out by symlink.
    pub fn readWorkspace(s: *const Store, a: std.mem.Allocator, conv: []const u8, rel: []const u8, limit: usize) ![]const u8 {
        const clean = try cleanPath(a, rel);
        var dir = try cwd().openDir(s.io, try s.workspace(a, conv), .{});
        defer dir.close(s.io);
        const f = try beneath.openRead(s.io, dir, clean);
        defer f.close(s.io);
        var buf: [4096]u8 = undefined;
        var r = f.reader(s.io, &buf);
        return r.interface.allocRemaining(a, .limited(limit)) catch |e| switch (e) {
            error.StreamTooLong => error.TooLarge,
            else => e,
        };
    }

    pub fn writeWorkspace(s: *const Store, a: std.mem.Allocator, conv: []const u8, rel: []const u8, data: []const u8) !void {
        return s.writeFile(a, conv, rel, data, false);
    }

    /// `copy`: an upload's own copy, its mtime set a second back. A file clock can be coarse
    /// (Windows: up to 16 ms), so an edit of the same size right after would else carry the
    /// same signature, and the old text would be served for it.
    fn writeFile(s: *const Store, a: std.mem.Allocator, conv: []const u8, rel: []const u8, data: []const u8, copy: bool) !void {
        const clean = try cleanPath(a, rel);
        var dir = try cwd().openDir(s.io, try s.workspace(a, conv), .{});
        defer dir.close(s.io);
        // no way out through a symlink run_code left behind
        const f = try beneath.create(s.io, dir, clean);
        defer f.close(s.io);
        try f.writeStreamingAll(s.io, data);
        if (copy) f.setTimestamps(s.io, .{ .modify_timestamp = .{ .new = .{ .nanoseconds = std.Io.Clock.real.now(s.io).nanoseconds - std.time.ns_per_s } } }) catch {};
    }

    /// Copy upload `id` to the workspace as `rel` when it was never copied under this id or the
    /// file is gone, and record its signature: an edit by the agent survives a re-render, and a
    /// re-upload under the same name (new id) replaces the old file.
    pub fn writeWorkspaceIfNew(s: *const Store, a: std.mem.Allocator, conv: []const u8, id: []const u8, rel: []const u8, data: []const u8) !void {
        if (s.recordedSig(a, conv, id) != null and !std.meta.isError(s.workspaceSig(a, conv, rel))) return;
        try s.writeFile(a, conv, rel, data, true);
        s.recordSig(a, conv, id, rel) catch {};
    }

    /// Identity of the workspace copy `attachBlock` wrote: size+mtime+ctime+inode,
    /// so an unedited attachment is recognised without rereading the upload.
    /// ctime is the load-bearing field: it bumps on every write, chmod and rename,
    /// and cannot be set back (utimensat cannot forge it), unlike mtime. Same-size
    /// rewrite with mtime restored, rename-swap and hardlink-alias edits all change
    /// it (inode catches the rename); tested in builtins_test. A read does not bump
    /// ctime, so reading the workspace copy in attachedText is safe.
    pub const Sig = struct { size: u64, mtime: i96, ctime: i96, inode: u64 };

    fn sigPath(s: *const Store, a: std.mem.Allocator, conv: []const u8, id: []const u8) ![]const u8 {
        try checkConv(conv);
        try checkId(id);
        return s.path(a, &.{ "attached", try std.fmt.allocPrint(a, "{s}-{s}.sig", .{ conv, id }) });
    }

    fn markPath(s: *const Store, a: std.mem.Allocator, conv: []const u8, id: []const u8) ![]const u8 {
        try checkConv(conv);
        try checkId(id);
        return s.path(a, &.{ "attached", try std.fmt.allocPrint(a, "{s}-{s}.unp", .{ conv, id }) });
    }

    fn workspaceSig(s: *const Store, a: std.mem.Allocator, conv: []const u8, rel: []const u8) !Sig {
        const clean = try cleanPath(a, rel);
        var dir = try cwd().openDir(s.io, try s.workspace(a, conv), .{});
        defer dir.close(s.io);
        const f = try beneath.openRead(s.io, dir, clean);
        defer f.close(s.io);
        const st = try f.stat(s.io);
        return .{ .size = st.size, .mtime = st.mtime.nanoseconds, .ctime = st.ctime.nanoseconds, .inode = @bitCast(st.inode) };
    }

    /// The recorded signature of the workspace copy for `id`, if any.
    pub fn recordedSig(s: *const Store, a: std.mem.Allocator, conv: []const u8, id: []const u8) ?Sig {
        const p = s.sigPath(a, conv, id) catch return null;
        const raw = cwd().readFileAlloc(s.io, p, a, .limited(512)) catch return null;
        var it = std.mem.tokenizeAny(u8, raw, " \r\n\t");
        const size = std.fmt.parseInt(u64, it.next() orelse return null, 10) catch return null;
        const mtime = std.fmt.parseInt(i96, it.next() orelse return null, 10) catch return null;
        const ctime = std.fmt.parseInt(i96, it.next() orelse return null, 10) catch return null;
        const inode = std.fmt.parseInt(u64, it.next() orelse return null, 10) catch return null;
        return .{ .size = size, .mtime = mtime, .ctime = ctime, .inode = inode };
    }

    /// Whether `now` can be trusted as the untouched attach copy recorded as `rec`: a
    /// zero ctime (a filesystem that reports none) carries no identity, so fall back.
    pub fn sigMatches(rec: Sig, now: Sig) bool {
        return rec.ctime != 0 and std.meta.eql(rec, now);
    }

    /// Whether the workspace copy of `rel` is still the untouched attach copy of `id`.
    pub fn isUnedited(s: *const Store, a: std.mem.Allocator, conv: []const u8, id: []const u8, rel: []const u8) bool {
        const rec = s.recordedSig(a, conv, id) orelse return false;
        const now = s.workspaceSig(a, conv, rel) catch return false;
        return sigMatches(rec, now);
    }

    fn recordSig(s: *const Store, a: std.mem.Allocator, conv: []const u8, id: []const u8, rel: []const u8) !void {
        const sig = try s.workspaceSig(a, conv, rel);
        try cwd().createDirPath(s.io, try s.path(a, &.{"attached"}));
        try cwd().writeFile(s.io, .{ .sub_path = try s.sigPath(a, conv, id), .data = try std.fmt.allocPrint(a, "{d} {d} {d} {d}\n", .{ sig.size, sig.mtime, sig.ctime, sig.inode }) });
    }

    fn attachedPath(s: *const Store, a: std.mem.Allocator, conv: []const u8) ![]const u8 {
        try checkConv(conv);
        return s.path(a, &.{ "attached", conv });
    }

    /// The documents attached to the conversation so far. The list lives at
    /// <root>/attached/<conv>, outside the workspace, so guest code cannot forge ids
    /// into it (an old workspace .zinc-attached is ignored: it may be forged).
    pub fn attached(s: *const Store, a: std.mem.Allocator, conv: []const u8) ![]Info {
        const p = try s.attachedPath(a, conv);
        const raw = cwd().readFileAlloc(s.io, p, a, .limited(1 << 20)) catch return &.{};
        var out: std.ArrayList(Info) = .empty;
        var it = std.mem.tokenizeScalar(u8, raw, '\n');
        while (it.next()) |id| try out.append(a, s.info(a, id) catch continue);
        return out.items;
    }

    fn addAttached(s: *const Store, a: std.mem.Allocator, conv: []const u8, id: []const u8) !void {
        const p = try s.attachedPath(a, conv);
        try cwd().createDirPath(s.io, try s.path(a, &.{"attached"}));
        // only a missing list starts a new one: any other error must not wipe the earlier ids
        const list = cwd().readFileAlloc(s.io, p, a, .limited(1 << 20)) catch |e| if (e == error.FileNotFound) "" else return e;
        if (std.mem.indexOf(u8, list, id) == null) try cwd().writeFile(s.io, .{ .sub_path = p, .data = try std.fmt.allocPrint(a, "{s}{s}\n", .{ list, id }) });
    }

    /// Put file `id` into the conversation (workspace copy, archives unpacked) and return
    /// the text for the user message: the document whole, or a note when it is huge.
    /// Repeat calls (every render) leave an existing copy alone, so the agent's edits stay.
    pub fn attachBlock(s: *const Store, a: std.mem.Allocator, _: ?std.Io, conv: []const u8, id: []const u8) ![]const u8 {
        const f = try s.info(a, id);
        switch (f.kind) {
            .archive => {
                const stem = try cleanName(a, stemOf(f.name));
                const mark = try s.markPath(a, conv, id);
                // the marker lives outside the workspace: the folder must still be there too
                const dir_here = if (cwd().access(s.io, try std.fs.path.join(a, &.{ try s.workspacePath(a, conv), stem }), .{})) |_| true else |_| false;
                if (dir_here and (if (cwd().access(s.io, mark, .{})) |_| true else |_| false)) {
                    return std.fmt.allocPrint(a, "\n\n[Attached archive {s}, in the workspace as {s}/]", .{ f.name, stem });
                }
                const names = try s.unpack(a, conv, stem, f.name, try s.read(a, id));
                var b: std.ArrayList(u8) = .empty;
                try b.print(a, "\n\n[Attached archive {s}, unpacked into the workspace as {s}/ ({d} files):", .{ f.name, stem, names.len });
                for (names[0..@min(names.len, 60)]) |n| try b.print(a, "\n{s}/{s}", .{ stem, n });
                if (names.len > 60) try b.appendSlice(a, "\n...");
                try b.appendSlice(a, "\nUse read_file to read them.]");
                try cwd().createDirPath(s.io, try s.path(a, &.{"attached"}));
                cwd().writeFile(s.io, .{ .sub_path = mark, .data = "1\n" }) catch {};
                return b.items;
            },
            .image => {
                try s.writeWorkspaceIfNew(a, conv, id, f.name, try s.read(a, id));
                return std.fmt.allocPrint(a, "\n\n[Attached image {s}, in the workspace]", .{f.name});
            },
            .document, .code => {
                // copy (and re-record its signature) only when new or gone: an edit stays
                if (s.recordedSig(a, conv, id) == null or std.meta.isError(s.workspaceSig(a, conv, f.name))) {
                    try s.writeFile(a, conv, f.name, try s.read(a, id), true);
                    try s.addAttached(a, conv, id);
                    s.recordSig(a, conv, id, f.name) catch {};
                }
                if (f.tokens > s.max_doc_tokens) return std.fmt.allocPrint(a, "\n\n[Attached file {s}: about {d} tokens, too large to include whole. Use search_files to find passages and read_file to read parts.]", .{ f.name, f.tokens });
                return std.fmt.allocPrint(a, "\n\n[Attached file {s}]\n{s}", .{ f.name, try s.text(a, id) });
            },
        }
    }

    /// Unpack a zip or tar(.gz) into workspace/<dest>/; the names written.
    fn unpack(s: *const Store, a: std.mem.Allocator, conv: []const u8, dest: []const u8, name: []const u8, data: []const u8) ![]const []const u8 {
        var names: std.ArrayList([]const u8) = .empty;
        var total: usize = 0;
        if (std.ascii.endsWithIgnoreCase(name, ".zip")) {
            const z = try zipr.Zip.open(a, data);
            for (z.entries) |e| {
                if (e.name.len == 0 or e.name[e.name.len - 1] == '/') continue;
                if (names.items.len >= s.max_entries) return error.TooManyFiles;
                const clean = cleanPath(a, e.name) catch continue;
                const body = try z.read(a, e, s.max_unpack - total);
                total += body.len;
                try s.writeWorkspace(a, conv, try std.fs.path.join(a, &.{ dest, clean }), body);
                try names.append(a, clean);
            }
            return names.items;
        }
        var in: std.Io.Reader = .fixed(data);
        var gz_buf: []u8 = &.{};
        var gz: std.compress.flate.Decompress = undefined;
        const src: *std.Io.Reader = if (data.len > 2 and data[0] == 0x1f and data[1] == 0x8b) blk: {
            gz_buf = try a.alloc(u8, std.compress.flate.max_window_len);
            gz = .init(&in, .gzip, gz_buf);
            break :blk &gz.reader;
        } else &in;
        var fnb: [std.fs.max_path_bytes]u8 = undefined;
        var lnb: [std.fs.max_path_bytes]u8 = undefined;
        var it: std.tar.Iterator = .init(src, .{ .file_name_buffer = &fnb, .link_name_buffer = &lnb });
        while (try it.next()) |e| {
            if (e.kind != .file) continue;
            if (names.items.len >= s.max_entries) return error.TooManyFiles;
            if (e.size > s.max_unpack - total) return error.TooLarge;
            total += e.size;
            var w: std.Io.Writer.Allocating = .init(a);
            try it.streamRemaining(e, &w.writer);
            const clean = cleanPath(a, e.name) catch continue;
            try s.writeWorkspace(a, conv, try std.fs.path.join(a, &.{ dest, clean }), w.written());
            try names.append(a, clean);
        }
        return names.items;
    }
};

fn stemOf(name: []const u8) []const u8 {
    for ([_][]const u8{ ".tar.gz", ".tgz", ".zip", ".tar" }) |e| if (std.ascii.endsWithIgnoreCase(name, e)) return name[0 .. name.len - e.len];
    return name;
}

pub fn checkId(id: []const u8) !void {
    if (id.len == 0 or id.len > 32) return error.BadId;
    for (id) |c| if (!std.ascii.isHex(c)) return error.BadId;
}

pub fn checkConv(c: []const u8) !void {
    if (c.len == 0 or c.len > 80) return error.BadConversation;
    for (c) |x| if (!std.ascii.isAlphanumeric(x) and x != '-' and x != '_') return error.BadConversation;
}

/// A base name safe on disk: no separators, no control characters, not "." or "..".
fn cleanName(a: std.mem.Allocator, in: []const u8) ![]const u8 {
    const base = std.fs.path.basename(std.mem.replaceOwned(u8, a, in, "\\", "/") catch in);
    var out = try a.dupe(u8, if (base.len > 200) base[base.len - 200 ..] else base);
    for (out) |*c| if (c.* < 0x20 or c.* == '/' or c.* == 0x7f) {
        c.* = '_';
    };
    if (out.len == 0 or std.mem.eql(u8, out, ".") or std.mem.eql(u8, out, "..")) out = try a.dupe(u8, "file");
    return out;
}

/// A relative path inside a workspace, or error.BadPath.
pub fn cleanPath(a: std.mem.Allocator, in: []const u8) ![]const u8 {
    var parts: std.ArrayList([]const u8) = .empty;
    var it = std.mem.tokenizeAny(u8, in, "/\\");
    while (it.next()) |p| {
        if (std.mem.eql(u8, p, ".")) continue;
        if (std.mem.eql(u8, p, "..") or p.len > 255) return error.BadPath;
        for (p) |c| if (c < 0x20) return error.BadPath;
        try parts.append(a, p);
    }
    if (parts.items.len == 0 or parts.items.len > 32) return error.BadPath;
    return std.mem.join(a, "/", parts.items);
}

test "paths stay inside the workspace" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("a/b.txt", try cleanPath(a, "/a/./b.txt"));
    try std.testing.expectError(error.BadPath, cleanPath(a, "a/../../etc/passwd"));
    try std.testing.expectError(error.BadPath, cleanPath(a, ""));
    try std.testing.expectEqualStrings("passwd", try cleanName(a, "../../etc/passwd"));
    try std.testing.expectError(error.BadConversation, checkConv("../x"));
    try std.testing.expectError(error.BadId, checkId("zz"));
}

test {
    _ = @import("files_test.zig");
    _ = @import("beneath.zig");
}
