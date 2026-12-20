//! Conversations on disk (docs/29): `<dir>/<id>.jsonl`, one record a line, appended with
//! fsync; `<dir>/index.json` (atomic rewrite) lists them with titles, previews and search
//! text. Records: {"t":"conv",id,created,title} first, {"t":"msg",msg:{id,role,...}} adds a
//! message or replaces the one with its id, {"t":"drop",id}, {"t":"title",title}, and the
//! compaction pair {"t":"compact",rec} and {"t":"uncompact",id,hold_until?}. A torn
//! or bad line is skipped. The index is a cache: entries whose file size changed are rebuilt.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const Value = std.json.Value;

pub const Conv = struct {
    arena: std.heap.ArenaAllocator,
    id: []const u8,
    title: []const u8 = "",
    created: i64 = 0,
    updated: i64 = 0,
    /// Objects: id, role, content, reasoning?, tools?, attachments?, stats?, settings?, time.
    msgs: std.ArrayList(Value) = .empty,
    /// Compaction records in order, rewound ones removed (compact.zig). The messages are never changed by one.
    compactions: std.ArrayList(Value) = .empty,
    hold_until: usize = 0,

    pub fn deinit(c: *Conv) void {
        c.arena.deinit();
    }
    pub fn a(c: *Conv) std.mem.Allocator {
        return c.arena.allocator();
    }
};

pub const Entry = struct {
    id: []const u8,
    title: []const u8,
    created: i64 = 0,
    updated: i64,
    messages: usize,
    preview: []const u8,
    /// Lowercased message text (capped) for search; not sent to clients.
    text: []const u8 = "",
    bytes: u64 = 0,
};

const text_cap = 32 << 10;

pub const Store = struct {
    io: std.Io,
    dir: []const u8,
    lock: std.Io.Mutex = .init,

    /// `<home>/<data dir>/conversations`.
    pub fn defaultDir(a: std.mem.Allocator, io: std.Io, home: []const u8) ![]u8 {
        return std.fmt.allocPrint(a, "{s}/{s}/conversations", .{ home, @import("../config.zig").dataDirName(io, home) });
    }

    fn path(s: *Store, buf: []u8, id: []const u8, ext: []const u8) ![]const u8 {
        if (!validId(id)) return error.BadId;
        return std.fmt.bufPrint(buf, "{s}/{s}{s}", .{ s.dir, id, ext });
    }

    /// A new conversation; returns its id (allocated with `a`).
    pub fn create(s: *Store, a: std.mem.Allocator, title: []const u8) ![]u8 {
        const id = try newId(a, s.io, 'c');
        errdefer a.free(id);
        const line = try std.json.Stringify.valueAlloc(a, .{ .t = "conv", .id = id, .created = nowMs(), .title = title }, .{});
        defer a.free(line);
        s.lock.lockUncancelable(s.io);
        defer s.lock.unlock(s.io);
        std.Io.Dir.cwd().createDirPath(s.io, s.dir) catch {};
        try s.appendRaw(id, line);
        var c = try s.loadLocked(a, id);
        defer c.deinit();
        try s.indexPut(a, &c);
        return id;
    }

    /// Append one record (a JSON object without newline).
    fn appendRaw(s: *Store, id: []const u8, line: []const u8) !void {
        var pb: [1024]u8 = undefined;
        const f = try std.Io.Dir.cwd().createFile(s.io, try s.path(&pb, id, ".jsonl"), .{ .truncate = false, .read = true });
        defer f.close(s.io);
        var end = try f.length(s.io);
        if (end > 0) { // after a torn line: start a fresh one
            var last: [1]u8 = undefined;
            if ((try f.readPositionalAll(s.io, &last, end - 1)) == 1 and last[0] != '\n') {
                try f.writePositionalAll(s.io, "\n", end);
                end += 1;
            }
        }
        try f.writePositionalAll(s.io, line, end);
        try f.writePositionalAll(s.io, "\n", end + line.len);
        try f.sync(s.io);
    }

    /// Append a record and refresh the index entry.
    pub fn append(s: *Store, a: std.mem.Allocator, id: []const u8, record: anytype) !void {
        const line = try std.json.Stringify.valueAlloc(a, record, .{ .emit_null_optional_fields = false });
        defer a.free(line);
        s.lock.lockUncancelable(s.io);
        defer s.lock.unlock(s.io);
        var pb: [1024]u8 = undefined;
        std.Io.Dir.cwd().access(s.io, try s.path(&pb, id, ".jsonl"), .{}) catch return error.NotFound;
        try s.appendRaw(id, line);
        var c = try s.loadLocked(a, id);
        defer c.deinit();
        try s.indexPut(a, &c);
    }

    /// Compare-and-set under the store lock: error.Stale unless the active compaction
    /// id still equals rec.base and rec.through is present.
    pub fn putCompaction(s: *Store, a: std.mem.Allocator, id: []const u8, rec: Value) !void {
        if (rec != .object) return error.Stale;
        const base = str(rec.object, "base") orelse return error.Stale;
        const through = str(rec.object, "through") orelse return error.Stale;
        if (through.len == 0) return error.Stale;
        s.lock.lockUncancelable(s.io);
        defer s.lock.unlock(s.io);
        var pb: [1024]u8 = undefined;
        std.Io.Dir.cwd().access(s.io, try s.path(&pb, id, ".jsonl"), .{}) catch return error.NotFound;
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        var cur = try s.loadLocked(arena.allocator(), id);
        defer cur.deinit();
        const act = @import("compact.zig").active(cur.msgs.items, cur.compactions.items);
        const cur_base = if (act) |x| str(x.rec.object, "id") orelse "" else "";
        if (!std.mem.eql(u8, cur_base, base)) return error.Stale;
        var found = false;
        for (cur.msgs.items) |m| {
            if (std.mem.eql(u8, str(m.object, "id") orelse "", through)) found = true;
        }
        if (!found) return error.Stale;
        const line = try std.json.Stringify.valueAlloc(a, .{ .t = "compact", .rec = rec }, .{});
        defer a.free(line);
        try s.appendRaw(id, line);
        var fresh = try s.loadLocked(a, id);
        defer fresh.deinit();
        try s.indexPut(a, &fresh);
    }
    pub fn rewindCompaction(s: *Store, a: std.mem.Allocator, id: []const u8, comp_id: []const u8) !void {
        return s.append(a, id, .{ .t = "uncompact", .id = comp_id });
    }
    pub fn rewindCompactionHold(s: *Store, a: std.mem.Allocator, id: []const u8, comp_id: []const u8, hold_until: usize) !void {
        return s.append(a, id, .{ .t = "uncompact", .id = comp_id, .hold_until = hold_until });
    }

    /// Add a message, or replace the one with the same id.
    pub fn putMsg(s: *Store, a: std.mem.Allocator, id: []const u8, msg: Value) !void {
        return s.append(a, id, .{ .t = "msg", .msg = msg });
    }
    pub fn dropMsg(s: *Store, a: std.mem.Allocator, id: []const u8, msg_id: []const u8) !void {
        return s.append(a, id, .{ .t = "drop", .id = msg_id });
    }
    pub fn rename(s: *Store, a: std.mem.Allocator, id: []const u8, title: []const u8) !void {
        return s.append(a, id, .{ .t = "title", .title = title });
    }

    pub fn load(s: *Store, a: std.mem.Allocator, id: []const u8) !Conv {
        s.lock.lockUncancelable(s.io);
        defer s.lock.unlock(s.io);
        return s.loadLocked(a, id);
    }

    fn loadLocked(s: *Store, gpa: std.mem.Allocator, id: []const u8) !Conv {
        var pb: [1024]u8 = undefined;
        const p = try s.path(&pb, id, ".jsonl");
        var c: Conv = .{ .arena = .init(gpa), .id = undefined };
        errdefer c.deinit();
        const a = c.a();
        c.id = try a.dupe(u8, id);
        const data = std.Io.Dir.cwd().readFileAlloc(s.io, p, a, .limited(1 << 30)) catch |e| return if (e == error.FileNotFound) error.NotFound else e;
        try replay(&c, data);
        if (std.Io.Dir.cwd().statFile(s.io, p, .{})) |st| {
            c.updated = @max(c.created, @as(i64, @intCast(@divTrunc(st.mtime.nanoseconds, std.time.ns_per_ms))));
        } else |_| {}
        return c;
    }

    /// Write the whole conversation at once (import, `zn chat`): temp file, then rename.
    pub fn rewrite(s: *Store, c: *Conv) !void {
        const a = c.a();
        var out: std.Io.Writer.Allocating = .init(a);
        try out.writer.print("{f}\n", .{std.json.fmt(.{ .t = "conv", .id = c.id, .created = c.created, .title = c.title }, .{})});
        for (c.msgs.items) |m| try out.writer.print("{f}\n", .{std.json.fmt(.{ .t = "msg", .msg = m }, .{})});
        for (c.compactions.items) |r| try out.writer.print("{f}\n", .{std.json.fmt(.{ .t = "compact", .rec = r }, .{})});
        s.lock.lockUncancelable(s.io);
        defer s.lock.unlock(s.io);
        std.Io.Dir.cwd().createDirPath(s.io, s.dir) catch {};
        var pb: [1024]u8 = undefined;
        try s.atomicWrite(try s.path(&pb, c.id, ".jsonl"), out.written());
        var fresh = try s.loadLocked(a, c.id);
        defer fresh.deinit();
        try s.indexPut(a, &fresh);
    }

    fn atomicWrite(s: *Store, p: []const u8, data: []const u8) !void {
        var tb: [1100]u8 = undefined;
        var rnd: [4]u8 = undefined;
        s.io.random(&rnd);
        const tmp = try std.fmt.bufPrint(&tb, "{s}.{x}.tmp", .{ p, std.mem.readInt(u32, &rnd, .little) });
        const f = try std.Io.Dir.cwd().createFile(s.io, tmp, .{});
        errdefer std.Io.Dir.cwd().deleteFile(s.io, tmp) catch {};
        {
            defer f.close(s.io);
            try f.writePositionalAll(s.io, data, 0);
            try f.sync(s.io);
        }
        try std.Io.Dir.cwd().rename(tmp, std.Io.Dir.cwd(), p, s.io);
    }

    pub fn delete(s: *Store, a: std.mem.Allocator, id: []const u8) !void {
        s.lock.lockUncancelable(s.io);
        defer s.lock.unlock(s.io);
        var pb: [1024]u8 = undefined;
        std.Io.Dir.cwd().deleteFile(s.io, try s.path(&pb, id, ".jsonl")) catch |e| return if (e == error.FileNotFound) error.NotFound else e;
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        var idx = try s.readIndex(arena.allocator());
        for (idx.items, 0..) |e, i| if (std.mem.eql(u8, e.id, id)) {
            _ = idx.orderedRemove(i);
            break;
        };
        try s.writeIndex(arena.allocator(), idx.items);
    }

    /// Newest first; `q` (case-insensitive) matches titles and message text.
    /// Everything is allocated with `a` (an arena).
    pub fn list(s: *Store, a: std.mem.Allocator, q: []const u8) ![]Entry {
        s.lock.lockUncancelable(s.io);
        defer s.lock.unlock(s.io);
        var idx = try s.readIndex(a);
        var changed = false;
        // the files are the truth: add missing or changed ones, drop entries without a file
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        if (std.Io.Dir.cwd().openDir(s.io, s.dir, .{ .iterate = true })) |d| {
            defer d.close(s.io);
            var it = d.iterate();
            while (try it.next(s.io)) |e| {
                if (e.kind != .file or !std.mem.endsWith(u8, e.name, ".jsonl")) continue;
                const id = try a.dupe(u8, e.name[0 .. e.name.len - 6]);
                if (!validId(id)) continue;
                try seen.put(a, id, {});
                const st = d.statFile(s.io, e.name, .{}) catch continue;
                const at = for (idx.items, 0..) |x, i| (if (std.mem.eql(u8, x.id, id)) break i) else null;
                if (at != null and idx.items[at.?].bytes == st.size) continue;
                var c = s.loadLocked(a, id) catch continue;
                const ent = try entryOf(a, &c, st.size);
                if (at) |i| idx.items[i] = ent else try idx.append(a, ent);
                changed = true;
            }
        } else |e| if (e != error.FileNotFound) return e; // a transient failure must not prune the index
        var i: usize = 0;
        while (i < idx.items.len) {
            if (seen.contains(idx.items[i].id)) i += 1 else {
                _ = idx.orderedRemove(i);
                changed = true;
            }
        }
        if (changed) s.writeIndex(a, idx.items) catch {};
        std.mem.sort(Entry, idx.items, {}, struct {
            fn lt(_: void, x: Entry, y: Entry) bool {
                return x.updated > y.updated;
            }
        }.lt);
        if (q.len == 0) return idx.items;
        const ql = try std.ascii.allocLowerString(a, q);
        var out: std.ArrayList(Entry) = .empty;
        for (idx.items) |e| {
            const tl = try std.ascii.allocLowerString(a, e.title);
            if (std.mem.indexOf(u8, tl, ql) != null or std.mem.indexOf(u8, e.text, ql) != null) try out.append(a, e);
        }
        return out.items;
    }

    fn readIndex(s: *Store, a: std.mem.Allocator) !std.ArrayList(Entry) {
        var pb: [1024]u8 = undefined;
        const p = try std.fmt.bufPrint(&pb, "{s}/index.json", .{s.dir});
        const data = std.Io.Dir.cwd().readFileAlloc(s.io, p, a, .limited(1 << 30)) catch return .empty;
        const items = std.json.parseFromSliceLeaky([]Entry, a, data, .{ .ignore_unknown_fields = true }) catch return .empty;
        return .fromOwnedSlice(items);
    }

    fn writeIndex(s: *Store, a: std.mem.Allocator, items: []const Entry) !void {
        var pb: [1024]u8 = undefined;
        const p = try std.fmt.bufPrint(&pb, "{s}/index.json", .{s.dir});
        const data = try std.json.Stringify.valueAlloc(a, items, .{});
        defer a.free(data);
        try s.atomicWrite(p, data);
    }

    fn indexPut(s: *Store, gpa: std.mem.Allocator, c: *Conv) !void {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        var pb: [1024]u8 = undefined;
        const st = try std.Io.Dir.cwd().statFile(s.io, try s.path(&pb, c.id, ".jsonl"), .{});
        var idx = try s.readIndex(a);
        const ent = try entryOf(a, c, st.size);
        const at = for (idx.items, 0..) |e, i| (if (std.mem.eql(u8, e.id, c.id)) break i) else null;
        if (at) |i| idx.items[i] = ent else try idx.append(a, ent);
        try s.writeIndex(a, idx.items);
    }
};

/// Apply the records in `data` to `c`.
pub fn replay(c: *Conv, data: []const u8) !void {
    const a = c.a();
    var lines = std.mem.splitScalar(u8, data, '\n');
    while (lines.next()) |line| {
        if (std.mem.trim(u8, line, " \t\r").len == 0) continue;
        const v = std.json.parseFromSliceLeaky(Value, a, line, .{}) catch |e| if (e == error.OutOfMemory) return e else continue; // torn or bad
        if (v != .object) continue;
        const o = v.object;
        const t = str(o, "t") orelse continue;
        if (std.mem.eql(u8, t, "conv")) {
            c.title = str(o, "title") orelse "";
            c.created = int(o, "created");
            c.updated = c.created;
        } else if (std.mem.eql(u8, t, "title")) {
            c.title = str(o, "title") orelse c.title;
        } else if (std.mem.eql(u8, t, "msg")) {
            const m = o.get("msg") orelse continue;
            if (m != .object) continue;
            const mid = str(m.object, "id") orelse continue;
            if (indexOf(c, mid)) |i| c.msgs.items[i] = m else try c.msgs.append(a, m);
            c.updated = @max(c.updated, int(m.object, "time"));
        } else if (std.mem.eql(u8, t, "compact")) {
            const r = o.get("rec") orelse continue;
            if (r == .object) try c.compactions.append(a, r);
        } else if (std.mem.eql(u8, t, "uncompact")) {
            const want = str(o, "id") orelse continue;
            for (c.compactions.items, 0..) |r, i| if (std.mem.eql(u8, str(r.object, "id") orelse "", want)) {
                _ = c.compactions.orderedRemove(i);
                break;
            };
            if (o.get("hold_until")) |h| {
                if (h == .integer and h.integer > 0) c.hold_until = @max(c.hold_until, @as(usize, @intCast(h.integer)));
            }
        } else if (std.mem.eql(u8, t, "drop")) {
            if (indexOf(c, str(o, "id") orelse continue)) |i| _ = c.msgs.orderedRemove(i);
        }
    }
}

pub fn indexOf(c: *const Conv, msg_id: []const u8) ?usize {
    for (c.msgs.items, 0..) |m, i| if (std.mem.eql(u8, str(m.object, "id") orelse "", msg_id)) return i;
    return null;
}

fn entryOf(a: std.mem.Allocator, c: *Conv, bytes: u64) !Entry {
    var text: std.ArrayList(u8) = .empty;
    var preview: []const u8 = "";
    for (c.msgs.items) |m| {
        const t = str(m.object, "content") orelse "";
        if (preview.len == 0 and t.len > 0) preview = t[0..utf8Cut(t, 120)];
        const room = text_cap -| text.items.len;
        if (room == 0) break;
        const part = t[0..utf8Cut(t, room)];
        for (part) |ch| try text.append(a, std.ascii.toLower(ch));
        try text.append(a, '\n');
    }
    return .{ .id = try a.dupe(u8, c.id), .title = try a.dupe(u8, c.title), .created = c.created, .updated = c.updated, .messages = c.msgs.items.len, .preview = try a.dupe(u8, preview), .text = text.items, .bytes = bytes };
}

/// The longest prefix of `s` within `n` bytes that does not split a character.
pub fn utf8Cut(s: []const u8, n: usize) usize {
    if (s.len <= n) return s.len;
    var i = n;
    while (i > 0 and s[i] & 0xc0 == 0x80) i -= 1;
    return i;
}

pub fn str(o: std.json.ObjectMap, k: []const u8) ?[]const u8 {
    const v = o.get(k) orelse return null;
    return if (v == .string) v.string else null;
}

fn int(o: std.json.ObjectMap, k: []const u8) i64 {
    const v = o.get(k) orelse return 0;
    return if (v == .integer) v.integer else 0;
}

/// 1-64 of [A-Za-z0-9_-]: safe as a file name.
pub fn validId(id: []const u8) bool {
    if (id.len == 0 or id.len > 64) return false;
    for (id) |ch| if (!std.ascii.isAlphanumeric(ch) and ch != '-' and ch != '_') return false;
    return true;
}

/// `prefix` + milliseconds + random, in hex.
pub fn newId(a: std.mem.Allocator, io: std.Io, prefix: u8) ![]u8 {
    var r: [8]u8 = undefined;
    io.random(&r);
    return std.fmt.allocPrint(a, "{c}{x}{x:0>16}", .{ prefix, nowMs(), std.mem.readInt(u64, &r, .little) });
}

pub fn nowMs() i64 {
    var ts: libc.timespec = undefined;
    _ = libc.clock_gettime(.REALTIME, &ts);
    return @as(i64, ts.sec) * 1000 + @divTrunc(@as(i64, ts.nsec), 1_000_000);
}

/// A message object (strings copied into `a`).
pub fn message(a: std.mem.Allocator, id: []const u8, role: []const u8, content: []const u8) !Value {
    var o: std.json.ObjectMap = .empty;
    try o.put(a, "id", .{ .string = try a.dupe(u8, id) });
    try o.put(a, "role", .{ .string = try a.dupe(u8, role) });
    try o.put(a, "content", .{ .string = try a.dupe(u8, content) });
    try o.put(a, "time", .{ .integer = nowMs() });
    return .{ .object = o };
}

test "store: create, messages, replace, drop, rename, search, torn line, delete" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var s: Store = .{ .io = io, .dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/conv", .{tmp.sub_path}) };
    const id = try s.create(a, "");
    try std.testing.expect(validId(id));
    try s.putMsg(a, id, try message(a, "m1", "user", "Hello Zebra"));
    var m2 = try message(a, "m2", "assistant", "partial");
    try s.putMsg(a, id, m2);
    try m2.object.put(a, "content", .{ .string = "done reply" });
    try m2.object.put(a, "tools", try std.json.parseFromSliceLeaky(Value, a, "[{\"id\":\"t1\",\"name\":\"web_search\"}]", .{}));
    try s.putMsg(a, id, m2);
    try s.putMsg(a, id, try message(a, "m3", "user", "gone"));
    try s.dropMsg(a, id, "m3");
    try s.rename(a, id, "Zoo talk");
    var c = try s.load(gpa, id);
    defer c.deinit();
    try std.testing.expectEqual(@as(usize, 2), c.msgs.items.len);
    try std.testing.expectEqualStrings("done reply", str(c.msgs.items[1].object, "content").?);
    try std.testing.expect(c.msgs.items[1].object.get("tools").? == .array);
    try std.testing.expectEqualStrings("Zoo talk", c.title);

    const id2 = try s.create(a, "other");
    try std.testing.expectEqual(@as(usize, 2), (try s.list(a, "")).len);
    try std.testing.expectEqual(@as(usize, 2), (try s.readIndex(a)).items.len); // one entry each
    const hits = try s.list(a, "zebra");
    try std.testing.expectEqual(@as(usize, 1), hits.len);
    try std.testing.expectEqualStrings(id, hits[0].id);
    try std.testing.expectEqualStrings("Hello Zebra", hits[0].preview);
    try std.testing.expectEqual(@as(usize, 1), (try s.list(a, "OTHER")).len);

    // a torn last line is dropped, and the next append still lands on its own line
    const p = try std.fmt.allocPrint(a, "{s}/{s}.jsonl", .{ s.dir, id });
    const f = try std.Io.Dir.cwd().openFile(io, p, .{ .mode = .read_write });
    try f.writePositionalAll(io, "{\"t\":\"msg\",\"msg\":{\"id\":\"m9\",\"ro", try f.length(io));
    f.close(io);
    var torn = try s.load(gpa, id);
    torn.deinit();
    try s.putMsg(a, id, try message(a, "m4", "user", "after"));
    var c2 = try s.load(gpa, id);
    defer c2.deinit();
    try std.testing.expectEqual(@as(usize, 3), c2.msgs.items.len);
    // the index is a cache: lost, it is rebuilt from the files
    try std.Io.Dir.cwd().deleteFile(io, try std.fmt.allocPrint(a, "{s}/index.json", .{s.dir}));
    try std.testing.expectEqual(@as(usize, 1), (try s.list(a, "after")).len);

    try s.delete(a, id2);
    try std.testing.expectEqual(@as(usize, 1), (try s.list(a, "")).len);
    try std.testing.expectError(error.NotFound, s.load(gpa, id2));
    try std.testing.expectError(error.BadId, s.load(gpa, "../etc"));
}
