//! Retention for stateless /v1 run_code workspaces (`workspaces/chat-<hex>`, one per request
//! without "zinc_conversation"): older than `max_age_s` go, then the oldest until the rest
//! fit `cap_bytes`, never one written to in the last `recent_s` (a live remote chat's: owner
//! 12-12). A workspace named by a stored conversation is never touched.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const sf = @import("sandbox_files.zig");
const shutdown = @import("../sys/shutdown.zig");

pub const max_age_s: i64 = 7 * 24 * 3600;
pub const cap_bytes: u64 = 10 << 30;
pub const recent_s: i64 = 24 * 3600;
pub const prefix = "chat-";
pub const remote_prefix = "chatremote-";

pub const Stats = struct { removed: usize = 0, bytes: u64 = 0, kept: usize = 0 };

const Ws = struct { name: []const u8, orig: []const u8, bytes: u64, newest_s: i64, cut: bool, leftover: bool };

const Meas = struct { bytes: u64, newest_s: i64, cut: bool };

const gc_prefix = ".gc-";

/// The workspace a `.gc-<name>-<hex>` leftover was renamed from, if it is one.
fn originOf(n: []const u8) ?[]const u8 {
    if (!std.mem.startsWith(u8, n, gc_prefix)) return null;
    const rest = n[gc_prefix.len..];
    const dash = std.mem.lastIndexOfScalar(u8, rest, '-') orelse return null;
    const o = rest[0..dash];
    if (!(std.mem.startsWith(u8, o, prefix) or std.mem.startsWith(u8, o, remote_prefix))) return null;
    return o;
}

/// Size and newest write time (seconds) of one workspace; null if it cannot be read. A guest can
/// stamp any mtime, so one after `now_s` is ignored; the dir's ctime (not settable) is the floor,
/// unless `moved`: a rename changes the ctime, so a renamed dir is judged by its contents.
fn measure(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, name: []const u8, path: []const u8, now_s: i64, moved: bool) ?Meas {
    var cut = false;
    const snap = sf.snapshotCut(a, io, path, &cut) catch return null;
    const st = dir.statFile(io, name, .{}) catch return null;
    const ns = std.time.ns_per_s;
    const limit: i96 = @as(i96, now_s) * ns;
    var newest: i96 = if (moved) 0 else @min(st.ctime.nanoseconds, limit);
    if (st.mtime.nanoseconds <= limit) newest = @max(newest, st.mtime.nanoseconds);
    var vit = snap.valueIterator();
    while (vit.next()) |v| {
        newest = @max(newest, @min(v.ctime, limit));
        if (v.mtime <= limit) newest = @max(newest, v.mtime);
    }
    return .{ .bytes = if (cut) 0 else sf.usage(snap, false), .newest_s = @intCast(@divTrunc(newest, ns)), .cut = cut };
}

fn oldestFirst(_: void, x: Ws, y: Ws) bool {
    return x.newest_s < y.newest_s;
}

var warned_cut = std.atomic.Value(bool).init(false);

/// Give every directory under `parent/name` u+rwx (never following a symlink): the guest may
/// have made one mode 000, which deleteTree cannot enter.
fn unlock(io: std.Io, parent: std.Io.Dir, name: []const u8, depth: usize) void {
    if (@import("builtin").os.tag == .windows or depth > 64) return; // Windows: no mode bits to clear
    parent.setFilePermissions(io, name, .fromMode(0o700), .{ .follow_symlinks = false }) catch return;
    var d = parent.openDir(io, name, .{ .iterate = true, .follow_symlinks = false }) catch return;
    defer d.close(io);
    var it = d.iterate();
    while (it.next(io) catch null) |e| if (e.kind == .directory) unlock(io, d, e.name, depth + 1);
}

/// One pass over `<data>/workspaces`. `referenced`: conversation ids that own workspaces.
/// A workspace is renamed to `.gc-<name>-<hex>` before it is deleted and measured again there:
/// a conversation that resumed meanwhile finds its name free (a new empty workspace) or its
/// files back, never a half-deleted tree. A walk that hit its entry cap is never deleted.
pub fn sweep(gpa: std.mem.Allocator, io: std.Io, data: []const u8, referenced: []const []const u8, now_s: i64, age_s: i64, cap: u64) !Stats {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const root = try std.fs.path.join(a, &.{ data, "workspaces" });
    var dir = std.Io.Dir.cwd().openDir(io, root, .{ .iterate = true }) catch return .{};
    defer dir.close(io);
    var list: std.ArrayList(Ws) = .empty;
    var it = dir.iterate();
    outer: while (try it.next(io)) |e| {
        if (e.kind != .directory) continue;
        const leftover = originOf(e.name);
        const orig = leftover orelse e.name;
        if (!(std.mem.startsWith(u8, orig, prefix) or std.mem.startsWith(u8, orig, remote_prefix))) continue;
        for (referenced) |r| if (std.mem.eql(u8, r, orig)) continue :outer;
        const name = try a.dupe(u8, e.name);
        const path = try std.fs.path.join(a, &.{ root, name });
        const m = measure(a, io, dir, name, path, now_s, leftover != null) orelse continue;
        try list.append(a, .{ .name = name, .orig = try a.dupe(u8, orig), .bytes = m.bytes, .newest_s = m.newest_s, .cut = m.cut, .leftover = leftover != null });
    }
    std.mem.sort(Ws, list.items, {}, oldestFirst);
    var total: u64 = 0;
    for (list.items) |w| total +|= w.bytes;
    var st: Stats = .{};
    for (list.items) |w| {
        const old = now_s - w.newest_s > age_s;
        const recent = now_s - w.newest_s < recent_s; // the cap never takes one in use
        if (w.cut) { // newest_s comes from the part that was walked: never delete on that
            if (!warned_cut.swap(true, .acq_rel)) std.debug.print("zn serve: workspace {s} has more than {d} entries: kept, never swept\n", .{ w.orig, sf.max_walk });
            st.kept += 1;
            continue;
        }
        if (w.leftover and recent) { // a crash between rename and delete: give it back its name
            dir.rename(w.name, dir, w.orig, io) catch {};
            st.kept += 1;
            continue;
        }
        if (!old and (total <= cap or recent)) {
            st.kept += 1;
            continue;
        }
        var tmp = w.name;
        if (!w.leftover) {
            var rnd: [8]u8 = undefined;
            io.random(&rnd);
            tmp = std.fmt.allocPrint(a, "{s}{s}-{x}", .{ gc_prefix, w.orig, &rnd }) catch continue;
            dir.rename(w.name, dir, tmp, io) catch {
                st.kept += 1;
                continue;
            };
        }
        // the snapshot may be minutes old: written since, or fresh, means in use: give it back
        const path = std.fs.path.join(a, &.{ root, tmp }) catch continue;
        const again = measure(a, io, dir, tmp, path, now_s, true);
        if (again == null or again.?.cut or again.?.newest_s > w.newest_s or now_s - again.?.newest_s < recent_s) {
            if (!w.leftover) dir.rename(tmp, dir, w.orig, io) catch {}; // name taken: stays as a .gc- leftover
            st.kept += 1;
            continue;
        }
        dir.deleteTree(io, tmp) catch {
            unlock(io, dir, tmp, 0);
            dir.deleteTree(io, tmp) catch {
                st.kept += 1;
                continue;
            };
        };
        total -|= w.bytes;
        st.removed += 1;
        st.bytes +|= w.bytes;
    }
    return st;
}

/// Earlier than this the wall clock is wrong (a build-time date, 2026-12-01).
pub const clock_floor_s: i64 = 1796083200;

/// Whether the wall clock can be trusted for a sweep: past the floor, and not jumped against the
/// monotonic clock since the last one (`last_wall` 0: no earlier sweep).
pub fn clockOk(now_s: i64, last_wall: i64, mono_s: i64, last_mono: i64) bool {
    if (now_s < clock_floor_s) return false;
    if (last_wall == 0) return true;
    const drift = (now_s - last_wall) - (mono_s - last_mono);
    return drift < 600 and drift > -600;
}

fn nowS(io: std.Io) i64 {
    return @intCast(@divTrunc(std.Io.Clock.real.now(io).nanoseconds, std.time.ns_per_s));
}

/// The ids of the stored conversations (the store's own list).
pub const Referenced = *const fn (ctx: *anyopaque, a: std.mem.Allocator) anyerror![]const []const u8;

pub const Job = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    data: []const u8,
    ctx: *anyopaque,
    referenced: Referenced,
    every_s: u64 = 3600,
    done: std.atomic.Value(bool) = .init(false),
    last_wall: i64 = 0,
    last_mono: i64 = 0,

    pub fn once(j: *Job) void {
        var arena = std.heap.ArenaAllocator.init(j.gpa);
        defer arena.deinit();
        const refs = j.referenced(j.ctx, arena.allocator()) catch return; // unsure what is owned: touch nothing
        const now = nowS(j.io);
        const mono: i64 = @intCast(@divTrunc(std.Io.Clock.awake.now(j.io).nanoseconds, std.time.ns_per_s));
        const ok = clockOk(now, j.last_wall, mono, j.last_mono);
        j.last_wall = now;
        j.last_mono = mono;
        if (!ok) { // an age judged on a wrong clock could delete a live workspace
            std.debug.print("zn serve: workspace sweep skipped: the clock looks wrong\n", .{});
            return;
        }
        const st = sweep(j.gpa, j.io, j.data, refs, now, max_age_s, cap_bytes) catch return;
        if (st.removed > 0) std.debug.print("zn serve: removed {d} stale run_code workspaces ({d} MB)\n", .{ st.removed, st.bytes >> 20 });
    }

    /// At start, then every `every_s` until `done` is set.
    pub fn run(j: *Job) void {
        j.once();
        var waited: u64 = 0;
        while (!j.done.load(.acquire)) {
            // poll the shutdown self-pipe in 20 ms slices: a stop (or done) must not
            // wait out a whole second, and a second Ctrl+C writes to the same pipe
            if (@import("builtin").os.tag == .windows) {
                var ts: libc.timespec = .{ .sec = 0, .nsec = 20 * std.time.ns_per_ms };
                _ = libc.nanosleep(&ts, null);
            } else {
                var pfd = [_]libc.pollfd{.{ .fd = shutdown.fd(), .events = libc.POLL.IN, .revents = 0 }};
                if (pfd[0].fd >= 0) {
                    _ = libc.poll(&pfd, 1, 20);
                } else {
                    var ts: libc.timespec = .{ .sec = 0, .nsec = 20 * std.time.ns_per_ms };
                    _ = libc.nanosleep(&ts, null);
                }
            }
            if (j.done.load(.acquire) or shutdown.requested()) break;
            waited += 20;
            if (waited >= j.every_s * 1000) {
                waited = 0;
                j.once();
            }
        }
    }
};

test "sweep: old and over-cap stateless workspaces go, referenced and others stay" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const data = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    for ([_][]const u8{ "chat-aaaa", "chat-bbbb", "chat-cccc", "chat-owned", "c1" }) |n| {
        const p = try std.fmt.allocPrint(a, "{s}/workspaces/{s}", .{ data, n });
        try std.Io.Dir.cwd().createDirPath(io, p);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/f.txt", .{p}), .data = "0123456789" });
    }
    const refs: []const []const u8 = &.{"chat-owned"};
    // a week later than the files: everything stateless and unreferenced is stale
    const later = nowS(io) + max_age_s + 60;
    const st = try sweep(std.testing.allocator, io, data, refs, later, max_age_s, cap_bytes);
    try std.testing.expectEqual(@as(usize, 3), st.removed);
    var ws = try std.Io.Dir.cwd().openDir(io, try std.fmt.allocPrint(a, "{s}/workspaces", .{data}), .{ .iterate = true });
    defer ws.close(io);
    try std.testing.expect(!std.meta.isError(ws.statFile(io, "chat-owned", .{})));
    try std.testing.expect(!std.meta.isError(ws.statFile(io, "c1", .{})));
    try std.testing.expect(std.meta.isError(ws.statFile(io, "chat-aaaa", .{})));
    // fresh ones stay; over the cap the oldest go first
    for ([_][]const u8{ "chat-n1", "chat-n2" }) |n| {
        const p = try std.fmt.allocPrint(a, "{s}/workspaces/{s}", .{ data, n });
        try std.Io.Dir.cwd().createDirPath(io, p);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/f.txt", .{p}), .data = "0123456789" });
    }
    const keep = try sweep(std.testing.allocator, io, data, refs, nowS(io), max_age_s, 1 << 20);
    try std.testing.expectEqual(@as(usize, 0), keep.removed);
    // Windows: sandbox_files sees no files (no openat; the sandbox is off), so no sizes for the cap
    if (@import("builtin").os.tag == .windows) return;
    // written to in the last day: the cap leaves them, even 20 bytes over a 10-byte cap
    const fresh = try sweep(std.testing.allocator, io, data, refs, nowS(io), max_age_s, 10);
    try std.testing.expectEqual(@as(usize, 0), fresh.removed);
    // Windows: sandbox_files sees no files (no openat; the sandbox is off), so no sizes for the cap
    if (@import("builtin").os.tag == .windows) return;
    const cut = try sweep(std.testing.allocator, io, data, refs, nowS(io) + recent_s + 3600, max_age_s, 10);
    try std.testing.expectEqual(@as(usize, 1), cut.removed); // a day on: 20 bytes over a 10-byte cap, one goes
}

test "B7: stale chatremote- workspaces are swept, referenced and fresh ones stay" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const data = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    for ([_][]const u8{ "chatremote-old", "chatremote-owned", "chat-aaaa" }) |n| {
        const p = try std.fmt.allocPrint(a, "{s}/workspaces/{s}", .{ data, n });
        try std.Io.Dir.cwd().createDirPath(io, p);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/f.txt", .{p}), .data = "0123456789" });
    }
    const refs: []const []const u8 = &.{"chatremote-owned"};
    const later = nowS(io) + max_age_s + 60;
    const st = try sweep(std.testing.allocator, io, data, refs, later, max_age_s, cap_bytes);
    // stale chatremote-old and chat-aaaa go; referenced chatremote-owned stays
    try std.testing.expectEqual(@as(usize, 2), st.removed);
    var ws = try std.Io.Dir.cwd().openDir(io, try std.fmt.allocPrint(a, "{s}/workspaces", .{data}), .{ .iterate = true });
    defer ws.close(io);
    try std.testing.expect(!std.meta.isError(ws.statFile(io, "chatremote-owned", .{})));
    try std.testing.expect(std.meta.isError(ws.statFile(io, "chatremote-old", .{})));
    try std.testing.expect(std.meta.isError(ws.statFile(io, "chat-aaaa", .{})));
    // a fresh chatremote- stays under the cap
    const p2 = try std.fmt.allocPrint(a, "{s}/workspaces/chatremote-fresh", .{data});
    try std.Io.Dir.cwd().createDirPath(io, p2);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/f.txt", .{p2}), .data = "0123456789" });
    const keep = try sweep(std.testing.allocator, io, data, refs, nowS(io), max_age_s, cap_bytes);
    try std.testing.expectEqual(@as(usize, 0), keep.removed);
    try std.testing.expect(!std.meta.isError(ws.statFile(io, "chatremote-fresh", .{})));
}

fn mk(a: std.mem.Allocator, io: std.Io, data: []const u8, name: []const u8, n: usize) !void {
    const p = try std.fmt.allocPrint(a, "{s}/workspaces/{s}", .{ data, name });
    try std.Io.Dir.cwd().createDirPath(io, p);
    for (0..n) |i| try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/f{d}.txt", .{ p, i }), .data = "0123456789" });
}

test "a future mtime does not keep a workspace forever (tools1 #32)" {
    if (@import("builtin").os.tag == .windows) return;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const data = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    try mk(a, io, data, "chat-future", 1);
    const f = try std.Io.Dir.cwd().openFile(io, try std.fmt.allocPrint(a, "{s}/workspaces/chat-future/f0.txt", .{data}), .{});
    defer f.close(io);
    try f.setTimestamps(io, .{ .modify_timestamp = .{ .new = .{ .nanoseconds = 4_102_444_800 * std.time.ns_per_s } } });
    const st = try sweep(std.testing.allocator, io, data, &.{}, nowS(io) + max_age_s + 60, max_age_s, cap_bytes);
    try std.testing.expectEqual(@as(usize, 1), st.removed);
}

test "a cut walk does not make every idle workspace over the cap (tools1 #33)" {
    if (@import("builtin").os.tag == .windows) return;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const data = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    try mk(a, io, data, "chat-big", 5);
    try mk(a, io, data, "chat-small", 1);
    sf.max_walk = 3;
    defer sf.max_walk = 100_000;
    // a day and a half on: neither is old (7 days), neither recent; only the cap could take them
    const st = try sweep(std.testing.allocator, io, data, &.{}, nowS(io) + recent_s + 3600, max_age_s, cap_bytes);
    try std.testing.expectEqual(@as(usize, 0), st.removed);
}

fn tmpData(a: std.mem.Allocator, tmp: *std.testing.TmpDir) ![]const u8 {
    return std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
}

test "a cut walk is never deleted, however old it looks (review 1)" {
    if (@import("builtin").os.tag == .windows) return;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const data = try tmpData(a, &tmp);
    try mk(a, io, data, "chat-huge", 6);
    sf.max_walk = 3;
    defer sf.max_walk = 100_000;
    const st = try sweep(std.testing.allocator, io, data, &.{}, nowS(io) + max_age_s + 60, max_age_s, cap_bytes);
    try std.testing.expectEqual(@as(usize, 0), st.removed);
}

test "a guest's mode 000 directory does not make a workspace uncollectable (review 3)" {
    if (@import("builtin").os.tag == .windows or std.c.geteuid() == 0) return;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const data = try tmpData(a, &tmp);
    try mk(a, io, data, "chat-locked", 1);
    const d = try std.fmt.allocPrint(a, "{s}/workspaces/chat-locked/d", .{data});
    try std.Io.Dir.cwd().createDirPath(io, d);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/x", .{d}), .data = "x" });
    try std.Io.Dir.cwd().setFilePermissions(io, d, .fromMode(0), .{});
    errdefer std.Io.Dir.cwd().setFilePermissions(io, d, .fromMode(0o700), .{}) catch {}; // never leave one behind
    const st = try sweep(std.testing.allocator, io, data, &.{}, nowS(io) + max_age_s + 60, max_age_s, cap_bytes);
    try std.testing.expectEqual(@as(usize, 1), st.removed);
}

test "a .gc- leftover: stale goes, recent gets its name back (review 2b)" {
    if (@import("builtin").os.tag == .windows) return;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const data = try tmpData(a, &tmp);
    try mk(a, io, data, ".gc-chat-old-00ff", 1);
    const st = try sweep(std.testing.allocator, io, data, &.{}, nowS(io) + max_age_s + 60, max_age_s, cap_bytes);
    try std.testing.expectEqual(@as(usize, 1), st.removed);
    try mk(a, io, data, ".gc-chat-live-00ff", 1);
    const st2 = try sweep(std.testing.allocator, io, data, &.{}, nowS(io), max_age_s, cap_bytes);
    try std.testing.expectEqual(@as(usize, 0), st2.removed);
    var ws = try std.Io.Dir.cwd().openDir(io, try std.fmt.allocPrint(a, "{s}/workspaces", .{data}), .{ .iterate = true });
    defer ws.close(io);
    try std.testing.expect(!std.meta.isError(ws.statFile(io, "chat-live", .{})));
    try std.testing.expect(std.meta.isError(ws.statFile(io, ".gc-chat-live-00ff", .{})));
}

test "the sweep trusts the wall clock only when it is sane (review 2c)" {
    const now = clock_floor_s + 1000;
    try std.testing.expect(clockOk(now, 0, 50, 0));
    try std.testing.expect(!clockOk(clock_floor_s - 1, 0, 50, 0)); // before the floor
    try std.testing.expect(clockOk(now, now - 3600, 3650, 50));
    try std.testing.expect(!clockOk(now, now - 3600, 3650, 3650 - 60)); // wall moved an hour, monotonic a minute
    try std.testing.expect(!clockOk(now - 7200, now, 100, 50)); // wall went back
}

test "workspaceDir touches an existing workspace (review 2a)" {
    if (@import("builtin").os.tag == .windows) return;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const data = try tmpData(a, &tmp);
    try mk(a, io, data, "chat-used", 1);
    const p = try std.fmt.allocPrint(a, "{s}/workspaces/chat-used", .{data});
    try std.Io.Dir.cwd().setTimestamps(io, p, .{ .modify_timestamp = .{ .new = .{ .nanoseconds = 1_000_000_000 } } });
    _ = try sf.workspaceDir(a, io, data, "chat-used");
    const st = try std.Io.Dir.cwd().statFile(io, p, .{});
    try std.testing.expect(st.mtime.nanoseconds > 1_000_000_000 * 2);
}
