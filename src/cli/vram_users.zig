//! Who else holds VRAM on this machine (`zn doctor`, serve startup): nvidia-smi's
//! per-process figures joined with /proc names, so a browser or Discord GPU process is
//! named instead of a bare "1 GiB free". Pure parsing is unit-tested; the live probe is
//! best-effort (no nvidia-smi, no names: nothing).
const std = @import("std");
const os = @import("../sys/os.zig");
const fsinfo = @import("fsinfo.zig");

pub const User = struct { pid: u32, mib: u64, name: []const u8 };

/// "1234, 1127" lines (nvidia-smi --query-compute-apps=pid,used_memory, csv,noheader,nounits).
/// Owned by `a` (free with a.free / list.deinit); parseSmi transfers the ArrayList buffer so
/// the returned slice frees exactly. (Returning list.items and freeing the slice crashes
/// when capacity > len.)
pub fn parseSmi(a: std.mem.Allocator, out: []const u8, own: u32) ![]User {
    var list: std.ArrayList(User) = .empty;
    var lines = std.mem.splitScalar(u8, out, '\n');
    while (lines.next()) |l| {
        var f = std.mem.tokenizeAny(u8, l, ", \t");
        const pid = std.fmt.parseInt(u32, f.next() orelse continue, 10) catch continue;
        const mib = std.fmt.parseInt(u64, f.next() orelse continue, 10) catch continue;
        if (pid == own or mib == 0) continue;
        try list.append(a, .{ .pid = pid, .mib = mib, .name = "" });
    }
    return list.toOwnedSlice(a);
}

fn stripSuffix(s: []const u8, suf: []const u8) []const u8 {
    return if (std.mem.endsWith(u8, s, suf)) s[0 .. s.len - suf.len] else s;
}

fn tokenize(line: []const u8) std.mem.TokenIterator(u8, .any) {
    return std.mem.tokenizeAny(u8, line, ", \t|");
}

/// Default-table lines: "|    0      N/A  N/A   3076     C   ... |" (pid = 2nd numeric,
/// type = 1st token after the pid, memory = last numeric-ish token before it).
/// Rows in the Processes section only (caller passes that slice).
pub fn parseDefaultTable(a: std.mem.Allocator, out: []const u8, own: u32) ![]User {
    var list: std.ArrayList(User) = .empty;
    var lines = std.mem.splitScalar(u8, out, '\n');
    while (lines.next()) |l| {
        if (std.mem.indexOfScalar(u8, l, '|') == null) continue;
        var toks: [16][]const u8 = undefined;
        var n: usize = 0;
        var last: []const u8 = "";
        var it = tokenize(l);
        while (it.next()) |tok| : (n += 1) {
            if (n < toks.len) toks[n] = tok;
            last = tok;
        }
        if (n < 5) continue;
        const pid = std.fmt.parseInt(u32, toks[3], 10) catch continue; // GPU GI CI PID ...
        const mibtok = last;
        const mib = std.fmt.parseInt(u64, mibtok, 10) catch blk: {
            // "1127MiB" as one token
            const t = stripSuffix(stripSuffix(mibtok, "MiB"), "MB");
            break :blk std.fmt.parseInt(u64, t, 10) catch continue;
        };
        if (pid == own or mib == 0) continue;
        const ty = toks[4];
        _ = ty; // G and C both count: either holds VRAM the cache could use
        try list.append(a, .{ .pid = pid, .mib = mib, .name = "" });
    }
    return list.toOwnedSlice(a);
}

fn procName(io: std.Io, a: std.mem.Allocator, pid: u32) []const u8 {
    if (os.darwin) {
        var buf: [4096]u8 = undefined;
        if (os.procArgs(@intCast(pid), &buf)) |cmd| {
            // argv[0]'s base name is the readable name on macOS
            const z = std.mem.indexOfScalar(u8, cmd, 0) orelse cmd.len;
            const base = std.fs.path.basename(cmd[0..z]);
            return plainCopy(a, base);
        }
        return "";
    }
    var pb: [64]u8 = undefined;
    const path = std.fmt.bufPrint(&pb, "/proc/{d}/status", .{pid}) catch return "";
    const st = fsinfo.readAll(io, a, path, 1 << 16) orelse return "";
    var lines = std.mem.splitScalar(u8, st, '\n');
    while (lines.next()) |l| {
        if (!std.mem.startsWith(u8, l, "Name:")) continue;
        return plainCopy(a, std.mem.trim(u8, l[5..], " \t"));
    }
    // /proc/<pid>/comm fallback (shorter status read may miss)
    var cb: [64]u8 = undefined;
    const cpath = std.fmt.bufPrint(&cb, "/proc/{d}/comm", .{pid}) catch return "";
    const cm = fsinfo.readAll(io, a, cpath, 4096) orelse return "";
    return plainCopy(a, std.mem.trim(u8, cm, " \n"));
}

/// A copy of another user's process name with control bytes shown as '?': it reaches the terminal.
fn plainCopy(a: std.mem.Allocator, s: []const u8) []const u8 {
    const c = a.dupe(u8, s) catch return "";
    @import("../engine/diag.zig").plain(c);
    return c;
}

test "a process name with an escape is printable" {
    const n = plainCopy(std.testing.allocator, "evil\x1b]0;x\x07\r");
    defer std.testing.allocator.free(n);
    try std.testing.expect(std.mem.indexOfAny(u8, n, "\x1b\x07\r") == null);
}

/// Below this MiB another process is not worth naming (desktop compositors etc. always hold some).
pub const min_mib: u64 = 256;

pub fn appendUser(a: std.mem.Allocator, users: []User, u: User) ![]User {
    const out = try a.alloc(User, users.len + 1);
    @memcpy(out[0..users.len], users);
    out[users.len] = u;
    if (users.len > 0) a.free(users);
    return out;
}

/// Merge two lists by pid, max MiB (compute-apps + default-table rows for one process).
pub fn mergeUsers(a: std.mem.Allocator, into: []User, extra: []const User) ![]User {
    var out = into;
    for (extra) |e| {
        var found = false;
        for (out) |*u| if (u.pid == e.pid) {
            found = true;
            u.mib = @max(u.mib, e.mib);
        };
        if (!found) out = try appendUser(a, out, e);
    }
    return out;
}

/// The biggest other VRAM users now (nvidia-smi compute apps joined with /proc names),
/// ours excluded; at most `n`, biggest first, each >= min_mib. Empty when nothing answers.
pub fn topUsers(io: std.Io, a: std.mem.Allocator, n: usize) []User {
    const own: u32 = @intCast(@import("../sys/pc.zig").c.getpid());
    var users: []User = &.{};
    // compute apps first (CUDA processes), then the default table's Processes section
    // (graphics type-G users: Discord, browsers, compositors) - merged by pid, max MiB.
    if (std.process.run(a, io, .{
        .argv = &.{ "nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits" },
        .timeout = .{ .duration = .{ .raw = .fromSeconds(3), .clock = .awake } },
    })) |r| users = parseSmi(a, r.stdout, own) catch &.{} else |_| {}
    if (std.process.run(a, io, .{
        .argv = &.{"nvidia-smi"},
        .timeout = .{ .duration = .{ .raw = .fromSeconds(3), .clock = .awake } },
    })) |r2| {
        const extra = parseDefaultTable(a, r2.stdout, own) catch &.{};
        defer if (extra.len > 0) a.free(extra);
        users = mergeUsers(a, users, extra) catch users;
    } else |_| {}
    errdefer a.free(users);
    for (users) |*u| u.name = procName(io, a, u.pid);
    std.mem.sort(User, users, {}, struct {
        fn lt(_: void, x: User, y: User) bool {
            return x.mib > y.mib;
        }
    }.lt);
    if (users.len > n) users = users[0..n];
    var keep: usize = 0;
    while (keep < users.len and users[keep].mib >= min_mib) keep += 1;
    return users[0..keep];
}

/// One tip line when the biggest other user holds >= 256 MiB.
pub fn tip(users: []const User) ?[]const u8 {
    if (users.len == 0 or users[0].mib < min_mib) return null;
    return "close or pause the apps above for more VRAM (zn's expert cache follows free VRAM and grows as it frees)";
}

test "nvidia-smi output parses, ours and zero excluded" {
    const out = "3076, 149\n4334, 1127\n3137695, 72\n999, 0\njunk\n";
    const us = try parseSmi(std.testing.allocator, out, 4334);
    defer std.testing.allocator.free(us);
    try std.testing.expectEqual(@as(usize, 2), us.len);
    try std.testing.expectEqual(@as(u32, 3076), us[0].pid);
    try std.testing.expectEqual(@as(u64, 149), us[0].mib);
    try std.testing.expectEqual(@as(u32, 3137695), us[1].pid);
}

test "tip only for a big other user" {
    try std.testing.expect(tip(&.{}) == null);
    try std.testing.expect(tip(&.{.{ .pid = 1, .mib = 100, .name = "x" }}) == null);
    try std.testing.expect(tip(&.{.{ .pid = 1, .mib = min_mib - 1, .name = "x" }}) == null);
    const t = tip(&.{.{ .pid = 1, .mib = 1127, .name = "Discord" }}).?;
    try std.testing.expect(std.mem.indexOf(u8, t, "grows") != null);
}

test "default table: graphics (G) users named, own excluded, merged with compute apps" {
    const a = std.testing.allocator;
    const smi =
        "| Processes:                                    |\n" ++
        "|  GPU   GI   CI        PID   Type   Process name        GPU Memory |\n" ++
        "|    0   N/A  N/A      3076      G   /usr/bin/discord        1127MiB |\n" ++
        "|    0   N/A  N/A      4334      C   zn                         500MiB |\n" ++
        "|    0   N/A  N/A      5555      G   /usr/bin/firefox         640MiB |\n";
    const us = try parseDefaultTable(a, smi, 4334);
    defer a.free(us);
    try std.testing.expectEqual(@as(usize, 2), us.len);
    try std.testing.expectEqual(@as(u32, 3076), us[0].pid);
    try std.testing.expectEqual(@as(u64, 1127), us[0].mib);
    try std.testing.expectEqual(@as(u32, 5555), us[1].pid);
    // a compute-app row for the same pid merges (max MiB, one entry)
    const merged = try mergeUsers(a, try parseSmi(a, "3076, 900\n", 4334), us);
    defer a.free(merged);
    try std.testing.expectEqual(@as(usize, 2), merged.len);
    var d_mib: u64 = 0;
    for (merged) |u| if (u.pid == 3076) {
        d_mib = u.mib;
    };
    try std.testing.expectEqual(@as(u64, 1127), d_mib);
}
