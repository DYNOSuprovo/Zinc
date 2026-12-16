//! Re-run `zn serve`/`zn chat` in a systemd user scope with a memory floor, when mlock is
//! out of reach and the ancestors would honor the floor. `systemd-run --scope` execs the
//! command in place: same pid, tty, stdin/stdout and signals. ZINC_SCOPED stops a loop;
//! ZINC_NO_SCOPE=1 turns it off; ZINC_SCOPE_FORCE=1 re-runs even where the floor would not
//! hold (to check the re-run).
const std = @import("std");
const libc = @import("pc.zig").c;
const cgroup = @import("cgroup.zig");
const resid = @import("resid.zig");

pub const guard = "ZINC_SCOPED";

/// Whether this command may be re-run (the env is `getenv`).
pub fn eligible(cmd: []const u8, getenv: *const fn ([*:0]const u8) ?[*:0]const u8) bool {
    if (@import("builtin").os.tag != .linux) return false;
    if (!std.mem.eql(u8, cmd, "serve") and !std.mem.eql(u8, cmd, "chat")) return false;
    return getenv(guard) == null and getenv("ZINC_NO_SCOPE") == null;
}

/// systemd-run's argv: the floor as MemoryMin and MemoryLow, then `exe` and our args.
pub fn argv(a: std.mem.Allocator, floor: u64, exe: []const u8, args: []const []const u8) ![]const []const u8 {
    var v: std.ArrayList([]const u8) = .empty;
    try v.appendSlice(a, &.{ "systemd-run", "--user", "--scope", "--quiet", "-p" });
    try v.append(a, try std.fmt.allocPrint(a, "MemoryMin={d}", .{floor}));
    try v.append(a, "-p");
    try v.append(a, try std.fmt.allocPrint(a, "MemoryLow={d}", .{floor}));
    try v.append(a, "--");
    try v.append(a, exe);
    try v.appendSlice(a, args);
    return v.items;
}

/// Our executable's path (not "/proc/self/exe": in systemd-run that is systemd-run).
pub fn exePath(buf: []u8) ?[]const u8 {
    const n = libc.readlink("/proc/self/exe", buf.ptr, buf.len);
    if (n <= 0 or n >= buf.len) return null;
    const p = buf[0..@intCast(n)];
    return if (std.mem.endsWith(u8, p, " (deleted)")) null else p;
}

/// Re-run in a floored scope if that is the best route; returns if not (or if it fails).
/// `args` is the whole argv. Call before any thread starts.
pub fn maybe(io: std.Io, a: std.mem.Allocator, env: *std.process.Environ.Map, args: []const []const u8, file: u64) void {
    if (args.len < 2 or !eligible(args[1], libcEnv)) return;
    const need = resid.need(file);
    var f: resid.Facts = .{ .need = need, .lock = resid.lockFits(file) };
    if (f.lock) return;
    const g = cgroup.Cg.self("") orelse return;
    resid.here(&g, &f);
    f.scope_floor = resid.scopeFloor(&g, libc.getuid());
    if (libc.getenv("ZINC_SCOPE_FORCE") != null) f.scope_floor = std.math.maxInt(u64);
    f.scope_ok = f.scope_floor >= need and probe(io, a, need);
    if (resid.route(f) != .rescope) return;
    var eb: [std.fs.max_path_bytes]u8 = undefined;
    const exe = exePath(&eb) orelse return;
    const v = argv(a, need, exe, args[1..]) catch return;
    env.put(guard, "1") catch return;
    const e = std.process.replace(io, .{ .argv = v, .environ_map = env });
    std.debug.print("zn: could not re-run in a memory-floored scope ({s}); going on\n", .{@errorName(e)});
}

/// A trial `systemd-run --user --scope ... true`: the tool is there, the user manager answers.
fn probe(io: std.Io, a: std.mem.Allocator, floor: u64) bool {
    const v = argv(a, floor, "true", &.{}) catch return false;
    var child = std.process.spawn(io, .{ .argv = v, .stdin = .ignore, .stdout = .ignore, .stderr = .ignore }) catch return false;
    const t = child.wait(io) catch return false;
    return t.success();
}

fn libcEnv(k: [*:0]const u8) ?[*:0]const u8 {
    return libc.getenv(k);
}

fn noEnv(_: [*:0]const u8) ?[*:0]const u8 {
    return null;
}

fn guarded(k: [*:0]const u8) ?[*:0]const u8 {
    return if (std.mem.eql(u8, std.mem.span(k), guard)) "1" else null;
}

test "scope: eligibility, the loop guard, argv" {
    const t = std.testing;
    const lin = @import("builtin").os.tag == .linux; // systemd scopes: Linux only
    try t.expectEqual(lin, eligible("serve", noEnv));
    try t.expectEqual(lin, eligible("chat", noEnv));
    try t.expect(!eligible("gen", noEnv));
    try t.expect(!eligible("serve", guarded)); // already re-run: never again
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const v = try argv(arena.allocator(), 123, "/opt/zn", &.{ "serve", "--port", "9" });
    const want = [_][]const u8{ "systemd-run", "--user", "--scope", "--quiet", "-p", "MemoryMin=123", "-p", "MemoryLow=123", "--", "/opt/zn", "serve", "--port", "9" };
    try t.expectEqual(want.len, v.len);
    for (want, v) |w, x| try t.expectEqualStrings(w, x);
    var b: [std.fs.max_path_bytes]u8 = undefined;
    if (lin) try t.expect(exePath(&b) != null);
}
