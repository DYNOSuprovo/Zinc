//! Post-edit diagnostics (docs/29, research/harness.md idea 1): after the model edits a
//! file, run a fast deterministic checker for its language and append a capped summary of
//! NEW errors to the edit's tool result, so the model fixes its own mistakes at once.
//!
//! Entry points for edit/write tools (neither exists in this tree yet): take a snapshot
//! before writing, then append the finish text to the result:
//!   var hook: diagnose.Hook = .{};
//!   hook.snapshot(a, io, path, root, .{});            // pre-edit run, never fails
//!   ... write the file ...
//!   result_text = try diagnose.append(a, result_text,
//!       try hook.finish(a, io, path, root, .{}));
//! With no snapshot, `check(a, io, path, root, .{})` reports every current error as new.
//! Everything here is best-effort: any failure (no checker, timeout, spawn error) yields ""
//! or a one-line note, never an error, and never blocks or undoes the edit.
//!
//! Checkers (only when installed, probed once per process and cached): zig `ast-check`,
//! python `compile()` via `python3 -I -S -B -c` with cwd=/ and the file passed as an
//! absolute argv path, so the project's own modules are never imported (+ `ruff check
//! --select E9,F --no-cache` when present; YAML uses `python3 -I -B` so an installed
//! PyYAML in site-packages stays visible, project imports are still impossible),
//! JS `node --check`, TS `tsc --noEmit -p <dir with tsconfig>`, Rust
//! `cargo check --message-format short`, Go `go vet`, C/C++ `cc -fsyntax-only` inside
//! a bwrap sandbox (only /usr and the workspace visible, same paths; skipped when
//! bwrap is missing), JSON via
//! std.json, YAML/TOML via python3 (PyYAML / tomllib) when importable. The exec-capable
//! checkers (tsc, cargo, go vet) can run project code (build.rs, tsconfig plugins), so
//! they run only with `Options.allow_exec`: a caller must set that only behind approval
//! or inside the bwrap sandbox, and debounce it (none of them is a 2 s check).
//! Only errors by default (`Options.include_warnings` shows warnings too), at most
//! `max_lines` diagnostic lines, errors already present before the edit are dropped
//! (compared with line/column numbers stripped, so a shifted pre-existing error stays
//! quiet; a second copy of a pre-existing error still counts as new). Timeouts: one
//! absolute 2 s deadline per checker step (20 s for cargo/tsc), never restarted by
//! output; on expiry or output overflow the child's whole process group is killed.
//! Nothing calls this module yet (no edit/write tools exist in this tree): when they
//! land, the hook above is the one call to add, under approval/sandbox for slow ones.
//!
//! LSP seam: `Options.extra` is an additional record source with the same shape; a future
//! LSP-backed source can fill it (and eventually replace the per-language commands below)
//! without changing the hook above.

const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const builtin = @import("builtin");
const sandbox = @import("sandbox.zig");

pub const max_lines_default = 20;
pub const max_bytes_default = 2048;
pub const timeout_ms_default: u32 = 2000;
pub const slow_timeout_ms_default: u32 = 20_000;
const output_cap = 1 << 20;
const line_cap = 300;

/// One diagnostic: a header line plus up to a few continuation lines (snippet, caret).
pub const Record = struct {
    lines: []const []const u8,
    /// Comparison key: normalised header (path kept, position numbers collapsed).
    key: []const u8,
};

pub const Kind = enum { zig, python, js, ts, rust, go, cc, cpp, json, yaml, toml, other };

pub fn kindOf(path: []const u8) Kind {
    const ext = std.fs.path.extension(path);
    const e = ext; // includes the dot; `eql` strips it
    if (eql(e, "zig")) return .zig;
    if (eql(e, "py")) return .python;
    if (eql(e, "js") or eql(e, "mjs") or eql(e, "cjs")) return .js;
    if (eql(e, "ts") or eql(e, "tsx") or eql(e, "mts") or eql(e, "cts")) return .ts;
    if (eql(e, "rs")) return .rust;
    if (eql(e, "go")) return .go;
    if (eql(e, "c") or eql(e, "h")) return .cc;
    if (eql(e, "cpp") or eql(e, "cc") or eql(e, "cxx") or eql(e, "hpp") or eql(e, "hh") or eql(e, "hxx")) return .cpp;
    if (eql(e, "json")) return .json;
    if (eql(e, "yaml") or eql(e, "yml")) return .yaml;
    if (eql(e, "toml")) return .toml;
    return .other;
}

fn eql(a: []const u8, b: []const u8) bool {
    const x = if (std.mem.startsWith(u8, a, ".")) a[1..] else a;
    return std.ascii.eqlIgnoreCase(x, b);
}

/// A checker invocation: argv plus its timeout and optional working directory.
pub const Step = struct { argv: []const []const u8, timeout_ms: u32, slow: bool = false, cwd: ?[]const u8 = null };
pub const Plan = struct {
    steps: []const Step,
    /// Working directory override (cargo manifest dir, tsconfig dir); null = project root.
    cwd: ?[]const u8 = null,
};

pub const RunOutput = struct {
    stdout: []u8,
    stderr: []u8,
    code: i32, // -1 when killed / timed out
    timed_out: bool = false,
    truncated: bool = false,
    pub fn deinit(o: *RunOutput, a: std.mem.Allocator) void {
        a.free(o.stdout);
        a.free(o.stderr);
        o.* = undefined;
    }
};

/// How a checker command runs. The real runner probes PATH once (cached); a fake runner
/// (`is_real = false`) skips probing and is assumed to provide every tool.
/// Outputs are allocated from the allocator passed to `run`.
pub const Runner = struct {
    ctx: ?*anyopaque = null,
    is_real: bool = true,
    run: *const fn (ctx: ?*anyopaque, a: std.mem.Allocator, io: std.Io, argv: []const []const u8, cwd: ?[]const u8, timeout_ms: u32) anyerror!RunOutput,
};

pub const Options = struct {
    enabled: bool = true,
    include_warnings: bool = false,
    /// Run the exec-capable checkers (cargo, tsc, go vet). They can execute
    /// project code (build.rs, plugins, vet passes), so a caller must set this only
    /// behind approval or inside the bwrap sandbox; debounce it (20 s budgets).
    allow_exec: bool = false,
    max_lines: usize = max_lines_default,
    max_bytes: usize = max_bytes_default,
    timeout_ms: u32 = timeout_ms_default,
    slow_timeout_ms: u32 = slow_timeout_ms_default,
    runner: ?*const Runner = null,
    /// LSP seam: extra record source merged into every run (see file header).
    extra: ?*const fn (ctx: ?*anyopaque, a: std.mem.Allocator, io: std.Io, path: []const u8, project_root: []const u8, opts: Options) anyerror![]Record = null,
    extra_ctx: ?*anyopaque = null,
};

pub const real_runner: Runner = .{ .run = realRun };

/// Absolute path of `path` under `root` (when it exists); falls back to the joined
/// path, then to `path` itself. Checks run from cwd=/, so relative paths need this.
fn absPath(a: std.mem.Allocator, io: std.Io, path: []const u8, root: []const u8) ![]const u8 {
    const joined = try join(a, root, path);
    if (std.fs.path.isAbsolute(joined)) return std.Io.Dir.realPathFileAbsoluteAlloc(io, joined, a) catch return joined;
    const rp = std.Io.Dir.cwd().realPathFileAlloc(io, joined, a) catch return joined;
    return rp;
}

/// Absolute, normalised form of a (possibly relative) directory: cwd-joined,
/// `..`/`.` collapsed, then realpath-resolved when it exists.
fn absDir(a: std.mem.Allocator, io: std.Io, dir: []const u8) ![]const u8 {
    var abs: []const u8 = dir;
    if (!std.fs.path.isAbsolute(dir)) {
        const cwd = std.Io.Dir.cwd().realPathFileAlloc(io, ".", a) catch return error.FileNotFound;
        abs = try std.fs.path.join(a, &.{ cwd, dir });
    }
    const n = try normalizePath(a, abs);
    const rp = std.Io.Dir.realPathFileAbsoluteAlloc(io, n, a) catch return n;
    return rp;
}

/// Lexically normalise an absolute path (collapse `.`/`..`); input stays if invalid.
fn normalizePath(a: std.mem.Allocator, p: []const u8) ![]const u8 {
    if (p.len == 0 or p[0] != '/') return p;
    var parts: std.ArrayList([]const u8) = .empty;
    var it = std.mem.tokenizeScalar(u8, p, '/');
    while (it.next()) |seg| {
        if (std.mem.eql(u8, seg, ".")) continue;
        if (std.mem.eql(u8, seg, "..")) {
            if (parts.items.len > 0) _ = parts.pop();
            continue;
        }
        try parts.append(a, seg);
    }
    var out: std.ArrayList(u8) = .empty;
    if (parts.items.len == 0) try out.append(a, '/');
    for (parts.items) |seg| {
        try out.append(a, '/');
        try out.appendSlice(a, seg);
    }
    return out.items;
}

fn realRun(_: ?*anyopaque, a: std.mem.Allocator, io: std.Io, argv: []const []const u8, cwd: ?[]const u8, timeout_ms: u32) anyerror!RunOutput {
    // copy argv: `plan` may hand us a comptime array whose backing is gone by now.
    const argv_copy = try a.dupe([]const u8, argv);
    defer a.free(argv_copy);
    if (builtin.os.tag == .windows) {
        // No process-group kill on Windows here; the std timeout still applies.
        const r = std.process.run(a, io, .{
            .argv = argv_copy,
            .cwd = if (cwd) |d| .{ .path = d } else .inherit,
            .stdout_limit = .limited(output_cap),
            .stderr_limit = .limited(output_cap),
            .timeout = .{ .duration = .{ .raw = .fromMilliseconds(timeout_ms), .clock = .awake } },
        }) catch |e| switch (e) {
            error.Timeout => return .{ .stdout = try a.dupe(u8, ""), .stderr = try a.dupe(u8, ""), .code = -1, .timed_out = true },
            error.StreamTooLong => return .{ .stdout = try a.dupe(u8, ""), .stderr = try a.dupe(u8, ""), .code = -1, .truncated = true },
            else => return e,
        };
        const code: i32 = switch (r.term) {
            .exited => |c| c,
            .signal => |s| 128 + @as(i32, @intCast(@backingInt(s))),
            else => -1,
        };
        return .{ .stdout = r.stdout, .stderr = r.stderr, .code = code };
    }
    // Own process group (pgid 0: the child's pid becomes its group id) so a timeout
    // kill takes the whole tree, not just the direct child. One absolute deadline
    // for the whole run: output arriving never extends it.
    var child = std.process.spawn(io, .{
        .argv = argv_copy,
        .cwd = if (cwd) |d| .{ .path = d } else .inherit,
        .stdin = .ignore,
        .stdout = .pipe,
        .stderr = .pipe,
        .pgid = 0,
    }) catch |e| return e;
    // Poll-pump like sandbox.zig: the deadline is checked here every iteration, so
    // arriving output (or a misbehaving poll) can never extend the run past it.
    const deadline = nowMs(io) + @as(i64, timeout_ms);
    var out: std.ArrayList(u8) = .empty;
    var err: std.ArrayList(u8) = .empty;
    var truncated = false;
    var timed_out = false;
    var fds = [2]libc.pollfd{
        .{ .fd = child.stdout.?.handle, .events = libc.POLL.IN, .revents = 0 },
        .{ .fd = child.stderr.?.handle, .events = libc.POLL.IN, .revents = 0 },
    };
    var buf: [65536]u8 = undefined;
    while (fds[0].fd >= 0 or fds[1].fd >= 0) {
        const left = deadline - nowMs(io);
        if (left <= 0) {
            timed_out = true;
            break;
        }
        if (libc.poll(&fds, fds.len, @intCast(@min(left, 50))) < 0) continue;
        for (&fds, [2]*std.ArrayList(u8){ &out, &err }) |*p, list| {
            if (p.fd < 0 or p.revents == 0) continue;
            const n = libc.read(p.fd, &buf, buf.len);
            if (n <= 0) {
                p.fd = -1;
                continue;
            }
            const got: usize = @intCast(n);
            const room = output_cap -| @min(output_cap, list.items.len);
            const k = @min(room, got);
            list.appendSlice(a, buf[0..k]) catch {
                killTree(&child, io);
                out.deinit(a);
                err.deinit(a);
                return error.OutOfMemory;
            };
            if (k < got) truncated = true;
        }
        if (truncated) break;
    }
    // Bounded wait: pipes can reach EOF while the child still runs (a grandchild
    // closed its inherited copies, or the child closed its own stdio and kept
    // going); an unbounded wait would hang past the deadline. Bound it by the
    // same deadline: when it expires, kill the tree and report timed_out.
    if (child.id) |pid| {
        if (!childExitedWithin(pid, deadline - nowMs(io))) {
            timed_out = true;
        }
    }
    if (timed_out or truncated) {
        killTree(&child, io);
        return .{
            .stdout = out.toOwnedSlice(a) catch try a.dupe(u8, ""),
            .stderr = err.toOwnedSlice(a) catch try a.dupe(u8, ""),
            .code = -1,
            .timed_out = timed_out,
            .truncated = truncated,
        };
    }
    // The child has exited (pidfd/kqueue said so, or no mechanism on this OS and
    // the pipes closing implies it): `wait` now returns at once and reaps.
    const term = child.wait(io) catch |e| {
        killTree(&child, io);
        out.deinit(a);
        err.deinit(a);
        return e;
    };
    const code: i32 = switch (term) {
        .exited => |c| c,
        .signal => |s| 128 + @as(i32, @intCast(@backingInt(s))),
        else => -1,
    };
    return .{ .stdout = try out.toOwnedSlice(a), .stderr = try err.toOwnedSlice(a), .code = code };
}

fn nowMs(io: std.Io) i64 {
    return @intCast(@divTrunc(std.Io.Clock.awake.now(io).nanoseconds, std.time.ns_per_ms));
}

/// Whether `pid` exits within `left_ms` (pidfd on Linux, kqueue on macOS, WNOHANG
/// poll elsewhere), without reaping it — `child.wait` still owns the reap, so a
/// WNOHANG reap here must never be redone by `wait`. Returns true when the exit
/// cannot be observed (no mechanism) or the budget is already spent.
fn childExitedWithin(pid: libc.pid_t, left_ms: i64) bool {
    if (left_ms <= 0) return false;
    if (builtin.os.tag == .linux) {
        const rc = std.os.linux.pidfd_open(pid, 0);
        if (std.os.linux.errno(rc) != .SUCCESS) return true;
        const fd: i32 = @intCast(rc);
        defer _ = libc.close(fd);
        var p = [1]libc.pollfd{.{ .fd = fd, .events = libc.POLL.IN, .revents = 0 }};
        return libc.poll(&p, 1, @intCast(@min(left_ms, 2_147_483_647))) > 0;
    }
    if (builtin.os.tag == .macos or builtin.os.tag == .ios) {
        const kq = libc.kqueue();
        if (kq < 0) return true;
        defer _ = libc.close(kq);
        const ch = [1]libc.Kevent{.{ .ident = @intCast(pid), .filter = libc.EVFILT.PROC, .flags = libc.EV.ADD | libc.EV.ONESHOT, .fflags = libc.NOTE.EXIT, .data = 0, .udata = 0 }};
        var ev: [1]libc.Kevent = undefined;
        const ts: libc.timespec = .{ .sec = @intCast(@divFloor(left_ms, 1000)), .nsec = @intCast(@mod(left_ms, 1000) * std.time.ns_per_ms) };
        return libc.kevent(kq, &ch, 1, &ev, 1, &ts) == 1;
    }
    return true;
}

/// SIGKILL the child's whole process group (it leads its own group, pgid 0), so
/// grandchildren a checker spawned die with it. Falls back to killing the child.
fn killTree(child: *std.process.Child, io: std.Io) void {
    if (child.id) |pid| _ = libc.kill(-pid, libc.SIG.KILL);
    child.kill(io); // terminates the direct child and reaps it; group already signalled
}

// --- one-time tool probing (cached process-wide) ---

const Probes = struct { zig: bool, python3: bool, ruff: bool, node: bool, tsc: bool, cargo: bool, go: bool, cc: ?[]const u8, yaml_mod: bool };

var probe_lock: std.Io.Mutex = .init;
var probes_cache: ?Probes = null;

fn probes(a: std.mem.Allocator, io: std.Io, runner: *const Runner) Probes {
    if (!runner.is_real) return .{ .zig = true, .python3 = true, .ruff = true, .node = true, .tsc = true, .cargo = true, .go = true, .cc = "cc", .yaml_mod = true };
    probe_lock.lock(io) catch return .{ .zig = false, .python3 = false, .ruff = false, .node = false, .tsc = false, .cargo = false, .go = false, .cc = null, .yaml_mod = false };
    defer probe_lock.unlock(io);
    if (probes_cache) |p| return p;
    const has = struct {
        fn f(aa: std.mem.Allocator, io_: std.Io, name: []const u8) bool {
            return sandbox.which(aa, io_, name) != null;
        }
    }.f;
    var p: Probes = .{
        .zig = has(a, io, "zig"),
        .python3 = has(a, io, "python3"),
        .ruff = has(a, io, "ruff"),
        .node = has(a, io, "node"),
        .tsc = has(a, io, "tsc"),
        .cargo = has(a, io, "cargo"),
        .go = has(a, io, "go"),
        .cc = if (has(a, io, "cc")) "cc" else if (has(a, io, "clang")) "clang" else null,
        .yaml_mod = false,
    };
    if (p.python3) {
        // cwd=/ (see runAll) plus an absolute file path: the project tree is never
        // on sys.path[0], so a repo-local yaml.py/traceback.py cannot be imported.
        var out = realRun(null, a, io, &.{ "python3", "-I", "-B", "-c", "import yaml" }, "/", timeout_ms_default) catch null;
        if (out) |*o| {
            p.yaml_mod = o.code == 0;
            o.deinit(a);
        }
    }
    probes_cache = p;
    return p;
}

/// Test seam: forget cached probes (the next run re-probes PATH).
pub fn resetProbesForTest() void {
    probes_cache = null;
}

// --- planning ---

fn exists(io: std.Io, path: []const u8) bool {
    std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

fn join(a: std.mem.Allocator, root: []const u8, path: []const u8) ![]const u8 {
    if (std.fs.path.isAbsolute(path)) return path;
    if (root.len == 0 or std.mem.eql(u8, root, ".")) return path;
    return std.fs.path.join(a, &.{ root, path });
}

/// Nearest ancestor of `start_dir` (itself included, up to and including `root`)
/// containing `name`, returned as a directory path; null when none.
fn findUpward(a: std.mem.Allocator, io: std.Io, start_dir: []const u8, root: []const u8, name: []const u8) ?[]const u8 {
    var dir = start_dir;
    var n: usize = 0;
    while (n < 64) : (n += 1) {
        const cand = std.fs.path.join(a, &.{ dir, name }) catch return null;
        if (exists(io, cand)) return dir;
        if (std.mem.eql(u8, dir, root)) return null;
        const parent = std.fs.path.dirname(dir) orelse return null;
        if (parent.len == dir.len) return null;
        dir = parent;
    }
    return null;
}

// Trimmed, <string>-free traceback printers: `python3 -c` frames (`File "<string>"`) are
// never shown; the real file frame + the error line (with the bad source line) are kept.
const py_compile_script = "import sys\ntry:\n compile(open(sys.argv[1], encoding='utf-8').read(), sys.argv[1], 'exec')\nexcept SyntaxError as e:\n print(f'{sys.argv[1]}:{e.lineno}: error: {e.msg}')\n if e.text: print(e.text.rstrip())\n if e.offset: print(' ' * (e.offset - 1) + '^')\n sys.exit(1)\n";
const yaml_script = "import sys\ntry:\n import yaml\nexcept ImportError:\n print('__zinc_no_yaml__'); sys.exit(0)\ntry:\n yaml.safe_load(open(sys.argv[1], encoding='utf-8'))\nexcept Exception as e:\n print(f'{sys.argv[1]}: error: {e}')\n";
const toml_script = "import sys\ntry:\n import tomllib\nexcept ImportError:\n print('__zinc_no_yaml__'); sys.exit(0)\ntry:\n tomllib.load(open(sys.argv[1], 'rb'))\nexcept Exception as e:\n print(f'{sys.argv[1]}: error: {e}')\n";

/// Heap-own a plan: steps and argv arrays are duped from `a`, because the
/// `&.{...}` temporaries in `plan` live in its stack frame and dangle after return.
fn mkPlan(a: std.mem.Allocator, steps: []const Step, cwd: ?[]const u8) ?Plan {
    const owned = a.dupe(Step, steps) catch return null;
    for (owned) |*s| s.argv = a.dupe([]const u8, s.argv) catch return null;
    return .{ .steps = owned, .cwd = cwd };
}

/// The checker command(s) for a file, or null when no checker applies / is installed.
/// `a` must outlive the plan (argv strings are allocated from it).
pub fn plan(a: std.mem.Allocator, io: std.Io, path: []const u8, project_root: []const u8, opts: Options) ?Plan {
    const runner = opts.runner orelse &real_runner;
    const p = probes(a, io, runner);
    const root = if (project_root.len == 0) "." else project_root;
    const file_arg = absPath(a, io, path, root) catch return null;
    // Directory of the file as given (for tsconfig/Cargo.toml upward search).
    const dir_of_file = dirName(a, root, path) catch return null;
    const slow_to = opts.slow_timeout_ms;
    switch (kindOf(path)) {
        .zig => if (p.zig) return mkPlan(a, &.{
            .{ .argv = &.{ "zig", "ast-check", file_arg }, .timeout_ms = opts.timeout_ms },
        }, null),
        .python => if (p.python3) {
            var steps: std.ArrayList(Step) = .empty;
            // -I -S -B with cwd=/ (in runAll): isolated mode drops the project dir
            // and user site, -S drops site imports entirely (tomllib is stdlib),
            // -B never writes bytecode. File path is argv[1], absolute.
            steps.append(a, .{ .argv = &.{ "python3", "-I", "-S", "-B", "-c", py_compile_script, file_arg }, .timeout_ms = opts.timeout_ms, .cwd = "/" }) catch return null;
            if (p.ruff) steps.append(a, .{ .argv = &.{ "ruff", "check", "--select", "E9,F", "--no-cache", "--output-format=concise", file_arg }, .timeout_ms = opts.timeout_ms, .cwd = "/" }) catch return null;
            return mkPlan(a, steps.items, null);
        },
        .js => if (p.node) return mkPlan(a, &.{
            .{ .argv = &.{ "node", "--check", file_arg }, .timeout_ms = opts.timeout_ms },
        }, null),
        .ts => {
            // tsc can run project code (plugins): slow path only, behind approval/sandbox.
            if (!opts.allow_exec or !p.tsc) return null;
            const dir = findUpward(a, io, dir_of_file, root, "tsconfig.json") orelse return null;
            return mkPlan(a, &.{
                .{ .argv = &.{ "tsc", "--noEmit", "-p", dir }, .timeout_ms = slow_to, .slow = true },
            }, root);
        },
        .rust => {
            if (!opts.allow_exec or !p.cargo) return null;
            const dir = findUpward(a, io, dir_of_file, root, "Cargo.toml") orelse return null;
            return mkPlan(a, &.{
                .{ .argv = &.{ "cargo", "check", "--message-format", "short" }, .timeout_ms = slow_to, .slow = true },
            }, dir);
        },
        .go => if (opts.allow_exec and p.go) return mkPlan(a, &.{
            .{ .argv = &.{ "go", "vet", file_arg }, .timeout_ms = slow_to, .slow = true },
        }, null),
        .cc, .cpp => if (p.cc) |cc| {
            const xflag: []const u8 = if (kindOf(path) == .cpp) "c++" else "c";
            // `cc -fsyntax-only` follows `#include "/abs"`: on the host that could
            // leak lines of e.g. an SSH key file. Run it in bwrap with only /usr
            // (toolchain) and the workspace (ro, same path) visible; skip without
            // bwrap, or when cc itself is not under /usr (its toolchain tree would
            // not be visible inside). A fake runner is assumed to provide bwrap.
            const bwrap_path: []const u8 = if (runner.is_real)
                (sandbox.which(a, io, "bwrap") orelse return null)
            else
                "bwrap";
            const cc_abs = if (std.fs.path.isAbsolute(cc)) cc else (normalizePath(a, sandbox.which(a, io, cc) orelse cc) catch return null);
            if (!std.mem.startsWith(u8, cc_abs, "/usr/")) return null;
            const root_abs = absDir(a, io, root) catch return null;
            var argv: std.ArrayList([]const u8) = .empty;
            argv.appendSlice(a, &.{
                bwrap_path, "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--ro-bind", "/usr", "/usr", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
            }) catch return null;
            // /bin,/lib are usually symlinks into /usr on merged systems; bind the
            // real dir read-only where they are not (mirrors sandbox.zig).
            for ([_][]const u8{ "/bin", "/lib", "/lib64", "/etc/ld.so.cache", "/etc/localtime", "/etc/alternatives" }) |d| {
                if (std.mem.eql(u8, d, "/bin") or std.mem.eql(u8, d, "/lib") or std.mem.eql(u8, d, "/lib64")) {
                    var linkbuf: [256]u8 = undefined;
                    const n = libc.readlink((a.dupeSentinel(u8, d, 0) catch return null).ptr, &linkbuf, linkbuf.len);
                    if (n > 0) {
                        argv.appendSlice(a, &.{ "--symlink", a.dupe(u8, linkbuf[0..@intCast(n)]) catch return null, d }) catch return null;
                    } else {
                        argv.appendSlice(a, &.{ "--ro-bind-try", d, d }) catch return null;
                    }
                } else {
                    argv.appendSlice(a, &.{ "--ro-bind-try", d, d }) catch return null;
                }
            }
            argv.appendSlice(a, &.{
                "--bind", root_abs, root_abs, "--remount-ro", root_abs, "--remount-ro", "/", "--clearenv", "--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin", "--chdir", root_abs, "--", cc_abs, "-fsyntax-only", "-x", xflag, file_arg,
            }) catch return null;
            return mkPlan(a, &.{.{ .argv = argv.items, .timeout_ms = opts.timeout_ms }}, null);
        },
        .yaml => if (p.python3 and p.yaml_mod) return mkPlan(a, &.{
            // -I -B (not -S): an installed PyYAML lives in site-packages; cwd=/
            // still keeps project-local yaml.py off sys.path[0].
            .{ .argv = &.{ "python3", "-I", "-B", "-c", yaml_script, file_arg }, .timeout_ms = opts.timeout_ms, .cwd = "/" },
        }, null),
        .toml => if (p.python3) return mkPlan(a, &.{
            .{ .argv = &.{ "python3", "-I", "-S", "-B", "-c", toml_script, file_arg }, .timeout_ms = opts.timeout_ms, .cwd = "/" },
        }, null),
        .json, .other => {},
    }
    return null;
}

fn dirName(a: std.mem.Allocator, root: []const u8, path: []const u8) ![]const u8 {
    const abs = try join(a, root, path);
    return std.fs.path.dirname(abs) orelse abs;
}

// --- in-process JSON parse (no external tool) ---

fn jsonRecord(a: std.mem.Allocator, io: std.Io, path: []const u8, root: []const u8) ![]Record {
    const full = try join(a, root, path);
    const data = std.Io.Dir.cwd().readFileAlloc(io, full, a, .limited(16 << 20)) catch return &.{};
    var diag = std.json.Diagnostics{};
    var scanner = std.json.Scanner.initCompleteInput(a, data);
    scanner.enableDiagnostics(&diag);
    defer scanner.deinit();
    while (true) {
        const t = scanner.next() catch {
            const line = try std.fmt.allocPrint(a, "{s}:{d}:{d}: error: invalid JSON", .{ path, diag.getLine(), diag.getColumn() });
            const lines = try a.dupe([]const u8, &.{line});
            return a.dupe(Record, &.{.{ .lines = lines, .key = try keyOf(a, line, path, root) }});
        };
        if (t == .end_of_document) return &.{};
    }
}

// --- output parsing/filtering ---

fn trimRight(s: []const u8) []const u8 {
    return std.mem.trimEnd(u8, s, " \t\r");
}

fn cleanLine(a: std.mem.Allocator, root: []const u8, s: []const u8) ![]const u8 {
    var line = trimRight(s);
    if (line.len > line_cap) line = line[0..line_cap];
    // make absolute paths relative to the project root for compact, stable display
    if (root.len > 1 and std.fs.path.isAbsolute(root)) {
        if (std.mem.startsWith(u8, line, root) and line.len > root.len and line[root.len] == '/') line = line[root.len + 1 ..];
    }
    return a.dupe(u8, line);
}

/// Normalised identity of a diagnostic header: root/path prefixes folded, every digit
/// run collapsed (line/col, error codes), whitespace collapsed. Two runs of the same
/// error at shifted lines therefore compare equal.
pub fn keyOf(a: std.mem.Allocator, header: []const u8, path: []const u8, root: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    var s: []const u8 = header;
    if (root.len > 1 and std.fs.path.isAbsolute(root)) {
        if (std.mem.indexOf(u8, s, root)) |i| {
            try out.appendSlice(a, s[0..i]);
            try out.appendSlice(a, s[i + root.len ..]);
            s = out.items;
            out.clearRetainingCapacity();
        }
    }
    _ = path;
    var last_space = false;
    var i: usize = 0;
    while (i < s.len) {
        const c = s[i];
        if (c >= '0' and c <= '9') {
            // collapse only position numbers: after ':' or after "line "
            const pos = (out.items.len > 0 and out.items[out.items.len - 1] == ':') or
                (out.items.len >= 5 and std.mem.eql(u8, out.items[out.items.len - 5 ..], "line "));
            if (pos) {
                if (out.items.len == 0 or out.items[out.items.len - 1] != '#') try out.append(a, '#');
                while (i < s.len and s[i] >= '0' and s[i] <= '9') i += 1;
            } else {
                try out.append(a, c);
                i += 1;
            }
            last_space = false;
            continue;
        }
        if (c == ' ' or c == '\t') {
            if (!last_space and out.items.len > 0) try out.append(a, ' ');
            last_space = true;
            i += 1;
            continue;
        }
        last_space = false;
        try out.append(a, c);
        i += 1;
    }
    return out.items;
}

fn digitsAt(s: []const u8, i: usize) bool {
    return i < s.len and s[i] >= '0' and s[i] <= '9';
}

/// Whether a line starts a diagnostic of `kind` (an error, or a warning when allowed).
pub fn isHeader(kind: Kind, line_in: []const u8, include_warnings: bool) bool {
    const line = trimRight(line_in);
    if (line.len == 0) return false;
    switch (kind) {
        .json, .yaml, .toml => return std.mem.indexOf(u8, line, ": error:") != null,
        .zig, .cc, .cpp, .ts, .rust => {
            if (std.mem.indexOf(u8, line, ": error") != null) return true;
            if (std.mem.startsWith(u8, line, "error:") or std.mem.startsWith(u8, line, "error[")) return true;
            if (include_warnings and std.mem.indexOf(u8, line, ": warning") != null) return true;
            return false;
        },
        .js => return false, // handled as one block by parseRecords
        .other => return false,
        .python => {
            if (std.mem.indexOf(u8, line, "<string>") != null) return false;
            return std.mem.indexOf(u8, line, "File \"") != null or isRuffLine(line) or isModulePyHeader(line);
        },
        .go => {
            if (line[0] == '#' or line[0] == ' ' or line[0] == '\t') return false;
            // `path:line:` / `path:line:col:`
            var i: usize = 0;
            while (i < line.len and line[i] != ':') i += 1;
            return digitsAt(line, i + 1);
        },
    }
    return false;
}

/// `...:<line>: error: ...` headers from the compile probe (and the cwd=/ absolute path).
fn isModulePyHeader(line: []const u8) bool {
    const idx = std.mem.indexOf(u8, line, ": error:") orelse return false;
    // digits before that colon (the line number digit run ends exactly at idx)
    if (idx == 0 or line[idx - 1] < '0' or line[idx - 1] > '9') return false;
    var i = idx - 1;
    while (i > 0 and line[i - 1] >= '0' and line[i - 1] <= '9') i -= 1;
    return i > 0;
}

fn isRuffLine(line: []const u8) bool {
    // `file.py:1:2: E999 ...` (concise format)
    var i: usize = 0;
    var colons: usize = 0;
    while (i < line.len) : (i += 1) {
        if (line[i] == ':') {
            colons += 1;
            if (colons >= 2) {
                var j = i + 1;
                while (j < line.len and line[j] == ' ') j += 1;
                return j + 1 < line.len and ((line[j] >= 'A' and line[j] <= 'Z') or (line[j] >= 'a' and line[j] <= 'z')) and digitsAt(line, j + 1);
            }
            if (!digitsAt(line, i + 1)) return false;
        }
    }
    return false;
}

/// Parse one checker run's combined stdout+stderr into error records (warnings dropped
/// unless `opts.include_warnings`). When the checker failed but nothing parsed, the
/// first lines are kept as one fallback record so the model never sees silence.
pub fn parseRecords(a: std.mem.Allocator, kind: Kind, stdout: []const u8, stderr: []const u8, code: i32, path: []const u8, root: []const u8, opts: Options) ![]Record {
    if (std.mem.indexOf(u8, stderr, "__zinc_no_yaml__") != null or std.mem.indexOf(u8, stdout, "__zinc_no_yaml__") != null) return &.{};
    var combined: std.ArrayList(u8) = .empty;
    try combined.appendSlice(a, stderr);
    if (stderr.len > 0 and stdout.len > 0) try combined.append(a, '\n');
    try combined.appendSlice(a, stdout);
    const failed = code != 0;
    if (!failed and !opts.include_warnings) return &.{};

    var records: std.ArrayList(Record) = .empty;
    var cur: std.ArrayList([]const u8) = .empty;
    var cur_done = false;
    var it = std.mem.splitScalar(u8, combined.items, '\n');
    const flush = struct {
        fn f(aa: std.mem.Allocator, records_: *std.ArrayList(Record), cur_: *std.ArrayList([]const u8), done_: bool, path_: []const u8, root_: []const u8) !void {
            _ = done_;
            if (cur_.items.len == 0) return;
            const lines = try aa.dupe([]const u8, cur_.items);
            try records_.append(aa, .{ .lines = lines, .key = try keyOf(aa, lines[0], path_, root_) });
            cur_.clearRetainingCapacity();
        }
    }.f;
    while (it.next()) |raw| {
        const line = trimRight(raw);
        if (line.len == 0) {
            try flush(a, &records, &cur, cur_done, path, root);
            cur_done = false;
            continue;
        }
        // `python3 -c` tracebacks lead with the probe's own <string> frame: drop it
        // (and the probe source line under it) so the file's error is counted once.
        if (kind == .python and std.mem.indexOf(u8, line, "<string>") != null) continue;
        const header = isHeader(kind, line, opts.include_warnings);
        if (kind == .js and cur.items.len == 0 and !cur_done) {
            // node --check prints one block; every line belongs to it
            try cur.append(a, try cleanLine(a, root, line));
            continue;
        }
        if (header and (kind != .python or !cur_done)) {
            try flush(a, &records, &cur, cur_done, path, root);
            cur_done = false;
            try cur.append(a, try cleanLine(a, root, line));
            continue;
        }
        if (cur.items.len == 0 or cur_done) continue;
        if (cur.items.len >= 5) continue;
        // the probe's own source line sits under its dropped <string> frame
        if (kind == .python and cur.items.len == 1 and std.mem.indexOf(u8, line, "compile(open") != null) continue;
        try cur.append(a, try cleanLine(a, root, line));
        if (kind == .python and (std.mem.endsWith(u8, line, "Error") or std.mem.indexOf(u8, line, "Error:") != null or std.mem.indexOf(u8, line, "error:") != null)) cur_done = true;
    }
    try flush(a, &records, &cur, cur_done, path, root);

    if (records.items.len == 0 and failed) {
        var fb: std.ArrayList([]const u8) = .empty;
        var it2 = std.mem.splitScalar(u8, combined.items, '\n');
        while (it2.next()) |raw| {
            const line = trimRight(raw);
            if (line.len == 0) continue;
            if (kind == .python and std.mem.indexOf(u8, line, "<string>") != null) continue;
            try fb.append(a, try cleanLine(a, root, line));
            if (fb.items.len >= 3) break;
        }
        if (fb.items.len == 0) {
            const l = try std.fmt.allocPrint(a, "{s}: checker failed (exit {d}) with no output", .{ path, code });
            try fb.append(a, l);
        }
        const lines = try a.dupe([]const u8, fb.items);
        try records.append(a, .{ .lines = lines, .key = try keyOf(a, lines[0], path, root) });
    }
    return records.items;
}

// --- running ---

const RunResult = struct { records: []Record, note: ?[]const u8 };

fn runAll(arena: std.mem.Allocator, io: std.Io, path: []const u8, root: []const u8, opts: Options) !RunResult {
    const kind = kindOf(path);
    if (kind == .json) {
        return .{ .records = try jsonRecord(arena, io, path, root), .note = null };
    }
    const p = plan(arena, io, path, root, opts) orelse return .{ .records = &.{}, .note = null };
    const runner = opts.runner orelse &real_runner;
    var records: std.ArrayList(Record) = .empty;
    var note: ?[]const u8 = null;
    for (p.steps) |step| {
        var out = runner.run(runner.ctx, arena, io, step.argv, step.cwd orelse p.cwd, step.timeout_ms) catch continue;
        defer out.deinit(arena);
        if (out.timed_out) {
            const tool = baseName(step.argv[0]);
            note = try std.fmt.allocPrint(arena, "[diagnostics skipped: {s} timed out after {d}s]", .{ tool, @divTrunc(step.timeout_ms, 1000) });
            continue;
        }
        const recs = try parseRecords(arena, kind, out.stdout, out.stderr, out.code, path, root, opts);
        try records.appendSlice(arena, recs);
    }
    if (opts.extra) |extra| {
        const recs = extra(opts.extra_ctx, arena, io, path, root, opts) catch &.{};
        try records.appendSlice(arena, recs);
    }
    return .{ .records = records.items, .note = note };
}

fn baseName(p: []const u8) []const u8 {
    return std.fs.path.basename(p);
}

/// The before/after hook edit and write tools use (see file header).
pub const Hook = struct {
    /// Normalised keys of the errors present at snapshot time.
    before_keys: []const []const u8 = &.{},

    /// Run the checker before the edit. Never fails; on any problem the snapshot is empty
    /// (the post-edit run then reports all current errors).
    pub fn snapshot(h: *Hook, a: std.mem.Allocator, io: std.Io, path: []const u8, project_root: []const u8, opts: Options) void {
        if (!opts.enabled or diagDisabled()) return;
        var arena_state = std.heap.ArenaAllocator.init(a);
        defer arena_state.deinit();
        const ar = arena_state.allocator();
        const r = runAll(ar, io, path, project_root, opts) catch return;
        var keys: std.ArrayList([]const u8) = .empty;
        for (r.records) |rec| keys.append(a, a.dupe(u8, rec.key) catch return) catch return;
        h.before_keys = keys.items;
    }

    /// Run the checker after the edit and format only the NEW errors (capped). ""
    /// when clean, unchecked, or unchanged. Never fails the caller except on OOM.
    pub fn finish(h: *Hook, a: std.mem.Allocator, io: std.Io, path: []const u8, project_root: []const u8, opts_in: Options) ![]const u8 {
        if (!opts_in.enabled or diagDisabled()) return "";
        var opts = opts_in;
        if (opts.max_lines == 0) opts.max_lines = max_lines_default;
        var arena_state = std.heap.ArenaAllocator.init(a);
        defer arena_state.deinit();
        const ar = arena_state.allocator();
        const r = runAll(ar, io, path, project_root, opts) catch return "";
        var fresh: std.ArrayList(Record) = .empty;
        // Multiset diff: a pre-existing error consumes one copy, so a second copy
        // of it (a genuinely new twin) is still reported instead of being hidden.
        var before_counts = std.StringHashMap(usize).init(ar);
        for (h.before_keys) |k| {
            const e = try before_counts.getOrPut(k);
            if (!e.found_existing) e.value_ptr.* = 0;
            e.value_ptr.* += 1;
        }
        var shown = std.StringHashMap(void).init(ar);
        for (r.records) |rec| {
            if (before_counts.getPtr(rec.key)) |n| if (n.* > 0) {
                n.* -= 1;
                continue;
            };
            if (shown.contains(rec.key)) continue; // same error from two checkers: show once
            try shown.put(rec.key, {});
            try fresh.append(ar, rec);
        }
        if (fresh.items.len == 0) {
            if (r.note) |n| return a.dupe(u8, n);
            return "";
        }
        var out: std.ArrayList(u8) = .empty;
        try out.print(ar, "[diagnostics after edit: {d} new error{s} in {s}]", .{ fresh.items.len, if (fresh.items.len == 1) "" else "s", path });
        var shown_lines: usize = 0;
        var shown_records: usize = 0;
        var cut = false;
        outer: for (fresh.items) |rec| {
            for (rec.lines) |line| {
                if (shown_lines >= opts.max_lines or out.items.len + line.len + 1 > opts.max_bytes) {
                    cut = true;
                    break :outer;
                }
                try out.append(ar, '\n');
                try out.appendSlice(ar, line);
                shown_lines += 1;
            }
            shown_records += 1;
        }
        if (cut) try out.print(ar, "\n[diagnostics cut: {d} of {d} errors shown]", .{ shown_records, fresh.items.len });
        return a.dupe(u8, out.items);
    }
};

/// `ZINC_DIAG=0` turns diagnostics off entirely (both snapshot and finish).
pub fn diagDisabled() bool {
    if (libc.getenv("ZINC_DIAG")) |v| return std.mem.eql(u8, std.mem.span(v), "0");
    return false;
}

/// Post-edit check with no pre-edit snapshot: every current error counts as new.
pub fn check(a: std.mem.Allocator, io: std.Io, path: []const u8, project_root: []const u8, opts: Options) ![]const u8 {
    var hook: Hook = .{};
    return hook.finish(a, io, path, project_root, opts);
}

/// `text` with a diagnostics block appended on a new line; unchanged when `diag` is empty.
pub fn append(a: std.mem.Allocator, text: []const u8, diag: []const u8) ![]const u8 {
    if (diag.len == 0) return text;
    if (text.len == 0) return diag;
    return std.fmt.allocPrint(a, "{s}\n{s}", .{ text, diag });
}

test {
    _ = @import("diagnose_test.zig");
}
