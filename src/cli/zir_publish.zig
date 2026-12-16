//! `zn zir publish --repo ID DIR`: the Hugging Face upload steps for a verified, signed
//! package, with the `hf` CLI. Prints them (dry run) unless --yes. Shards go first and the
//! manifest last, so a half-finished upload never names a shard that is not there.
const std = @import("std");
const zir = @import("../zir/zir.zig");
const diag = @import("../engine/diag.zig");
const ExitCode = @import("../config.zig").ExitCode;
const zcli = @import("zir.zig");

pub const Plan = struct { steps: []const []const []const u8, entry: ?[]const u8 };

/// The `hf` commands (and, for a variant, its variants.json entry).
pub fn plan(a: std.mem.Allocator, repo: []const u8, dir: []const u8, variant: ?[]const u8, private: bool, m: *const zir.manifest.Manifest, manifest_sha: []const u8) !Plan {
    const pre = if (variant) |v| try std.fmt.allocPrint(a, "{s}/", .{v}) else "";
    var steps: std.ArrayList([]const []const u8) = .empty;
    try steps.append(a, &.{ "hf", "auth", "whoami" });
    try steps.append(a, if (private) try a.dupe([]const u8, &.{ "hf", "repos", "create", repo, "--type", "model", "--private", "--exist-ok" }) else try a.dupe([]const u8, &.{ "hf", "repos", "create", repo, "--type", "model", "--exist-ok" }));
    try steps.append(a, try a.dupe([]const u8, &.{ "hf", "upload", repo, try std.fmt.allocPrint(a, "{s}/shards", .{dir}), "shards", "--type", "model", "--exclude", "*.part", "--exclude", ".partial", "--commit-message", "zir shards" }));
    try steps.append(a, try a.dupe([]const u8, &.{ "hf", "upload", repo, try std.fmt.allocPrint(a, "{s}/{s}", .{ dir, zir.sign.sig_name }), try std.fmt.allocPrint(a, "{s}{s}", .{ pre, zir.sign.sig_name }), "--type", "model", "--commit-message", "zir signature" }));
    try steps.append(a, try a.dupe([]const u8, &.{ "hf", "upload", repo, try std.fmt.allocPrint(a, "{s}/manifest.json", .{dir}), try std.fmt.allocPrint(a, "{s}manifest.json", .{pre}), "--type", "model", "--commit-message", try std.fmt.allocPrint(a, "zir manifest {s}", .{manifest_sha[0..12]}) }));
    var entry: ?[]const u8 = null;
    if (variant) |v| {
        var total: u64 = 0;
        for (m.shards) |s| total += s.bytes;
        entry = try std.fmt.allocPrint(a, "{{\"name\":\"{s}\",\"path\":\"{s}\",\"bytes\":{d},\"min_ram_gib\":{d:.1}}}", .{ v, v, total, zir.pull.minRamGib(compBytes(m, "experts"), compBytes(m, "ple")) });
    }
    return .{ .steps = steps.items, .entry = entry };
}

fn compBytes(m: *const zir.manifest.Manifest, name: []const u8) u64 {
    const c = zir.manifest.component(m, name) orelse return 0;
    var n: u64 = 0;
    for (c.entries) |e| for (e.parts) |p| {
        n += p.bytes;
    };
    return n;
}

pub fn run(io: std.Io, gpa: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    var repo: ?[]const u8 = null;
    var variant: ?[]const u8 = null;
    var dir: ?[]const u8 = null;
    var yes = false;
    var private = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--yes")) yes = true else if (std.mem.eql(u8, a, "--private")) private = true else if ((std.mem.eql(u8, a, "--repo") or std.mem.eql(u8, a, "--variant")) and i + 1 < args.len) {
            i += 1;
            if (a[2] == 'r') repo = args[i] else variant = args[i];
        } else if (dir == null and !std.mem.startsWith(u8, a, "--")) dir = a else return badFlag(out, a);
    }
    const r = repo orelse return usage(out);
    const d = dir orelse return usage(out);
    if (std.mem.count(u8, r, "/") != 1) return usage(out);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    // only a verified package with a good signature (by any key; zn must trust it to pull)
    var pkg = zir.verify.open(io, gpa, d) catch |e| return fail(out, e);
    defer pkg.deinit();
    _ = zir.stamp.check(io, gpa, d, pkg.raw, pkg.manifest()) catch |e| return fail(out, e);
    const sig = (try zcli.readIn(io, a, d, zir.sign.sig_name, 4096)) orelse {
        try out.print("zn zir publish: {s} is not signed: zn zir sign --key KEY {s}\n", .{ d, d });
        try out.flush();
        return @backingInt(ExitCode.pack_invalid);
    };
    const key = zir.sign.keyOf(sig) orelse return fail(out, error.BadSignature);
    _ = zir.sign.check(pkg.raw, sig, &.{key}) catch |e| return fail(out, e);
    const trusted = for (zir.sign.trusted) |k| {
        if (std.mem.eql(u8, &k, &key)) break true;
    } else false;
    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(pkg.raw, &sha, .{});
    const hex = try std.fmt.allocPrint(a, "{x}", .{sha});
    const p = try plan(a, r, d, variant, private, pkg.manifest(), hex);

    try out.print("zn zir publish: {s} -> https://huggingface.co/{s}{s}{s}\n", .{ d, r, if (variant != null) " as variant " else "", variant orelse "" });
    if (!trusted) try out.print("  warning: key {x} is not in this zn's trusted list: `zn pull` will refuse the package\n", .{key});
    for (p.steps) |s| {
        try out.writeAll("  ");
        for (s, 0..) |w, k| try out.print("{s}{s}", .{ if (k > 0) " " else "", try quote(a, w) });
        try out.writeByte('\n');
    }
    if (p.entry) |e| try out.print("  then add to the repository's variants.json (best variant first):\n    {s}\n", .{e});
    if (!yes) {
        try out.writeAll("dry run: nothing uploaded. --yes runs these with `hf` (logged in as the owner).\n");
        try out.flush();
        return 0;
    }
    try out.flush();
    for (p.steps) |s| {
        var child = std.process.spawn(io, .{ .argv = s }) catch |e| {
            try out.print("zn zir publish: cannot run hf ({s}); install it: curl -LsSf https://hf.co/cli/install.sh | bash -s\n", .{@errorName(e)});
            try out.flush();
            return 1;
        };
        const term = try child.wait(io);
        if (!term.success()) {
            try out.print("zn zir publish: `{s} {s}` failed; nothing after it ran\n", .{ s[0], s[1] });
            try out.flush();
            return 1;
        }
    }
    try out.writeAll("zn zir publish: uploaded\n");
    try out.flush();
    return 0;
}

fn quote(a: std.mem.Allocator, w: []const u8) ![]const u8 {
    for (w) |c| if (!std.ascii.isAlphanumeric(c) and std.mem.indexOfScalar(u8, "/._-=:", c) == null) return std.fmt.allocPrint(a, "'{s}'", .{w});
    return w;
}

fn fail(out: *std.Io.Writer, e: anyerror) !u8 {
    try out.print("zn zir publish: {s}: {s}\n", .{ @errorName(e), diag.last });
    try out.flush();
    return @backingInt(ExitCode.pack_invalid);
}

fn usage(out: *std.Io.Writer) !u8 {
    try out.writeAll("usage: zn zir publish --repo OWNER/NAME [--variant NAME] [--private] [--yes] DIR\n");
    try out.flush();
    return @backingInt(ExitCode.usage);
}

fn badFlag(out: *std.Io.Writer, flag: []const u8) !u8 {
    return @import("cli_io.zig").badFlag(out, "zir publish", flag, "usage: zn zir publish --repo OWNER/NAME [--variant NAME] [--private] [--yes] DIR\n");
}
