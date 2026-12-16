//! The resumable steps of `zn setup`: each checks whether its result is already there.
const std = @import("std");
const pull = @import("pull.zig");
const fsinfo = @import("fsinfo.zig");
const chk = @import("doctor_check.zig");
const ecfg = @import("../engine/config.zig");

/// Docs and source, not the KL or gate texts (tools/calib/make.py). The fallback when
/// calib/mix is not fetched (see mixTexts in compile.zig).
pub const calib_text = @embedFile("calib.txt");
/// The balanced mix at 128K tokens measured best on the real model (docs/04,
/// night/RESULTS.md H2: prose 0.161 -> 0.145 -> 0.127 over default -> 40K -> 128K).
/// That is a fetched corpus: the in-repo calib/mix seed is ~40K tokens (MANIFEST.md),
/// so a default run over it alone reads 40K, not 128K.
pub const calib_tokens = "131072";
pub const mix_tokens = "131072";
/// Shares of --tokens for calib/mix (scripts/recal.sh's weights).
pub const mix_weights = [_][]const u8{ "prose:3", "chat:3", "code:4", "math:2", "tools:2", "multi:1" };

fn size(io: std.Io, path: []const u8) ?u64 {
    const st = std.Io.Dir.cwd().statFile(io, path, .{}) catch return null;
    return st.size;
}

/// Shards in the index that are missing or incomplete (null: no index yet).
pub fn badShards(io: std.Io, a: std.mem.Allocator, dir: []const u8) ?usize {
    const idx_path = std.fmt.allocPrint(a, "{s}/model.safetensors.index.json", .{dir}) catch return null;
    const raw = std.Io.Dir.cwd().readFileAlloc(io, idx_path, a, .limited(64 << 20)) catch return null;
    const shards = pull.parseShardIndex(a, raw) catch return null;
    var bad: usize = 0;
    for (shards) |s| {
        const p = std.fmt.allocPrint(a, "{s}/{s}", .{ dir, s }) catch return null;
        if (!pull.shardComplete(io, a, p)) bad += 1;
    }
    return bad;
}

/// On btrfs with compression: `chattr +m` the models dir before anything is written to it.
pub fn noCompress(io: std.Io, a: std.mem.Allocator, models: []const u8, out: *std.Io.Writer) !void {
    std.Io.Dir.cwd().createDirPath(io, models) catch return;
    const st = fsinfo.stat(models) orelse return;
    if (st.magic != fsinfo.btrfs_magic) return;
    const mi = fsinfo.readAll(io, a, "/proc/self/mountinfo", 1 << 20) orelse return;
    const c = chk.compression(chk.mountFor(mi, models) orelse return) orelse return;
    if (fsinfo.flags(models)) |f| if (f.nocomp and !c.force) return;
    if (c.force) {
        try out.print("  btrfs compress-force is on: model files will be compressed (slow PLE reads); a subvolume without it is better\n", .{});
    } else if (fsinfo.setNoCompress(models)) {
        try out.print("  btrfs compression is on: set +m (no compression) on {s} for the model files\n", .{models});
    } else try out.print("  btrfs compression is on; could not set +m: run `chattr +m {s}` before downloading\n", .{models});
}

/// Write the built-in calibration text unless it is already there.
pub fn calibText(io: std.Io, path: []const u8) !void {
    if (size(io, path) == calib_text.len) return;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = calib_text });
}

/// The experts file loads with this checkpoint (header and size; not the fingerprint).
pub fn expertsOk(io: std.Io, a: std.mem.Allocator, model: []const u8, path: []const u8) bool {
    const n = size(io, path) orelse return false;
    const cfg_path = std.fmt.allocPrint(a, "{s}/config.json", .{model}) catch return false;
    const raw = std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(1 << 20)) catch return false;
    const c = ecfg.Config.parse(a, raw) catch return false;
    var head: [64]u8 = undefined;
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return false;
    defer f.close(io);
    const got = f.readPositionalAll(io, &head, 0) catch return false;
    const v = chk.checkExperts(head[0..got], n, .{ .layers = c.numLayers(), .experts = c.num_experts, .hidden = c.hidden_size, .inter = c.moe_inter });
    return v.level() != .block;
}

/// Minutes for `zn compile`, scaled by physical cores from its step estimates for 8
/// (two walks, GPTQ, the BF16 reference and two KL runs: ~22 min, not yet measured).
pub fn gptqMinutes(cores: u32) u32 {
    const c: u32 = @max(cores, 1);
    return @max(8, (22 * 60 * 8 / c + 59) / 60);
}

/// Stamp of a passed smoke test: which experts file it ran with.
pub fn stampText(buf: []u8, experts_size: u64, mtime_ns: i128) []const u8 {
    return std.fmt.bufPrint(buf, "smoke ok {d} {d}\n", .{ experts_size, mtime_ns }) catch "";
}

pub fn stampFor(io: std.Io, buf: []u8, experts: []const u8) []const u8 {
    const st = std.Io.Dir.cwd().statFile(io, experts, .{}) catch return stampText(buf, 0, 0);
    return stampText(buf, st.size, st.mtime.nanoseconds);
}

test "gptq estimate and smoke stamp" {
    try std.testing.expectEqual(@as(u32, 22), gptqMinutes(8));
    try std.testing.expect(gptqMinutes(4) > gptqMinutes(16));
    try std.testing.expectEqual(@as(u32, 8), gptqMinutes(1000));
    var b: [64]u8 = undefined;
    try std.testing.expectEqualStrings("smoke ok 12 34\n", stampText(&b, 12, 34));
    try std.testing.expect(calib_text.len > 300_000);
    // held-out texts stay out of the calibration text
    try std.testing.expect(std.mem.indexOf(u8, calib_text, "ferry left" ++ " the harbour") == null);
}
