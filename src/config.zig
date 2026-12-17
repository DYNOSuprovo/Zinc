const std = @import("std");

/// Use the legacy data directory only when the new directory is absent.
pub fn dataDirName(io: std.Io, home: []const u8) []const u8 {
    if (@import("builtin").os.tag == .windows) return "zinc"; // home is %LOCALAPPDATA%
    const dir = std.Io.Dir.cwd().openDir(io, home, .{}) catch return ".zinc";
    defer dir.close(io);
    dir.access(io, ".zinc", .{}) catch |err| {
        if (err == error.FileNotFound) {
            dir.access(io, ".q4z", .{}) catch return ".zinc";
            return ".q4z";
        }
    };
    return ".zinc";
}

/// $HOME, else our password entry's directory; never a shared /tmp (another user could
/// pre-populate a config there). Neither: a path that does not exist, so nothing is read or written.
pub fn homeDir() []const u8 {
    const libc = @import("sys/pc.zig").c;
    if (libc.getenv("HOME")) |h| if (h[0] != 0) return std.mem.span(h);
    if (@import("builtin").os.tag != .windows) {
        if (libc.getpwuid(libc.getuid())) |pw| if (pw.dir) |d| if (d[0] != 0) return std.mem.span(d);
    }
    return "/nonexistent-home";
}

/// A switch variable: set, not empty and not "0" (`ZINC_SERIAL=0` is off).
pub fn envOn(name: [*:0]const u8) bool {
    return onValue(if (@import("sys/pc.zig").c.getenv(name)) |v| std.mem.span(v) else null);
}

pub fn onValue(v: ?[]const u8) bool {
    const x = v orelse return false;
    return x.len > 0 and !std.mem.eql(u8, x, "0");
}

/// One line to stderr when HOME is not set: which home is used instead, or that there is none;
/// and an older /tmp/.zinc of this user (what earlier zn versions used) is named, not silently skipped.
pub fn homeNotice(io: std.Io, out: *std.Io.Writer) void {
    const libc = @import("sys/pc.zig").c;
    if (@import("builtin").os.tag == .windows) return;
    if (libc.getenv("HOME")) |h| if (h[0] != 0) return;
    const home = homeDir();
    if (std.mem.eql(u8, home, "/nonexistent-home")) {
        out.writeAll("zn: HOME is not set and no home directory is known for this user; set HOME\n") catch {};
        return;
    }
    out.print("zn: HOME is not set; using {s} (from the password file)\n", .{home}) catch {};
    // writable by us (a directory of another user in /tmp is not): the data earlier versions kept here
    const old = std.Io.Dir.cwd().openDir(io, "/tmp/.zinc", .{}) catch return;
    defer old.close(io);
    old.access(io, ".", .{ .write = true }) catch return;
    const dir = std.Io.Dir.cwd().openDir(io, home, .{}) catch return;
    defer dir.close(io);
    dir.access(io, ".zinc", .{}) catch {
        out.print("zn: your older /tmp/.zinc has the data earlier versions used; move it to {s}/.zinc to keep it\n", .{home}) catch {};
    };
}

test "homeDir is never empty or /tmp" {
    try std.testing.expect(homeDir().len > 0 and !std.mem.eql(u8, homeDir(), "/tmp"));
}

pub const ExitCode = enum(u8) {
    ok = 0,
    usage = 1,
    refused_resource = 2,
    gate_failed = 3,
    pack_invalid = 4,
    device_mismatch = 5,
    snap_corrupt = 6,
    gpu_reset = 7,
    engram_io = 8,
    router_diverged = 9,
    nan_detected = 10,
};

pub const Model = struct {
    pub const repo_id = "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED";
    pub const hidden: u32 = 2048;
    pub const layers: u32 = 40;
    pub const gdn_layers: u32 = 30;
    pub const attn_layers: u32 = 10;
    pub const head_dim: u32 = 256;
    pub const kv_heads: u32 = 2;
    pub const experts: u32 = 256;
    pub const top_k: u32 = 8;
    pub const expert_ffn: u32 = 512;
    pub const vocab: u32 = 248_320;
    pub const max_ctx: u32 = 1_048_576;
};

pub const Config = struct {
    nice: i32 = -10,
    threads: u8 = 8,
    max_tokens: u32 = 1_048_576,
    fallback_tokens: [2]u32 = .{ 786_432, 524_288 },
    kv_bits: u8 = 4,
    recent_window: u32 = 4096,
    mtp: bool = true,
    deterministic: bool = false,
    chunk_tokens: u32 = 16_384,
};
