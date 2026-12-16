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
