const std = @import("std");
const vmem = @import("../sys/vmem.zig");
const qpk = @import("qpk.zig");
const safetensors = @import("safetensors.zig");
const bp2 = @import("../quant/bp2.zig");
const bp3 = @import("../quant/bp3.zig");
const q4 = @import("../quant/q4.zig");

extern "c" fn quarry_bp3_quantize_matrix(w: [*]const f32, rows: usize, cols: usize, asym: bool, planes: [*]u8, scales: [*]u16, zeros: ?[*]u16) void;
extern "c" fn quarry_f32_to_f16(f: f32) u16;
extern "c" fn quarry_f16_to_f32(h: u16) f32;

pub const PackProfile = struct {
    /// Experts with index >= bp2_expert_cutoff (cold tail) use 2-bitplane ternary BP2.
    bp2_expert_cutoff: usize,
    label: []const u8,
};

/// Tailor quantization bit-budget to the user's exact available RAM (docs/20 §3).
pub fn planBudget(avail_ram_gib: f64) PackProfile {
    if (avail_ram_gib < 20.0) return .{ .bp2_expert_cutoff = 112, .label = "compact-16G (56% BP2 cold tail)" };
    if (avail_ram_gib < 44.0) return .{ .bp2_expert_cutoff = 192, .label = "balanced-32G (25% BP2 cold tail)" };
    return .{ .bp2_expert_cutoff = 256, .label = "max-quality-64G+ (all BP3/Q4)" };
}

pub const TensorClass = enum {
    expert_bp2,
    expert_bp3,
    expert_q4,
    ple_i8,
    high_prec_fp16,
};

pub const pack_usage = "usage: zn pack <out.qpk> <shard1.safetensors> [shard2...] [--delete-shards]   (experimental: the engine cannot load .qpk yet; --delete-shards is accepted and ignored)\n";

/// `zn pack` args after `pack`: reject a leading `-` anywhere except accepted `--delete-shards`.
pub fn packBadFlag(args: []const []const u8, out: *std.Io.Writer) !?u8 {
    for (args) |a| {
        if (std.mem.eql(u8, a, "--delete-shards")) continue;
        if (std.mem.startsWith(u8, a, "-") and a.len > 1) return @as(?u8, try @import("../cli/cli_io.zig").badFlag(out, "pack", a, pack_usage));
    }
    return null;
}

fn parseExpertIndex(name: []const u8) ?usize {
    const marker = ".experts.";
    const pos = std.mem.indexOf(u8, name, marker) orelse return null;
    const rest = name[pos + marker.len ..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    return std.fmt.parseInt(usize, rest[0..dot], 10) catch null;
}

/// Parse layer index from `model.language_model.layers.{N}.*` or `model.layers.{N}.*`.
fn parseLayerIndex(name: []const u8) ?usize {
    const marker = ".layers.";
    const pos = std.mem.indexOf(u8, name, marker) orelse return null;
    const rest = name[pos + marker.len ..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    return std.fmt.parseInt(usize, rest[0..dot], 10) catch null;
}

/// Skip multimodal vision encoder weights (`model.visual.*` / `visual.*` / `vision_tower`).
pub fn isVisionTensor(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "model.visual.") or
        std.mem.startsWith(u8, name, "visual.") or
        std.mem.indexOf(u8, name, "vision_tower") != null;
}

/// Classify a Hugging Face Qwen4-35B-A3B tensor name into its target .qpk layout.
pub fn classifyTensor(name: []const u8, profile: PackProfile) TensorClass {
    if (std.mem.indexOf(u8, name, "ngram_embedding.shard_") != null or
        std.mem.indexOf(u8, name, ".ple.") != null or
        std.mem.indexOf(u8, name, "engram") != null)
    {
        return .ple_i8;
    }
    if (parseExpertIndex(name)) |exp_idx| {
        if (std.mem.indexOf(u8, name, "down_proj") != null) return .expert_q4;
        if (std.mem.indexOf(u8, name, "gate_proj") != null or std.mem.indexOf(u8, name, "up_proj") != null) {
            return if (exp_idx >= profile.bp2_expert_cutoff) .expert_bp2 else .expert_bp3;
        }
    }
    return .high_prec_fp16;
}

fn floatDtype(d: safetensors.Dtype) bool {
    return d == .bf16 or d == .f16 or d == .f32;
}

fn decodeToF32(alloc: std.mem.Allocator, raw: []const u8, dtype: safetensors.Dtype, n: usize) ![]f32 {
    const out = try alloc.alloc(f32, n);
    errdefer alloc.free(out);
    switch (dtype) {
        .bf16 => {
            const u16s: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw[0 .. n * 2]));
            for (u16s, 0..) |b, i| out[i] = safetensors.bf16ToF32(b);
        },
        .f16 => {
            const u16s: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw[0 .. n * 2]));
            for (u16s, 0..) |h, i| out[i] = quarry_f16_to_f32(h);
        },
        .f32 => {
            const f32s: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, raw[0 .. n * 4]));
            @memcpy(out, f32s);
        },
        else => return error.UnsupportedDtype,
    }
    return out;
}

fn packTensorBytes(alloc: std.mem.Allocator, wf: []const f32, rows: usize, cols: usize, cls: TensorClass) !struct { layout: qpk.Layout, bits: u8, scale: qpk.ScaleDtype, group: u32, bytes: []u8 } {
    switch (cls) {
        .expert_bp2 => {
            const pbytes = bp2.planesBytes(rows, cols);
            const scnt = bp2.scalesCount(rows, cols);
            const buf = try alloc.alloc(u8, pbytes + scnt * 2);
            errdefer alloc.free(buf);
            const scales_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, buf[pbytes..]));
            var m = try bp2.OwnedBp2.init(alloc, rows, cols, true, false);
            defer m.deinit();
            m.quantizeFrom(wf);
            @memcpy(buf[0..pbytes], m.planes[0..pbytes]);
            @memcpy(scales_u16[0..scnt], m.scales[0..scnt]);
            return .{ .layout = .bp2, .bits = 2, .scale = .fp16, .group = 128, .bytes = buf };
        },
        .expert_bp3 => {
            const pbytes = bp3.planesBytes(rows, cols);
            const scnt = bp3.scalesCount(rows, cols);
            const buf = try alloc.alloc(u8, pbytes + scnt * 2);
            errdefer alloc.free(buf);
            const planes_al = try alloc.alignedAlloc(u8, .@"64", (pbytes + 63) & ~@as(usize, 63));
            defer alloc.free(planes_al);
            const scales_al = try alloc.alignedAlloc(u16, .@"64", (scnt + 31) & ~@as(usize, 31));
            defer alloc.free(scales_al);
            quarry_bp3_quantize_matrix(wf.ptr, rows, cols, false, planes_al.ptr, scales_al.ptr, null);
            @memcpy(buf[0..pbytes], planes_al[0..pbytes]);
            @memcpy(buf[pbytes..], std.mem.sliceAsBytes(scales_al[0..scnt]));
            return .{ .layout = .bp3, .bits = 3, .scale = .fp16, .group = 128, .bytes = buf };
        },
        .expert_q4 => {
            const nbytes = q4.dataBytes(rows, cols);
            const scnt = q4.scalesCount(rows, cols);
            const buf = try alloc.alloc(u8, nbytes + scnt * 2);
            errdefer alloc.free(buf);
            const nib_al = try alloc.alignedAlloc(u8, .@"64", (nbytes + 63) & ~@as(usize, 63));
            defer alloc.free(nib_al);
            const sc_al = try alloc.alignedAlloc(u16, .@"64", (scnt + 31) & ~@as(usize, 31));
            defer alloc.free(sc_al);
            q4.zinc_q4_quantize_matrix(wf.ptr, rows, cols, false, nib_al.ptr, sc_al.ptr, null);
            @memcpy(buf[0..nbytes], nib_al[0..nbytes]);
            @memcpy(buf[nbytes..], std.mem.sliceAsBytes(sc_al[0..scnt]));
            return .{ .layout = .nibble4, .bits = 4, .scale = .fp16, .group = 128, .bytes = buf };
        },
        .ple_i8 => {
            // Per-row symmetric INT8 + FP32 scale for Layer-2 Engram/PLE lookup (halves size vs FP16)
            const data_bytes = rows * cols;
            const scale_bytes = rows * 4;
            const buf = try alloc.alloc(u8, data_bytes + scale_bytes);
            errdefer alloc.free(buf);
            const i8_out: []i8 = @ptrCast(buf[0..data_bytes]);
            const sc_out: []f32 = @alignCast(std.mem.bytesAsSlice(f32, buf[data_bytes..]));
            for (0..rows) |r| {
                const row = wf[r * cols ..][0..cols];
                var amax: f32 = 0.0;
                for (row) |v| amax = @max(amax, @abs(v));
                const s = if (amax > 1e-8) amax / 127.0 else 1.0;
                const inv = if (amax > 1e-8) 1.0 / s else 0.0;
                sc_out[r] = s;
                for (0..cols) |c| {
                    const q = @round(row[c] * inv);
                    i8_out[r * cols + c] = @intFromFloat(std.math.clamp(q, -127.0, 127.0));
                }
            }
            return .{ .layout = .bf16, .bits = 8, .scale = .fp32, .group = @intCast(cols), .bytes = buf };
        },
        .high_prec_fp16 => {
            const buf = try alloc.alloc(u8, wf.len * 2);
            errdefer alloc.free(buf);
            const out_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, buf));
            for (wf, 0..) |v, i| out_u16[i] = quarry_f32_to_f16(v);
            return .{ .layout = .fp16, .bits = 16, .scale = .none, .group = 0, .bytes = buf };
        },
    }
}

pub const PackStats = struct {
    shards_processed: usize = 0,
    tensors_packed: usize = 0,
    bp2_tensors: usize = 0,
    bp3_tensors: usize = 0,
    q4_tensors: usize = 0,
    ple_tensors: usize = 0,
    fp16_tensors: usize = 0,
    output_bytes: usize = 0,
};

/// Stream-pack a single mmap'd .safetensors shard directly into `sw` (< 256 MB peak RAM even on 50 GB shards).
pub fn packSingleShard(
    io: std.Io,
    alloc: std.mem.Allocator,
    sw: *qpk.StreamWriter,
    sp: []const u8,
    profile: PackProfile,
    stats: *PackStats,
    delete_shard: bool,
) !void {
    const f = try std.Io.Dir.cwd().openFile(io, sp, .{});
    defer f.close(io);
    const st = try f.stat(io);
    if (st.size < 8) return error.InvalidSafetensors;
    const file_len: usize = @intCast(st.size);

    const raw = try vmem.mmap(null, file_len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, f.handle, 0);
    defer vmem.munmap(raw);

    const hdr_len = std.mem.readInt(u64, raw[0..8], .little);
    if (hdr_len > safetensors.max_header or 8 + hdr_len > raw.len) return error.InvalidSafetensors; // no wrap
    var idx = try safetensors.parseHeader(alloc, raw[8 .. 8 + @as(usize, @intCast(hdr_len))], raw.len);
    defer idx.deinit();

    const elem_bytes_fn = struct {
        fn sz(dt: safetensors.Dtype) usize {
            return switch (dt) {
                .bf16, .f16 => 2,
                .f32 => 4,
                else => dt.size(),
            };
        }
    }.sz;

    for (idx.entries) |e| {
        // Skip unused 27-layer multimodal vision encoder (`model.visual.*`)
        if (isVisionTensor(e.name)) continue;
        // only float tensors decode; anything else would pack as silent zeros
        if (!floatDtype(e.dtype)) return error.UnsupportedDtype;

        const payload_start: usize = @intCast(idx.payload_offset + e.data_start);
        const payload_end: usize = @intCast(idx.payload_offset + e.data_end);
        const n = e.numElements();
        const esz = elem_bytes_fn(e.dtype);

        // Real Qwen4-35B-A3B fused 3D MoE expert tensors (decoded 1 expert at a time = 4 MB scratch!):
        if (e.shape.len == 3 and std.mem.endsWith(u8, e.name, "mlp.experts.gate_up_proj")) {
            const layer_idx = parseLayerIndex(e.name) orelse 0;
            const n_exp = e.shape[0];
            const two_inter = e.shape[1];
            const inter = two_inter / 2;
            const hidden = e.shape[2];
            const half_elems = try std.math.mul(usize, inter, hidden);
            const half_bytes = try std.math.mul(usize, half_elems, esz);
            const exp_bytes = try std.math.mul(usize, half_bytes, 2);
            var nb: [64]u8 = undefined;

            for (0..n_exp) |ei| {
                const cls: TensorClass = if (ei >= profile.bp2_expert_cutoff) .expert_bp2 else .expert_bp3;
                const e_off = payload_start + ei * exp_bytes;

                const g_f32 = try decodeToF32(alloc, raw[e_off .. e_off + half_bytes], e.dtype, half_elems);
                defer alloc.free(g_f32);
                const g_packed = try packTensorBytes(alloc, g_f32, inter, hidden, cls);
                defer alloc.free(g_packed.bytes);
                const g_name = std.fmt.bufPrint(&nb, "L{d}.e{d}.gate", .{ layer_idx, ei }) catch continue;
                try sw.append(g_name, g_packed.layout, g_packed.bits, g_packed.scale, g_packed.group, @intCast(inter), @intCast(hidden), g_packed.bytes);

                const u_f32 = try decodeToF32(alloc, raw[e_off + half_bytes .. e_off + exp_bytes], e.dtype, half_elems);
                defer alloc.free(u_f32);
                const u_packed = try packTensorBytes(alloc, u_f32, inter, hidden, cls);
                defer alloc.free(u_packed.bytes);
                const u_name = std.fmt.bufPrint(&nb, "L{d}.e{d}.up", .{ layer_idx, ei }) catch continue;
                try sw.append(u_name, u_packed.layout, u_packed.bits, u_packed.scale, u_packed.group, @intCast(inter), @intCast(hidden), u_packed.bytes);

                stats.tensors_packed += 2;
                if (cls == .expert_bp2) stats.bp2_tensors += 2 else stats.bp3_tensors += 2;
            }
            continue;
        }

        if (e.shape.len == 3 and std.mem.endsWith(u8, e.name, "mlp.experts.down_proj")) {
            const layer_idx = parseLayerIndex(e.name) orelse 0;
            const n_exp = e.shape[0];
            const hidden = e.shape[1];
            const inter = e.shape[2];
            const exp_elems = try std.math.mul(usize, hidden, inter);
            const exp_bytes = try std.math.mul(usize, exp_elems, esz);
            var nb: [64]u8 = undefined;

            for (0..n_exp) |ei| {
                const e_off = payload_start + ei * exp_bytes;
                const d_f32 = try decodeToF32(alloc, raw[e_off .. e_off + exp_bytes], e.dtype, exp_elems);
                defer alloc.free(d_f32);
                const d_packed = try packTensorBytes(alloc, d_f32, hidden, inter, .expert_q4);
                defer alloc.free(d_packed.bytes);
                const d_name = std.fmt.bufPrint(&nb, "L{d}.e{d}.down", .{ layer_idx, ei }) catch continue;
                try sw.append(d_name, d_packed.layout, d_packed.bits, d_packed.scale, d_packed.group, @intCast(hidden), @intCast(inter), d_packed.bytes);
                stats.tensors_packed += 1;
                stats.q4_tensors += 1;
            }
            continue;
        }

        const rows: usize = if (e.shape.len >= 2) e.shape[0] else 1;
        if (rows == 0) return error.InvalidSafetensors;
        const cols: usize = if (e.shape.len >= 2) n / rows else n;
        _ = std.math.mul(usize, rows, cols) catch return error.InvalidSafetensors;

        const wf = try decodeToF32(alloc, raw[payload_start..payload_end], e.dtype, n);
        defer alloc.free(wf);

        const cls = if (e.shape.len >= 2 and cols >= 128) classifyTensor(e.name, profile) else .high_prec_fp16;
        const packed_t = try packTensorBytes(alloc, wf, rows, cols, cls);
        defer alloc.free(packed_t.bytes);

        const short_name = if (e.name.len >= qpk.name_max) e.name[e.name.len - (qpk.name_max - 1) ..] else e.name;
        try sw.append(short_name, packed_t.layout, packed_t.bits, packed_t.scale, packed_t.group, @intCast(rows), @intCast(cols), packed_t.bytes);

        stats.tensors_packed += 1;
        switch (cls) {
            .expert_bp2 => stats.bp2_tensors += 1,
            .expert_bp3 => stats.bp3_tensors += 1,
            .expert_q4 => stats.q4_tensors += 1,
            .ple_i8 => stats.ple_tensors += 1,
            .high_prec_fp16 => stats.fp16_tensors += 1,
        }
    }
    stats.shards_processed += 1;
    if (delete_shard) {
        std.Io.Dir.cwd().deleteFile(io, sp) catch {};
    }
}

/// Stream-pack a sequence of .safetensors shards into a single Blake3-verified .qpk file.
/// When `delete_shards` is true, each raw shard is deleted immediately after packing to save SSD space.
pub fn packShards(
    io: std.Io,
    alloc: std.mem.Allocator,
    shard_paths: []const []const u8,
    out_qpk_path: []const u8,
    profile: PackProfile,
    delete_shards: bool,
) !PackStats {
    var stats = PackStats{};
    // the pack is renamed over out_qpk_path: never let that be an input shard
    if (std.mem.endsWith(u8, out_qpk_path, ".safetensors")) return error.OutputIsShard;
    for (shard_paths) |sp| if (std.mem.eql(u8, sp, out_qpk_path)) return error.OutputIsShard;
    // every header first: nothing is packed, and no shard deleted, before a bad tensor is found
    for (shard_paths) |sp| {
        var idx = try safetensors.openIndex(io, alloc, sp);
        defer idx.deinit();
        for (idx.entries) |e| if (!isVisionTensor(e.name) and !floatDtype(e.dtype)) return error.UnsupportedDtype;
    }
    var sw = try qpk.StreamWriter.init(alloc, out_qpk_path);
    defer sw.deinit();

    for (shard_paths) |sp| {
        try packSingleShard(io, alloc, &sw, sp, profile, &stats, delete_shards);
    }

    var model_hash: [32]u8 = @splat(0x4B);
    var corpus_hash: [32]u8 = @splat(0x2A);
    model_hash[0] = @intCast(profile.bp2_expert_cutoff & 0xFF);
    corpus_hash[0] = @intCast(stats.shards_processed & 0xFF);

    stats.output_bytes = @intCast(try sw.finish(model_hash, corpus_hash, 0x9042_0001));
    return stats;
}

fn writeSyntheticShard(io: std.Io, alloc: std.mem.Allocator, path: []const u8, names: []const []const u8, rows: usize, cols: usize) !void {
    const n = rows * cols;
    const tensor_bytes = n * 2; // BF16
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(alloc);
    try hdr.append(alloc, '{');
    for (names, 0..) |nm, i| {
        if (i > 0) try hdr.append(alloc, ',');
        var buf: [256]u8 = undefined;
        const entry = try std.fmt.bufPrint(&buf, "\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{
            nm, rows, cols, i * tensor_bytes, (i + 1) * tensor_bytes,
        });
        try hdr.appendSlice(alloc, entry);
    }
    try hdr.append(alloc, '}');

    const total = 8 + hdr.items.len + names.len * tensor_bytes;
    const file_buf = try alloc.alloc(u8, total);
    defer alloc.free(file_buf);
    std.mem.writeInt(u64, file_buf[0..8], hdr.items.len, .little);
    @memcpy(file_buf[8 .. 8 + hdr.items.len], hdr.items);

    const payload: []u16 = @alignCast(std.mem.bytesAsSlice(u16, file_buf[8 + hdr.items.len ..]));
    for (payload, 0..) |*v, i| {
        const f: f32 = @sin(@as(f32, @floatFromInt(i)) * 0.01) * 0.5;
        v.* = safetensors.f32ToBf16(f);
    }
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = file_buf });
}

test "zn pack: multi-shard streaming pack with BP2/BP3/Q4/FP16 + shard cleanup" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    // a directory of its own: test runs at the same time must not share the files
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var b1: [128]u8 = undefined;
    var b2: [128]u8 = undefined;
    var b3: [128]u8 = undefined;
    const s1 = try std.fmt.bufPrint(&b1, ".zig-cache/tmp/{s}/shard_1.safetensors", .{tmp.sub_path});
    const s2 = try std.fmt.bufPrint(&b2, ".zig-cache/tmp/{s}/shard_2.safetensors", .{tmp.sub_path});
    const out_qpk = try std.fmt.bufPrint(&b3, ".zig-cache/tmp/{s}/out.qpk", .{tmp.sub_path});

    try writeSyntheticShard(io, alloc, s1, &.{
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.block_sparse_moe.experts.5.gate_proj.weight",
    }, 16, 128);
    try writeSyntheticShard(io, alloc, s2, &.{
        "model.layers.0.block_sparse_moe.experts.210.up_proj.weight",
        "model.layers.0.block_sparse_moe.experts.5.down_proj.weight",
    }, 16, 128);

    const prof = planBudget(32.0); // cutoff 192: exp 5 -> BP3, exp 210 -> BP2, down -> Q4, attn -> FP16
    const stats = try packShards(io, alloc, &.{ s1, s2 }, out_qpk, prof, true);
    try std.testing.expectEqual(@as(usize, 2), stats.shards_processed);
    try std.testing.expectEqual(@as(usize, 4), stats.tensors_packed);
    try std.testing.expectEqual(@as(usize, 1), stats.bp2_tensors);
    try std.testing.expectEqual(@as(usize, 1), stats.bp3_tensors);
    try std.testing.expectEqual(@as(usize, 1), stats.q4_tensors);
    try std.testing.expectEqual(@as(usize, 1), stats.fp16_tensors);

    // Verify raw shards were deleted after packing
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, s1, .{}));
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, s2, .{}));

    // Verify output .qpk passes full Blake3 + XXH3 validation
    const raw_qpk = try std.Io.Dir.cwd().readFileAlloc(io, out_qpk, alloc, .limited(64 * 1024 * 1024));
    defer alloc.free(raw_qpk);
    var p = try qpk.openMem(alloc, raw_qpk, true);
    defer p.deinit();
    try std.testing.expectEqual(@as(usize, 4), p.tensors.len);
}

test "zn pack: a header length near 2^64 is refused, not wrapped" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var bytes: [16]u8 = @splat(0);
    std.mem.writeInt(u64, bytes[0..8], std.math.maxInt(u64) - 3, .little); // 8 + it wraps to 4
    try tmp.dir.writeFile(io, .{ .sub_path = "s.safetensors", .data = &bytes });
    var b1: [128]u8 = undefined;
    var b2: [128]u8 = undefined;
    const sp = try std.fmt.bufPrint(&b1, ".zig-cache/tmp/{s}/s.safetensors", .{tmp.sub_path});
    const out = try std.fmt.bufPrint(&b2, ".zig-cache/tmp/{s}/out.qpk", .{tmp.sub_path});
    var sw = try qpk.StreamWriter.init(std.testing.allocator, out);
    defer sw.deinit();
    var stats: PackStats = .{};
    try std.testing.expectError(error.InvalidSafetensors, packSingleShard(io, std.testing.allocator, &sw, sp, planBudget(32.0), &stats, false));
}

test "packer: a tensor with a zero dimension is refused, not divided by" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const hdr = "{\"model.embed_tokens.weight\":{\"dtype\":\"BF16\",\"shape\":[0,4],\"data_offsets\":[0,0]}}";
    var bytes: [8 + hdr.len]u8 = undefined;
    std.mem.writeInt(u64, bytes[0..8], hdr.len, .little);
    @memcpy(bytes[8..], hdr);
    try tmp.dir.writeFile(io, .{ .sub_path = "s.safetensors", .data = &bytes });
    var b1: [128]u8 = undefined;
    var b2: [128]u8 = undefined;
    const sp = try std.fmt.bufPrint(&b1, ".zig-cache/tmp/{s}/s.safetensors", .{tmp.sub_path});
    const out = try std.fmt.bufPrint(&b2, ".zig-cache/tmp/{s}/out.qpk", .{tmp.sub_path});
    var sw = try qpk.StreamWriter.init(std.testing.allocator, out);
    defer sw.deinit();
    var stats: PackStats = .{};
    try std.testing.expectError(error.InvalidSafetensors, packSingleShard(io, std.testing.allocator, &sw, sp, planBudget(32.0), &stats, false));
}

test "pack: an unknown flag names the flag, shows usage, exits nonzero" {
    const testing = std.testing;
    var out: std.Io.Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    const code = try packBadFlag(&.{ "out.qpk", "--bogus" }, &out.writer);
    try testing.expectEqual(@as(u8, @backingInt(@import("../config.zig").ExitCode.usage)), code.?);
    try testing.expect(std.mem.indexOf(u8, out.written(), "zn pack: unknown flag '--bogus'\n") != null);
    try testing.expect(std.mem.indexOf(u8, out.written(), "usage: zn pack ") != null);
    try testing.expect(std.mem.indexOf(u8, out.written(), "--delete-shards") != null);
    var out2: std.Io.Writer.Allocating = .init(testing.allocator);
    defer out2.deinit();
    try testing.expect(try packBadFlag(&.{ "out.qpk", "a.safetensors", "--delete-shards" }, &out2.writer) == null);
}

test "pack: an output path equal to an input shard is refused and the shard survives" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var b1: [128]u8 = undefined;
    const s1 = try std.fmt.bufPrint(&b1, ".zig-cache/tmp/{s}/a.safetensors", .{tmp.sub_path});
    try writeSyntheticShard(io, alloc, s1, &.{"model.layers.0.self_attn.q_proj.weight"}, 16, 128);
    const before = try std.Io.Dir.cwd().statFile(io, s1, .{});
    try std.testing.expectError(error.OutputIsShard, packShards(io, alloc, &.{s1}, s1, planBudget(32.0), false));
    try std.testing.expectError(error.OutputIsShard, packShards(io, alloc, &.{}, s1, planBudget(32.0), false));
    const after = try std.Io.Dir.cwd().statFile(io, s1, .{});
    try std.testing.expectEqual(before.size, after.size);
}

test "pack: a non-float tensor is refused, not packed as zeros" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var b1: [128]u8 = undefined;
    var b2: [128]u8 = undefined;
    const s1 = try std.fmt.bufPrint(&b1, ".zig-cache/tmp/{s}/a.safetensors", .{tmp.sub_path});
    const out = try std.fmt.bufPrint(&b2, ".zig-cache/tmp/{s}/o.qpk", .{tmp.sub_path});
    const hdr = "{\"w\":{\"dtype\":\"I32\",\"shape\":[1,128],\"data_offsets\":[0,512]}}";
    var buf: [8 + hdr.len + 512]u8 = @splat(7);
    std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
    @memcpy(buf[8..][0..hdr.len], hdr);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = s1, .data = &buf });
    try std.testing.expectError(error.UnsupportedDtype, packShards(io, alloc, &.{s1}, out, planBudget(32.0), false));
}

test "pack: an unsupported tensor in the last shard is found before any shard is packed or deleted" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var b1: [128]u8 = undefined;
    var b2: [128]u8 = undefined;
    var b3: [128]u8 = undefined;
    const s1 = try std.fmt.bufPrint(&b1, ".zig-cache/tmp/{s}/a.safetensors", .{tmp.sub_path});
    const s2 = try std.fmt.bufPrint(&b2, ".zig-cache/tmp/{s}/b.safetensors", .{tmp.sub_path});
    const out = try std.fmt.bufPrint(&b3, ".zig-cache/tmp/{s}/o.qpk", .{tmp.sub_path});
    try writeSyntheticShard(io, alloc, s1, &.{"model.layers.0.self_attn.q_proj.weight"}, 16, 128);
    const hdr = "{\"w\":{\"dtype\":\"I32\",\"shape\":[1,128],\"data_offsets\":[0,512]}}";
    var buf: [8 + hdr.len + 512]u8 = @splat(7);
    std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
    @memcpy(buf[8..][0..hdr.len], hdr);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = s2, .data = &buf });
    try std.testing.expectError(error.UnsupportedDtype, packShards(io, alloc, &.{ s1, s2 }, out, planBudget(32.0), true));
    _ = try std.Io.Dir.cwd().statFile(io, s1, .{}); // still there
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, out, .{}));
}
