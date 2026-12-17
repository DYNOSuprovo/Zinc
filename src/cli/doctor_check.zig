//! The pure parts of `zn doctor`: parsing and verdicts, tested without the machine.
const std = @import("std");
const bpx = @import("../engine/bpx.zig");
const pin = @import("../gpu/ptx_pin.zig");

pub const Level = enum { ok, info, warn, block };

pub fn fsName(magic: u64) []const u8 {
    return switch (magic) {
        0x9123683E => "btrfs",
        0xEF53 => "ext4",
        0x58465342 => "xfs",
        0x01021994 => "tmpfs",
        0x2FC12FC1 => "zfs",
        0x794c7630 => "overlayfs",
        0xF2F52010 => "f2fs",
        0xca451a4e => "bcachefs",
        0x6969 => "nfs",
        0xFF534D42 => "cifs",
        0x65735546 => "fuse",
        else => "other",
    };
}

/// One CPU flag in /proc/cpuinfo's first "flags" line.
pub fn hasFlag(cpuinfo: []const u8, name: []const u8) bool {
    var lines = std.mem.splitScalar(u8, cpuinfo, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "flags")) continue;
        const c = std.mem.indexOfScalar(u8, line, ':') orelse return false;
        var it = std.mem.tokenizeAny(u8, line[c + 1 ..], " \t");
        while (it.next()) |f| if (std.mem.eql(u8, f, name)) return true;
        return false;
    }
    return false;
}

/// What the expert kernels test for (`src/cpu/*_avx512.c`), in cpuinfo spelling.
pub const kernel_flags = [_][]const u8{ "avx512f", "avx512bw", "avx512_vnni", "gfni", "f16c" };

/// Zig feature names a build may assume, with their cpuinfo spelling.
pub const feature_map = [_]struct { std.Target.x86.Feature, []const u8 }{
    .{ .avx2, "avx2" },             .{ .fma, "fma" },                  .{ .f16c, "f16c" },
    .{ .bmi2, "bmi2" },             .{ .movbe, "movbe" },              .{ .avx512f, "avx512f" },
    .{ .avx512bw, "avx512bw" },     .{ .avx512dq, "avx512dq" },        .{ .avx512vl, "avx512vl" },
    .{ .avx512cd, "avx512cd" },     .{ .avx512vnni, "avx512_vnni" },   .{ .gfni, "gfni" },
    .{ .avx512vbmi, "avx512vbmi" }, .{ .avx512vbmi2, "avx512_vbmi2" }, .{ .avx512bf16, "avx512_bf16" },
};

/// cpuinfo names of features `set` assumes that the CPU lacks, space-separated into `buf`.
pub fn missingFeatures(buf: []u8, set: std.Target.Cpu.Feature.Set, cpuinfo: []const u8) []const u8 {
    var w: std.Io.Writer = .fixed(buf);
    for (feature_map) |m| {
        if (std.Target.x86.featureSetHas(set, m[0]) and !hasFlag(cpuinfo, m[1])) w.print("{s} ", .{m[1]}) catch break;
    }
    return std.mem.trimEnd(u8, w.buffered(), " ");
}

pub const Mount = struct { point: []const u8, opts: []const u8, fstype: []const u8, super: []const u8 };

/// The mount holding `path` in /proc/self/mountinfo (longest mount point; the last of equals).
/// Mount points with escaped characters (\040) do not match.
pub fn mountFor(mountinfo: []const u8, path: []const u8) ?Mount {
    var best: ?Mount = null;
    var lines = std.mem.splitScalar(u8, mountinfo, '\n');
    while (lines.next()) |line| {
        const sep = std.mem.indexOf(u8, line, " - ") orelse continue;
        var a = std.mem.tokenizeScalar(u8, line[0..sep], ' ');
        for (0..4) |_| _ = a.next();
        const point = a.next() orelse continue;
        const opts = a.next() orelse continue;
        var b = std.mem.tokenizeScalar(u8, line[sep + 3 ..], ' ');
        const fstype = b.next() orelse continue;
        _ = b.next() orelse continue;
        const super = b.next() orelse "";
        if (!under(path, point)) continue;
        if (best == null or point.len >= best.?.point.len) best = .{ .point = point, .opts = opts, .fstype = fstype, .super = super };
    }
    return best;
}

fn under(path: []const u8, point: []const u8) bool {
    if (!std.mem.startsWith(u8, path, point)) return false;
    return std.mem.eql(u8, point, "/") or path.len == point.len or path[point.len] == '/';
}

pub const Compress = struct { algo: []const u8, force: bool };

/// btrfs `compress=` / `compress-force=` in either option list; null when off.
pub fn compression(m: Mount) ?Compress {
    for ([_][]const u8{ m.opts, m.super }) |list| {
        var it = std.mem.tokenizeScalar(u8, list, ',');
        while (it.next()) |o| {
            const force = std.mem.startsWith(u8, o, "compress-force");
            if (!force and !std.mem.startsWith(u8, o, "compress")) continue;
            const eq = std.mem.indexOfScalar(u8, o, '=');
            const algo = if (eq) |e| o[e + 1 ..] else "zlib";
            if (std.mem.eql(u8, algo, "no") or std.mem.eql(u8, algo, "none")) continue;
            return .{ .algo = algo, .force = force };
        }
    }
    return null;
}

/// CUDA's driver version number (12080) as "12.8".
pub fn cudaVersion(buf: []u8, v: c_int) []const u8 {
    if (v <= 0) return "none";
    return std.fmt.bufPrint(buf, "{d}.{d}", .{ @divTrunc(v, 1000), @divTrunc(@mod(v, 1000), 10) }) catch "?";
}

/// Which kernels engine/gpu.zig loads: sm_75 needs compute 7.5 and CUDA 10.2 (PTX ISA 6.5, gpu/ptx_pin.zig);
/// sm_61 (no tensor cores: vision scalar) compute 6.1 and CUDA 10.1 (ISA 6.4).
pub const Kernels = enum { none, sm61, sm75 };

pub fn gpuKernels(cc: c_int, driver: c_int) Kernels {
    if (cc >= 75 and driver >= pin.main_driver) return .sm75;
    return if (cc >= 61 and driver >= 10010) .sm61 else .none;
}

test gpuKernels {
    try std.testing.expectEqual(Kernels.sm75, gpuKernels(86, 13050));
    try std.testing.expectEqual(Kernels.sm75, gpuKernels(86, 11000));
    try std.testing.expectEqual(Kernels.sm61, gpuKernels(86, 10010));
    try std.testing.expectEqual(Kernels.sm61, gpuKernels(61, 12080));
    try std.testing.expectEqual(Kernels.none, gpuKernels(52, 13050));
    try std.testing.expectEqual(Kernels.none, gpuKernels(61, 9020));
}

pub const Experts = union(enum) {
    bitplane: struct { rotated: bool },
    /// Q4ZX: the older qmat file, still loadable
    qmat,
    not_experts,
    newer,
    wrong_shape,
    truncated,

    pub fn level(e: Experts) Level {
        return switch (e) {
            .bitplane => .ok,
            .qmat => .info,
            else => .block,
        };
    }
};

/// Verdict on an experts file from its first 4 KiB and size, against the model's shape.
/// The fingerprint (which weights it came from) needs the model; `--deep` checks it.
pub fn checkExperts(head: []const u8, size: u64, l: bpx.Layout) Experts {
    if (head.len < 32) return .not_experts;
    const v = std.mem.readInt(u32, head[4..8], .little);
    const dims = [_]u32{ @intCast(l.layers), @intCast(l.experts), @intCast(l.hidden), @intCast(l.inter) };
    var got: [4]u32 = undefined;
    for (&got, 0..) |*g, i| g.* = std.mem.readInt(u32, head[16 + 4 * i ..][0..4], .little);
    if (std.mem.eql(u8, head[0..4], "Q4ZX")) {
        if (v != 1) return .newer;
        return if (std.mem.eql(u32, &got, &dims)) .qmat else .wrong_shape;
    }
    if (!std.mem.eql(u8, head[0..4], "Q4ZB")) return .not_experts;
    if (v < 1 or v > 4) return .newer;
    if (!std.mem.eql(u32, &got, &dims)) return .wrong_shape;
    if (v == 4) {
        // per-expert: size needs the kind table; head may hold only the header
        // (setup_steps reads 64 B), so fall back to the padded-table floor there.
        const plan = blk: {
            if (head.len < @sizeOf(bpx.Header) + l.layers * l.experts * 2) break :blk null;
            const h = std.mem.bytesToValue(bpx.Header, head[0..@sizeOf(bpx.Header)]);
            var ll = l;
            ll.plan = bpx.Header.planFromTable(&h, std.heap.page_allocator, head[@sizeOf(bpx.Header)..][0 .. l.layers * l.experts * 2], l.layers, l.experts) orelse break :blk null;
            defer std.heap.page_allocator.free(ll.plan.gu_e);
            defer std.heap.page_allocator.free(ll.plan.dn_e);
            break :blk ll.fileBytes();
        };
        if (plan) |want| {
            if (size != want) return .truncated;
            return .{ .bitplane = .{ .rotated = head.len >= 36 and std.mem.readInt(u32, head[32..36], .little) != 0 } };
        }
        if (size < @sizeOf(bpx.Header) + l.layers * l.experts * 2) return .truncated;
        return .{ .bitplane = .{ .rotated = head.len >= 36 and std.mem.readInt(u32, head[32..36], .little) != 0 } };
    }
    // v2/v3: exact size of the plan the header names (item 8), not the default
    // bp3/q4 layout's size: a smaller valid file is the 8 GB case.
    {
        if (head.len >= @sizeOf(bpx.Header)) {
            const h = std.mem.bytesToValue(bpx.Header, head[0..@sizeOf(bpx.Header)]);
            var ll = l;
            if (h.plan()) |pl| {
                ll.plan = pl;
                if (size != ll.fileBytes()) return .truncated;
                return .{ .bitplane = .{ .rotated = head.len >= 36 and std.mem.readInt(u32, head[32..36], .little) != 0 } };
            }
        }
    }
    if (size < l.fileBytes()) return .truncated;
    return .{ .bitplane = .{ .rotated = head.len >= 36 and std.mem.readInt(u32, head[32..36], .little) != 0 } };
}

pub fn headerFingerprint(head: []const u8) ?u64 {
    if (head.len < 16) return null;
    return std.mem.readInt(u64, head[8..16], .little);
}

test "cpu flags and features" {
    const info = "processor : 0\nflags\t\t: fpu avx2 avx512f avx512_vnni gfni\nflags : sse\n";
    try std.testing.expect(hasFlag(info, "avx512_vnni"));
    try std.testing.expect(!hasFlag(info, "avx512"));
    try std.testing.expect(!hasFlag(info, "sse"));
    var buf: [128]u8 = undefined;
    const set = std.Target.x86.featureSet(&.{ .avx2, .avx512f, .avx512bw, .gfni });
    try std.testing.expectEqualStrings("avx512bw", missingFeatures(&buf, set, info));
    try std.testing.expectEqualStrings("", missingFeatures(&buf, std.Target.x86.featureSet(&.{.avx2}), info));
}

test "mountinfo: longest mount point and btrfs compression" {
    const mi =
        \\22 1 0:21 / / rw,relatime shared:1 - btrfs /dev/nvme0n1p2 rw,compress=zstd:3,ssd,subvol=/@
        \\23 22 0:22 / /home rw,relatime shared:2 - btrfs /dev/nvme0n1p2 rw,compress-force=zstd:1,subvol=/@home
        \\24 22 0:23 / /homework rw - ext4 /dev/sda1 rw
        \\25 22 0:24 / /data rw,noatime - xfs /dev/sdb1 rw,attr2
    ;
    const h = mountFor(mi, "/home/me/.zinc/models").?;
    try std.testing.expectEqualStrings("/home", h.point);
    const c = compression(h).?;
    try std.testing.expect(c.force);
    try std.testing.expectEqualStrings("zstd:1", c.algo);
    try std.testing.expectEqualStrings("/", mountFor(mi, "/opt").?.point);
    try std.testing.expectEqualStrings("/homework", mountFor(mi, "/homework/x").?.point);
    try std.testing.expect(compression(mountFor(mi, "/data/m").?) == null);
    const off: Mount = .{ .point = "/", .opts = "rw", .fstype = "btrfs", .super = "compress=no" };
    try std.testing.expect(compression(off) == null);
}

test "cuda version, fs names" {
    var buf: [64]u8 = undefined;
    try std.testing.expectEqualStrings("12.8", cudaVersion(&buf, 12080));
    try std.testing.expectEqualStrings("none", cudaVersion(&buf, 0));
    try std.testing.expectEqualStrings("btrfs", fsName(0x9123683E));
}

test "experts header verdicts" {
    const l: bpx.Layout = .{ .layers = 2, .experts = 4, .hidden = 128, .inter = 128 };
    var h = bpx.Header.make(0xabc, l, null);
    const head = std.mem.asBytes(&h);
    try std.testing.expectEqual(Experts{ .bitplane = .{ .rotated = false } }, checkExperts(head, l.fileBytes(), l));
    try std.testing.expectEqual(Experts.truncated, checkExperts(head, l.fileBytes() - 1, l));
    try std.testing.expectEqual(@as(?u64, 0xabc), headerFingerprint(head));
    h = bpx.Header.make(1, l, 7);
    try std.testing.expectEqual(Experts{ .bitplane = .{ .rotated = true } }, checkExperts(std.mem.asBytes(&h), l.fileBytes(), l));
    var other = l;
    other.layers = 3;
    try std.testing.expectEqual(Experts.wrong_shape, checkExperts(std.mem.asBytes(&h), l.fileBytes(), other));
    h.version = 5;
    try std.testing.expectEqual(Experts.newer, checkExperts(std.mem.asBytes(&h), l.fileBytes(), l));
    try std.testing.expectEqual(Experts.not_experts, checkExperts("hello world, this is not it", 100, l));
    try std.testing.expectEqual(Level.block, (Experts{ .truncated = {} }).level());
    // item 8: a v2 file smaller than the default bp3/q4 layout checks ok at its
    // own plan's size, and truncated at one byte less than that.
    var small = l;
    small.plan.gu[0] = .bp2;
    small.plan.dn[0] = .bp3;
    small.plan.gu[1] = .bp2;
    small.plan.dn[1] = .bp3;
    const hs = bpx.Header.make(1, small, null);
    try std.testing.expectEqual(Experts{ .bitplane = .{ .rotated = false } }, checkExperts(std.mem.asBytes(&hs), small.fileBytes(), l));
    try std.testing.expectEqual(Experts.truncated, checkExperts(std.mem.asBytes(&hs), small.fileBytes() - 1, l));
    try std.testing.expectEqual(Experts.truncated, checkExperts(std.mem.asBytes(&hs), small.fileBytes() + 1, l));
    // v4 exact when the kind table is in head; padded table is 4096
    var pe = l;
    const gu_e = [_]bpx.Kind{ .bp3, .bp2, .bp3, .bp2, .bp3, .bp2, .bp3, .bp2 };
    const dn_e = [_]bpx.Kind{ .q4, .bp3, .q4, .bp3, .q4, .bp3, .q4, .bp3 };
    pe.plan.gu_e = &gu_e;
    pe.plan.dn_e = &dn_e;
    try std.testing.expectEqual(@as(usize, 4096), pe.kindTableBytes());
    const hp = bpx.Header.make(1, pe, null);
    try std.testing.expectEqual(@as(u32, 4), hp.version);
    var buf: [8192]u8 = @splat(0);
    @memcpy(buf[0..@sizeOf(bpx.Header)], std.mem.asBytes(&hp));
    bpx.Header.writeKindTable(pe, buf[@sizeOf(bpx.Header)..][0..16]);
    try std.testing.expectEqual(Experts{ .bitplane = .{ .rotated = false } }, checkExperts(buf[0..5000], pe.fileBytes(), l));
    try std.testing.expectEqual(Experts.truncated, checkExperts(buf[0..5000], pe.fileBytes() - 1, l));
}
