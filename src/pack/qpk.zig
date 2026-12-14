const std = @import("std");
const vmem = @import("../sys/vmem.zig");
const libc = @import("../sys/pc.zig").c;
const Blake3 = std.crypto.hash.Blake3;
const XxHash3 = std.hash.XxHash3;

pub const magic = "QPK1".*;
pub const version: u32 = 1;
pub const alignment: u64 = 64;
pub const max_tensors: u32 = 65_536;
pub const name_max: usize = 88;

pub const Layout = enum(u8) { fp16 = 0, bf16 = 1, bp3 = 2, bp2 = 3, nibble4 = 4, bundled6 = 5 };
pub const ScaleDtype = enum(u8) { none = 0, fp16 = 1, fp32 = 2 };

pub const Header = extern struct {
    magic: [4]u8,
    version: u32,
    tensor_count: u32,
    flags: u32,
    created_unix: u64,
    seed: u64,
    index_offset: u64,
    data_offset: u64,
    file_bytes: u64,
    model_hash: [32]u8,
    corpus_hash: [32]u8,
    reserved: [8]u8,
};

pub const TensorDesc = extern struct {
    name: [name_max]u8,
    layout: u8,
    bits: u8,
    scale_dtype: u8,
    reserved0: u8,
    group_size: u32,
    rows: u32,
    cols: u32,
    offset: u64,
    bytes: u64,
    xxh3: u64,

    pub fn nameSlice(self: *const TensorDesc) []const u8 {
        return std.mem.sliceTo(&self.name, 0);
    }
};

comptime {
    std.debug.assert(@sizeOf(Header) == 128);
    std.debug.assert(@sizeOf(TensorDesc) == 128);
}

pub const WriteTensor = struct {
    name: []const u8,
    layout: Layout,
    bits: u8,
    scale_dtype: ScaleDtype,
    group_size: u32,
    rows: u32,
    cols: u32,
    data: []const u8,
};

pub const PackError = error{
    InvalidPack,
    ChecksumMismatch,
    OverlappingTensors,
    UnalignedOffset,
    OutOfBounds,
    TooManyTensors,
    IoFailed,
    OutOfMemory,
};

pub const Pack = struct {
    header: Header,
    tensors: []TensorDesc,
    raw_buf: []const u8,
    owned_mmap: ?[]align(std.heap.page_size_min) u8,
    file_blake3: [32]u8,
    allocator: std.mem.Allocator,

    pub fn tensorData(self: *const Pack, idx: usize) ?[]const u8 {
        if (idx >= self.tensors.len) return null;
        const td = self.tensors[idx];
        const off: usize = @intCast(td.offset);
        return self.raw_buf[off .. off + @as(usize, @intCast(td.bytes))];
    }

    pub fn findTensor(self: *const Pack, name: []const u8) ?usize {
        for (self.tensors, 0..) |*td, i| {
            if (std.mem.eql(u8, td.nameSlice(), name)) return i;
        }
        return null;
    }

    pub fn deinit(self: *Pack) void {
        self.allocator.free(self.tensors);
        if (self.owned_mmap) |m| vmem.munmap(m);
        self.* = undefined;
    }
};

fn alignUp(v: u64) u64 {
    return (v + (alignment - 1)) & ~(alignment - 1);
}

pub fn writeMem(
    allocator: std.mem.Allocator,
    model_hash: [32]u8,
    corpus_hash: [32]u8,
    seed: u64,
    tensors: []const WriteTensor,
) ![]u8 {
    if (tensors.len > max_tensors) return error.TooManyTensors;

    const index_off: u64 = @sizeOf(Header);
    const data_off: u64 = alignUp(index_off + @as(u64, tensors.len) * @sizeOf(TensorDesc));
    var cursor: u64 = data_off;
    for (tensors) |t| cursor = std.math.add(u64, alignUp(cursor), t.data.len) catch return error.OutOfBounds;
    const footer_off = alignUp(cursor);
    const total = std.math.add(u64, footer_off, 32) catch return error.OutOfBounds;

    const buf = try allocator.alloc(u8, @intCast(total));
    errdefer allocator.free(buf);
    @memset(buf, 0);

    const hdr = Header{
        .magic = magic,
        .version = version,
        .tensor_count = @intCast(tensors.len),
        .flags = 0,
        .created_unix = 0,
        .seed = seed,
        .index_offset = index_off,
        .data_offset = data_off,
        .file_bytes = total,
        .model_hash = model_hash,
        .corpus_hash = corpus_hash,
        .reserved = @splat(0),
    };
    @memcpy(buf[0..@sizeOf(Header)], std.mem.asBytes(&hdr));

    var off: u64 = data_off;
    for (tensors, 0..) |t, i| {
        off = alignUp(off);
        var td = std.mem.zeroes(TensorDesc);
        const nlen = @min(t.name.len, name_max - 1);
        @memcpy(td.name[0..nlen], t.name[0..nlen]);
        td.layout = @backingInt(t.layout);
        td.bits = t.bits;
        td.scale_dtype = @backingInt(t.scale_dtype);
        td.group_size = t.group_size;
        td.rows = t.rows;
        td.cols = t.cols;
        td.offset = off;
        td.bytes = t.data.len;
        td.xxh3 = XxHash3.hash(0, t.data);

        const uoff: usize = @intCast(off);
        @memcpy(buf[uoff .. uoff + t.data.len], t.data);
        const ipos: usize = @intCast(index_off + @as(u64, i) * @sizeOf(TensorDesc));
        @memcpy(buf[ipos .. ipos + @sizeOf(TensorDesc)], std.mem.asBytes(&td));
        off += t.data.len;
    }

    var hash: [32]u8 = undefined;
    const foff: usize = @intCast(footer_off);
    Blake3.hash(buf[0..foff], &hash, .{});
    @memcpy(buf[foff .. foff + 32], &hash);
    return buf;
}

const Span = struct { start: u64, end: u64 };
fn spanLt(_: void, a: Span, b: Span) bool {
    return if (a.start != b.start) a.start < b.start else a.end < b.end;
}

pub fn openMem(allocator: std.mem.Allocator, buf: []const u8, verify: bool) PackError!Pack {
    if (buf.len < @sizeOf(Header) + 32) return error.InvalidPack;

    var hdr: Header = undefined;
    @memcpy(std.mem.asBytes(&hdr), buf[0..@sizeOf(Header)]);
    if (!std.mem.eql(u8, &hdr.magic, &magic) or hdr.version != version or hdr.file_bytes != buf.len) {
        return error.InvalidPack;
    }
    if (hdr.tensor_count > max_tensors) return error.TooManyTensors;

    const footer_off: u64 = @as(u64, buf.len) - 32;
    const index_bytes: u64 = @as(u64, hdr.tensor_count) * @sizeOf(TensorDesc);
    if (hdr.index_offset < @sizeOf(Header) or hdr.index_offset > footer_off) return error.OutOfBounds;
    if (index_bytes > footer_off - hdr.index_offset) return error.OutOfBounds;
    if (hdr.data_offset < hdr.index_offset + index_bytes or hdr.data_offset > footer_off) return error.OutOfBounds;
    if ((hdr.data_offset % alignment) != 0) return error.UnalignedOffset;

    var file_blake3: [32]u8 = undefined;
    const foff: usize = @intCast(footer_off);
    if (verify) {
        Blake3.hash(buf[0..foff], &file_blake3, .{});
        if (!std.mem.eql(u8, &file_blake3, buf[foff .. foff + 32])) return error.ChecksumMismatch;
    } else {
        @memcpy(&file_blake3, buf[foff .. foff + 32]);
    }

    const tensors = try allocator.alloc(TensorDesc, hdr.tensor_count);
    errdefer allocator.free(tensors);

    if (hdr.tensor_count > 0) {
        const iu: usize = @intCast(hdr.index_offset);
        @memcpy(std.mem.sliceAsBytes(tensors), buf[iu .. iu + @as(usize, @intCast(index_bytes))]);

        const spans = try allocator.alloc(Span, hdr.tensor_count);
        defer allocator.free(spans);

        for (tensors, 0..) |td, i| {
            if ((td.offset % alignment) != 0) return error.UnalignedOffset;
            if (td.offset < hdr.data_offset or td.offset > footer_off or td.bytes > footer_off - td.offset) {
                return error.OutOfBounds;
            }
            const ou: usize = @intCast(td.offset);
            if (verify and XxHash3.hash(0, buf[ou .. ou + @as(usize, @intCast(td.bytes))]) != td.xxh3) {
                return error.ChecksumMismatch;
            }
            spans[i] = .{ .start = td.offset, .end = td.offset + td.bytes };
        }
        std.mem.sort(Span, spans, {}, spanLt);
        for (1..spans.len) |i| {
            if (spans[i].start < spans[i - 1].end) return error.OverlappingTensors;
        }
    }

    return .{
        .header = hdr,
        .tensors = tensors,
        .raw_buf = buf,
        .owned_mmap = null,
        .file_blake3 = file_blake3,
        .allocator = allocator,
    };
}

pub fn writeFile(
    io: std.Io,
    allocator: std.mem.Allocator,
    path: []const u8,
    model_hash: [32]u8,
    corpus_hash: [32]u8,
    seed: u64,
    tensors: []const WriteTensor,
) !void {
    const bytes = try writeMem(allocator, model_hash, corpus_hash, seed, tensors);
    defer allocator.free(bytes);

    const tmp = try std.fmt.allocPrint(allocator, "{s}.new", .{path});
    defer allocator.free(tmp);

    const cwd = std.Io.Dir.cwd();
    const f = try cwd.createFile(io, tmp, .{ .truncate = true });
    errdefer {
        f.close(io);
        cwd.deleteFile(io, tmp) catch {};
    }
    try f.writePositionalAll(io, bytes, 0);
    try f.sync(io);
    f.close(io);
    try cwd.rename(tmp, cwd, path, io);
}

fn posixWriteAll(fd: libc.fd_t, data: []const u8) !void {
    var off: usize = 0;
    while (off < data.len) {
        const n = libc.write(fd, data.ptr + off, data.len - off);
        if (n <= 0) return error.IoFailed;
        off += @intCast(n);
    }
}

/// Zero-RAM-blowup streaming .qpk writer for 35B+ / 100GB+ models.
/// Streams quantized tensor payloads directly to disk, keeping only 128B descriptors in RAM,
/// then assembles Header + TensorDesc table + aligned payload + streaming Blake3 footer.
pub const StreamWriter = struct {
    alloc: std.mem.Allocator,
    out_path: []u8,
    payload_path: [:0]u8,
    payload_fd: libc.fd_t,
    descs: std.ArrayList(TensorDesc),
    rel_off: u64 = 0,

    pub fn init(alloc: std.mem.Allocator, out_path: []const u8) !StreamWriter {
        const out_dup = try alloc.dupe(u8, out_path);
        errdefer alloc.free(out_dup);
        const payload_path = try std.fmt.allocPrintSentinel(alloc, "{s}.payload.tmp", .{out_path}, 0);
        errdefer alloc.free(payload_path);

        const fd = libc.open(payload_path.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(libc.mode_t, 0o644));
        if (fd < 0) return error.IoFailed;
        return .{
            .alloc = alloc,
            .out_path = out_dup,
            .payload_path = payload_path,
            .payload_fd = fd,
            .descs = .empty,
        };
    }

    pub fn deinit(self: *StreamWriter) void {
        if (self.payload_fd >= 0) {
            _ = libc.close(self.payload_fd);
            self.payload_fd = -1;
        }
        _ = libc.unlink(@ptrCast(self.payload_path.ptr));
        self.descs.deinit(self.alloc);
        self.alloc.free(self.payload_path);
        self.alloc.free(self.out_path);
    }

    pub fn append(
        self: *StreamWriter,
        name: []const u8,
        layout: Layout,
        bits: u8,
        scale_dtype: ScaleDtype,
        group_size: u32,
        rows: u32,
        cols: u32,
        data: []const u8,
    ) !void {
        if (self.descs.items.len >= max_tensors) return error.TooManyTensors;
        const aligned = alignUp(self.rel_off);
        const pad_len: usize = @intCast(aligned - self.rel_off);
        if (pad_len > 0) {
            const zeros: [64]u8 = @splat(0);
            try posixWriteAll(self.payload_fd, zeros[0..pad_len]);
            self.rel_off = aligned;
        }

        var td = std.mem.zeroes(TensorDesc);
        const nlen = @min(name.len, name_max - 1);
        @memcpy(td.name[0..nlen], name[0..nlen]);
        td.layout = @backingInt(layout);
        td.bits = bits;
        td.scale_dtype = @backingInt(scale_dtype);
        td.group_size = group_size;
        td.rows = rows;
        td.cols = cols;
        td.offset = self.rel_off;
        td.bytes = data.len;
        td.xxh3 = XxHash3.hash(0, data);

        try posixWriteAll(self.payload_fd, data);
        self.rel_off += data.len;
        try self.descs.append(self.alloc, td);
    }

    pub fn finish(self: *StreamWriter, model_hash: [32]u8, corpus_hash: [32]u8, seed: u64) !u64 {
        const index_off: u64 = @sizeOf(Header);
        const index_bytes: u64 = @as(u64, self.descs.items.len) * @sizeOf(TensorDesc);
        const data_off: u64 = alignUp(index_off + index_bytes);
        const footer_off: u64 = alignUp(data_off + self.rel_off);
        const file_bytes: u64 = footer_off + 32;

        for (self.descs.items) |*td| td.offset += data_off;

        const hdr = Header{
            .magic = magic,
            .version = version,
            .tensor_count = @intCast(self.descs.items.len),
            .flags = 0,
            .created_unix = 0,
            .seed = seed,
            .index_offset = index_off,
            .data_offset = data_off,
            .file_bytes = file_bytes,
            .model_hash = model_hash,
            .corpus_hash = corpus_hash,
            .reserved = @splat(0),
        };

        const tmp_path = try std.fmt.allocPrintSentinel(self.alloc, "{s}.new", .{self.out_path}, 0);
        defer self.alloc.free(tmp_path);
        const out_z = try std.fmt.allocPrintSentinel(self.alloc, "{s}", .{self.out_path}, 0);
        defer self.alloc.free(out_z);

        var out_fd = libc.open(tmp_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(libc.mode_t, 0o644));
        if (out_fd < 0) return error.IoFailed;
        errdefer {
            if (out_fd >= 0) _ = libc.close(out_fd); // closed already: its number may be reused
            _ = libc.unlink(tmp_path.ptr);
        }

        var hasher = Blake3.init(.{});
        const hdr_bytes = std.mem.asBytes(&hdr);
        try posixWriteAll(out_fd, hdr_bytes);
        hasher.update(hdr_bytes);

        const idx_bytes = std.mem.sliceAsBytes(self.descs.items);
        if (idx_bytes.len > 0) {
            try posixWriteAll(out_fd, idx_bytes);
            hasher.update(idx_bytes);
        }

        const zeros: [64]u8 = @splat(0);
        const pre_pad: usize = @intCast(data_off - (index_off + index_bytes));
        if (pre_pad > 0) {
            try posixWriteAll(out_fd, zeros[0..pre_pad]);
            hasher.update(zeros[0..pre_pad]);
        }

        // Rewind payload temp file and stream-copy in 4 MiB chunks
        _ = libc.lseek(self.payload_fd, 0, libc.SEEK.SET);
        const copy_buf = try self.alloc.alloc(u8, 4 * 1024 * 1024);
        defer self.alloc.free(copy_buf);
        var rem: u64 = self.rel_off;
        while (rem > 0) {
            const want: usize = @intCast(@min(rem, copy_buf.len));
            const nr = libc.read(self.payload_fd, copy_buf.ptr, want);
            if (nr <= 0) return error.IoFailed;
            const got: usize = @intCast(nr);
            try posixWriteAll(out_fd, copy_buf[0..got]);
            hasher.update(copy_buf[0..got]);
            rem -= got;
        }

        const post_pad: usize = @intCast(footer_off - (data_off + self.rel_off));
        if (post_pad > 0) {
            try posixWriteAll(out_fd, zeros[0..post_pad]);
            hasher.update(zeros[0..post_pad]);
        }

        var file_hash: [32]u8 = undefined;
        hasher.final(&file_hash);
        try posixWriteAll(out_fd, &file_hash);
        if (libc.fsync(out_fd) != 0) return error.IoFailed;
        _ = libc.close(out_fd);
        out_fd = -1;

        _ = libc.close(self.payload_fd);
        self.payload_fd = -1;
        _ = libc.unlink(@ptrCast(self.payload_path.ptr));

        if (libc.rename(tmp_path.ptr, out_z.ptr) != 0) return error.IoFailed;
        return file_bytes;
    }
};

pub fn openFile(io: std.Io, allocator: std.mem.Allocator, path: []const u8, verify: bool) !Pack {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const st = try f.stat(io);
    if (st.size == 0) return error.InvalidPack;
    const len: usize = @intCast(st.size);

    // True file-backed mmap: instant startup & lazy NVMe streaming for 35B+ models and 20GB PLE tables!
    const mem = try vmem.mmap(null, len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, f.handle, 0);
    errdefer vmem.munmap(mem);

    var pk = try openMem(allocator, mem[0..len], verify);
    errdefer pk.deinit();

    pk.owned_mmap = mem;
    return pk;
}

pub fn inspect(io: std.Io, allocator: std.mem.Allocator, w: *std.Io.Writer, path: []const u8) !void {
    var pk = try openFile(io, allocator, path, true);
    defer pk.deinit();
    try w.print("{s}: v{d}, {d} bytes, {d} tensors, blake3={x}\n", .{
        path, pk.header.version, pk.header.file_bytes, pk.header.tensor_count, pk.file_blake3,
    });
    for (pk.tensors, 0..) |*t, i| {
        try w.print("  [{d:3}] {s:<32} layout={d} {d}x{d} bits={d} off={d} bytes={d}\n", .{
            i, t.nameSlice(), t.layout, t.rows, t.cols, t.bits, t.offset, t.bytes,
        });
    }
    try w.flush();
}

test "M1: 100,000 tensors bit-exact round-trip" {
    const alloc = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5EED_0001);
    const rand = prng.random();

    const per_pack = 1000;
    const wlist = try alloc.alloc(WriteTensor, per_pack);
    defer alloc.free(wlist);
    const payloads = try alloc.alloc([]u8, per_pack);
    defer alloc.free(payloads);
    const names = try alloc.alloc([name_max]u8, per_pack);
    defer alloc.free(names);

    var total: usize = 0;
    for (0..100) |p| {
        for (0..per_pack) |t| {
            const idx = p * per_pack + t;
            const elems = 1 + (rand.int(usize) % 32);
            const raw = try alloc.alloc(u8, elems * 2);
            payloads[t] = raw;
            const u16s = std.mem.bytesAsSlice(u16, raw);
            switch (idx % 5) {
                0 => for (u16s) |*v| {
                    var h = rand.int(u16);
                    if ((h & 0x7C00) == 0x7C00) h &= 0x7BFF;
                    v.* = h;
                },
                1 => @memset(u16s, if ((idx & 1) == 1) @as(u16, 0x8000) else 0),
                2 => for (u16s, 0..) |*v, j| {
                    v.* = if ((j & 1) == 1) 0xFBFF else 0x7BFF;
                },
                3 => for (u16s, 0..) |*v, j| {
                    v.* = (1 + (rand.int(u16) % 1023)) | (if ((j & 1) == 1) @as(u16, 0x8000) else 0);
                },
                4 => {
                    @memset(u16s, 0);
                    u16s[rand.int(usize) % elems] = 0x3C00;
                },
                else => unreachable,
            }
            wlist[t] = .{
                .name = try std.fmt.bufPrint(&names[t], "b{d}.t{d}", .{ p, t }),
                .layout = .fp16,
                .bits = 16,
                .scale_dtype = .none,
                .group_size = 0,
                .rows = 1,
                .cols = @intCast(elems),
                .data = raw,
            };
        }
        defer for (payloads) |pl| alloc.free(pl);

        const pack_bytes = try writeMem(alloc, @splat(1), @splat(2), p, wlist);
        defer alloc.free(pack_bytes);
        var pk = try openMem(alloc, pack_bytes, true);
        defer pk.deinit();

        for (0..per_pack) |t| {
            try std.testing.expectEqual(@as(u64, 0), pk.tensors[t].offset % alignment);
            try std.testing.expectEqualSlices(u8, payloads[t], pk.tensorData(t).?);
            total += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 100_000), total);
}

test "M1: byte-flip, truncation, overlap, and 10k fuzz" {
    const alloc = std.testing.allocator;
    var a: [64]u16 = undefined;
    var b: [128]u16 = undefined;
    for (&a, 0..) |*v, i| v.* = @intCast(0x3C00 + i);
    for (&b, 0..) |*v, i| v.* = @intCast(0x4000 + i);

    const wt = [_]WriteTensor{
        .{ .name = "l0.router", .layout = .fp16, .bits = 16, .scale_dtype = .none, .group_size = 0, .rows = 8, .cols = 8, .data = std.mem.sliceAsBytes(&a) },
        .{ .name = "l0.exp0", .layout = .bp3, .bits = 3, .scale_dtype = .fp16, .group_size = 128, .rows = 2, .cols = 128, .data = std.mem.sliceAsBytes(&b) },
    };

    const buf = try writeMem(alloc, @splat(1), @splat(2), 0x5EED, &wt);
    defer alloc.free(buf);

    for (0..buf.len) |i| {
        buf[i] ^= 0x01;
        defer buf[i] ^= 0x01;
        try std.testing.expect(std.meta.isError(openMem(alloc, buf, true)));
    }
    var tlen: usize = 0;
    while (tlen < buf.len) : (tlen += 17) {
        try std.testing.expect(std.meta.isError(openMem(alloc, buf[0..tlen], true)));
    }

    const ov = try alloc.dupe(u8, buf);
    defer alloc.free(ov);
    var td0: TensorDesc = undefined;
    var td1: TensorDesc = undefined;
    @memcpy(std.mem.asBytes(&td0), ov[@sizeOf(Header) .. @sizeOf(Header) + @sizeOf(TensorDesc)]);
    @memcpy(std.mem.asBytes(&td1), ov[@sizeOf(Header) + @sizeOf(TensorDesc) .. @sizeOf(Header) + 2 * @sizeOf(TensorDesc)]);
    td1.offset = td0.offset;
    @memcpy(ov[@sizeOf(Header) + @sizeOf(TensorDesc) .. @sizeOf(Header) + 2 * @sizeOf(TensorDesc)], std.mem.asBytes(&td1));
    try std.testing.expectError(error.OverlappingTensors, openMem(alloc, ov, false));

    var prng = std.Random.DefaultPrng.init(0xCAFE_BABE);
    const rand = prng.random();
    var junk: [1024]u8 = undefined;
    for (0..10_000) |iter| {
        const jlen = rand.int(usize) % junk.len;
        rand.bytes(junk[0..jlen]);
        if (jlen >= 4 and (iter & 1) == 1) @memcpy(junk[0..4], &magic);
        if (openMem(alloc, junk[0..jlen], true)) |pk_ok| {
            var mut_pk = pk_ok;
            mut_pk.deinit();
        } else |_| {}
    }
}

test "StreamWriter: a failed rename leaves no temp file" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.testing.io, "out/x"); // out: a non-empty directory
    const out = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/out", .{tmp.sub_path});
    defer std.testing.allocator.free(out);
    var sw = try StreamWriter.init(std.testing.allocator, out);
    defer sw.deinit();
    try sw.append("t", .fp16, 16, .none, 0, 1, 2, &.{ 1, 2, 3, 4 });
    try std.testing.expectError(error.IoFailed, sw.finish(@splat(0), @splat(0), 0));
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(std.testing.io, "out.new", .{}));
}
