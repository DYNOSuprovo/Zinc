//! The tuned head as a copy of the source MTP file with the trained tensors rewritten in
//! place (same names, shapes, dtypes and offsets); adapters are merged into their matrices.
const std = @import("std");
const st = @import("../pack/safetensors.zig");
const head = @import("head.zig");

fn put(io: std.Io, f: std.Io.File, idx: *const st.SafetensorsIndex, gpa: std.mem.Allocator, name: []const u8, v: []const f32) !void {
    const e = idx.find(name) orelse return error.MissingTensor;
    if (e.numElements() != v.len) return error.ShapeMismatch;
    const b = try gpa.alloc(u8, e.byteLen());
    defer gpa.free(b);
    switch (e.dtype) {
        .bf16 => for (v, 0..) |x, i| std.mem.writeInt(u16, b[i * 2 ..][0..2], st.f32ToBf16(x), .little),
        .f16 => for (v, 0..) |x, i| std.mem.writeInt(u16, b[i * 2 ..][0..2], @bitCast(@as(f16, @floatCast(x))), .little),
        .f32 => for (v, 0..) |x, i| std.mem.writeInt(u32, b[i * 4 ..][0..4], @bitCast(x), .little),
        else => return error.UnsupportedDtype,
    }
    try f.writePositionalAll(io, b, idx.payload_offset + e.data_start);
}

pub fn write(io: std.Io, gpa: std.mem.Allocator, net: *const head.Net, src: []const u8, dst: []const u8) !void {
    var idx = try st.openIndex(io, gpa, src);
    defer idx.deinit();
    const cwd = std.Io.Dir.cwd();
    // build beside dst and rename on success: a failed or killed write keeps the old head
    const tmp = try std.fmt.allocPrint(gpa, "{s}.tmp", .{dst});
    defer gpa.free(tmp);
    errdefer cwd.deleteFile(io, tmp) catch {};
    {
        const in = try cwd.openFile(io, src, .{});
        defer in.close(io);
        // truncating dst would empty the source (and the head's weights may map it)
        if (cwd.statFile(io, dst, .{})) |d| {
            const s = try in.stat(io);
            if (d.inode == s.inode and d.size == s.size) return error.SameFile;
        } else |_| {}
        const out = try cwd.createFile(io, tmp, .{ .truncate = true });
        defer out.close(io);
        const buf = try gpa.alloc(u8, 8 << 20);
        defer gpa.free(buf);
        var at: u64 = 0;
        while (at < idx.file_size) {
            const n = try in.readPositionalAll(io, buf[0..@intCast(@min(buf.len, idx.file_size - at))], at);
            if (n == 0) return error.ShortRead;
            try out.writePositionalAll(io, buf[0..n], at);
            at += n;
        }
    }
    const f = try cwd.openFile(io, tmp, .{ .mode = .read_write });
    defer f.close(io);
    const H = net.cfg.hidden_size;
    try put(io, f, &idx, gpa, "mtp.fc_embedding.weight", @as([]const f32, @alignCast(std.mem.bytesAsSlice(f32, net.fc_e.w.data)))[0 .. H * H]);
    try put(io, f, &idx, gpa, "mtp.fc_hidden.weight", @as([]const f32, @alignCast(std.mem.bytesAsSlice(f32, net.fc_h.w.data)))[0 .. H * H]);
    for ([_][]const f32{ net.en, net.hn }, [_][]const u8{ "mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight" }) |w, name| {
        const raw = try gpa.alloc(f32, w.len);
        defer gpa.free(raw);
        for (raw, w) |*r, x| r.* = x - 1; // stored as weight - 1
        try put(io, f, &idx, gpa, name, raw);
    }
    if (net.rank != 0) try putLora(io, gpa, net, f, &idx);
    try cwd.rename(tmp, cwd, dst, io);
}

fn putLora(io: std.Io, gpa: std.mem.Allocator, net: *const head.Net, f: std.Io.File, idx: *const st.SafetensorsIndex) !void {
    for (net.lins(), head.lora_names) |l, name| {
        const R = l.w.rows;
        const C = l.w.cols;
        const m = try gpa.alloc(f32, R * C);
        defer gpa.free(m);
        for (0..R) |r| {
            const row = m[r * C ..][0..C];
            l.w.row(r, row);
            for (0..l.r) |q| {
                const g = l.b[r * l.r + q];
                for (row, l.a[q * C ..][0..C]) |*d, x| d.* += g * x;
            }
        }
        var nb: [96]u8 = undefined;
        try put(io, f, idx, gpa, try std.fmt.bufPrint(&nb, "mtp.layers.0.{s}.weight", .{name}), m);
    }
}
