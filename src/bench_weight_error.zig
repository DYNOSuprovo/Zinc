//! Relative weight error of int8, int4, NVFP4 and SQ4 on checkpoint matrices (read only).
//! usage: bench-weight-error --model DIR [--rows N] [--formats int8,int4,nvfp4,sq4] TENSOR[@EXPERT] ...
//! A 3-D tensor is [experts, rows, cols]; @EXPERT selects one slice (default 0). --rows caps
//! the rows read from each matrix, so large tables such as the embedding stay small. The NVFP4
//! tensor scale is always taken from the whole checkpoint tensor, even when rows are capped.
const std = @import("std");
const Checkpoint = @import("engine/checkpoint.zig").Checkpoint;
const we = @import("quant/weight_error.zig");

fn usage() u8 {
    std.debug.print("usage: bench-weight-error --model DIR [--rows N] [--formats int8,int4,nvfp4,sq4] TENSOR[@EXPERT] ...\n", .{});
    return 1;
}

/// Whether the format is selected by --formats (all when the list is absent).
fn selected(filter: ?[]const u8, f: we.Format) bool {
    const list = filter orelse return true;
    var it = std.mem.tokenizeScalar(u8, list, ',');
    while (it.next()) |name| {
        const hit = switch (f) {
            .int8 => std.mem.eql(u8, name, "int8"),
            .int4 => std.mem.eql(u8, name, "int4"),
            .nvfp4 => std.mem.eql(u8, name, "nvfp4"),
            else => std.mem.startsWith(u8, name, "sq4"),
        };
        if (hit) return true;
    }
    return false;
}

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.gpa;
    const io = init.io;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const args = try init.minimal.args.toSlice(arena);

    var model: ?[]const u8 = null;
    var row_cap: usize = std.math.maxInt(usize);
    var filter: ?[]const u8 = null;
    var specs: std.ArrayList([]const u8) = .empty;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--model") and i + 1 < args.len) {
            i += 1;
            model = args[i];
        } else if (std.mem.eql(u8, args[i], "--rows") and i + 1 < args.len) {
            i += 1;
            row_cap = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--formats") and i + 1 < args.len) {
            i += 1;
            filter = args[i];
        } else {
            try specs.append(arena, args[i]);
        }
    }
    const dir = model orelse return usage();
    if (specs.items.len == 0) return usage();

    var ckpt = try Checkpoint.openDir(io, gpa, dir);
    defer ckpt.deinit();

    for (specs.items) |spec| {
        var name = spec;
        var expert: usize = 0;
        if (std.mem.indexOfScalar(u8, spec, '@')) |at| {
            name = spec[0..at];
            expert = try std.fmt.parseInt(usize, spec[at + 1 ..], 10);
        }
        const t = ckpt.map.get(name) orelse {
            std.debug.print("missing tensor {s}\n", .{name});
            return 1;
        };
        if (t.shape.len == 2 and name.len != spec.len) {
            std.debug.print("{s}: an @expert index needs a rank-3 tensor\n", .{name});
            return 1;
        }
        if (t.dtype != .bf16) {
            std.debug.print("{s}: expected BF16, got {s}\n", .{ name, @tagName(t.dtype) });
            return 1;
        }
        const rows_full, const cols, const base = switch (t.shape.len) {
            2 => .{ t.shape[0], t.shape[1], 0 },
            3 => blk: {
                if (expert >= t.shape[0]) {
                    std.debug.print("{s}: expert {d} out of {d}\n", .{ name, expert, t.shape[0] });
                    return 1;
                }
                break :blk .{ t.shape[1], t.shape[2], expert * t.shape[1] * t.shape[2] };
            },
            else => {
                std.debug.print("{s}: unsupported rank {d}\n", .{ name, t.shape.len });
                return 1;
            },
        };
        const rows = @min(rows_full, row_cap);
        const data = t.data[2 * base ..][0 .. 2 * rows * cols];
        const w = try arena.alloc(f32, rows * cols);
        for (w, 0..) |*v, k| {
            const bits: u32 = std.mem.readInt(u16, data[2 * k ..][0..2], .little);
            v.* = @bitCast(bits << 16);
        }
        const out = try arena.alloc(f32, rows * cols);

        const tensor_scale = we.bf16TensorScale(t.data);
        std.debug.print("{s} [{d} x {d}] tensor scale {e:.4}\n", .{ name, rows, cols, tensor_scale });
        for (std.enums.values(we.Format)) |f| {
            if (!selected(filter, f)) continue;
            we.fakeQuant(gpa, f, w, rows, cols, out, tensor_scale) catch |err| {
                if (err == error.OutOfMemory) return err;
                std.debug.print("  {s:<26} n/a ({s})\n", .{ f.label(), @errorName(err) });
                continue;
            };
            std.debug.print("  {s:<26} {d:>6.3} bpw  rel err {d:.6}\n", .{ f.label(), f.bitsPerWeight(), we.relError(w, out) });
        }
    }
    return 0;
}
