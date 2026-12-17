//! The PTX ISA `.version` each committed PTX file declares, the lowest ptxas accepts for
//! every arch it loads on, and the oldest CUDA driver that reads it. `zig build ptx` rewrites
//! the header to `isa` and checks it with ptxas; ptx_pin_test.zig fails if a file goes above.
pub const Pin = struct {
    file: []const u8,
    isa: []const u8,
    cuda: []const u8, // driver release that reads `isa` (NVIDIA's PTX ISA table)
    archs: []const []const u8,
};

pub const pins = [_]Pin{
    .{ .file = "matvec.ptx", .isa = "6.5", .cuda = "10.2", .archs = &.{ "sm_75", "sm_80", "sm_86", "sm_89", "sm_90" } }, // ldmatrix
    .{ .file = "matvec_sm80.ptx", .isa = "7.0", .cuda = "11.0", .archs = &.{ "sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_120" } }, // cp.async
    .{ .file = "matvec_sm120.ptx", .isa = "8.8", .cuda = "12.9", .archs = &.{"sm_120"} }, // 256-bit ld/st
    .{ .file = "matvec_sm61.ptx", .isa = "6.4", .cuda = "10.1", .archs = &.{} }, // clang +ptx64; CUDA 13 ptxas has no sm_61
};

/// CUDA driver version (as cuDriverGetVersion: 10020) the sm_75 module needs.
pub const main_driver: c_int = 10020;
pub const main_cuda = pins[0].cuda;
