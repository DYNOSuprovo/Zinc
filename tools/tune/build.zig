const std = @import("std");

pub fn add(b: *std.Build) void {
    const ptx = b.addSystemCommand(&.{
        b.graph.zig_exe, "build-obj", "-target",       "nvptx64-cuda-none", "-mcpu=sm_89",
        "-OReleaseFast", "-fllvm",    "-fno-emit-bin",
    });
    const zig_ptx = ptx.addPrefixedOutputFileArg("-femit-asm=", "tune.ptx");
    ptx.addFileArg(b.path("tools/tune/kernels.zig"));
    ptx.addFileInput(b.path("tools/tune/config.zig"));

    const harness = b.addExecutable(.{
        .name = "zinc-tune",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/tune/main.zig"),
            .target = b.graph.host,
            .optimize = .ReleaseFast,
            .link_libc = true,
        }),
    });
    if (b.graph.host.result.os.tag != .windows) harness.root_module.linkSystemLibrary("dl", .{});
    const check = b.step("tune-check", "Build the tuner and generate its PTX without a device");
    check.dependOn(&harness.step);
    check.dependOn(&ptx.step);

    const tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/tune/reference.zig"),
            .target = b.graph.host,
        }),
    });
    b.step("tune-test", "Run the tuner CPU reference tests").dependOn(&b.addRunArtifact(tests).step);

    const run = b.addRunArtifact(harness);
    run.addFileArg(zig_ptx);
    b.step("tune", "Autotune BF16 and Q8 matvec variants on CUDA device 0").dependOn(&run.step);
}
