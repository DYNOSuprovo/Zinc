//! run_code's seccomp filter (a cBPF program for `bwrap --seccomp FD`): EPERM for syscalls
//! that widen the kernel's attack surface or leave the sandbox (namespaces, mounts, io_uring,
//! keyrings, bpf, perf, ptrace, kexec, modules), ENOSYS for clone3 (glibc falls back to
//! clone, whose flags we can check). Native arch only; other ABIs (x32, i386) are refused.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const builtin = @import("builtin");
const SYS = std.os.linux.SYS;

pub const Insn = extern struct { code: u16, jt: u8, jf: u8, k: u32 };

const ld_w_abs = 0x20; // BPF_LD | BPF_W | BPF_ABS
const jeq_k = 0x15; // BPF_JMP | BPF_JEQ | BPF_K
const jge_k = 0x35;
const jset_k = 0x45;
const ret_k = 0x06;
const allow = 0x7fff0000;
const kill = 0x80000000; // SECCOMP_RET_KILL_PROCESS
const errno_ret = 0x00050000;
const EPERM = 1;
const ENOSYS = 38;
const EOPNOTSUPP = 95;

/// Denied with EOPNOTSUPP (glibc falls back to writing zeros).
pub const eopnotsupp = [_][]const u8{"fallocate"};

/// CLONE_NEWNS|NEWCGROUP|NEWUTS|NEWIPC|NEWUSER|NEWPID|NEWNET|NEWTIME.
pub const clone_new: u32 = 0x00020000 | 0x02000000 | 0x04000000 | 0x08000000 | 0x10000000 | 0x20000000 | 0x40000000 | 0x80;

pub const denied = [_][]const u8{
    "unshare",           "setns",           "mount",             "umount2",          "pivot_root",        "move_mount",
    "open_tree",         "fsopen",          "fsconfig",          "fsmount",          "fspick",            "mount_setattr",
    "io_uring_setup",    "io_uring_enter",  "io_uring_register", "keyctl",           "add_key",           "request_key",
    "bpf",               "perf_event_open", "ptrace",            "process_vm_readv", "process_vm_writev", "pidfd_getfd",
    "kexec_load",        "kexec_file_load", "init_module",       "finit_module",     "delete_module",     "userfaultfd",
    "reboot",            "swapon",          "swapoff",           "acct",             "quotactl",          "open_by_handle_at",
    "name_to_handle_at", "iopl",            "ioperm",            "syslog",           "settimeofday",      "clock_settime",
    "adjtimex",          "clock_adjtime",   "fanotify_init",     "vhangup",          "lookup_dcookie",    "uselib",
};

fn audit() ?u32 {
    if (builtin.os.tag != .linux) return null;
    return switch (builtin.cpu.arch) {
        .x86_64 => 0xc000003e,
        .aarch64 => 0xc00000b7,
        else => null,
    };
}

/// The filter for this machine, or null where we have none (not Linux x86_64/aarch64).
pub fn program(a: std.mem.Allocator) !?[]Insn {
    const arch = audit() orelse return null;
    var nrs: std.ArrayList(u32) = .empty;
    defer nrs.deinit(a);
    inline for (denied) |n| if (@hasField(SYS, n)) try nrs.append(a, @intCast(@backingInt(@field(SYS, n))));
    var ens: std.ArrayList(u32) = .empty;
    defer ens.deinit(a);
    inline for (eopnotsupp) |n| if (@hasField(SYS, n)) try ens.append(a, @intCast(@backingInt(@field(SYS, n))));

    var p: std.ArrayList(Insn) = .empty;
    errdefer p.deinit(a);
    try p.appendSlice(a, &.{
        .{ .code = ld_w_abs, .jt = 0, .jf = 0, .k = 4 }, // arch
        .{ .code = jeq_k, .jt = 1, .jf = 0, .k = arch },
        .{ .code = ret_k, .jt = 0, .jf = 0, .k = kill },
        .{ .code = ld_w_abs, .jt = 0, .jf = 0, .k = 0 }, // nr
    });
    // jumps to the tail: [allow, clone: ld arg0, jset, allow, deny, enosys, eopnotsupp]
    const Fix = struct { at: usize, to: enum { deny, clone, enosys, eopnotsupp } };
    var fixes: std.ArrayList(Fix) = .empty;
    defer fixes.deinit(a);
    if (builtin.cpu.arch == .x86_64) { // x32 numbers
        try fixes.append(a, .{ .at = p.items.len, .to = .deny });
        try p.append(a, .{ .code = jge_k, .jt = 0, .jf = 0, .k = 0x40000000 });
    }
    for (nrs.items) |nr| {
        try fixes.append(a, .{ .at = p.items.len, .to = .deny });
        try p.append(a, .{ .code = jeq_k, .jt = 0, .jf = 0, .k = nr });
    }
    try fixes.append(a, .{ .at = p.items.len, .to = .clone });
    try p.append(a, .{ .code = jeq_k, .jt = 0, .jf = 0, .k = @intCast(@backingInt(SYS.clone)) });
    try fixes.append(a, .{ .at = p.items.len, .to = .enosys });
    try p.append(a, .{ .code = jeq_k, .jt = 0, .jf = 0, .k = @intCast(@backingInt(SYS.clone3)) });
    for (ens.items) |nr| {
        try fixes.append(a, .{ .at = p.items.len, .to = .eopnotsupp });
        try p.append(a, .{ .code = jeq_k, .jt = 0, .jf = 0, .k = nr });
    }
    try p.append(a, .{ .code = ret_k, .jt = 0, .jf = 0, .k = allow });
    const clone_at = p.items.len;
    try p.appendSlice(a, &.{
        .{ .code = ld_w_abs, .jt = 0, .jf = 0, .k = 16 }, // args[0], low half (flags)
        .{ .code = jset_k, .jt = 1, .jf = 0, .k = clone_new },
        .{ .code = ret_k, .jt = 0, .jf = 0, .k = allow },
        .{ .code = ret_k, .jt = 0, .jf = 0, .k = errno_ret | EPERM },
        .{ .code = ret_k, .jt = 0, .jf = 0, .k = errno_ret | ENOSYS },
        .{ .code = ret_k, .jt = 0, .jf = 0, .k = errno_ret | EOPNOTSUPP },
    });
    const deny_at = clone_at + 3;
    for (fixes.items) |f| {
        const to = switch (f.to) {
            .deny => deny_at,
            .clone => clone_at,
            .enosys => deny_at + 1,
            .eopnotsupp => deny_at + 2,
        };
        const off = to - f.at - 1;
        if (off > 255) return error.FilterTooLong;
        p.items[f.at].jt = @intCast(off);
    }
    return try p.toOwnedSlice(a);
}

/// The program in a memfd (CLOEXEC: spawn passes it to bwrap with inherit_files, at offset 0); -1 when there is none.
pub fn memfd(a: std.mem.Allocator) !i32 {
    if (builtin.os.tag != .linux) return -1;
    const prog = try program(a) orelse return -1;
    defer a.free(prog);
    const linux = std.os.linux;
    const rc = linux.memfd_create("zinc-seccomp", linux.MFD.CLOEXEC);
    if (linux.errno(rc) != .SUCCESS) return error.MemfdFailed;
    const fd: i32 = @intCast(rc);
    errdefer _ = libc.close(fd);
    const bytes = std.mem.sliceAsBytes(prog);
    if (libc.write(fd, bytes.ptr, bytes.len) != bytes.len) return error.MemfdFailed;
    if (libc.lseek(fd, 0, libc.SEEK.SET) != 0) return error.MemfdFailed;
    return fd;
}

test "seccomp: the filter's jumps land on its tail" {
    const p = (try program(std.testing.allocator)) orelse return error.SkipZigTest;
    defer std.testing.allocator.free(p);
    try std.testing.expectEqual(@as(u32, allow), p[p.len - 4].k);
    try std.testing.expectEqual(@as(u32, errno_ret | EPERM), p[p.len - 3].k);
    try std.testing.expectEqual(@as(u32, errno_ret | EOPNOTSUPP), p[p.len - 1].k);
    for (p, 0..) |insn, i| if (insn.code == jeq_k or insn.code == jge_k) try std.testing.expect(i + 1 + insn.jt < p.len);
}
