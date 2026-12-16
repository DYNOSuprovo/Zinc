//! Writes a PLE table extract (ple_file.zig): 8 threads take 16 MB chunks of rows, the
//! written pages and the read source pages are dropped as they go, so RAM stays small.
//! The header records the rows done (synced first), so a stopped run (Ctrl+C: at a chunk
//! boundary) resumes there.
//! On btrfs the file is marked not to compress (FS_NOCOMP_FL, `chattr +m`).
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const linux = std.os.linux;
const shutdown = @import("../sys/shutdown.zig");
const os = @import("../sys/os.zig");
const ple = @import("ple.zig");
const pf = @import("ple_file.zig");
const hot_zig = @import("ple_hot.zig");
const Mat = @import("mat.zig").Mat;
const rowq = @import("../quant/rowq.zig");

const chunk_bytes = 16 << 20;
const n_threads = 8;
const save_every = 64; // chunks between progress records

// <linux/fs.h>
const FS_IOC_GETFLAGS: u32 = 0x80086601;
const FS_IOC_SETFLAGS: u32 = 0x40086602;
const FS_NOCOMP_FL: c_int = 0x400;

/// Ask the filesystem not to compress fd's data (a new, empty file or a directory, whose
/// new files inherit it). False where there is no such flag.
pub fn noCompress(fd: std.posix.fd_t) bool {
    if (!os.linux) return false;
    var flags: c_int = 0;
    if (linux.errno(linux.ioctl(fd, FS_IOC_GETFLAGS, @intFromPtr(&flags))) != .SUCCESS) return false;
    flags |= FS_NOCOMP_FL;
    return linux.errno(linux.ioctl(fd, FS_IOC_SETFLAGS, @intFromPtr(&flags))) == .SUCCESS;
}

/// Free bytes for unprivileged users on the filesystem holding `dir`.
pub fn freeBytes(dir: [*:0]const u8) ?u64 {
    if (!os.linux) return os.freeBytes(dir);
    var buf: [15]u64 = undefined; // struct statfs (x86_64/aarch64): bsize at 1, bavail at 4
    if (linux.errno(linux.syscall2(.statfs, @intFromPtr(dir), @intFromPtr(&buf))) != .SUCCESS) return null;
    return buf[1] * buf[4];
}

/// The rows to write: the checkpoint's shards or a BF16 extract's.
pub const Src = struct {
    shards: []const Mat,
    rows_per_shard: usize,
    row_dim: usize,

    pub fn of(p: *const ple.Ple) Src {
        return .{ .shards = p.shards, .rows_per_shard = p.rows_per_shard, .row_dim = p.row_dim };
    }

    fn row(s: Src, r: usize) []const u8 {
        return s.shards[r / s.rows_per_shard].rowsView(r % s.rows_per_shard, 1).data;
    }

    fn pageOut(s: Src, first: usize, n: usize) void {
        const page = std.heap.pageSize();
        var r = first;
        while (r < first + n) { // a shard at a time: shards need not be adjacent
            const k = @min(first + n, (r / s.rows_per_shard + 1) * s.rows_per_shard) - r;
            const b = s.shards[r / s.rows_per_shard].rowsView(r % s.rows_per_shard, k).data;
            const lo = std.mem.alignForward(usize, @intFromPtr(b.ptr), page);
            const hi = std.mem.alignBackward(usize, @intFromPtr(b.ptr) + b.len, page);
            if (os.linux and hi > lo) _ = linux.madvise(@ptrFromInt(lo), hi - lo, linux.MADV.PAGEOUT);
            r += k;
        }
    }
};

/// The header of src's rows (fingerprint fp) in `codec`, `hot` rows kept BF16.
pub fn headerFor(src: Src, fp: u64, codec: ?rowq.Codec, hot: []const u32) pf.Header {
    return .{
        .codec = pf.codecId(codec),
        .enc = @backingInt(src.shards[0].enc),
        .fingerprint = fp,
        .n_shards = src.shards.len,
        .rows_per_shard = src.rows_per_shard,
        .row_dim = src.row_dim,
        .row_bytes = if (codec) |c| c.rowBytes(src.row_dim) else src.shards[0].rowBytes(),
        .n_hot = hot.len,
        .hot_hash = hot_zig.hash(hot),
    };
}

/// Rows already done in fd, a stopped run of the same file `want`; 0 if none.
pub fn resumeAt(fd: std.posix.fd_t, want: pf.Header) usize {
    var b: [@sizeOf(pf.Header)]u8 = undefined;
    if (libc.pread(fd, &b, b.len, 0) != b.len) return 0;
    const h = pf.read(&b) orelse return 0;
    if (!h.sameRows(want) or h.n_hot != want.n_hot or h.hot_hash != want.hot_hash or h.pending == 0) return 0;
    return @intCast(h.pending - 1);
}

pub const Opts = struct {
    hot: []const u32 = &.{}, // sorted; must be the list h was made with
    from: usize = 0, // rows already written (resumeAt)
    stop_after: ?usize = null, // chunks, then error.Interrupted (tests)
    chunk_rows: usize = 0, // 0: 16 MB of rows (tests: smaller; a resume needs the same)
    progress: ?*const fn (usize) void = null,
};

const Job = struct {
    src: Src,
    h: pf.Header,
    o: Opts,
    fd: std.posix.fd_t,
    rows: usize,
    per_chunk: usize,
    first_chunk: usize,
    done: []std.atomic.Value(bool),
    next: std.atomic.Value(usize),
    failed: std.atomic.Value(bool) = .init(false),
    exited: std.atomic.Value(usize) = .init(0),

    fn run(j: *Job) void {
        defer _ = j.exited.fetchAdd(1, .release);
        const rb = j.h.row_bytes;
        const hb = 2 * j.src.row_dim; // a side row
        const a = std.heap.page_allocator;
        const buf = a.alloc(u8, j.per_chunk * rb) catch return j.fail();
        defer a.free(buf);
        var side: std.ArrayList(u8) = .empty;
        defer side.deinit(a);
        var x: [ple.max_row_bytes]f32 = undefined;
        const codec = j.h.codecOf();
        while (!j.failed.load(.monotonic) and !shutdown.requested()) { // Ctrl+C: stop at a chunk
            const ci = j.next.fetchAdd(1, .monotonic);
            if (j.o.stop_after) |s| if (ci - j.first_chunk >= s) return;
            const first = ci * j.per_chunk;
            if (first >= j.rows) return;
            const n = @min(j.per_chunk, j.rows - first);
            const out = buf[0 .. n * rb];
            const lo = hot_zig.lowerBound(j.o.hot, first);
            const hi = hot_zig.lowerBound(j.o.hot, first + n);
            side.resize(a, (hi - lo) * hb) catch return j.fail();
            var k = lo;
            for (0..n) |i| {
                const r = first + i;
                const src = j.src.row(r);
                const dst = out[i * rb ..][0..rb];
                const c = codec orelse {
                    @memcpy(dst, src);
                    continue;
                };
                if (k < hi and j.o.hot[k] == r) {
                    rowq.markHot(c, j.src.row_dim, @intCast(k), dst);
                    @memcpy(side.items[(k - lo) * hb ..][0..hb], src);
                    k += 1;
                    continue;
                }
                const xs = x[0..j.src.row_dim];
                (Mat{ .enc = j.src.shards[0].enc, .rows = 1, .cols = j.src.row_dim, .data = src }).row(0, xs);
                rowq.encodeRow(c, xs, dst);
            }
            const off = pf.header_size + first * rb;
            writeAll(j.fd, out, off) catch return j.fail();
            if (hi > lo) writeAll(j.fd, side.items, j.h.hotOffset() + lo * hb) catch return j.fail();
            // drop the written pages and the source pages just read
            if (os.linux) {
                _ = linux.syscall4(.sync_file_range, @bitCast(@as(isize, j.fd)), off, out.len, 7);
                _ = linux.fadvise(j.fd, @intCast(off), @intCast(out.len), linux.POSIX_FADV.DONTNEED);
                j.src.pageOut(first, n);
            }
            j.done[ci].store(true, .release);
        }
    }

    fn fail(j: *Job) void {
        j.failed.store(true, .monotonic);
    }
};

fn writeAll(fd: std.posix.fd_t, bytes: []const u8, at: usize) !void {
    var off: usize = 0;
    while (off < bytes.len) {
        const r = libc.pwrite(fd, bytes[off..].ptr, bytes.len - off, @intCast(at + off));
        if (r <= 0) return error.WriteFailed;
        off += @intCast(r);
    }
}

fn putHeader(fd: std.posix.fd_t, h: pf.Header, pending: u64) !void {
    var hb: [pf.header_size]u8 = @splat(0);
    var x = h;
    x.pending = pending;
    @memcpy(hb[0..@sizeOf(pf.Header)], std.mem.asBytes(&x));
    try writeAll(fd, &hb, 0);
}

fn sync(fd: std.posix.fd_t) !void {
    if (if (os.linux) linux.errno(linux.fdatasync(fd)) != .SUCCESS else libc.fsync(fd) != 0) return error.WriteFailed;
}

/// Write the first `rows` rows of src to fd as header h says (headerFor), from row
/// o.from on. The header is final only when all rows are in.
pub fn write(src: Src, h: pf.Header, fd: std.posix.fd_t, rows: usize, o: Opts) !void {
    if (src.row_dim > ple.max_row_bytes) return error.RowTooWide;
    if (o.hot.len != h.n_hot or hot_zig.hash(o.hot) != h.hot_hash) return error.HotMismatch;
    if (o.hot.len != 0 and (h.codec == 0 or src.shards[0].enc != .bf16)) return error.HotNeedsBf16;
    const per_chunk = if (o.chunk_rows != 0) o.chunk_rows else @max(1, chunk_bytes / h.row_bytes);
    const n_chunks = (rows + per_chunk - 1) / per_chunk;
    const first_chunk = @min(o.from / per_chunk, n_chunks);
    const done = try std.heap.page_allocator.alloc(std.atomic.Value(bool), n_chunks);
    defer std.heap.page_allocator.free(done);
    for (done, 0..) |*d, i| d.* = .init(i < first_chunk);
    try putHeader(fd, h, 1 + first_chunk * per_chunk);
    var j: Job = .{ .src = src, .h = h, .o = o, .fd = fd, .rows = rows, .per_chunk = per_chunk, .first_chunk = first_chunk, .done = done, .next = .init(first_chunk) };
    var ts: [n_threads]?std.Thread = @splat(null);
    var n_run: usize = 0;
    for (&ts) |*t| {
        t.* = std.Thread.spawn(.{}, Job.run, .{&j}) catch null;
        n_run += @intFromBool(t.* != null);
    }
    if (n_run == 0) {
        j.run();
        n_run = 1;
    }
    var mark = first_chunk; // chunks below are all written
    var saved = mark;
    while (true) {
        const all_out = j.exited.load(.acquire) == n_run;
        while (mark < n_chunks and done[mark].load(.acquire)) mark += 1;
        if (j.failed.load(.monotonic)) break;
        if (mark - saved >= save_every or (all_out and mark != saved)) {
            // on error stop the workers and join them: they use j and done
            sync(fd) catch {
                j.fail();
                break;
            };
            putHeader(fd, h, 1 + @min(rows, mark * per_chunk)) catch {
                j.fail();
                break;
            };
            saved = mark;
            if (o.progress) |f| f(@min(rows, mark * per_chunk));
        }
        if (all_out) break;
        _ = libc.nanosleep(&.{ .sec = 0, .nsec = 50 * std.time.ns_per_ms }, null);
    }
    for (ts) |t| if (t) |th| th.join();
    if (j.failed.load(.monotonic)) return error.WriteFailed;
    if (mark < n_chunks) return error.Interrupted;
    try sync(fd);
    try putHeader(fd, h, 0);
    try sync(fd);
}
