//! Cited folder and ZIP text RAG: line-numbered chunking, safe budget-bounded indexing,
//! and BM25 or cached hybrid BM25 + dense cosine retrieval returning exact `path:start-end` citations.
const std = @import("std");
const zipr = @import("zipr.zig");
const files = @import("files.zig");
const extract = @import("extract.zig");
const beneath = @import("beneath.zig");
const embed = @import("../embed/embed.zig");

pub const Mode = enum { bm25, hybrid };

pub const Chunk = struct {
    path: []const u8,
    start_line: usize,
    end_line: usize,
    text: []const u8,
    score: f32 = 0,

    pub fn citation(self: Chunk, a: std.mem.Allocator) ![]u8 {
        if (self.start_line == self.end_line) return std.fmt.allocPrint(a, "{s}:{d}", .{ self.path, self.start_line });
        return std.fmt.allocPrint(a, "{s}:{d}-{d}", .{ self.path, self.start_line, self.end_line });
    }
};

pub const Opts = struct {
    chunk_bytes: usize = 1200,
    max_files: usize = 2000,
    max_entries_tried: usize = 4000,
    max_file_bytes: usize = 4 << 20,
    max_total_bytes: usize = 32 << 20,
    max_depth: usize = 16,
};

pub const SearchResult = struct {
    hits: []Chunk,
    mode: Mode,
};

pub const Budget = struct {
    files_seen: usize = 0,
    entries_tried: usize = 0,
    bytes_seen: usize = 0,
    truncated: bool = false,

    pub fn exhausted(self: Budget, opts: Opts) bool {
        return self.files_seen >= opts.max_files or
            self.entries_tried >= opts.max_entries_tried or
            self.bytes_seen >= opts.max_total_bytes;
    }

    pub fn remaining(self: Budget, opts: Opts) usize {
        if (self.exhausted(opts)) return 0;
        return @min(opts.max_file_bytes, opts.max_total_bytes - self.bytes_seen);
    }

    /// Remaining total bytes for a container (e.g. `.zip`) that may exceed a single file's cap.
    pub fn remainingTotal(self: Budget, opts: Opts) usize {
        if (self.exhausted(opts)) return 0;
        return opts.max_total_bytes - self.bytes_seen;
    }
};

/// Split `text` into line-aligned chunks with exact 1-based inclusive `[start_line, end_line]`.
pub fn chunkLines(a: std.mem.Allocator, path: []const u8, text: []const u8, size: usize, out: *std.ArrayList(Chunk)) !void {
    const step = @max(size, 64);
    var start: usize = 0;
    var line: usize = 1;
    while (start < text.len) {
        var end = @min(text.len, start + step);
        if (end < text.len) {
            if (std.mem.lastIndexOfScalar(u8, text[start..end], '\n')) |nl| {
                if (nl > step / 3) end = start + nl + 1;
            }
            // a hard cut must not split a UTF-8 character (invalid bytes: keep the cut)
            if (end == start + step) {
                var back: usize = 0;
                while (back < 3 and end - back > start + 1 and text[end - back] & 0xC0 == 0x80) back += 1;
                if (text[end - back] & 0xC0 != 0x80) end -= back;
            }
        }
        const slice = text[start..end];
        const nl_total = std.mem.count(u8, slice, "\n");
        if (std.mem.trim(u8, slice, " \t\r\n").len > 0) {
            const trimmed_tail = std.mem.trimEnd(u8, slice, "\n");
            const span_nl = std.mem.count(u8, trimmed_tail, "\n");
            const lead = std.mem.count(u8, slice[0 .. slice.len - std.mem.trimStart(u8, slice, " \t\r\n").len], "\n");
            try out.append(a, .{
                .path = path,
                .start_line = line + lead,
                .end_line = line + span_nl,
                .text = slice,
            });
        }
        line += nl_total;
        start = end;
    }
}

/// Index all text/document entries in an in-memory `.zip` archive with zip-bomb and traversal guards.
pub fn indexZip(a: std.mem.Allocator, io: ?std.Io, zip_bytes: []const u8, prefix: []const u8, opts: Opts, out: *std.ArrayList(Chunk)) !void {
    var budget: Budget = .{};
    try indexZipBudget(a, io, zip_bytes, prefix, opts, &budget, out);
}

pub fn indexZipBudget(a: std.mem.Allocator, io: ?std.Io, zip_bytes: []const u8, prefix: []const u8, opts: Opts, budget: *Budget, out: *std.ArrayList(Chunk)) !void {
    const z = try zipr.Zip.open(a, zip_bytes);
    const bytes_before = budget.bytes_seen;
    for (z.entries) |e| {
        if (budget.exhausted(opts)) {
            budget.truncated = true;
            break;
        }
        budget.entries_tried += 1;
        if (e.name.len == 0 or e.name[e.name.len - 1] == '/') continue;
        const clean = files.cleanPath(a, e.name) catch continue;
        if (shouldSkipPath(clean) or isBinaryExt(clean)) continue;

        const room = budget.remaining(opts);
        if (room == 0) {
            budget.truncated = true;
            break;
        }

        // scratch arena per entry so failed/oversized inflates do not accumulate in `a`
        var scratch = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer scratch.deinit();
        const sa = scratch.allocator();

        const raw = z.read(sa, e, room) catch |re| {
            // an over-limit entry did `room` bytes of work; a corrupt one is charged its packed size, but
            // never next to nothing: many entries can point at one small stream that inflates far
            budget.bytes_seen +|= if (re == error.TooLarge) room else @min(room, @max(e.csize, room / 64, 1));
            budget.truncated = true;
            continue;
        };
        budget.files_seen += 1;

        var too_large = false;
        const text = extractTextSafe(sa, io, clean, raw, room, &too_large) orelse {
            budget.bytes_seen +|= if (too_large) room else raw.len;
            if (too_large) budget.truncated = true;
            continue;
        };
        budget.bytes_seen +|= @max(raw.len, text.len);
        const kept = try a.dupe(u8, text);
        const disp = if (prefix.len > 0) try std.fmt.allocPrint(a, "{s}/{s}", .{ prefix, clean }) else clean;
        try chunkLines(a, disp, kept, opts.chunk_bytes, out);
    }
    // an empty or binary-only zip still consumes its compressed size so it cannot bypass the budget
    if (budget.bytes_seen == bytes_before and zip_bytes.len > 0) {
        budget.bytes_seen +|= @min(zip_bytes.len, budget.remainingTotal(opts));
    }
}

/// Safely index a local directory tree: never follows symlinks and confines reads via `beneath`.
pub fn indexDir(a: std.mem.Allocator, io: std.Io, root_path: []const u8, skip_paths: []const []const u8, opts: Opts, out: *std.ArrayList(Chunk)) !void {
    var budget: Budget = .{};
    return indexDirSubBudget(a, io, root_path, "", skip_paths, opts, &budget, out);
}

/// Safely index `root_path` or a relative `subdir` beneath it without following symlinks.
pub fn indexDirSub(a: std.mem.Allocator, io: std.Io, root_path: []const u8, subdir: []const u8, skip_paths: []const []const u8, opts: Opts, out: *std.ArrayList(Chunk)) !void {
    var budget: Budget = .{};
    return indexDirSubBudget(a, io, root_path, subdir, skip_paths, opts, &budget, out);
}

pub fn indexDirSubBudget(a: std.mem.Allocator, io: std.Io, root_path: []const u8, subdir: []const u8, skip_paths: []const []const u8, opts: Opts, budget: *Budget, out: *std.ArrayList(Chunk)) !void {
    var root = try std.Io.Dir.cwd().openDir(io, root_path, .{ .iterate = true });
    defer root.close(io);
    if (subdir.len == 0) {
        return walkDir(a, io, root, root, "", 0, skip_paths, opts, budget, out);
    }
    const clean = try files.cleanPath(a, subdir);
    if (!isSafeSubdir(clean)) return error.BadPath;
    var cur = root;
    var owned = false;
    defer if (owned) cur.close(io);
    var it = std.mem.splitScalar(u8, clean, '/');
    while (it.next()) |seg| {
        if (seg.len == 0) continue;
        const next = try cur.openDir(io, seg, .{ .iterate = true, .follow_symlinks = false });
        if (owned) cur.close(io);
        cur = next;
        owned = true;
    }
    try walkDir(a, io, root, cur, clean, 0, skip_paths, opts, budget, out);
}

/// Reject drive letters, NTFS alternate data streams, and Windows reserved device names.
pub fn isSafeSubdir(clean: []const u8) bool {
    if (std.mem.indexOfScalar(u8, clean, ':') != null) return false;
    var it = std.mem.splitScalar(u8, clean, '/');
    while (it.next()) |seg| {
        if (seg.len == 0) continue;
        const stem = std.mem.sliceTo(seg, '.');
        if (isReservedWinName(stem)) return false;
    }
    return true;
}

fn isReservedWinName(s: []const u8) bool {
    const names = [_][]const u8{
        "CON",  "PRN",  "AUX",  "NUL",
        "COM1", "COM2", "COM3", "COM4",
        "COM5", "COM6", "COM7", "COM8",
        "COM9", "LPT1", "LPT2", "LPT3",
        "LPT4", "LPT5", "LPT6", "LPT7",
        "LPT8", "LPT9",
    };
    for (names) |n| if (std.ascii.eqlIgnoreCase(s, n)) return true;
    return false;
}

fn walkDir(
    a: std.mem.Allocator,
    io: std.Io,
    root: std.Io.Dir,
    cur: std.Io.Dir,
    rel_prefix: []const u8,
    depth: usize,
    skip_paths: []const []const u8,
    opts: Opts,
    budget: *Budget,
    out: *std.ArrayList(Chunk),
) !void {
    if (depth > opts.max_depth) {
        budget.truncated = true;
        return;
    }
    if (budget.exhausted(opts)) {
        budget.truncated = true;
        return;
    }
    var it = cur.iterate();
    while (try it.next(io)) |entry| {
        if (budget.exhausted(opts)) {
            budget.truncated = true;
            break;
        }
        budget.entries_tried += 1;
        if (entry.name.len == 0 or entry.name[0] == '.') continue;
        var kind = entry.kind;
        if (kind == .unknown) {
            // filesystems that return DT_UNKNOWN (e.g. some NFS/FUSE mounts): stat without following symlinks
            const st = cur.statFile(io, entry.name, .{ .follow_symlinks = false }) catch continue;
            kind = st.kind;
        }
        if (kind == .directory) {
            if (shouldSkipDir(entry.name)) continue;
            const sub_rel = if (rel_prefix.len > 0) try std.fmt.allocPrint(a, "{s}/{s}", .{ rel_prefix, entry.name }) else try a.dupe(u8, entry.name);
            var sub = cur.openDir(io, entry.name, .{ .iterate = true, .follow_symlinks = false }) catch continue;
            defer sub.close(io);
            try walkDir(a, io, root, sub, sub_rel, depth + 1, skip_paths, opts, budget, out);
            continue;
        }
        if (kind != .file) continue;

        const rel = if (rel_prefix.len > 0) try std.fmt.allocPrint(a, "{s}/{s}", .{ rel_prefix, entry.name }) else try a.dupe(u8, entry.name);
        if (inList(skip_paths, rel)) continue;

        if (std.ascii.endsWithIgnoreCase(entry.name, ".zip")) {
            const zip_room = budget.remainingTotal(opts);
            if (zip_room == 0) {
                budget.truncated = true;
                break;
            }
            var scratch = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer scratch.deinit();
            const raw = readBeneath(scratch.allocator(), io, root, rel, zip_room) catch {
                budget.bytes_seen +|= zip_room;
                budget.truncated = true;
                continue;
            };
            indexZipBudget(a, io, raw, rel, opts, budget, out) catch {
                budget.bytes_seen +|= raw.len;
            };
            continue;
        }
        if (isBinaryExt(entry.name)) continue;

        const room = budget.remaining(opts);
        if (room == 0) {
            budget.truncated = true;
            break;
        }

        var scratch = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer scratch.deinit();
        const sa = scratch.allocator();

        const raw = readBeneath(sa, io, root, rel, room) catch {
            budget.bytes_seen +|= room;
            budget.truncated = true;
            continue;
        };
        budget.files_seen += 1;

        var too_large = false;
        const text = extractTextSafe(sa, io, rel, raw, room, &too_large) orelse {
            budget.bytes_seen +|= if (too_large) room else raw.len;
            if (too_large) budget.truncated = true;
            continue;
        };
        budget.bytes_seen +|= @max(raw.len, text.len);
        const kept = try a.dupe(u8, text);
        try chunkLines(a, rel, kept, opts.chunk_bytes, out);
    }
}

fn readBeneath(a: std.mem.Allocator, io: std.Io, root: std.Io.Dir, rel: []const u8, limit: usize) ![]u8 {
    const f = try beneath.openRead(io, root, rel);
    defer f.close(io);
    var buf: [4096]u8 = undefined;
    var r = f.reader(io, &buf);
    return r.interface.allocRemaining(a, .limited(limit)) catch |e| switch (e) {
        error.StreamTooLong => error.TooLarge,
        else => e,
    };
}

fn extractTextSafe(a: std.mem.Allocator, io: ?std.Io, name: []const u8, raw: []const u8, room: usize, too_large: *bool) ?[]const u8 {
    if (raw.len == 0) return null;
    const is_docx = std.ascii.endsWithIgnoreCase(name, ".docx");
    const is_pdf = std.ascii.endsWithIgnoreCase(name, ".pdf") or std.mem.startsWith(u8, raw, "%PDF");
    if (!is_docx and !is_pdf and std.mem.indexOfScalar(u8, raw[0..@min(raw.len, 8192)], 0) != null) return null;
    const text = extract.textLimited(a, io, name, raw, null, room) catch |e| {
        if (e == error.TooLarge) too_large.* = true;
        return null;
    };
    if (text.len == 0) return null;
    if (text.len > room) {
        too_large.* = true;
        return null;
    }
    return text;
}

fn inList(list: []const []const u8, item: []const u8) bool {
    for (list) |x| if (std.mem.eql(u8, x, item)) return true;
    return false;
}

fn shouldSkipDir(name: []const u8) bool {
    const skip = [_][]const u8{ ".git", "node_modules", ".zig-cache", "zig-out", "target", "__pycache__", "__MACOSX" };
    for (skip) |s| if (std.mem.eql(u8, name, s)) return true;
    return false;
}

fn shouldSkipPath(rel: []const u8) bool {
    var it = std.mem.splitScalar(u8, rel, '/');
    while (it.next()) |seg| {
        if (seg.len > 0 and (seg[0] == '.' or shouldSkipDir(seg))) return true;
    }
    return false;
}

fn isBinaryExt(name: []const u8) bool {
    const exts = [_][]const u8{
        ".png", ".jpg", ".jpeg",  ".gif",         ".webp", ".ico",  ".bmp",   ".svg",
        ".mp3", ".mp4", ".wav",   ".ogg",         ".mov",  ".avi",  ".mkv",   ".o",
        ".a",   ".so",  ".dylib", ".dll",         ".exe",  ".wasm", ".class", ".pyc",
        ".spv", ".ptx", ".cubin", ".safetensors", ".gguf", ".bin",  ".zir",   ".tar",
        ".gz",  ".xz",  ".bz2",   ".zst",         ".7z",
    };
    for (exts) |ext| if (std.ascii.endsWithIgnoreCase(name, ext)) return true;
    return false;
}

const max_query_terms: usize = 64;

fn isWordByte(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c >= 0x80;
}

/// Extract up to `max_query_terms` unique lowercased query terms and their index map.
fn queryTerms(a: std.mem.Allocator, s: []const u8, map: *std.StringHashMapUnmanaged(usize)) !usize {
    var count: usize = 0;
    var i: usize = 0;
    while (i < s.len and count < max_query_terms) {
        while (i < s.len and !isWordByte(s[i])) i += 1;
        const b = i;
        while (i < s.len and isWordByte(s[i])) i += 1;
        if (i == b) break;
        const low = try std.ascii.allocLowerString(a, s[b..i]);
        const gop = try map.getOrPut(a, low);
        if (!gop.found_existing) {
            gop.value_ptr.* = count;
            count += 1;
        }
    }
    return count;
}

// Bounded, thread-safe embedding cache keyed by (model ptr, content hash, dim) so repeated
// hybrid RAG queries over a repo or ZIP avoid re-embedding unchanged chunks.
const cache_cap: usize = 512;
const max_cached_dim: usize = 1024;
const CacheEntry = struct {
    used: bool = false,
    key: u64 = 0,
    dim: u16 = 0,
    vec: [max_cached_dim]f32 = undefined,
};
var emb_cache_lock: std.atomic.Mutex = .unlocked;
var emb_cache: [cache_cap]CacheEntry = @splat(.{});
var emb_cache_next: usize = 0;

fn cacheKey(model: *const embed.Model, text: []const u8) u64 {
    var h = std.hash.Wyhash.init(@intFromPtr(model));
    h.update(text);
    return h.final();
}

fn embedChunkCached(a: std.mem.Allocator, model: *const embed.Model, text: []const u8) ![]f32 {
    const dim = model.cfg.hidden_size;
    if (dim <= max_cached_dim) {
        const key = cacheKey(model, text);
        while (!emb_cache_lock.tryLock()) std.atomic.spinLoopHint();
        for (&emb_cache) |*e| {
            if (e.used and e.key == key and e.dim == dim) {
                const copy = a.alloc(f32, dim) catch {
                    emb_cache_lock.unlock();
                    return error.OutOfMemory;
                };
                @memcpy(copy, e.vec[0..dim]);
                emb_cache_lock.unlock();
                return copy;
            }
        }
        emb_cache_lock.unlock();

        const res = try model.embedText(a, text, null);
        while (!emb_cache_lock.tryLock()) std.atomic.spinLoopHint();
        const slot = &emb_cache[emb_cache_next % cache_cap];
        emb_cache_next +%= 1;
        slot.used = true;
        slot.key = key;
        slot.dim = @intCast(dim);
        @memcpy(slot.vec[0..dim], res.vec);
        emb_cache_lock.unlock();
        return res.vec;
    }
    return (try model.embedText(a, text, null)).vec;
}

/// Rank `list` for `query`, returning up to `k` hits. Uses BM25 always and upgrades to
/// cached hybrid BM25 + dense cosine (RRF) when `embed_model` is provided.
pub fn search(a: std.mem.Allocator, list: []Chunk, query: []const u8, k: usize, embed_model: ?*const embed.Model) !SearchResult {
    return searchCtl(a, list, query, k, embed_model, .{});
}

/// Limits for the dense half: a taken gate, a passed deadline or a cancel gives plain BM25.
pub const Ctl = struct {
    io: ?std.Io = null,
    cancel: ?*const std.atomic.Value(bool) = null,
    budget_ns: i64 = 30 * std.time.ns_per_s,

    fn stop(self: Ctl, t0: ?i64) bool {
        if (self.cancel) |c| if (c.load(.acquire)) return true;
        const t = t0 orelse return false;
        return nowNs(self.io.?) - t >= self.budget_ns;
    }
};

fn nowNs(io: std.Io) i64 {
    return @intCast(@min(std.Io.Clock.awake.now(io).nanoseconds, std.math.maxInt(i64)));
}

fn bm25Only(list: []Chunk, bm_scores: []const f32, k: usize) SearchResult {
    for (list, bm_scores) |*c, s| c.score = s;
    std.mem.sort(Chunk, list, {}, struct {
        fn gt(_: void, x: Chunk, y: Chunk) bool {
            return x.score > y.score;
        }
    }.gt);
    var m: usize = 0;
    while (m < @min(k, list.len) and list[m].score > 0) m += 1;
    return .{ .hits = list[0..m], .mode = .bm25 };
}

pub fn searchCtl(a: std.mem.Allocator, list: []Chunk, query: []const u8, k: usize, embed_model: ?*const embed.Model, ctl: Ctl) !SearchResult {
    if (list.len == 0 or k == 0) return .{ .hits = &.{}, .mode = .bm25 };
    var q_map: std.StringHashMapUnmanaged(usize) = .empty;
    const nq = try queryTerms(a, query, &q_map);

    const bm_scores = try a.alloc(f32, list.len);
    @memset(bm_scores, 0);
    if (nq > 0) {
        // single streaming pass per chunk with stack lowercasing avoids per-word heap allocations
        // and keeps BM25 O(corpus_bytes) regardless of query length
        const doc_lens = try a.alloc(usize, list.len);
        const df = try a.alloc(u32, nq);
        @memset(df, 0);
        const tfs = try a.alloc(u32, list.len * nq);
        @memset(tfs, 0);

        var total: usize = 0;
        var low_buf: [128]u8 = undefined;
        for (list, 0..) |c, ci| {
            const row_tf = tfs[ci * nq ..][0..nq];
            var dl: usize = 0;
            var i: usize = 0;
            while (i < c.text.len) {
                while (i < c.text.len and !isWordByte(c.text[i])) i += 1;
                const b = i;
                while (i < c.text.len and isWordByte(c.text[i])) i += 1;
                if (i == b) break;
                dl += 1;
                const w = c.text[b..i];
                const ti_opt: ?usize = if (w.len <= low_buf.len) blk: {
                    for (w, 0..) |ch, wi| low_buf[wi] = std.ascii.toLower(ch);
                    break :blk q_map.get(low_buf[0..w.len]);
                } else blk: {
                    const tmp = try std.ascii.allocLowerString(a, w);
                    break :blk q_map.get(tmp);
                };
                if (ti_opt) |ti| {
                    if (row_tf[ti] == 0) df[ti] += 1;
                    row_tf[ti] +|= 1;
                }
            }
            doc_lens[ci] = dl;
            total += dl;
        }
        const avg = @as(f32, @floatFromInt(total)) / @as(f32, @floatFromInt(list.len));
        const n: f32 = @floatFromInt(list.len);
        for (0..nq) |ti| {
            if (df[ti] == 0) continue;
            const df_f: f32 = @floatFromInt(df[ti]);
            const idf = @log(1 + (n - df_f + 0.5) / (df_f + 0.5));
            for (0..list.len) |ci| {
                const tf_u = tfs[ci * nq + ti];
                if (tf_u == 0) continue;
                const tf: f32 = @floatFromInt(tf_u);
                const len: f32 = @floatFromInt(doc_lens[ci]);
                bm_scores[ci] += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len / @max(avg, 1)));
            }
        }
    }

    if (embed_model == null) return bm25Only(list, bm_scores, k);
    // one embedding job at a time; a busy gate or a cancelled caller gets BM25
    if (ctl.stop(null) or !embed.tryAcquire()) return bm25Only(list, bm_scores, k);
    defer embed.release();
    const t0: ?i64 = if (ctl.io) |io| nowNs(io) else null;

    const model = embed_model.?;
    const q_emb = try model.embedText(a, query, null);

    const order = try a.alloc(usize, list.len);
    for (order, 0..) |*o, i| o.* = i;
    std.mem.sort(usize, order, bm_scores, struct {
        fn gt(sc: []const f32, x: usize, y: usize) bool {
            return sc[x] > sc[y];
        }
    }.gt);

    // Embed up to 256 chunks (with cache): top BM25 hits plus evenly strided chunks across
    // the full corpus so pure semantic queries with zero lexical overlap still reach later files.
    const dense_cap: usize = @min(list.len, 256);
    var cand_list: std.ArrayList(usize) = .empty;
    var seen = try a.alloc(bool, list.len);
    @memset(seen, false);
    const bm_take = @min(list.len, 64);
    for (order[0..bm_take]) |idx| {
        if (bm_scores[idx] <= 0) break;
        seen[idx] = true;
        try cand_list.append(a, idx);
    }
    if (cand_list.items.len < dense_cap) {
        const need = dense_cap - cand_list.items.len;
        const stride = @max(1, list.len / need);
        var pos: usize = 0;
        while (pos < list.len and cand_list.items.len < dense_cap) : (pos += stride) {
            if (!seen[pos]) {
                seen[pos] = true;
                try cand_list.append(a, pos);
            }
        }
        pos = 0;
        while (pos < list.len and cand_list.items.len < dense_cap) : (pos += 1) {
            if (!seen[pos]) {
                seen[pos] = true;
                try cand_list.append(a, pos);
            }
        }
    }
    const cands = cand_list.items;

    const dense_scores = try a.alloc(f32, cands.len);
    const dense_order = try a.alloc(usize, cands.len);
    for (cands, 0..) |idx, ci| {
        if (ctl.stop(t0)) return bm25Only(list, bm_scores, k);
        const ce = try embedChunkCached(a, model, list[idx].text);
        dense_scores[ci] = embed.cosine(q_emb.vec, ce);
        dense_order[ci] = ci;
    }
    std.mem.sort(usize, dense_order, dense_scores, struct {
        fn gt(sc: []const f32, x: usize, y: usize) bool {
            return sc[x] > sc[y];
        }
    }.gt);

    const dense_rank = try a.alloc(usize, cands.len);
    for (dense_order, 0..) |ci, rank| dense_rank[ci] = rank;

    const bm_rank_of = try a.alloc(usize, list.len);
    for (order, 0..) |idx, r| bm_rank_of[idx] = r;

    for (list) |*c| c.score = 0;
    const rrf_k: f32 = 60.0;
    var dense_used = false;
    for (cands, 0..) |idx, ci| {
        const bm = bm_scores[idx];
        const ds = dense_scores[ci];
        var combined: f32 = 0;
        if (bm > 0) combined += 1.0 / (rrf_k + @as(f32, @floatFromInt(bm_rank_of[idx] + 1)));
        if (ds > 0.05) {
            dense_used = true;
            combined += (1.0 / (rrf_k + @as(f32, @floatFromInt(dense_rank[ci] + 1)))) * (0.5 + 0.5 * @min(ds, 1.0));
        }
        list[idx].score = combined;
    }

    std.mem.sort(Chunk, list, {}, struct {
        fn gt(_: void, x: Chunk, y: Chunk) bool {
            return x.score > y.score;
        }
    }.gt);
    var m: usize = 0;
    while (m < @min(k, list.len) and list[m].score > 0) m += 1;
    return .{ .hits = list[0..m], .mode = if (dense_used) .hybrid else .bm25 };
}

/// Build a valid uncompressed (stored, method 0) ZIP archive in memory (for tests).
pub fn buildTestZip(a: std.mem.Allocator, entries: []const struct { name: []const u8, body: []const u8 }) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    var cd: std.ArrayList(u8) = .empty;
    for (entries) |e| {
        const off: u32 = @intCast(out.items.len);
        const crc = std.hash.Crc32.hash(e.body);
        const sz: u32 = @intCast(e.body.len);
        const nlen: u16 = @intCast(e.name.len);

        // local file header
        try out.appendSlice(a, "PK\x03\x04");
        try appendU16(a, &out, 20);
        try appendU16(a, &out, 0);
        try appendU16(a, &out, 0); // stored
        try appendU16(a, &out, 0);
        try appendU16(a, &out, 0);
        try appendU32(a, &out, crc);
        try appendU32(a, &out, sz);
        try appendU32(a, &out, sz);
        try appendU16(a, &out, nlen);
        try appendU16(a, &out, 0);
        try out.appendSlice(a, e.name);
        try out.appendSlice(a, e.body);

        // central directory entry
        try cd.appendSlice(a, "PK\x01\x02");
        try appendU16(a, &cd, 20);
        try appendU16(a, &cd, 20);
        try appendU16(a, &cd, 0);
        try appendU16(a, &cd, 0);
        try appendU16(a, &cd, 0);
        try appendU16(a, &cd, 0);
        try appendU32(a, &cd, crc);
        try appendU32(a, &cd, sz);
        try appendU32(a, &cd, sz);
        try appendU16(a, &cd, nlen);
        try appendU16(a, &cd, 0);
        try appendU16(a, &cd, 0);
        try appendU16(a, &cd, 0);
        try appendU16(a, &cd, 0);
        try appendU32(a, &cd, 0);
        try appendU32(a, &cd, off);
        try cd.appendSlice(a, e.name);
    }
    const cd_off: u32 = @intCast(out.items.len);
    const cd_sz: u32 = @intCast(cd.items.len);
    try out.appendSlice(a, cd.items);
    // end of central directory
    try out.appendSlice(a, "PK\x05\x06");
    try appendU16(a, &out, 0);
    try appendU16(a, &out, 0);
    try appendU16(a, &out, @intCast(entries.len));
    try appendU16(a, &out, @intCast(entries.len));
    try appendU32(a, &out, cd_sz);
    try appendU32(a, &out, cd_off);
    try appendU16(a, &out, 0);
    return out.items;
}

fn appendU16(a: std.mem.Allocator, list: *std.ArrayList(u8), v: u16) !void {
    var b: [2]u8 = undefined;
    std.mem.writeInt(u16, &b, v, .little);
    try list.appendSlice(a, &b);
}

fn appendU32(a: std.mem.Allocator, list: *std.ArrayList(u8), v: u32) !void {
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, v, .little);
    try list.appendSlice(a, &b);
}

test "rag indexes zip archive with exact file:line citations and skips binary/traversal entries" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const zip_bytes = try buildTestZip(a, &.{
        .{ .name = "docs/guide.md", .body = "line one intro\nline two setup\nline three zinc router uses GDN recurrence\nline four outro\n" },
        .{ .name = "src/other.txt", .body = "completely unrelated notes\nabout baking bread\n" },
        .{ .name = "../escape.txt", .body = "should never be indexed GDN recurrence\n" },
        .{ .name = "img/logo.png", .body = "\x89PNG\x00\x01\x02GDN recurrence" },
    });

    var chunks: std.ArrayList(Chunk) = .empty;
    try indexZip(a, std.testing.io, zip_bytes, "", .{ .chunk_bytes = 64 }, &chunks);
    const res = try search(a, chunks.items, "GDN recurrence", 3, null);
    try std.testing.expectEqual(Mode.bm25, res.mode);
    try std.testing.expect(res.hits.len >= 1);
    try std.testing.expectEqualStrings("docs/guide.md", res.hits[0].path);
    try std.testing.expect(res.hits[0].start_line <= 3 and res.hits[0].end_line >= 3);
    const cite = try res.hits[0].citation(a);
    try std.testing.expect(std.mem.startsWith(u8, cite, "docs/guide.md:"));
    for (res.hits) |h| {
        try std.testing.expect(std.mem.indexOf(u8, h.path, "escape") == null);
        try std.testing.expect(std.mem.indexOf(u8, h.path, "logo.png") == null);
    }
}

test "rag rejects Windows drive/ADS/device names and bounds failing zip entries" {
    try std.testing.expect(isSafeSubdir("docs/sub"));
    try std.testing.expect(!isSafeSubdir("C:/Windows"));
    try std.testing.expect(!isSafeSubdir("foo:stream"));
    try std.testing.expect(!isSafeSubdir("sub/NUL"));
    try std.testing.expect(!isSafeSubdir("con.txt"));

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const big_body = try a.alloc(u8, 256);
    @memset(big_body, 'x');
    const zip_bytes = try buildTestZip(a, &.{
        .{ .name = "a.txt", .body = big_body },
        .{ .name = "b.txt", .body = big_body },
        .{ .name = "c.txt", .body = "small ok\n" },
    });
    var budget: Budget = .{};
    var chunks: std.ArrayList(Chunk) = .empty;
    // max_file_bytes=64, max_total_bytes=128: two failing oversized entries exhaust the budget
    try indexZipBudget(a, std.testing.io, zip_bytes, "", .{ .max_file_bytes = 64, .max_total_bytes = 128 }, &budget, &chunks);
    try std.testing.expectEqual(@as(usize, 2), budget.entries_tried);
    try std.testing.expectEqual(@as(usize, 0), chunks.items.len);
    try std.testing.expect(budget.truncated);
}

test "rag enforces size budget during PDF extraction and deduplicates/caps query terms" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;

    // craft a tiny valid PDF whose extracted text exceeds the tight 64-byte RAG budget
    const big_text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega";
    const pdf_bytes = try std.fmt.allocPrint(
        a,
        "%PDF-1.4\n" ++
            "4 0 obj << /Type /Catalog /Pages 1 0 R >> endobj\n" ++
            "1 0 obj << /Type /Pages /Kids [2 0 R] /Count 1 >> endobj\n" ++
            "2 0 obj << /Type /Page /Parent 1 0 R /Contents 3 0 R >> endobj\n" ++
            "3 0 obj << /Length {d} >>\nstream\nBT ({s}) Tj ET\nendstream\nendobj\n",
        .{ big_text.len + 12, big_text },
    );

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "big.pdf", .data = pdf_bytes });
    try tmp.dir.writeFile(io, .{ .sub_path = "ok.txt", .data = "small needle\n" });

    var pbuf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const root = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    var budget: Budget = .{};
    var chunks: std.ArrayList(Chunk) = .empty;
    try indexDirSubBudget(a, io, root, "", &.{}, .{ .max_file_bytes = 64, .max_total_bytes = 256 }, &budget, &chunks);
    try std.testing.expect(budget.truncated);
    for (chunks.items) |ch| try std.testing.expect(!std.mem.eql(u8, ch.path, "big.pdf"));

    // direct PDF extraction budget: parses cleanly at 4096B, rejects at 64B
    const pdf_mod = @import("pdf.zig");
    const parsed_pdf = try pdf_mod.textLimited(a, pdf_bytes, 4096);
    try std.testing.expect(std.mem.indexOf(u8, parsed_pdf, "alpha beta") != null);
    try std.testing.expectError(error.TooLarge, pdf_mod.textLimited(a, pdf_bytes, 64));

    // query with 200 repeated/distinct terms stays bounded and deduplicated
    var long_q: std.ArrayList(u8) = .empty;
    for (0..200) |i| try long_q.print(a, "term{d} needle ", .{i});
    var list: std.ArrayList(Chunk) = .empty;
    try chunkLines(a, "ok.txt", "small needle\n", 128, &list);
    const r = try search(a, list.items, long_q.items, 3, null);
    try std.testing.expectEqual(@as(usize, 1), r.hits.len);
}

test "rag indexes local folder, ignores symlinks, and hybrid mode finds semantic matches" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "corpus/sub");
    try tmp.dir.writeFile(io, .{ .sub_path = "corpus/sub/animals.txt", .data = "cat\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "corpus/tools.txt", .data = "zinc zip\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "secret.txt", .data = "cat secret outside corpus\n" });
    if (@import("builtin").os.tag != .windows) {
        tmp.dir.symLink(io, "../secret.txt", "corpus/leak.txt", .{}) catch {};
    }

    var em_dir = std.testing.tmpDir(.{});
    defer em_dir.cleanup();
    try embed.bert.writeSyntheticDir(io, a, em_dir.dir);
    var ebuf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const e_root = ebuf[0..try em_dir.dir.realPath(io, &ebuf)];
    var model = try embed.Model.loadDir(std.testing.allocator, io, e_root, 1);
    defer model.deinit();

    var cbuf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const c_root = try std.fmt.allocPrint(a, "{s}/corpus", .{cbuf[0..try tmp.dir.realPath(io, &cbuf)]});
    var chunks: std.ArrayList(Chunk) = .empty;
    try indexDir(a, io, c_root, &.{}, .{}, &chunks);
    for (chunks.items) |ch| try std.testing.expect(std.mem.indexOf(u8, ch.path, "leak.txt") == null);

    // pure semantic query ("feline") has zero lexical overlap with "cat", yet hybrid ranks sub/animals.txt first
    const res = try search(a, chunks.items, "feline", 2, &model);
    try std.testing.expectEqual(Mode.hybrid, res.mode);
    try std.testing.expect(res.hits.len >= 1);
    try std.testing.expectEqualStrings("sub/animals.txt", res.hits[0].path);
    try std.testing.expectEqual(@as(usize, 1), res.hits[0].start_line);
}

test "chunkLines never splits a UTF-8 character and cites the first real line" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cjk: std.ArrayList(u8) = .empty;
    for (0..100) |_| try cjk.appendSlice(a, "漢字"); // 600 bytes, no newline
    var out: std.ArrayList(Chunk) = .empty;
    try chunkLines(a, "c.txt", cjk.items, 64, &out);
    var total: usize = 0;
    for (out.items) |c| {
        try std.testing.expect(std.unicode.utf8ValidateSlice(c.text));
        total += c.text.len;
    }
    try std.testing.expectEqual(cjk.items.len, total);
    // invalid bytes still make progress
    const bad = try a.alloc(u8, 300);
    @memset(bad, 0x80);
    var out2: std.ArrayList(Chunk) = .empty;
    try chunkLines(a, "b.bin", bad, 64, &out2);
    try std.testing.expect(out2.items.len > 0);

    var out3: std.ArrayList(Chunk) = .empty;
    try chunkLines(a, "l.txt", "\n\n\nfoo\nbar\n", 128, &out3);
    try std.testing.expectEqual(@as(usize, 4), out3.items[0].start_line);
    try std.testing.expectEqual(@as(usize, 5), out3.items[0].end_line);
    var out4: std.ArrayList(Chunk) = .empty;
    try chunkLines(a, "w.txt", "\r\n  \r\nfoo\r\n", 128, &out4);
    try std.testing.expectEqual(@as(usize, 3), out4.items[0].start_line);
}

test "unreadable zip entries do not hide the files after them" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const zb = try buildTestZip(a, &.{
        .{ .name = "b1.txt", .body = "x" }, .{ .name = "b2.txt", .body = "x" },
        .{ .name = "b3.txt", .body = "x" }, .{ .name = "ok.txt", .body = "needle here\n" },
    });
    // break the local headers of the first three entries: z.read fails with NotZip
    var at: usize = 0;
    for (0..3) |_| {
        at = std.mem.indexOfPos(u8, zb, at, "PK\x03\x04").?;
        zb[at] = 'X';
        at += 4;
    }
    var budget: Budget = .{};
    var chunks: std.ArrayList(Chunk) = .empty;
    try indexZipBudget(a, std.testing.io, zb, "", .{ .max_file_bytes = 64, .max_total_bytes = 128 }, &budget, &chunks);
    try std.testing.expectEqual(@as(usize, 1), chunks.items.len);
}

test "hybrid search falls back to BM25 when the embed gate is taken or cancelled" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var em_dir = std.testing.tmpDir(.{});
    defer em_dir.cleanup();
    try embed.bert.writeSyntheticDir(io, a, em_dir.dir);
    var ebuf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const e_root = ebuf[0..try em_dir.dir.realPath(io, &ebuf)];
    var model = try embed.Model.loadDir(std.testing.allocator, io, e_root, 1);
    defer model.deinit();
    var list: std.ArrayList(Chunk) = .empty;
    try chunkLines(a, "a.txt", "cat needle\n", 128, &list);
    {
        try std.testing.expect(embed.tryAcquire());
        defer embed.release();
        const r = try searchCtl(a, list.items, "needle", 3, &model, .{});
        try std.testing.expectEqual(Mode.bm25, r.mode);
        try std.testing.expectEqual(@as(usize, 1), r.hits.len);
    }
    var flag: std.atomic.Value(bool) = .init(true);
    const r = try searchCtl(a, list.items, "needle", 3, &model, .{ .cancel = &flag });
    try std.testing.expectEqual(Mode.bm25, r.mode);
    try std.testing.expectEqual(@as(usize, 1), r.hits.len);
}
