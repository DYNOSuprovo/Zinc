//! Site icons from pages already fetched (docs/29): the <link rel=icon> in that HTML
//! (else /favicon.ico on its origin), fetched through web.zig like a page, sniffed,
//! and cached one file per domain under <data>/favicons/. Never a third-party service.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const web = @import("web.zig");
const tags = @import("tags.zig");
const cites = @import("cites.zig");
const Domains = @import("domains.zig").Domains;

pub const max_bytes = 64 * 1024;
pub const iconTimeoutMs: u64 = 2_000; // one try, soon: the page must not wait on its icon
pub const ttl_s: i64 = 30 * 24 * 60 * 60;
pub const max_entries_default: usize = 500;

pub fn nowSeconds() i64 {
    var ts: libc.timespec = undefined;
    _ = libc.clock_gettime(.REALTIME, &ts);
    return @as(i64, @intCast(ts.sec)) + @divTrunc(@as(i64, @intCast(ts.nsec)), std.time.ns_per_s);
}

/// The content types an icon may be (canonical: ico is image/x-icon).
/// SVG is never accepted: it is text and can carry script (stored XSS on the
/// same-origin /zinc/favicon route), so no svg is cached or served.
pub fn canonicalType(ct: []const u8) ?[]const u8 {
    var b: [64]u8 = undefined;
    const t = std.mem.trim(u8, std.mem.sliceTo(ct, ';'), " \t");
    if (t.len == 0 or t.len > b.len) return null;
    const l = std.ascii.lowerString(&b, t);
    if (std.mem.eql(u8, l, "image/png")) return "image/png";
    if (std.mem.eql(u8, l, "image/x-icon") or std.mem.eql(u8, l, "image/vnd.microsoft.icon")) return "image/x-icon";
    if (std.mem.eql(u8, l, "image/jpeg")) return "image/jpeg";
    if (std.mem.eql(u8, l, "image/webp")) return "image/webp";
    return null;
}

/// The type the bytes themselves say (a text file named .png is none of these).
pub fn sniff(body: []const u8) ?[]const u8 {
    if (std.mem.startsWith(u8, body, "\x89PNG\r\n\x1a\n")) return "image/png";
    if (body.len >= 3 and body[0] == 0xff and body[1] == 0xd8 and body[2] == 0xff) return "image/jpeg";
    if (body.len >= 4 and body[0] == 0 and body[1] == 0 and body[2] == 1 and body[3] == 0) return "image/x-icon";
    if (body.len >= 12 and std.mem.eql(u8, body[0..4], "RIFF") and std.mem.eql(u8, body[8..12], "WEBP")) return "image/webp";
    return null; // svg (script-capable text) is refused here too: never sniffed as an image
}

/// Lower-case, no www./trailing dot; a strict hostname (labels of [a-z0-9-]).
pub fn normalizeDomain(a: std.mem.Allocator, in: []const u8) !?[]const u8 {
    var d = std.mem.trim(u8, in, " \t");
    if (std.mem.endsWith(u8, d, ".")) d = d[0 .. d.len - 1];
    if (d.len == 0 or d.len > 253) return null;
    var out = try a.alloc(u8, d.len);
    for (d, out) |c, *o| o.* = std.ascii.toLower(c);
    if (std.ascii.startsWithIgnoreCase(out, "www.")) out = out[4..];
    if (out.len == 0 or out.len > 253) return null;
    var it = std.mem.splitScalar(u8, out, '.');
    while (it.next()) |label| {
        if (label.len == 0 or label.len > 63) return null;
        if (label[0] == '-' or label[label.len - 1] == '-') return null;
        for (label) |c| if (!(std.ascii.isAlphanumeric(c) or c == '-')) return null;
    }
    return out;
}

pub const Entry = struct { content_type: []const u8, body: []const u8 };

pub const Cache = struct {
    dir: []const u8,
    io: std.Io,
    max_entries: usize = max_entries_default,

    fn dataPath(c: *const Cache, a: std.mem.Allocator, domain: []const u8) ![]const u8 {
        return std.fmt.allocPrint(a, "{s}/{s}", .{ c.dir, domain });
    }
    fn metaPath(c: *const Cache, a: std.mem.Allocator, domain: []const u8) ![]const u8 {
        return std.fmt.allocPrint(a, "{s}/{s}.meta", .{ c.dir, domain });
    }

    /// The cached icon for `domain` (normalized here), fresh at `now`; null when none/expired/bad.
    pub fn get(c: *const Cache, a: std.mem.Allocator, domain_in: []const u8, now: i64) ?Entry {
        const domain = (normalizeDomain(a, domain_in) catch return null) orelse return null;
        const meta_raw = std.Io.Dir.cwd().readFileAlloc(c.io, c.metaPath(a, domain) catch return null, a, .limited(256)) catch return null;
        const ct, const ts = parseMeta(meta_raw) orelse return null;
        if (now - ts > ttl_s or ts > now + 60) return null;
        const body = std.Io.Dir.cwd().readFileAlloc(c.io, c.dataPath(a, domain) catch return null, a, .limited(max_bytes + 1)) catch return null;
        if (body.len == 0 or body.len > max_bytes) return null;
        const real = sniff(body) orelse return null;
        if (!std.mem.eql(u8, real, ct)) return null;
        return .{ .content_type = ct, .body = body };
    }

    pub fn cachedUrl(c: *const Cache, a: std.mem.Allocator, domain_in: []const u8, now: i64) ?[]const u8 {
        const domain = (normalizeDomain(a, domain_in) catch return null) orelse return null;
        if (c.get(a, domain, now) == null) return null;
        return std.fmt.allocPrint(a, "/zinc/favicon/{s}", .{domain}) catch return null;
    }

    /// Store `body` for `domain` if it sniffs as `ct` (canonicalized); atomic (tmp + rename),
    /// oldest evicted past the cap. Returns false when refused or the write failed.
    pub fn put(c: *const Cache, a: std.mem.Allocator, domain_in: []const u8, ct_in: []const u8, body: []const u8, now: i64) bool {
        const domain = (normalizeDomain(a, domain_in) catch return false) orelse return false;
        const ct = canonicalType(ct_in) orelse return false;
        const real = sniff(body) orelse return false;
        if (!std.mem.eql(u8, real, ct) or body.len == 0 or body.len > max_bytes) return false;
        const cwd = std.Io.Dir.cwd();
        cwd.createDirPath(c.io, c.dir) catch return false;
        c.evict(a, domain) catch {};
        var rnd: [8]u8 = undefined;
        c.io.random(&rnd);
        const suffix = std.fmt.allocPrint(a, ".tmp-{x}", .{rnd}) catch return false;
        const tmp_data = std.fmt.allocPrint(a, "{s}{s}", .{ c.dataPath(a, domain) catch return false, suffix }) catch return false;
        const tmp_meta = std.fmt.allocPrint(a, "{s}{s}", .{ c.metaPath(a, domain) catch return false, suffix }) catch return false;
        writeAtomic(c, a, tmp_data, c.dataPath(a, domain) catch return false, body) orelse return false;
        const meta = std.fmt.allocPrint(a, "{s} {d}\n", .{ ct, now }) catch return false;
        if (writeAtomic(c, a, tmp_meta, c.metaPath(a, domain) catch return false, meta) == null) {
            cwd.deleteFile(c.io, c.dataPath(a, domain) catch return false) catch {};
            return false;
        }
        return true;
    }

    fn writeAtomic(c: *const Cache, a: std.mem.Allocator, tmp: []const u8, dest: []const u8, data: []const u8) ?void {
        const cwd = std.Io.Dir.cwd();
        _ = a;
        cwd.writeFile(c.io, .{ .sub_path = tmp, .data = data }) catch return null;
        cwd.rename(tmp, cwd, dest, c.io) catch {
            cwd.deleteFile(c.io, tmp) catch {};
            return null;
        };
        return {};
    }

    /// Evict oldest entries until a new domain fits under the cap.
    fn evict(c: *const Cache, a: std.mem.Allocator, keep: []const u8) !void {
        const cwd = std.Io.Dir.cwd();
        var dir = cwd.openDir(c.io, c.dir, .{ .iterate = true }) catch return;
        defer dir.close(c.io);
        var names: std.ArrayList([]const u8) = .empty;
        var it = dir.iterate();
        while (try it.next(c.io)) |e| {
            if (e.kind != .file) continue;
            if (std.mem.endsWith(u8, e.name, ".meta") or std.mem.indexOf(u8, e.name, ".tmp-") != null) continue;
            try names.append(a, try a.dupe(u8, e.name));
        }
        var count = names.items.len;
        var fresh = true;
        for (names.items) |n| if (std.mem.eql(u8, n, keep)) {
            fresh = false;
        };
        if (!fresh) return;
        while (count >= c.max_entries and count > 0) {
            var oldest: ?[]const u8 = null;
            var oldest_ts: i64 = std.math.maxInt(i64);
            for (names.items) |n| {
                if (std.mem.eql(u8, n, keep)) continue;
                const raw = cwd.readFileAlloc(c.io, c.metaPath(a, n) catch continue, a, .limited(256)) catch "";
                const ts = if (parseMeta(raw)) |m| m[1] else 0;
                if (ts < oldest_ts) {
                    oldest_ts = ts;
                    oldest = n;
                }
            }
            const victim = oldest orelse break;
            cwd.deleteFile(c.io, c.dataPath(a, victim) catch break) catch {};
            cwd.deleteFile(c.io, c.metaPath(a, victim) catch break) catch {};
            count -= 1;
            var kept: std.ArrayList([]const u8) = .empty;
            for (names.items) |n| if (!std.mem.eql(u8, n, victim)) try kept.append(a, n);
            names = kept;
        }
    }
};

fn parseMeta(raw: []const u8) ?struct { []const u8, i64 } {
    var it = std.mem.tokenizeAny(u8, raw, " \t\r\n");
    const ct = canonicalType(it.next() orelse return null) orelse return null;
    const ts = std.fmt.parseInt(i64, it.next() orelse return null, 10) catch return null;
    return .{ ct, ts };
}

/// The registrable site of a host: the last two labels (three under a few known
/// suffixes); a host with fewer labels is itself. Only the last three dot
/// positions are kept, so any depth is safe. Comparison is case-insensitive.
pub fn registrable(host_in: []const u8) []const u8 {
    const h = std.mem.trim(u8, host_in, "[]");
    if (std.Io.net.IpAddress.parse(h, 0)) |_| return h else |_| {}
    var last3: [3]usize = .{ 0, 0, 0 }; // starts of the last 3 labels after the first
    var n: usize = 0; // dots seen, capped at 3
    for (h, 0..) |c, i| if (c == '.') {
        last3[0] = last3[1];
        last3[1] = last3[2];
        last3[2] = i + 1;
        n = @min(n + 1, 3);
    };
    if (n <= 1) return h;
    const last2 = h[last3[1]..];
    const two_level = [_][]const u8{ "co.uk", "com.au", "co.jp", "com.br", "co.in", "com.cn", "co.nz", "com.tw", "co.kr", "com.mx", "co.za", "uk" };
    for (two_level) |s| if (std.ascii.eqlIgnoreCase(last2, s)) {
        if (n >= 3) return h[last3[0]..];
        return h;
    };
    return last2;
}

fn hostOf(a: std.mem.Allocator, url: []const u8) ?[]const u8 {
    const u = std.Uri.parse(url) catch return null;
    const h = (u.host orelse return null).toRawMaybeAlloc(a) catch return null;
    return std.mem.trim(u8, h, "[]");
}

pub fn sameSite(a: std.mem.Allocator, url_a: []const u8, url_b: []const u8) bool {
    const ha = hostOf(a, url_a) orelse return false;
    const hb = hostOf(a, url_b) orelse return false;
    if (std.ascii.eqlIgnoreCase(ha, hb)) return true;
    return std.ascii.eqlIgnoreCase(registrable(ha), registrable(hb));
}

/// Resolve `href` against `base`; http(s) only, no userinfo, dot segments folded, fragment gone.
pub fn resolveUrl(a: std.mem.Allocator, base: []const u8, href_in: []const u8) ?[]const u8 {
    const href0 = std.mem.trim(u8, href_in, " \t\r\n");
    if (href0.len == 0) return null;
    for (href0) |c| if (c <= ' ' or c == '\\') return null;
    const href = href0[0 .. std.mem.indexOfScalar(u8, href0, '#') orelse href0.len];
    if (href.len == 0) return null;
    const bu = std.Uri.parse(base) catch return null;
    if (!std.mem.eql(u8, bu.scheme, "http") and !std.mem.eql(u8, bu.scheme, "https")) return null;
    // any scheme present must be http(s)
    if (std.mem.indexOfScalar(u8, href, ':')) |colon| {
        const before_slash = std.mem.indexOfAny(u8, href, "/?") orelse href.len;
        if (colon < before_slash and colon > 0) {
            const scheme = href[0..colon];
            var ok = std.ascii.isAlphabetic(scheme[0]);
            for (scheme) |c| ok = ok and (std.ascii.isAlphanumeric(c) or c == '+' or c == '-' or c == '.');
            if (ok and !std.ascii.eqlIgnoreCase(scheme, "http") and !std.ascii.eqlIgnoreCase(scheme, "https")) return null;
            if (ok) return cleanAbsolute(a, href);
        }
    }
    var hb: [512]u8 = undefined;
    const bhost = (bu.host orelse return null).toRaw(&hb) catch return null;
    const bport = bu.port;
    const origin = if (bport) |p| std.fmt.allocPrint(a, "{s}://{s}:{d}", .{ bu.scheme, bhost, p }) catch return null else std.fmt.allocPrint(a, "{s}://{s}", .{ bu.scheme, bhost }) catch return null;
    if (std.mem.startsWith(u8, href, "//")) return cleanAbsolute(a, std.fmt.allocPrint(a, "{s}:{s}", .{ bu.scheme, href }) catch return null);
    const path_end = std.mem.indexOfAny(u8, href, "?") orelse href.len;
    const q = href[path_end..];
    if (href[0] == '/') return std.fmt.allocPrint(a, "{s}{s}{s}", .{ origin, foldPath(a, href[0..path_end]) orelse return null, q }) catch return null;
    var pb: [2048]u8 = undefined;
    const bpath = bu.path.toRaw(&pb) catch return null;
    const dir = if (std.mem.lastIndexOfScalar(u8, bpath, '/')) |i| bpath[0 .. i + 1] else "/";
    const joined = std.fmt.allocPrint(a, "{s}{s}", .{ dir, href[0..path_end] }) catch return null;
    return std.fmt.allocPrint(a, "{s}{s}{s}", .{ origin, foldPath(a, joined) orelse return null, q }) catch return null;
}

fn cleanAbsolute(a: std.mem.Allocator, url: []const u8) ?[]const u8 {
    const u = std.Uri.parse(url) catch return null;
    if (!std.mem.eql(u8, u.scheme, "http") and !std.mem.eql(u8, u.scheme, "https")) return null;
    const after = (std.mem.indexOf(u8, url, "://") orelse return null) + 3;
    const hend = std.mem.indexOfAny(u8, url[after..], "/?") orelse url.len - after;
    if (std.mem.indexOfScalar(u8, url[after..][0..hend], '@') != null) return null;
    var pb: [2048]u8 = undefined;
    const path = u.path.toRaw(&pb) catch return null;
    var hb: [512]u8 = undefined;
    const host = (u.host orelse return null).toRaw(&hb) catch return null;
    if (host.len == 0) return null;
    const origin = if (u.port) |p| std.fmt.allocPrint(a, "{s}://{s}:{d}", .{ u.scheme, host, p }) catch return null else std.fmt.allocPrint(a, "{s}://{s}", .{ u.scheme, host }) catch return null;
    const q = if (std.mem.indexOfScalar(u8, url, '?')) |i| url[i..] else "";
    return std.fmt.allocPrint(a, "{s}{s}{s}", .{ origin, foldPath(a, path) orelse return null, q }) catch return null;
}

fn foldPath(a: std.mem.Allocator, path: []const u8) ?[]const u8 {
    var parts: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitScalar(u8, path, '/');
    while (it.next()) |p| {
        if (p.len == 0 or std.mem.eql(u8, p, ".")) continue;
        if (std.mem.eql(u8, p, "..")) {
            if (parts.items.len > 0) _ = parts.pop();
            continue;
        }
        parts.append(a, p) catch return null;
    }
    const joined = std.mem.join(a, "/", parts.items) catch return null;
    const trailing = path.len > 1 and path[path.len - 1] == '/';
    return std.fmt.allocPrint(a, "/{s}{s}", .{ joined, if (trailing and joined.len > 0) "/" else "" }) catch return null;
}

const Cand = struct { url: []const u8, score: i64 };

/// The best icon link in `html` for a page at `page_url`, resolved and same-site; null if none.
pub fn iconLink(a: std.mem.Allocator, html: []const u8, page_url: []const u8) ?[]const u8 {
    var best: ?Cand = null;
    var it: tags.Iter = .{ .s = html };
    while (it.next()) |t| {
        if (t.is("body")) break;
        if (t.closing or !t.is("link")) continue;
        const rel = t.attr("rel") orelse continue;
        const href = t.attr("href") orelse continue;
        var rank: i64 = -1;
        var tok = std.mem.tokenizeAny(u8, rel, " \t\r\n");
        while (tok.next()) |w| {
            if (std.ascii.eqlIgnoreCase(w, "icon")) rank = if (rank < 0) 0 else @min(rank, 0);
            if (std.ascii.eqlIgnoreCase(w, "apple-touch-icon") or std.ascii.eqlIgnoreCase(w, "apple-touch-icon-precomposed")) rank = if (rank < 0) 100 else @min(rank, 100);
        }
        if (rank < 0) continue;
        const resolved = resolveUrl(a, page_url, href) orelse continue;
        if (!sameSite(a, page_url, resolved)) continue;
        var score = rank;
        if (t.attr("sizes")) |sz| score += sizeScore(sz);
        if (t.attr("type")) |ty| score += typeScore(ty);
        if (best == null or score < best.?.score) best = .{ .url = resolved, .score = score };
    }
    return if (best) |b| b.url else null;
}

fn sizeScore(sz: []const u8) i64 {
    var best: i64 = 40;
    var toks = std.mem.tokenizeAny(u8, sz, " \t\r\n,");
    while (toks.next()) |w| {
        if (std.ascii.eqlIgnoreCase(w, "any")) {
            best = @min(best, 32);
            continue;
        }
        const x = std.mem.indexOfScalar(u8, w, 'x') orelse continue;
        const dim = std.fmt.parseInt(i64, w[0..x], 10) catch continue;
        if (dim < 1 or dim > 4096) continue; // a negative size would win; a huge one overflows
        const s: i64 = if (dim <= 64) dim else 200 + dim;
        best = @min(best, s);
    }
    return best;
}

fn typeScore(ty: []const u8) i64 {
    const ct = canonicalType(ty) orelse return 50;
    if (std.mem.eql(u8, ct, "image/png")) return 0;
    if (std.mem.eql(u8, ct, "image/x-icon")) return 5;
    return 10;
}

/// The /favicon.ico URL on `page_url`'s own origin.
pub fn originFavicon(a: std.mem.Allocator, page_url: []const u8) ?[]const u8 {
    const u = std.Uri.parse(page_url) catch return null;
    var hb: [512]u8 = undefined;
    const host = (u.host orelse return null).toRaw(&hb) catch return null;
    const origin = if (u.port) |p| std.fmt.allocPrint(a, "{s}://{s}:{d}", .{ u.scheme, host, p }) catch return null else std.fmt.allocPrint(a, "{s}://{s}", .{ u.scheme, host }) catch return null;
    return std.fmt.allocPrint(a, "{s}/favicon.ico", .{origin}) catch return null;
}

/// Fetch the page's icon (the best link, else /favicon.ico) and cache it; the icon
/// URL or null. One try, bounded by iconTimeoutMs, so the page's reply waits at most
/// that long for its icon. A failure is silent; a redirect to another site is refused.
pub fn fetchAndCache(c: *const Cache, a: std.mem.Allocator, io: std.Io, page_url: []const u8, html: []const u8, opts: web.Options, domains: ?*const Domains) ?[]const u8 {
    const key = (normalizeDomain(a, cites.domain(page_url)) catch return null) orelse return null;
    if (c.cachedUrl(a, key, nowSeconds())) |u| return u;
    const url = (iconLink(a, html, page_url) orelse originFavicon(a, page_url)) orelse return null;
    var o = opts;
    o.max_bytes = max_bytes;
    o.timeout_ms = iconTimeoutMs;
    o.accept = "image/png,image/x-icon,image/vnd.microsoft.icon,image/jpeg,image/webp;q=0.8,*/*;q=0.3";
    o.post = null;
    o.headers = &.{};
    if (domains) |d| if (!d.allows(url, true)) return null;
    const page = web.get(a, io, url, o) catch return null;
    if (page.status != 200 or page.cut) return null;
    if (!sameSite(a, page_url, page.url)) return null; // redirected to another site
    if (domains) |d| if (!d.allows(page.url, true)) return null;
    const real = sniff(page.body) orelse return null;
    const hdr = canonicalType(page.content_type);
    if (page.content_type.len > 0 and hdr == null and !std.ascii.eqlIgnoreCase(std.mem.trim(u8, std.mem.sliceTo(page.content_type, ';'), " \t"), "application/octet-stream")) return null;
    if (hdr) |h| if (!std.mem.eql(u8, h, real)) return null;
    if (!c.put(a, key, real, page.body, nowSeconds())) return null;
    return std.fmt.allocPrint(a, "/zinc/favicon/{s}", .{key}) catch return null;
}

test "icon link: forms, resolution, same-site only, junk schemes refused" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const page = "https://www.example.com/news/story.html";
    try std.testing.expectEqualStrings("https://www.example.com/favicon.png", (iconLink(a, "<link rel=\"icon\" href=\"/favicon.png\">", page)).?);
    try std.testing.expectEqualStrings("https://www.example.com/news/i.png", (iconLink(a, "<link rel='shortcut icon' href='i.png'>", page)).?);
    try std.testing.expectEqualStrings("https://cdn.example.com/i.svg", (iconLink(a, "<link rel=icon href=//cdn.example.com/i.svg>", page)).?);
    try std.testing.expectEqualStrings("https://static.example.com/a.png", (iconLink(a, "<link rel=\"apple-touch-icon\" href=\"https://static.example.com/a.png\">", page)).?);
    // smallest sensible <=64 wins over a large png and an apple icon
    const many = "<link rel=\"apple-touch-icon\" sizes=\"180x180\" href=\"/apple.png\"><link rel=\"icon\" sizes=\"512x512\" type=\"image/png\" href=\"/big.png\"><link rel=\"icon\" sizes=\"32x32\" href=\"/s.png\"><link rel=\"icon\" sizes=\"16x16\" href=\"/t.png\">";
    try std.testing.expectEqualStrings("https://www.example.com/t.png", (iconLink(a, many, page)).?);
    try std.testing.expect(iconLink(a, "<link rel=\"icon\" href=\"https://other.org/i.png\">", page) == null);
    try std.testing.expect(iconLink(a, "<link rel=\"icon\" href=\"https://example.co.uk/i.png\">", "https://other.co.uk/x") == null);
    try std.testing.expect(iconLink(a, "<link rel=\"icon\" href=\"javascript:alert(1)\">", page) == null);
    try std.testing.expect(iconLink(a, "<link rel=\"icon\" href=\"data:image/png;base64,AAAA\">", page) == null);
    try std.testing.expect(iconLink(a, "<link rel=\"icon\" href=\"https://user@example.com/i.png\">", page) == null);
    try std.testing.expectEqualStrings("https://www.example.com/a/i.png", (iconLink(a, "<link rel=\"icon\" href=\"../a/i.png\">", page)).?);
    try std.testing.expectEqualStrings("https://www.example.com/favicon.ico", (originFavicon(a, page)).?);
    // tools1 #19: junk sizes never win or overflow
    const junk = "<link rel=\"icon\" sizes=\"-5x5\" href=\"/neg.png\"><link rel=\"icon\" sizes=\"9223372036854775807x10\" href=\"/huge.png\"><link rel=\"icon\" sizes=\"16x16\" href=\"/ok.png\">";
    try std.testing.expectEqualStrings("https://www.example.com/ok.png", (iconLink(a, junk, page)).?);
}

test "sniffing refuses text pretending to be an image" {
    try std.testing.expectEqualStrings("image/png", sniff("\x89PNG\r\n\x1a\nrest").?);
    try std.testing.expectEqualStrings("image/x-icon", sniff("\x00\x00\x01\x00rest").?);
    try std.testing.expect(sniff(" <svg xmlns=\"x\"></svg>") == null); // svg refused: script-capable text
    try std.testing.expect(sniff("hello, definitely not a png") == null);
    try std.testing.expect(sniff("<html>a png in name only</html>") == null);
    try std.testing.expectEqualStrings("image/x-icon", canonicalType("image/vnd.microsoft.icon").?);
    try std.testing.expect(canonicalType("text/html") == null);
}

test "favicons: svg sniffed and cached is refused; registrable and icon fetch bound" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // SVG is refused by type, by sniff and by the cache: a script-carrying
    // <svg onload=...> must never be stored or served as an icon.
    try t.expect(canonicalType("image/svg+xml") == null);
    try t.expect(sniff("<svg xmlns=\"x\" onload=\"alert(1)\"></svg>") == null);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(t.io, &buf)];
    var cache: Cache = .{ .dir = try std.fmt.allocPrint(a, "{s}/favicons", .{root}), .io = t.io };
    const svg = "<svg xmlns=\"x\" onload=\"alert(1)\"></svg>";
    try t.expect(!cache.put(a, "evil.com", "image/svg+xml", svg, 1000));
    // an already-cached svg entry (meta + data written by hand, as an older build left)
    // is not served either
    try std.Io.Dir.cwd().createDirPath(t.io, cache.dir);
    try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/evil.com", .{cache.dir}), .data = svg });
    try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/evil.com.meta", .{cache.dir}), .data = "image/svg+xml 1000\n" });
    try t.expect(cache.get(a, "evil.com", 1000) == null);
    // registrable: one dot keeps the host (else every .com is one site), deep hosts
    // do not overflow the dot table, subdomains share the registrable site
    try t.expectEqualStrings("example.com", registrable("example.com"));
    try t.expectEqualStrings("example.com", registrable("cdn.example.com"));
    try t.expectEqualStrings("example.co.uk", registrable("www.example.co.uk"));
    try t.expectEqualStrings("example.com", registrable("a.b.c.d.e.f.g.h.i.j.example.com"));
    try t.expectEqualStrings("example.co.uk", registrable("a.b.example.co.uk"));
    try t.expect(!sameSite(a, "https://example.com/x", "https://tracker.com/i.png"));
    try t.expect(sameSite(a, "https://example.com/x", "https://cdn.example.com/i.png"));
    try t.expect(!sameSite(a, "https://example.com/x", "https://a.b.c.d.e.f.g.h.i.j.other.com/i.png"));
    // the icon fetch is bounded: one constant, 2 s
    try t.expectEqual(@as(u64, 2_000), iconTimeoutMs);
}

test "cache: store, hit, expiry, cap, no tmp left behind" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(t.io, &buf)];
    const dir = try std.fmt.allocPrint(a, "{s}/favicons", .{root});
    var c: Cache = .{ .dir = dir, .io = t.io, .max_entries = 2 };
    const png = "\x89PNG\r\n\x1a\nbody";
    try t.expect(c.put(a, "WWW.Example.COM.", "image/png", png, 1000));
    try t.expectEqualStrings("/zinc/favicon/example.com", (c.cachedUrl(a, "example.com", 1000)).?);
    const hit = c.get(a, "example.com", 2000).?;
    try t.expectEqualStrings("image/png", hit.content_type);
    try t.expectEqualStrings(png, hit.body);
    // a text file named .png is refused; a mismatch is refused
    try t.expect(!c.put(a, "bad.com", "image/png", "text", 1000));
    try t.expect(!c.put(a, "bad.com", "image/jpeg", png, 1000));
    // expiry at 30 days
    try t.expect(c.get(a, "example.com", 1000 + ttl_s + 1) == null);
    // strict domains
    try t.expect((try normalizeDomain(a, "../x")) == null);
    try t.expect((try normalizeDomain(a, "a/b")) == null);
    try t.expect((try normalizeDomain(a, "-bad.com")) == null);
    try t.expect((try normalizeDomain(a, "a..com")) == null);
    // cap: a third domain evicts the oldest
    try t.expect(c.put(a, "b.com", "image/png", png, 1001));
    try t.expect(c.put(a, "c.com", "image/png", png, 1002));
    try t.expect(c.get(a, "example.com", 1003) == null);
    try t.expect(c.get(a, "b.com", 1003) != null and c.get(a, "c.com", 1003) != null);
    // atomic write left no tmp files, and the data file is exactly the bytes
    var d = try std.Io.Dir.cwd().openDir(t.io, dir, .{ .iterate = true });
    defer d.close(t.io);
    var it = d.iterate();
    while (try it.next(t.io)) |e| try t.expect(std.mem.indexOf(u8, e.name, ".tmp-") == null);
    try t.expectEqualStrings(png, try std.Io.Dir.cwd().readFileAlloc(t.io, try std.fmt.allocPrint(a, "{s}/b.com", .{dir}), a, .limited(100)));
}
