//! allowed_domains / blocked_domains of a server-tool entry (Anthropic's rules): a domain
//! covers its subdomains, a path matches what starts with it (`*` in the path: anything),
//! web fetch matches on the domain alone (an entry with a path never matches it).
const std = @import("std");

pub const Domains = struct {
    allowed: []const []const u8 = &.{},
    blocked: []const []const u8 = &.{},

    pub fn empty(d: Domains) bool {
        return d.allowed.len == 0 and d.blocked.len == 0;
    }

    /// Whether `url` may be shown (search) or fetched (fetch).
    pub fn allows(d: Domains, url: []const u8, fetch: bool) bool {
        for (d.blocked) |e| if (matches(e, url, fetch)) return false;
        if (d.allowed.len == 0) return true;
        for (d.allowed) |e| if (matches(e, url, fetch)) return true;
        return false;
    }

    /// The query with site: operators, so the engine returns pages we may show (one
    /// allowed domain; several are left to the filter).
    pub fn query(d: Domains, a: std.mem.Allocator, q: []const u8) ![]const u8 {
        var out: std.ArrayList(u8) = .empty;
        try out.appendSlice(a, q);
        if (d.allowed.len == 1) try out.print(a, " site:{s}", .{host(d.allowed[0])});
        for (d.blocked) |e| try out.print(a, " -site:{s}", .{host(e)});
        return out.items;
    }
};

fn host(entry: []const u8) []const u8 {
    return entry[0 .. std.mem.indexOfScalar(u8, entry, '/') orelse entry.len];
}

/// A valid entry: no scheme, no wildcard, port, userinfo, query or bracket in the domain, ASCII.
pub fn valid(entry: []const u8) bool {
    const h = host(entry);
    if (h.len == 0 or std.mem.indexOf(u8, entry, "://") != null or std.mem.indexOfAny(u8, h, "*:@?#[]\\") != null) return false;
    for (entry) |ch| if (ch <= ' ' or ch >= 0x7f) return false;
    return true;
}

fn matches(entry: []const u8, url: []const u8, fetch: bool) bool {
    const u = std.Uri.parse(url) catch return false;
    var hb: [256]u8 = undefined;
    const h = std.mem.trimEnd(u8, (u.host orelse return false).toRaw(&hb) catch return false, "."); // "bad.com." is bad.com
    const eh = host(entry);
    const ec = std.mem.trimEnd(u8, eh, ".");
    const host_ok = std.ascii.eqlIgnoreCase(h, ec) or (h.len > ec.len and h[h.len - ec.len - 1] == '.' and std.ascii.eqlIgnoreCase(h[h.len - ec.len ..], ec));
    if (!host_ok) return false;
    if (eh.len == entry.len) return true;
    if (fetch) return false;
    var pb: [2048]u8 = undefined;
    const path = u.path.toRaw(&pb) catch return false;
    return glob(entry[eh.len..], path);
}

/// `pat` matches a prefix of `s`; `*` matches any run.
fn glob(pat: []const u8, s: []const u8) bool {
    if (pat.len == 0) return true;
    if (pat[0] == '*') {
        var i: usize = 0;
        while (i <= s.len) : (i += 1) if (glob(pat[1..], s[i..])) return true;
        return false;
    }
    return s.len > 0 and s[0] == pat[0] and glob(pat[1..], s[1..]);
}

test "domains: subdomains, paths, wildcards, fetch on the domain alone" {
    const d: Domains = .{ .allowed = &.{ "example.com", "docs.python.org", "blog.org/posts/*/2025" } };
    try std.testing.expect(d.allows("https://example.com/x", false));
    try std.testing.expect(d.allows("https://docs.example.com/", true));
    try std.testing.expect(!d.allows("https://python.org/", false));
    try std.testing.expect(!d.allows("https://notexample.com/", false));
    try std.testing.expect(d.allows("https://blog.org/posts/a/2025/x", false));
    try std.testing.expect(!d.allows("https://blog.org/posts/a/2025/x", true));
    const b: Domains = .{ .blocked = &.{"bad.com"} };
    try std.testing.expect(!b.allows("http://www.bad.com/", true) and b.allows("http://good.com/", true));
    // tools1 #4 #15: a rooted host is the same host; an entry that could never match is refused
    try std.testing.expect(!b.allows("https://bad.com./page", true) and !b.allows("https://www.bad.com./", false));
    try std.testing.expect(!valid("bad.com:443") and !valid("u@bad.com") and !valid("bad.com?x") and valid("a.org/x?y"));
    try std.testing.expect(valid("example.com/*/articles") and !valid("*.example.com") and !valid("https://a.com"));
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    try std.testing.expectEqualStrings("zig", try d.query(arena.allocator(), "zig"));
    try std.testing.expectEqualStrings("zig site:a.org", try (Domains{ .allowed = &.{"a.org/x"} }).query(arena.allocator(), "zig"));
    try std.testing.expectEqualStrings("zig -site:bad.com", try b.query(arena.allocator(), "zig"));
}
