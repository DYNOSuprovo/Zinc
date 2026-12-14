//! An upload's kind and its text: PDF, DOCX, HTML, Markdown/text/code as they are.
const std = @import("std");
const pdf = @import("pdf.zig");
const html = @import("html.zig");
const zipr = @import("zipr.zig");

pub const Kind = enum { image, document, code, archive };

const images = [_][]const u8{ ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp" };
const archives = [_][]const u8{ ".zip", ".tar", ".tgz", ".tar.gz" };
const docs = [_][]const u8{ ".pdf", ".docx", ".md", ".markdown", ".txt", ".rst", ".html", ".htm", ".csv", ".log", ".org", ".tex" };

fn endsWithAny(name: []const u8, list: []const []const u8) bool {
    for (list) |e| if (std.ascii.endsWithIgnoreCase(name, e)) return true;
    return false;
}

pub fn kindOf(name: []const u8) Kind {
    if (endsWithAny(name, &images)) return .image;
    if (endsWithAny(name, &archives)) return .archive;
    if (endsWithAny(name, &docs)) return .document;
    return .code;
}

/// The text of a document or code file ("" for images and archives). `path` (the stored
/// file) lets a PDF fall back to pdftotext.
pub fn text(a: std.mem.Allocator, io: ?std.Io, name: []const u8, data: []const u8, path: ?[]const u8) ![]const u8 {
    switch (kindOf(name)) {
        .image, .archive => return "",
        else => {},
    }
    if (std.ascii.endsWithIgnoreCase(name, ".pdf") or std.mem.startsWith(u8, data, "%PDF")) {
        const t = pdf.text(a, data) catch "";
        if (readable(t)) return t;
        if (io != null and path != null) if (pdftotext(a, io.?, path.?)) |x| return x else |_| {};
        return t;
    }
    if (std.ascii.endsWithIgnoreCase(name, ".docx")) return docx(a, data);
    if (std.ascii.endsWithIgnoreCase(name, ".html") or std.ascii.endsWithIgnoreCase(name, ".htm")) return html.text(a, data);
    return utf8(a, data);
}

/// Bounded text extraction for RAG and untrusted files: never inflates PDF/DOCX streams or
/// returns extracted text beyond `limit` bytes.
pub fn textLimited(a: std.mem.Allocator, io: ?std.Io, name: []const u8, data: []const u8, path: ?[]const u8, limit: usize) ![]const u8 {
    switch (kindOf(name)) {
        .image, .archive => return "",
        else => {},
    }
    if (std.ascii.endsWithIgnoreCase(name, ".pdf") or std.mem.startsWith(u8, data, "%PDF")) {
        const t = try pdf.textLimited(a, data, limit);
        if (readable(t)) return t;
        if (io != null and path != null) if (pdftotextLimited(a, io.?, path.?, limit)) |x| return x else |_| {};
        return t;
    }
    if (std.ascii.endsWithIgnoreCase(name, ".docx")) {
        const t = try docxLimited(a, data, limit);
        if (t.len > limit) return error.TooLarge;
        return t;
    }
    if (std.ascii.endsWithIgnoreCase(name, ".html") or std.ascii.endsWithIgnoreCase(name, ".htm")) {
        const t = try html.text(a, data);
        if (t.len > limit) return error.TooLarge;
        return t;
    }
    const t = try utf8(a, data);
    if (t.len > limit) return error.TooLarge;
    return t;
}

/// Mostly letters and spaces: the extractor understood the file.
fn readable(t: []const u8) bool {
    if (t.len < 16) return false;
    var good: usize = 0;
    for (t) |c| good += @intFromBool(std.ascii.isAlphanumeric(c) or c == ' ' or c == '\n' or c >= 0x80);
    return good * 10 >= t.len * 8;
}

fn pdftotext(a: std.mem.Allocator, io: std.Io, path: []const u8) ![]const u8 {
    return pdftotextLimited(a, io, path, 64 << 20);
}

fn pdftotextLimited(a: std.mem.Allocator, io: std.Io, path: []const u8, limit: usize) ![]const u8 {
    const r = try std.process.run(a, io, .{ .argv = &.{ "pdftotext", "-layout", path, "-" }, .stdout_limit = .limited(limit), .stderr_limit = .limited(1 << 16) });
    if (r.term != .exited or r.term.exited != 0) return error.PdftotextFailed;
    return r.stdout;
}

/// Bad bytes become U+FFFD.
pub fn utf8(a: std.mem.Allocator, data: []const u8) ![]const u8 {
    if (std.unicode.utf8ValidateSlice(data)) return data;
    return std.fmt.allocPrint(a, "{f}", .{std.unicode.fmtUtf8(data)});
}

/// word/document.xml's runs: paragraphs as lines, tabs and breaks kept.
pub fn docx(a: std.mem.Allocator, data: []const u8) ![]const u8 {
    return docxLimited(a, data, 64 << 20);
}

pub fn docxLimited(a: std.mem.Allocator, data: []const u8, limit: usize) ![]const u8 {
    const z = try zipr.Zip.open(a, data);
    const x = try z.read(a, z.find("word/document.xml") orelse return error.NotDocx, limit);
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (std.mem.indexOfScalarPos(u8, x, i, '<')) |lt| {
        const gt = std.mem.indexOfScalarPos(u8, x, lt, '>') orelse break;
        const tag = x[lt + 1 .. gt];
        i = gt + 1;
        if (std.mem.startsWith(u8, tag, "w:t") and (tag.len == 3 or tag[3] == ' ' or tag[3] == '>')) {
            if (tag[tag.len - 1] == '/') continue;
            const end = std.mem.indexOfPos(u8, x, i, "</w:t>") orelse break;
            try html.entities(a, x[i..end], &out);
            i = end + 6;
        } else if (std.mem.eql(u8, tag, "/w:p")) {
            try out.append(a, '\n');
        } else if (std.mem.startsWith(u8, tag, "w:tab")) {
            try out.append(a, '\t');
        } else if (std.mem.startsWith(u8, tag, "w:br") or std.mem.startsWith(u8, tag, "w:cr")) {
            try out.append(a, '\n');
        }
    }
    return out.items;
}

test "kinds by name" {
    try std.testing.expectEqual(Kind.image, kindOf("a.PNG"));
    try std.testing.expectEqual(Kind.archive, kindOf("x.tar.gz"));
    try std.testing.expectEqual(Kind.document, kindOf("r.pdf"));
    try std.testing.expectEqual(Kind.code, kindOf("main.zig"));
}

test "docx paragraphs and entities" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const t = try text(arena.allocator(), null, "r.docx", @embedFile("testdata/sample.docx"), null);
    try std.testing.expectEqualStrings("Title & more\nSecond\tpara\n", t);
    const u = try text(arena.allocator(), null, "x.txt", "ok \xff", null);
    try std.testing.expectEqualStrings("ok \u{fffd}", u);
}
