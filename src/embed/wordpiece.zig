//! WordPiece tokenizer for BERT, MiniLM, and BGE embedding checkpoints.
//! Loads either HuggingFace `tokenizer.json` or `vocab.txt` (+ optional `tokenizer_config.json`).
const std = @import("std");

pub const Tokenizer = struct {
    arena: std.heap.ArenaAllocator,
    vocab: std.StringHashMapUnmanaged(u32) = .empty,
    unk_id: u32 = 100,
    cls_id: u32 = 101,
    sep_id: u32 = 102,
    pad_id: u32 = 0,
    lowercase: bool = true,
    strip_accents: bool = true,
    continuing_prefix: []const u8 = "##",
    max_chars_per_word: usize = 100,

    pub fn deinit(self: *Tokenizer) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// Load from a directory containing `tokenizer.json` or `vocab.txt`.
    pub fn loadDir(gpa: std.mem.Allocator, io: std.Io, dir_path: []const u8) !Tokenizer {
        var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
        defer dir.close(io);
        if (dir.readFileAlloc(io, "tokenizer.json", gpa, .limited(64 << 20))) |raw| {
            defer gpa.free(raw);
            return fromTokenizerJson(gpa, raw);
        } else |_| {}
        const raw = try dir.readFileAlloc(io, "vocab.txt", gpa, .limited(32 << 20));
        defer gpa.free(raw);
        var lowercase = true;
        if (dir.readFileAlloc(io, "tokenizer_config.json", gpa, .limited(1 << 20))) |cfg| {
            defer gpa.free(cfg);
            if (std.json.parseFromSlice(std.json.Value, gpa, cfg, .{})) |p| {
                defer p.deinit();
                if (p.value == .object) {
                    if (p.value.object.get("do_lower_case")) |v| if (v == .bool) {
                        lowercase = v.bool;
                    };
                }
            } else |_| {}
        } else |_| {}
        return fromVocabTxt(gpa, raw, lowercase);
    }

    pub fn fromTokenizerJson(gpa: std.mem.Allocator, json_bytes: []const u8) !Tokenizer {
        var tok: Tokenizer = .{ .arena = std.heap.ArenaAllocator.init(gpa) };
        errdefer tok.deinit();
        const a = tok.arena.allocator();

        var parsed = try std.json.parseFromSlice(std.json.Value, a, json_bytes, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidTokenizer;
        const root = parsed.value.object;

        if (root.get("normalizer")) |nv| if (nv == .object) {
            if (nv.object.get("lowercase")) |lv| if (lv == .bool) {
                tok.lowercase = lv.bool;
            };
            if (nv.object.get("strip_accents")) |sv| switch (sv) {
                .bool => |b| tok.strip_accents = b,
                .null => tok.strip_accents = tok.lowercase,
                else => {},
            } else {
                tok.strip_accents = tok.lowercase;
            }
        };

        const model_v = root.get("model") orelse return error.InvalidTokenizer;
        if (model_v != .object) return error.InvalidTokenizer;
        const model = model_v.object;

        if (model.get("continuing_subword_prefix")) |pv| if (pv == .string) {
            tok.continuing_prefix = try a.dupe(u8, pv.string);
        };
        if (model.get("max_input_chars_per_word")) |mv| if (mv == .integer and mv.integer > 0) {
            tok.max_chars_per_word = @intCast(@min(mv.integer, 4096));
        };

        const vocab_v = model.get("vocab") orelse return error.InvalidTokenizer;
        if (vocab_v != .object) return error.InvalidTokenizer;
        const max_vocab_entries: usize = 1 << 21;
        if (vocab_v.object.count() > max_vocab_entries) return error.InvalidTokenizer;
        try tok.vocab.ensureTotalCapacity(a, @intCast(vocab_v.object.count()));
        var it = vocab_v.object.iterator();
        while (it.next()) |kv| {
            if (kv.value_ptr.* != .integer) return error.InvalidTokenizer;
            const raw_id = kv.value_ptr.integer;
            if (raw_id < 0 or raw_id > std.math.maxInt(u32)) return error.InvalidTokenizer;
            const id: u32 = @intCast(raw_id);
            try tok.vocab.put(a, try a.dupe(u8, kv.key_ptr.*), id);
        }

        if (root.get("added_tokens")) |av| if (av == .array) {
            for (av.array.items) |item| {
                if (item != .object) continue;
                const content = item.object.get("content") orelse continue;
                const id_v = item.object.get("id") orelse continue;
                if (content != .string or id_v != .integer) return error.InvalidTokenizer;
                if (id_v.integer < 0 or id_v.integer > std.math.maxInt(u32)) return error.InvalidTokenizer;
                try tok.vocab.put(a, try a.dupe(u8, content.string), @intCast(id_v.integer));
            }
        };

        const unk_tok = if (model.get("unk_token")) |u| (if (u == .string) u.string else "[UNK]") else "[UNK]";
        tok.resolveSpecials(unk_tok);
        return tok;
    }

    pub fn fromVocabTxt(gpa: std.mem.Allocator, raw: []const u8, lowercase: bool) !Tokenizer {
        var tok: Tokenizer = .{
            .arena = std.heap.ArenaAllocator.init(gpa),
            .lowercase = lowercase,
            .strip_accents = lowercase,
        };
        errdefer tok.deinit();
        const a = tok.arena.allocator();

        var id: u32 = 0;
        const max_vocab_entries: u32 = 1 << 21;
        var it = std.mem.splitScalar(u8, raw, '\n');
        while (it.next()) |line_raw| {
            const line = std.mem.trimEnd(u8, line_raw, "\r");
            if (line.len == 0 and it.peek() == null) break;
            if (id >= max_vocab_entries) return error.InvalidTokenizer;
            try tok.vocab.put(a, try a.dupe(u8, line), id);
            id += 1;
        }
        tok.resolveSpecials("[UNK]");
        return tok;
    }

    fn resolveSpecials(self: *Tokenizer, unk_tok: []const u8) void {
        if (self.vocab.get(unk_tok)) |id| self.unk_id = id else if (self.vocab.get("[UNK]")) |id| self.unk_id = id else if (self.vocab.get("<unk>")) |id| self.unk_id = id;
        if (self.vocab.get("[CLS]")) |id| self.cls_id = id else if (self.vocab.get("<s>")) |id| self.cls_id = id;
        if (self.vocab.get("[SEP]")) |id| self.sep_id = id else if (self.vocab.get("</s>")) |id| self.sep_id = id;
        if (self.vocab.get("[PAD]")) |id| self.pad_id = id else if (self.vocab.get("<pad>")) |id| self.pad_id = id;
    }

    /// Encode `text` into `[CLS] ... [SEP]` token ids, truncated to at most `max_len`.
    pub fn encode(self: *const Tokenizer, alloc: std.mem.Allocator, text: []const u8, max_len: usize) ![]u32 {
        const cap = @max(max_len, 2);
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(alloc);
        try out.append(alloc, self.cls_id);

        var word_buf: std.ArrayList(u8) = .empty;
        defer word_buf.deinit(alloc);
        var sub_buf: std.ArrayList(u8) = .empty;
        defer sub_buf.deinit(alloc);

        var i: usize = 0;
        while (i < text.len and out.items.len + 1 < cap) {
            const cp_len = std.unicode.utf8ByteSequenceLength(text[i]) catch 1;
            const end = @min(i + cp_len, text.len);
            const cp = std.unicode.utf8Decode(text[i..end]) catch @as(u21, text[i]);
            i = end;

            if (isControl(cp) or isFormat(cp) or (self.strip_accents and isCombiningMark(cp))) continue;
            if (isWhitespace(cp)) {
                try self.flushWord(alloc, &word_buf, &sub_buf, &out, cap - 1);
                continue;
            }
            if (isPunctuation(cp) or isCjk(cp)) {
                try self.flushWord(alloc, &word_buf, &sub_buf, &out, cap - 1);
                if (out.items.len + 1 >= cap) break;
                var enc: [4]u8 = undefined;
                const n = std.unicode.utf8Encode(cp, &enc) catch continue;
                try self.appendWordPiece(alloc, enc[0..n], &sub_buf, &out, cap - 1);
                continue;
            }
            var norm_cp = if (self.lowercase) foldLower(cp) else cp;
            if (self.strip_accents) norm_cp = stripAccent(norm_cp);
            var enc: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(norm_cp, &enc) catch continue;
            try word_buf.appendSlice(alloc, enc[0..n]);
        }
        try self.flushWord(alloc, &word_buf, &sub_buf, &out, cap - 1);
        try out.append(alloc, self.sep_id);
        return out.toOwnedSlice(alloc);
    }

    fn flushWord(self: *const Tokenizer, alloc: std.mem.Allocator, word_buf: *std.ArrayList(u8), sub_buf: *std.ArrayList(u8), out: *std.ArrayList(u32), limit: usize) !void {
        if (word_buf.items.len == 0) return;
        defer word_buf.clearRetainingCapacity();
        if (out.items.len >= limit) return;
        try self.appendWordPiece(alloc, word_buf.items, sub_buf, out, limit);
    }

    fn appendWordPiece(self: *const Tokenizer, alloc: std.mem.Allocator, word: []const u8, sub_buf: *std.ArrayList(u8), out: *std.ArrayList(u32), limit: usize) !void {
        if (out.items.len >= limit) return;
        const cp_count = std.unicode.utf8CountCodepoints(word) catch word.len;
        if (cp_count > self.max_chars_per_word) {
            try out.append(alloc, self.unk_id);
            return;
        }
        if (self.vocab.get(word)) |id| {
            try out.append(alloc, id);
            return;
        }
        var piece_ids: std.ArrayList(u32) = .empty;
        defer piece_ids.deinit(alloc);
        var start: usize = 0;
        var bad = false;
        while (start < word.len) {
            var end = word.len;
            var found: ?u32 = null;
            while (start < end) {
                const candidate = if (start == 0) word[start..end] else blk: {
                    sub_buf.clearRetainingCapacity();
                    try sub_buf.appendSlice(alloc, self.continuing_prefix);
                    try sub_buf.appendSlice(alloc, word[start..end]);
                    break :blk sub_buf.items;
                };
                if (self.vocab.get(candidate)) |id| {
                    found = id;
                    break;
                }
                end = prevUtf8Start(word, end);
            }
            if (found) |id| {
                try piece_ids.append(alloc, id);
                start = end;
            } else {
                bad = true;
                break;
            }
        }
        if (bad or piece_ids.items.len == 0) {
            try out.append(alloc, self.unk_id);
            return;
        }
        const take = @min(piece_ids.items.len, limit - out.items.len);
        try out.appendSlice(alloc, piece_ids.items[0..take]);
    }
};

fn prevUtf8Start(s: []const u8, pos: usize) usize {
    if (pos == 0) return 0;
    var i = pos - 1;
    while (i > 0 and (s[i] & 0xC0) == 0x80) i -= 1;
    return i;
}

fn isWhitespace(cp: u21) bool {
    return cp == ' ' or cp == '\t' or cp == '\n' or cp == '\r' or cp == 0x00A0 or cp == 0x3000;
}

fn isControl(cp: u21) bool {
    if (cp == '\t' or cp == '\n' or cp == '\r') return false;
    return cp == 0 or cp == 0xFFFD or cp < 0x20 or (cp >= 0x7F and cp <= 0x9F);
}

fn isFormat(cp: u21) bool {
    return cp == 0x00AD or (cp >= 0x200B and cp <= 0x200F) or (cp >= 0x202A and cp <= 0x202E) or
        (cp >= 0x2060 and cp <= 0x206F) or cp == 0xFEFF;
}

fn isCombiningMark(cp: u21) bool {
    return (cp >= 0x0300 and cp <= 0x036F) or (cp >= 0x1AB0 and cp <= 0x1AFF) or
        (cp >= 0x1DC0 and cp <= 0x1DFF) or (cp >= 0x20D0 and cp <= 0x20FF) or
        (cp >= 0xFE20 and cp <= 0xFE2F);
}

fn isPunctuation(cp: u21) bool {
    if ((cp >= 33 and cp <= 47) or (cp >= 58 and cp <= 64) or (cp >= 91 and cp <= 96) or (cp >= 123 and cp <= 126)) return true;
    // Unicode general punctuation, CJK symbols/punctuation, fullwidth punctuation
    return (cp >= 0x2010 and cp <= 0x2027) or (cp >= 0x2030 and cp <= 0x205E) or
        (cp >= 0x3001 and cp <= 0x303F) or (cp >= 0xFF01 and cp <= 0xFF0F) or
        (cp >= 0xFF1A and cp <= 0xFF20) or (cp >= 0xFF3B and cp <= 0xFF40) or
        (cp >= 0xFF5B and cp <= 0xFF65) or cp == 0x00A1 or cp == 0x00AB or cp == 0x00BB or cp == 0x00BF;
}

fn isCjk(cp: u21) bool {
    return (cp >= 0x4E00 and cp <= 0x9FFF) or
        (cp >= 0x3400 and cp <= 0x4DBF) or
        (cp >= 0x20000 and cp <= 0x2A6DF) or
        (cp >= 0x2A700 and cp <= 0x2B73F) or
        (cp >= 0x2B740 and cp <= 0x2B81F) or
        (cp >= 0x2B820 and cp <= 0x2CEAF) or
        (cp >= 0xF900 and cp <= 0xFAFF) or
        (cp >= 0x2F800 and cp <= 0x2FA1F);
}

fn foldLower(cp: u21) u21 {
    if (cp >= 'A' and cp <= 'Z') return cp + 32;
    if (cp >= 0x00C0 and cp <= 0x00D6) return cp + 32;
    if (cp >= 0x00D8 and cp <= 0x00DE) return cp + 32;
    if (cp >= 0x0100 and cp <= 0x012E and (cp & 1) == 0) return cp + 1;
    if (cp >= 0x0132 and cp <= 0x0136 and (cp & 1) == 0) return cp + 1;
    if (cp >= 0x0139 and cp <= 0x0147 and (cp & 1) == 1) return cp + 1;
    if (cp >= 0x014A and cp <= 0x0176 and (cp & 1) == 0) return cp + 1;
    if (cp == 0x0178) return 0x00FF;
    if (cp >= 0x0179 and cp <= 0x017D and (cp & 1) == 1) return cp + 1;
    if (cp >= 0x0391 and cp <= 0x03AB and cp != 0x03A2) return cp + 32;
    if (cp >= 0x0410 and cp <= 0x042F) return cp + 32;
    return cp;
}

fn stripAccent(cp: u21) u21 {
    return switch (cp) {
        0x00C0...0x00C5 => 'A',
        0x00C7 => 'C',
        0x00C8...0x00CB => 'E',
        0x00CC...0x00CF => 'I',
        0x00D1 => 'N',
        0x00D2...0x00D6, 0x00D8 => 'O',
        0x00D9...0x00DC => 'U',
        0x00DD => 'Y',
        0x00E0...0x00E5 => 'a',
        0x00E7 => 'c',
        0x00E8...0x00EB => 'e',
        0x00EC...0x00EF => 'i',
        0x00F1 => 'n',
        0x00F2...0x00F6, 0x00F8 => 'o',
        0x00F9...0x00FC => 'u',
        0x00FD, 0x00FF => 'y',
        0x0100...0x0105 => if ((cp & 1) == 0) 'A' else 'a',
        0x0106...0x010D => if ((cp & 1) == 0) 'C' else 'c',
        0x0112...0x011B => if ((cp & 1) == 0) 'E' else 'e',
        0x0128...0x012F => if ((cp & 1) == 0) 'I' else 'i',
        0x0143, 0x0145, 0x0147 => 'N',
        0x0144, 0x0146, 0x0148 => 'n',
        0x014C...0x0151 => if ((cp & 1) == 0) 'O' else 'o',
        0x015A, 0x015C, 0x015E, 0x0160 => 'S',
        0x015B, 0x015D, 0x015F, 0x0161 => 's',
        0x0168...0x0173 => if ((cp & 1) == 0) 'U' else 'u',
        0x0179, 0x017B, 0x017D => 'Z',
        0x017A, 0x017C, 0x017E => 'z',
        else => cp,
    };
}

test "wordpiece encodes subwords, punctuation, and truncates cleanly" {
    const a = std.testing.allocator;
    const json =
        \\{
        \\  "normalizer": {"lowercase": true},
        \\  "model": {
        \\    "unk_token": "[UNK]",
        \\    "continuing_subword_prefix": "##",
        \\    "vocab": {
        \\      "[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3,
        \\      "hello": 4, "world": 5, "play": 6, "##ing": 7, "!": 8, ",": 9
        \\    }
        \\  }
        \\}
    ;
    var tok = try Tokenizer.fromTokenizerJson(a, json);
    defer tok.deinit();

    const ids = try tok.encode(a, "Hello, playing world!", 32);
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 2, 4, 9, 6, 7, 5, 8, 3 }, ids);

    const short = try tok.encode(a, "Hello, playing world!", 4);
    defer a.free(short);
    try std.testing.expectEqualSlices(u32, &.{ 2, 4, 9, 3 }, short);

    const unk = try tok.encode(a, "unknownword", 16);
    defer a.free(unk);
    try std.testing.expectEqualSlices(u32, &.{ 2, 1, 3 }, unk);
}

test "wordpiece loads vocab.txt" {
    const a = std.testing.allocator;
    var tok = try Tokenizer.fromVocabTxt(a, "[PAD]\n[UNK]\n[CLS]\n[SEP]\nzig\n##lang\n", true);
    defer tok.deinit();
    const ids = try tok.encode(a, "ZigLang", 16);
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 2, 4, 5, 3 }, ids);
}

test "wordpiece strips accents, format chars, and splits CJK and Unicode punctuation" {
    const a = std.testing.allocator;
    var tok = try Tokenizer.fromVocabTxt(a, "[PAD]\n[UNK]\n[CLS]\n[SEP]\ncafe\nresume\n\xe6\x97\xa5\n\xe6\x9c\xac\n\xe2\x80\x9c\n\xe2\x80\x9d\n", true);
    defer tok.deinit();
    // "“Café”\u200b résumé 日本"
    const ids = try tok.encode(a, "\xe2\x80\x9cCaf\xc3\xa9\xe2\x80\x9d\xe2\x80\x8b r\xc3\xa9sum\xc3\xa9 \xe6\x97\xa5\xe6\x9c\xac", 32);
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 2, 8, 4, 9, 5, 6, 7, 3 }, ids);
}

test "wordpiece rejects overflowing or negative vocab ids" {
    const a = std.testing.allocator;
    const overflow_vocab =
        \\{"model":{"vocab":{"[UNK]":1,"bad":4294967296}}}
    ;
    try std.testing.expectError(error.InvalidTokenizer, Tokenizer.fromTokenizerJson(a, overflow_vocab));

    const neg_vocab =
        \\{"model":{"vocab":{"[UNK]":1,"bad":-5}}}
    ;
    try std.testing.expectError(error.InvalidTokenizer, Tokenizer.fromTokenizerJson(a, neg_vocab));

    const overflow_added =
        \\{"model":{"vocab":{"[UNK]":1}},"added_tokens":[{"content":"[X]","id":5000000000}]}
    ;
    try std.testing.expectError(error.InvalidTokenizer, Tokenizer.fromTokenizerJson(a, overflow_added));
}
