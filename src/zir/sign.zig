//! Manifest signatures (docs/23 stage 3): Ed25519 over a context string and the manifest's
//! SHA-256, in a detached `manifest.json.sig`, so the manifest, its hash and the stamp are
//! unchanged. Signature file:
//!   zir-sig 1
//!   key <64 hex: public key>
//!   sig <128 hex: signature>
//! Private key file (`zn zir keygen`, mode 0600, never in the repository):
//!   zir-key 1
//!   seed <64 hex>
const std = @import("std");
const Ed = std.crypto.sign.Ed25519;
const diag = @import("../engine/diag.zig");

pub const sig_name = "manifest.json.sig";
const context = "zinc zir manifest v1\x00";

/// Public keys whose signatures `zn pull` and `zn zir verify` accept.
/// TODO(owner): put the release public key here (`zn zir keygen` prints it). Until then
/// nothing verifies and official pulls need --allow-unsigned. Never a key with a known seed.
pub const trusted = [_][32]u8{
    // the owner's release key (2026-12-10), public half; private: ~/.ssh/zinc_zir_signing on the build machine
    .{ 0xfb, 0xf6, 0xdb, 0x6a, 0x11, 0xe4, 0x9e, 0x5a, 0x76, 0xcf, 0x49, 0x9b, 0x51, 0x6c, 0x13, 0xa9, 0x09, 0xf5, 0xd6, 0xca, 0x72, 0x99, 0xb4, 0x3f, 0x58, 0x74, 0x4a, 0x85, 0xe5, 0x53, 0x6e, 0xbf },
};

pub const Error = error{ Unsigned, BadSignature, UntrustedKey, BadKeyFile };

fn message(manifest: []const u8) [context.len + 32]u8 {
    var m: [context.len + 32]u8 = undefined;
    @memcpy(m[0..context.len], context);
    std.crypto.hash.sha2.Sha256.hash(manifest, m[context.len..][0..32], .{});
    return m;
}

/// The signature file's text for `manifest` (deterministic: no noise).
pub fn sign(a: std.mem.Allocator, kp: Ed.KeyPair, manifest: []const u8) ![]u8 {
    const s = try kp.sign(&message(manifest), null);
    return std.fmt.allocPrint(a, "zir-sig 1\nkey {x}\nsig {x}\n", .{ kp.public_key.toBytes(), s.toBytes() });
}

fn field(text: []const u8, name: []const u8, out: []u8) !void {
    var it = std.mem.tokenizeScalar(u8, text, '\n');
    if (!std.mem.eql(u8, it.next() orelse "", if (out.len == 32 and std.mem.eql(u8, name, "seed")) "zir-key 1" else "zir-sig 1")) return error.BadFormat;
    while (it.next()) |line| {
        if (line.len == name.len + 1 + 2 * out.len and std.mem.startsWith(u8, line, name) and line[name.len] == ' ') {
            _ = std.fmt.hexToBytes(out, line[name.len + 1 ..]) catch return error.BadFormat;
            return;
        }
    }
    return error.BadFormat;
}

/// Check `sig_text` (null: no signature file) over `manifest` against `keys`. Returns the
/// signing key. A present but bad or untrusted signature always fails.
pub fn check(manifest: []const u8, sig_text: ?[]const u8, keys: []const [32]u8) Error![32]u8 {
    const t = sig_text orelse return fail(Error.Unsigned, "the manifest is not signed ({s} is missing)", .{sig_name});
    var pk: [32]u8 = undefined;
    var sb: [64]u8 = undefined;
    field(t, "key", &pk) catch return fail(Error.BadSignature, "{s} is malformed", .{sig_name});
    field(t, "sig", &sb) catch return fail(Error.BadSignature, "{s} is malformed", .{sig_name});
    for (keys) |k| {
        if (!std.mem.eql(u8, &k, &pk)) continue;
        const key = Ed.PublicKey.fromBytes(pk) catch break;
        Ed.Signature.fromBytes(sb).verify(&message(manifest), key) catch break;
        return pk;
    } else return fail(Error.UntrustedKey, "signed by key {x}, which this build does not trust", .{pk});
    return fail(Error.BadSignature, "the signature does not match the manifest", .{});
}

/// The key a signature file names (not checked).
pub fn keyOf(sig_text: []const u8) ?[32]u8 {
    var pk: [32]u8 = undefined;
    field(sig_text, "key", &pk) catch return null;
    return pk;
}

/// Policy for a package: a good trusted signature, or none at all with `allow_unsigned`.
pub fn require(manifest: []const u8, sig_text: ?[]const u8, keys: []const [32]u8, allow_unsigned: bool) Error!?[32]u8 {
    return check(manifest, sig_text, keys) catch |e| {
        if (e == Error.Unsigned and allow_unsigned) return null;
        return e;
    };
}

fn fail(e: Error, comptime fmt: []const u8, args: anytype) Error {
    diag.set(fmt, args);
    return e;
}

pub fn keyText(a: std.mem.Allocator, seed: [32]u8) ![]u8 {
    return std.fmt.allocPrint(a, "zir-key 1\nseed {x}\n", .{seed});
}

pub fn readKey(text: []const u8) Error!Ed.KeyPair {
    var seed: [32]u8 = undefined;
    field(text, "seed", &seed) catch return Error.BadKeyFile;
    return Ed.KeyPair.generateDeterministic(seed) catch Error.BadKeyFile;
}

/// A new key pair in `path` (0600; refuses to overwrite). Returns the public key.
pub fn keygen(io: std.Io, a: std.mem.Allocator, path: []const u8) ![32]u8 {
    var seed: [32]u8 = undefined;
    io.random(&seed);
    defer std.crypto.secureZero(u8, &seed);
    const kp = try Ed.KeyPair.generateDeterministic(seed);
    const text = try keyText(a, seed);
    defer {
        std.crypto.secureZero(u8, text);
        a.free(text);
    }
    const f = try std.Io.Dir.cwd().createFile(io, path, .{ .exclusive = true, .permissions = if (@import("builtin").os.tag == .windows) .default_file else .fromMode(0o600) });
    defer f.close(io);
    errdefer std.Io.Dir.cwd().deleteFile(io, path) catch {}; // a half-written key blocks a retry
    try f.writeStreamingAll(io, text);
    return kp.public_key.toBytes();
}

const tt = std.testing;

test "sign: good, tampered, untrusted, missing and malformed signatures" {
    const a = tt.allocator;
    const kp = try Ed.KeyPair.generateDeterministic(@splat(7));
    const other = try Ed.KeyPair.generateDeterministic(@splat(8));
    const keys = [_][32]u8{kp.public_key.toBytes()};
    const m = "{\"format\":\"zir\"}\n";
    const s = try sign(a, kp, m);
    defer a.free(s);
    try tt.expectEqual(keys[0], try check(m, s, &keys));
    try tt.expectError(Error.BadSignature, check("{\"format\":\"zir\"} \n", s, &keys));
    try tt.expectError(Error.UntrustedKey, check(m, s, &.{other.public_key.toBytes()}));
    try tt.expectError(Error.UntrustedKey, check(m, s, &trusted)); // a test key is never in the release list
    try tt.expectError(Error.Unsigned, check(m, null, &keys));
    try tt.expectEqual(null, try require(m, null, &keys, true));
    try tt.expectError(Error.BadSignature, require("x", s, &keys, true)); // a bad one never passes
    // a signature from another key, under this key's name
    const forged = try sign(a, other, m);
    defer a.free(forged);
    var ob: [64]u8 = undefined;
    var kb: [64]u8 = undefined;
    const swapped = try std.mem.replaceOwned(u8, a, forged, try std.fmt.bufPrint(&ob, "{x}", .{other.public_key.toBytes()}), try std.fmt.bufPrint(&kb, "{x}", .{keys[0]}));
    defer a.free(swapped);
    try tt.expectError(Error.BadSignature, check(m, swapped, &keys));
    try tt.expectError(Error.BadSignature, check(m, "zir-sig 1\nkey 00\n", &keys));
    // key files round trip
    const kt = try keyText(a, @splat(7));
    defer a.free(kt);
    try tt.expectEqual(keys[0], (try readKey(kt)).public_key.toBytes());
    try tt.expectError(Error.BadKeyFile, readKey("zir-key 1\nseed zz\n"));
}
