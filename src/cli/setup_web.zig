//! `zn setup --web [--port N]`: the chat UI's setup wizard, on a server with no model yet.
//! It runs the same steps as `zn setup` and, when done, restarts itself as `zn serve`.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const config = @import("../config.zig");
const http = @import("../server/http.zig");
const ui_embed = @import("../server/ui_embed.zig");
const setup_web = @import("../server/setup_web.zig");

pub fn run(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    var port: u16 = 8080;
    for (args, 0..) |a, i| {
        if (std.mem.eql(u8, a, "--port") and i + 1 < args.len) port = std.fmt.parseInt(u16, args[i + 1], 10) catch port else if (std.mem.startsWith(u8, a, "-")) return @import("cli_io.zig").badFlag(out, "setup --web", a, "usage: zn setup --web [--port N]\n");
    }
    const home = std.mem.span(libc.getenv("HOME") orelse "/tmp");
    const data_dir = try std.fmt.allocPrint(arena, "{s}/{s}", .{ home, config.dataDirName(io, home) });
    try setup_web.configure(arena, io, data_dir, port);

    const bundle: ?*const ui_embed.Bundle = if (ui_embed.embedded.entries.len > 0) &ui_embed.embedded else null;
    const ui_path = try std.fmt.allocPrint(arena, "{s}/ui", .{data_dir});
    const ui_dir: ?std.Io.Dir = if (bundle != null) null else std.Io.Dir.cwd().openDir(io, ui_path, .{}) catch null;
    if (bundle == null and ui_dir == null) {
        try out.print("zn setup --web: this zn has no chat UI built in and {s} is missing; use `zn setup`\n", .{ui_path});
        return 1;
    }
    const url = try std.fmt.allocPrint(arena, "http://127.0.0.1:{d}/", .{port});
    try out.print("zn setup: open {s} to set up in the browser (Ctrl-C stops)\n", .{url});
    try out.flush();
    // best effort: a desktop opens the page; a server without one just prints the URL
    if (std.process.spawn(io, .{ .argv = &.{ "xdg-open", url }, .stdin = .ignore, .stdout = .ignore, .stderr = .ignore })) |child| {
        _ = child;
    } else |_| {}
    _ = try http.serve(gpa, .{ .port = port, .io = io, .ui_bundle = bundle, .ui_dir = ui_dir }, out);
    return 0;
}
