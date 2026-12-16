# 34 — Windows (x86_64): CPU and CUDA

`zig build -Dtarget=x86_64-windows --release=fast` makes `zn.exe` (mingw-w64 target, UCRT,
no winpthread DLL). CI cross-builds it on every push; a tag releases
`zn-x86_64-windows-{avx512,v3}.exe` with the chat UI built in. `install.ps1` installs one.
Linux code paths are unchanged: every Windows path sits behind a comptime OS check.

## How it is put together

| Need | Linux | Windows (file) |
|---|---|---|
| libc calls on fds | `std.c` | `sys/pc.zig` picks `sys/win_c.zig`: int fds, a socket is its SOCKET value, else a CRT fd; read/write/close also take a HANDLE |
| sockets | BSD | Winsock (`win_sock.zig`): WSAPoll, `socketpair` as a loopback TCP pair, SO_RCVTIMEO in ms, no inheritance (`WSA_FLAG_NO_HANDLE_INHERIT`) |
| mmap / madvise | `std.posix` | `sys/vmem.zig` + `win_mem.zig`: VirtualAlloc, CreateFileMapping/MapViewOfFile, PrefetchVirtualMemory; DONTNEED zeroes private pages |
| mlock | mlock2 ONFAULT | VirtualLock after raising the working-set minimum, only with `ZINC_MLOCK=1` (no memlock limit to opt in with) |
| memory status | /proc/meminfo | GlobalMemoryStatusEx through `os.macMem()`; pagefile beyond RAM counts as swap |
| PSI trigger | /proc/pressure/memory | low-memory resource notification (`win_mem.waitLow`) |
| cores, L3 groups, pinning | sysfs, sched_setaffinity | GetLogicalProcessorInformationEx, SetThreadGroupAffinity (`win_topo.zig`, `hw_probe_win.c`) |
| Ctrl+C / SIGTERM | sigaction + self-pipe | SetConsoleCtrlHandler; the self-pipe is a socket pair |
| terminal | termios, poll | console modes (VT output, VT input, raw), waits on the console handle (`win_con.zig`) |
| data dir | `~/.zinc` | `%LOCALAPPDATA%\zinc` (`getenv("HOME")` returns `%LOCALAPPDATA%`) |
| GPU driver | libcuda.so.1, libnvidia-ml.so.1 | nvcuda.dll, nvml.dll (`sys/dl.h`, `win_c.dlopen`) |
| file access under a dir | openat2 RESOLVE_BENEATH | component by component without following reparse points (`beneath_win.zig`) |

The hand-written Zen 5 asm is SysV-only and left out; the C AVX-512 kernels take its place.

## Tools

- **run_code is off.** bwrap and seccomp do not exist, and a Job Object alone confines no
  files or network. `zn doctor` says so and the tool answers "no sandbox". An AppContainer
  runner (no file or network access by default, Job Object limits, kill-on-close) is the way
  to turn it on; it needs a real Windows machine to build and check.
- Files, web search and fetch, MCP (stdio and HTTP) work. MCP stdio servers are not
  sandboxed on Linux either.
- Creating a file under the workspace checks for a link and then opens, so a link swapped in
  between is not caught (Linux's openat2 has no such gap).

## Not on Windows yet

- `zn serve` restart in place and `zn setup --web`'s hand-over: no exec, so a restart
  only stops the server and the setup continues in the terminal.
- `zn stop` ends the server with TerminateProcess: no graceful save of conversations.
- Tailscale address detection (no getifaddrs): pass `--host`.
- Paging counters (swap-ins, major faults) read as 0; the governor runs on available RAM and
  the low-memory notification.
- `zn service` (systemd) has no Windows counterpart.

## Tested

- Cross-build, `zig build test` on Linux unchanged, `aarch64-macos` still builds.
- Under Wine 10: `zn --help`, `zn preflight`, `zn doctor`. Wine does not enforce Job Objects,
  large pages or memory notifications, so it proves nothing about those.

Needs a real Windows box: CUDA through nvcuda.dll (the PTX JIT and graphs), large pages and
VirtualLock, processor groups past 64 CPUs, the console raw mode in `zn chat`, Ctrl+C in
`zn serve`, `install.ps1` end to end, and the release binaries.
