# Saved conversations and notifications

## Resume instantly

`zn serve` saves a conversation's end-of-prompt state (KV pages in their codec, index keys,
GDN state, PLE history and ring, its tokens) to `~/.zinc/cache/conv/` when:

- it has had no request for `--conv-idle MIN` minutes (default 5; checked by the scheduler
  when it has nothing to run),
- its slot is evicted,
- the server stops on SIGINT/SIGTERM (`src/sys/shutdown.zig`). Streams end at their next
  token and queued requests get 503; once the connections have drained (at most 1.5 s)
  the scheduler and the memory governor stop, then each open conversation is saved.
  Saves start and write only until 4 s after the signal: one cut short leaves no file
  and the log says how many were not saved. The watchdog forces the exit at 5 s, and a
  second signal at once (exit 130).

`zn chat` saves its conversation at exit.

A file is named `<hash of its tokens>-<count>.conv`. Any later prompt that extends a saved
one (web UI, `zn chat` after `/load`, agents, after a restart) restores the longest match
instead of prefilling. That happens when the match holds at least 256 more tokens than
what is in memory. Saving a longer state of the same conversation deletes the shorter
file. `--conv-budget GB` (default: 10% of the free space on the disk holding the cache, within 2 and 20 GB, re-read at each save; 0 turns it off) keeps the newest files. A restore
refreshes its file's mtime, so this works on `noatime` mounts. Conversations under 2048
tokens are not saved, because each file carries about 66 MB of fixed state.

A file is refused if any of these fail:

- magic and format version
- variant: the model fingerprint, the experts file and the PLE codec
- KV codec (the hash is also seeded with it) and K row size. A restore looks for both
  codecs (kv_room may have switched the conversation to NVFP4); the state takes the file's
- layer count
- every length, checked against the model before anything is read
- exact size
- its tokens equal the prompt's

States with images, or with f32 KV, are not saved. The directory is made uncompressed
(`chattr +m`, btrfs) and files are read in 8 MiB sequential calls, straight into fresh KV
pages.

Code: `src/engine/conv_file.zig` (format), `src/engine/conv_store.zig` (names, lookup,
budget), `Session.saveConv`/`convRestore`, `Slots.saveIdle`/`saveAll`, `shutdown.overdue`.

### Restore against re-prefill

`zig build bench-conv --release=fast` uses synthetic files in the real model's shapes:

- BF16 is 21.3 KB a token. NVFP4 is 6.9 KB a token, 3.1x smaller.
- Both carry 66 MB of fixed state.
- Files are on NVMe btrfs. "Cold" means dropped from the page cache first.
- Re-prefill is extrapolated from the 245 tok/s measured at 8K. Real prefill at 128K is
  slower, so the gap there is wider.

| tokens | BF16 MiB | cold s | warm s | NVFP4 MiB | cold s | warm s | re-prefill s |
|-------:|---------:|-------:|-------:|----------:|-------:|-------:|-------------:|
|   8192 |      232 |  0.060 |  0.041 |       117 |  0.025 |  0.013 |           33 |
|  32768 |      742 |  0.182 |  0.132 |       282 |  0.070 |  0.045 |          134 |
| 131072 |     2782 |  0.634 |  0.449 |       942 |  0.256 |  0.180 |          535 |

Reads run at about 4 GB/s. The machine was shared with other jobs and its RAM was under
pressure. One run of 128K BF16 took 5.2 s cold and 9.1 s warm while that was so.

A restore needs the prompt to extend the saved one exactly. That holds for the chat
template, with thinking on or off (`src/tok/chat_resume_test.zig`).

## Notifications

`zn chat` sends a desktop notification when a reply, prefill included, took more than
10 s. It uses `notify-send` on a desktop session (DISPLAY or WAYLAND_DISPLAY set), else
the terminal's OSC 777 (foot, rxvt) or OSC 9, wrapped for tmux. Text is passed after `--`,
with control bytes and `;` removed. Code: `src/cli/chat/notify.zig`.

### For the web UI (ui/ fork)

The server needs nothing more from the browser. OpenAI chat replies carry `timings`. Both
non-streamed replies and the streamed timings chunk sent with `timings_per_token` or
`stream_options.include_usage` include:

- `prompt_n`, `cache_n`, `prompt_ms`, `predicted_n`, `predicted_ms` (llama.cpp's)
- `restored_n`, `restore_ms`: of `cache_n`, the tokens read back from a saved
  conversation, and the time that took
- `total_ms`: from request in to reply done

The UI notifies when a reply that took over 10 s finishes while the tab is hidden: opt-in
with "Notify when a reply is ready" in the model settings, which asks the browser for
permission (`ui/apps/chat/src/lib/components/app/zinc/zinc-notify.ts`).

`restored_n > 0` can be shown as "resumed from disk in `restore_ms` ms". `/health` also
reports `conv_saves` and `conv_loads`.

## Prefix checkpoints, content lookup and spill

The shared prefix cache (`src/engine/prefix_cache.zig`) is the one mechanism for reusing
any prefix; read-ahead while typing uses it through `Session.share` too.

- **Checkpoints.** Any prefill leaves an entry (GDN state copy plus KV page-table forks)
  every `every` tokens, 1024 by default (`ZINC_PREFIX_EVERY=N`, 0 off), and every 4096 past
  8192 tokens (`ZINC_PREFIX_WIDE=N` moves that point, 0 keeps `every` throughout; each entry
  ends a prefill slice, and each slice streams every expert once), at absolute positions,
  so the same prefix leaves the same entries in every conversation and a cold run chunks
  exactly like a resumed one. An edit, regeneration or branch restores the longest entry
  that is a prefix of the new prompt: the nearest checkpoint at or before the first changed
  token. Entries also stay at the system-turn ends (the older marks).
- **Lookup by content.** `Cache.match` hashes the prompt's prefixes once (FNV, extendable)
  against the entries' keys, so it does not matter which slot, session or API made an entry:
  chat, messages, responses and conversations all tokenize to the same ids. Coding agents
  that resend the same system prompt and tool list hit it from the second request on. The
  minimum entry is 64 tokens (a fork costs a copy of the recurrent state, about 10 ms,
  against about 64 tokens of prefill).
- **Eviction.** Past the byte budget (KV pages counted once, tracked incrementally):
  unrestored periodic entries go first, then unrestored marked ones, then restored ones,
  each by least recent use. A periodic entry is not made when four of it would not fit
  (lite mode, `--ram`). The pinned entry (serve's warmed system prompt, docs/29) is never
  evicted nor freed by the idle release; serve's stop spills it.
- **Spill.** An evicted entry goes to the conversation store (same file format, same
  budget, LRU by mtime) when reading it back is estimated to beat prefill:
  `tokens / prefill_tps > 1.25 * bytes / disk_bps`, both figures running averages of what
  was measured. Spilled files keep the shorter files of the same tokens (an edit resumes
  from them); a later saved conversation that extends them supersedes them. A restore
  (`Session.convRestore`) applies the same test to the tokens it would gain. Idle for
  `--conv-idle` minutes, the scheduler spills the whole cache and frees its RAM.
- **Budget.** The default `--conv-budget` is 10% of the free space where `~/.zinc/cache`
  lives, within 2 to 20 GB, recomputed at each save; the startup line logs it. The spill
  shares this one budget with saved conversations.
- **Stats.** `/health` `prefix_cache`: entries, bytes, budget, hits, puts, evictions,
  spilled, misses, and `reuse` by source (`slot`, `shared`, `disk`) with hits and tokens.
  The request log line ends with `from slot|shared|disk` when a prefix was reused.

## Compaction (Zinc's own conversations)

A stored conversation (web UI, `/zinc/conversations`) that reaches the trigger is compacted instead
of refused. API clients that send their own history are not touched (that is later work, on request
only). Code: `src/server/compact*.zig`; the design is in the main session's notes.

- **Trigger.** `--compact-at N` tokens (default 131072, provisional until the needle sweep gives a
  measured knee; `/health` says `provisional`; 0 turns it off), never past 80% of the context
  (`--ctx`). `/health` `context`: `limit`, `compact_at`, `compactions`, `failed`, `blocked`,
  `tokens_saved`; `/v1/models` has `context_length`.
- **The log is never rewritten.** A compaction is one record (`{"t":"compact",rec}`) in the
  conversation's `.jsonl`: the id of the last message it covers, the summary text, token counts.
  The model sees `[start][summary as a user message][messages after the covered one]`; a rewind is
  a `{"t":"uncompact"}` record, and the next prompt is the earlier one token for token.
- **Start identical.** The system prompt, tools and the opening of the first turn render the same
  before and after (checked with the real prompts; a compaction that changes them is not applied),
  so the prefix cache keeps hitting there. The summary text has no times or counters: the same span
  gives the same bytes.
- **Cut.** Only before a user message, so an assistant message and its tool calls and results never
  part; the newest two turns (`keep`) and about 20K tokens (`tail`) stay word for word. The
  rendered messages are checked for call/result pairing before a compaction is stored.
- **Summary.** Written by the same model in idle time: the conversation up to the cut as the
  prompt (so the cache hits) plus an instruction, decoded under a JSON schema (four arrays of short
  lines: goal, progress, decisions, next). Code writes the rest: every user request (verbatim, old
  ones cut), the file ledger (read/changed per file, stale flags, from the stored tool steps), the
  todo list (a `plan`/`TodoWrite`-style call), the open errors. Headings are fixed by code.
- **Checks.** Each model-written line is dropped when a path, a backticked name or a number of 3
  digits or more in it is not in the covered text. More than half dropped: written again once,
  then not applied. The result must be smaller and under 70% of the trigger. A failed compaction
  leaves the conversation as it is (it continues if it fits, else it is refused as before) and is
  not tried again until the prompt grows 10%.
- **When.** At 60% of the trigger, after a reply and once the client has its reply (the stream
  is ended with a FIN, the model lock is still held), the summary is written ahead; it gives way
  as soon as a request waits (`http.model_waiters`). At the trigger the swap happens at a turn
  boundary, and the prefix cache is warmed with the new prompt before the next message. A message
  that finds the prompt over the trigger compacts first (events `compacting`, `compacted`).
- **Not built.** Shrinking old tool outputs: `compact.shrinkOutputs` is the hook, off and a no-op.
  `zn chat` keeps its own history over `/v1` and is not compacted. A single long turn (one user
  message, then a long tool loop) is not compacted mid-turn; tool-loop compaction is later work.
- **Eval.** `zn eval --compaction N`: N scripted coding sessions with planted facts, compacted and
  probed with the summary and tail (B) and with the whole history (A); files by code, facts by
  substring. Code: `src/eval/compaction.zig`; in-process on the tiny model in `compact_eval_test.zig`.
