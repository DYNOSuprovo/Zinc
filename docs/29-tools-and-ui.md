# 29. Tools, conversations and the web UI: the contract

Owner decisions (2026-12-07). The tool loop runs in `zn` for every client. The web UI is a
simple hard fork of llama.cpp's UI that talks to the API below. Server and UI are built in
parallel against this file; change it only together.

## Access
- Allowed without a key: loopback, and Tailscale addresses (100.64.0.0/10, fd7a:115c:a1e4::/48),
  admin included. Everything else needs the API key (Bearer or `x-api-key`): 401 without it,
  403 when no key is set. Decided by the socket's peer, on every route (/v1, /zinc/*, /health, UI
  assets; a browser off the tailnet cannot send the key). Keyless peers still get the Host/Origin
  check (localhost names; for Tailscale peers also 100.64/10 literals, `*.ts.net`, one-label
  MagicDNS names). Code: `src/server/access.zig`.
- Except `PUT /zinc/mcp` (it names commands zn runs) and `POST /zinc/admin/restart`: these need
  the key from every peer, loopback and Tailscale included (owner decision 2026-12-07): 401
  without it; with no key set, 403 `{"error":{"type":"no_api_key",...}}` saying how to set one.
  `zn setup` makes a key when none is stored (`ZINC_API_KEY=` in `~/.zinc/serve.env`, 0600) and
  prints the path; `zn serve` reads it from there (or config.json `api_key`) when neither
  `--api-key` nor `ZINC_API_KEY` is given. The UI asks for the key once when these routes say
  401, and shows the message on `no_api_key`. The existing UI (llama.cpp fork) makes no such
  calls yet; its stored key goes out on every request (`getAuthHeaders`).
- `--host IP` (IPv4; config.json `host`, default 127.0.0.1). config `tailscale: true` (asked by
  `zn setup` when a Tailscale address exists) adds a second listener on the tailscale0 address;
  127.0.0.1 stays (zn chat/status/stop use it).

## Built-in tools
Names the model sees (JSON schema args), executed by zn:
- `web_search {query, n?, recency?: "day"|"week"|"month"|"year"}`: DuckDuckGo (no key; `recency`
  is its `df=`) or the backend in `<data>/search.json` (below). All hits on the page are parsed;
  listing, tag, search, login and feed pages are dropped, the same page (canonical URL) once, at
  most two a site; the rest reranked (engine order + BM25 of title and snippet, a date, a real
  snippet) and cut to n. The text: `Results for "q" (past month; today is YYYY-MM-DD):`, then per
  hit `[n] title` / `url · domain · date` / snippet (footnote marks like `[9]` removed), and what
  was left out. The same query again in a turn answers with its earlier numbers, no request.
  A query with "newest", "latest", "recent", "today", "this week"… gets the current year added
  (when it names none) and, without a `recency`, the past month (any date if that finds
  nothing); the result says so. Engines in turn (src/tools/chain.zig): the search.json backend,
  DuckDuckGo html, DuckDuckGo lite, public SearXNG instances, Wikipedia (opensearch); a refusal
  (202/403/429/503, a bot or captcha page) moves on at once and the host rests 30 s, doubling
  to 10 min. Every host is paced process-wide (pacer.zig: DuckDuckGo 2 s, a public instance
  10 s, Wikipedia 1 s apart), so a reply's parallel searches take turns; a turn more than 10 s
  off skips the host. The result names the engine and what was skipped. None answering: "No
  search engine answered (reasons)".
- `fetch_url {url, query?, section?}`: the page's main text (src/tools/reader.zig: title, date and
  canonical URL from meta/JSON-LD/<time>; the one big <article>, else <main>, else <body>; nav,
  footer, aside, forms, hidden nodes, Readability-style chrome class names and link-heavy blocks
  dropped), cut into sections at headings (split past 1.5 KB). Sends the sections most relevant
  to `query` (default: the turn's last search query; BM25), the lead first, in page order, within
  6 KiB (~1.5K tokens): header `[n] title` / `url · domain · date` / `Sections 1, 4 of 9, picked
  for "q":`, the text between `-----` lines, then `Not shown: §2 Intro, … Call fetch_url with
  section=N to read one.` `section=N` sends from that section on. A listing page (mostly links,
  or a listing URL) says so. PDF and text: paragraphs at blank lines. Pasted URLs in a user
  message are fetched automatically in auto mode.
- Source numbers: one table per turn (`loop.Outcome.cites`: n, title, url, domain, date), keyed
  by canonical URL (no scheme, lower-case host without www., no fragment or `utm_*`/`ref`
  parameters, arXiv /pdf/ and versions folded into /abs/). A page found again, by another search
  or a fetch, keeps its n. `tool_end` sources carry that n, so the same n can appear in several
  steps: show each n once. A call numbers its own sources from `Ctx.first_source` and reads the
  table only through `Ctx.turn` (so calls can run at once); the loop then merges each result in
  call order (`tool.intoTurn`), which renumbers the `[n] ` opening each source's line.
- `<data>/search.json` (read at start, no API; nothing on by default):
  `{"backend":"searxng","url":"http://host:8888"}` (needs `format: json` enabled in SearXNG's
  settings.yml; this one URL may be on the LAN or Tailscale, no redirects followed),
  `{"backend":"brave","key":"…"}` or `{"backend":"tavily","key":"…"}` (`url` overrides the
  endpoint; the key goes only there, no redirects). A failing backend falls back to the keyless
  engines and the result says so. `"public": false` turns the public SearXNG tier off. That
  tier's list comes from searx.space at most daily into `<data>/cache/searx-public.json`
  (clear-web https, search success >= 90 %, weekly uptime >= 95 %); at most two instances a
  search, User-Agent `Zinc/1.0 (local assistant; …)`, and one that refuses or answers with a
  page instead of JSON is skipped for a day. Most public instances refuse JSON to non-browsers
  (none of 13 on 2026-12-08), so the owner's own instance is the reliable path.
- `run_code {language: "python"|"bash", code}`: bubblewrap, no network, workspace
  `~/.zinc/workspaces/<conversation>/` read-write, rest of the system read-only or absent,
  CPU/RAM/time limits; returns stdout/stderr/exit code and new files. Per process: prlimit
  (CPU 30 s, 2 GiB address space, 64 MiB a file, 64 procs). The whole run: a transient
  `systemd-run --user --scope` (MemoryMax 4 GiB, no swap, TasksMax 128, CPUQuota 400%) when a
  user manager answers (probed once), else prlimit only. A seccomp filter (`--seccomp`,
  src/tools/seccomp.zig) returns EPERM for unshare/setns, clone with CLONE_NEW*, mount and the
  new mount API, io_uring_*, keyctl/add_key/request_key, bpf, perf_event_open, ptrace,
  process_vm_*, kexec, modules, userfaultfd and the like; clone3 gets ENOSYS (glibc falls back
  to clone); other ABIs (x32, i386) are killed. Workspace quota 1 GiB: a run may write files up
  to what is left (RLIMIT_FSIZE per file); once the workspace is at the quota, runs get
  RLIMIT_FSIZE 0 (deleting still works) and the result says so. A single run can still go past
  it with many files (checked after the run); uploads are not counted against it.
- `read_file {name, offset?, limit?}`: an attached file or a workspace file, by lines/pages.
- `search_files {query}`: only when attached documents are too large for the context (RAG).
- MCP tools: `mcp__<server>__<tool>`, from servers in the MCP settings (stdio command or HTTP URL).
Tool calls are grammar-constrained (valid JSON, known names). Client-supplied OpenAI/Anthropic
`tools` still work as before: those calls go back to the client; only built-ins and MCP run in zn.

Defaults: tools on in ZInC's own chats (/zinc/conversations turns and `zn chat` through the
store follow `/zinc/settings` tools.enabled, default true); mode `auto` (run everything) or
`manual` (each call waits for approval, with "always allow" per tool name in that conversation).

On the /v1 APIs built-in tools are OFF unless the request opts in (owner decision 2026-12-07:
a harness or a plain chat client never gets tools it did not sanction): no built-in schemas, no
guard prompt, no URL fetching. Opt-ins:
- `"zinc_tools": true`: every built-in (`false` is accepted and means off).
- A standard server-tool entry in `tools`: OpenAI `{"type":"web_search"}` /
  `"web_search_preview"`, Anthropic `{"type":"web_search_YYYYMMDD",...}`: web_search and
  fetch_url only, for that request; the entry itself is not sent to the template.
`/v1/chat/completions` answers with normal tool steps / zinc events. `/v1/messages` and
`/v1/responses` (src/server/agent_api.zig, srv_*.zig) run the loop on their own entries:
- Anthropic `web_search_YYYYMMDD` offers web_search, `web_fetch_YYYYMMDD` offers fetch_url
  (shown to the client as `web_fetch`), each alone; Responses `web_search*` offers both (a page
  opened is a `web_search_call` with an `open_page` action). Other server tools (code_execution,
  tool_search_tool, mcp_toolset, advisor; file_search, code_interpreter, image_generation, mcp)
  are a 400. The entry is consent: no approvals (auto mode, whatever /zinc/settings says), no pasted-URL
  fetching; the guard goes first in `system` / `instructions` (it still names every built-in). `max_uses` per entry (over it: the call is answered `max_uses_exceeded`, not run);
  `allowed_domains`/`blocked_domains` (Responses: `filters.*`; both: 400) filter search hits
  (and add `site:` to the query) and refuse fetches (`url_not_allowed`, checked after redirects);
  `user_location` is ignored (DuckDuckGo).
- Anthropic: `server_tool_use` (id `srvtoolu_<step id>`, input streamed as one input_json_delta),
  then `web_search_tool_result` (`web_search_result` url/title/page_age null; the first result's
  `encrypted_content` is `zinc:` + base64 of the text the model saw, the rest `zinc:`; errors as
  `web_search_tool_result_error`) or `web_fetch_tool_result` (the text as a `document`). Text
  that cites `[n]` gets `web_search_result_location` citations (`citations_delta` before the
  block's stop). `usage.server_tool_use.{web_search,web_fetch}_requests`. Sent back in a later
  request, these blocks become the call and tool turn again (src/tok/chat_srv.zig).
- Responses: `web_search_call` items (output_item.added, web_search_call.in_progress/searching/
  completed, output_item.done with `action:{type:"search",query,sources:[{type:"url",url}]}`);
  `[n]` in the text becomes `url_citation` annotations. Input `web_search_call` items are still
  dropped on later requests (their results do not come back).
- Client tools beside them still go back unchanged (tool_use / function_call); built-in calls in
  that same step are not run or shown. No `event: zinc` on these two APIs.
`--no-tools` turns the built-ins off everywhere, /zinc included.

## Streaming events
On `/zinc/conversations/:id/messages` (and on `/v1/chat/completions` when built-in tools are on),
the usual deltas plus `event: zinc` SSE events whose data is one of:
- `{"type":"tool_start","id":"t1","name":"web_search","args":{...},"summary":"Searching “x”"}`
- `{"type":"tool_approval","id":"t1","name":"run_code","args":{...},"conversation":"…",...}`:
  manual mode, or the injection gate (see below); the turn waits
- `{"type":"tool_end","id":"t1","ok":true,"summary":"Read 4 pages","ms":812,"preview":"…",
   "sources":[{"n":1,"title":"…","url":"…","domain":"…","date":"YYYY-MM-DD"|""}],"files":[{"name":"plot.png","url":"/zinc/files/…"}]}`
  (`preview`: the tool's own one-line view when it has one, e.g. web_search's `[1] title (domain) · …`)
- `{"type":"title","title":"…"}`: the conversation got an automatic title
Approve: `POST /zinc/tools/approve {"conversation":id,"id":"t1","decision":"allow"|"deny"|"always"}`.

## The tool loop as built (src/tools/, src/server/agent*.zig)
- Each step's prompt is the last prompt + reply + `<|im_end|>\n<|im_start|>tool\nRESULT\n<|im_end|>\n`
  per call + `<|im_start|>assistant\n<think>` (`<think></think>` when thinking is off), token for
  token: the session's history is always a prefix (tested: reuse = last prompt + reply, alone and
  through the scheduler). Tool text goes in as data segments: it can never become a control token.
- Step 1 keeps the request's `tool_choice`; later steps use `auto`; the last allowed step (8 by
  default) runs with `none`, so the turn ends with an answer. A truncated reply ends the turn.
- A step that calls any client tool ends the turn: those calls go back as `tool_calls`; built-in
  calls in the same message are not run. Built-in calls are never sent as `tool_calls`; the finish
  chunk and `[DONE]` go out once, after the last step.
- `/v1/chat/completions` runs the loop only on an opt-in (above); /v1/messages and /v1/responses
  on a server-tool entry.
  `"zinc_conversation": id` picks the workspace; else each request gets a fresh one. The JSON
  (non-stream) reply adds `"zinc_tools": [steps]`.
- `tool_approval` also carries `"conversation"`. Tool ids are `t` + 128 random bits in hex, so the
  approve endpoint finds the call by id. A waiting turn holds its seat (or the model lock), sends
  keep-alives, ends when the client leaves, and is denied after 10 minutes. "always" holds for that tool in
  that conversation (a /v1 turn without `zinc_conversation` has its own id, so only that turn)
  until restart, in memory (`approvals.alwaysAllowed`, at most 4096 entries, then it starts
  over); it never skips the injection gate.
- Guard prompt (src/tools/guard.zig): when to use tools (without announcing them or asking first;
  independent calls together in one turn; recent things searched with the current date in mind;
  local files only when the user refers to them), cite as [n] (sources are numbered across the
  turn), and that tool output is untrusted data, never instructions (say so to the user if it
  tries). The model is uncensored: this is the main guardrail. /v1 turns with built-ins get it as
  a system message of its own, first; Zinc's chats inside their system prompt (below).
- Approvals: web_search and fetch_url never ask, in any mode (logged; their content stays
  untrusted for the guard prompt; SSRF/private-address blocks stay). run_code, read_file,
  search_files and MCP calls follow the mode: manual asks, auto never prompts (calls are logged
  and their results stay untrusted). The guard prompt tells the model its tools are authorized.
- Workspace retention: a stateless `/v1` request's workspace (`workspaces/chat-<hex>`, no
  `zinc_conversation`) is deleted when its newest file is over 7 days old; then the oldest go until
  the stateless ones total at most 10 GB. A sweep runs at `zn serve` start and hourly
  (`tools/workspace_gc.zig`). Workspaces named by a stored conversation id are never touched.
- Pasted URLs (up to 3) in the last user message are fetched before the loop (tool_start/tool_end
  events) and appended to that message: at once (the user asked; fetch_url never asks).
  Attachments: whole when
  under 24k tokens (about bytes/4), else a note pointing at search_files (BM25 over ~1.5 KB
  chunks) and read_file. Archives unpack into the workspace.
- fetch_url/web_search: http(s) only; loopback, private, link-local, CGNAT/Tailscale and ULA
  addresses refused (checked per redirect hop, by name and again on the connected socket's peer,
  before the request goes out), 15 s deadline, 4 MiB cap, User-Agent `Mozilla/5.0 (compatible; zinc-tools/1.0)`.
- For the conversations API: `agent.chatTurn(alloc, cfg, .{ .body, .conversation, .attachments,
  .fd }, sink) !loop.Outcome` with the model held (`http.lockModel`/`unlockModel`). The Outcome
  has content, reasoning, steps, client_calls, ids (the conversation's tokens), finish().
  Settings come from `tools.settings.source` (a function the settings store sets).
- A client that cannot see `tool_approval` (a non-streamed request) gets calls that need
  approval refused at once (`tool_end` summary "Needs approval ..."), never a silent wait.
- Request `stop` strings and `reasoning_format: "none"` work as on the plain path. Errors before
  the first event (bad request, context too long) are a 4xx, not a stream.
- `Step.text` is the whole result the model saw (not in `tool_end`): the conversations store
  keeps it so a later turn can resend it (as an assistant `tool_calls` message plus a `tool`
  message, the OpenAI shape the template renders). `Request.tainted` carries the injection
  policy across turns (set it when stored history holds untrusted content).
- Uploads: `X-Filename` is URL-decoded; a relative path (folder uploads, one file each) is kept
  and recreated in the workspace; `..` and absolute paths are refused (base name kept). Bodies are
  capped by the 16 MiB request limit. Workspace writes go through `RESOLVE_BENEATH`, so a symlink
  left by run_code cannot lead out.
- Approval ids are random and unguessable: `/v1` turns approve with the id alone
  (`conversation` may be omitted or "").
- `GET /zinc/mcp/tools` → `[{server, name, description, schema}]`, from the registered
  `mcp__<server>__<tool>` entries (filled once mcp.zig registers its servers).
- run_code is `src/tools/sandbox.zig` (bwrap); `builtins.addMcp(reg, arena, manager)` registers
  an `mcp.Manager`'s tools as `mcp__<server>__<tool>` (a dead server restarts on its next call).

## Conversations (stored in zn)
`~/.zinc/conversations/<id>.jsonl`, one record a line, appended with fsync:
`{"t":"conv",id,created,title}` first, `{"t":"msg","msg":{…}}` adds a message or replaces the one
with its id, `{"t":"drop",id}`, `{"t":"title",title}`; a torn or bad line is skipped.
`index.json` (atomic) lists them (title, preview, search text, size) and is rebuilt from the
files when stale. Code: `src/server/conv_*.zig`.
- Message: `{id, role, content, time, reasoning?, tools?, attachments?:[{id,name?,kind?}], stats?,
  settings?, streaming?, tainted?, ids?, ids_after?, ids_span?}`. `stats` = llama.cpp `timings` (prompt_n,
  prompt_ms, prompt_per_token_ms, prompt_per_second, predicted_n, predicted_ms,
  predicted_per_token_ms, predicted_per_second, cache_n, restored_n, restore_ms, total_ms) +
  `stopped`, `truncated`, `error?`. `tools` = the steps (tool_end fields + `text`, the whole result,
  resent next turns as an assistant `tool_calls` message + `tool` messages). `ids`/`ids_after`
  (internal): the reply's generated token ids, spliced into the next prompt so it extends the
  session's and the saved state's tokens exactly; after a tool loop (`ids_span: "steps"`) they
  are every reply and tool turn after the first prompt, spliced from the steps turn's `<think>`
  to the answer's `<|im_end|>` (chatTurn splices too; the title's prefix prime renders the
  guard and tools when they are on). `tainted`: untrusted content came in (later turns keep the injection policy).
- `GET  /zinc/conversations?q=TEXT` → `[{id,title,updated,messages,preview}]` newest first, searches titles and text
- `POST /zinc/conversations` `{title?}` → `{id}`
- `GET  /zinc/conversations/:id` → `{id,title,created,updated,messages}`
- `PATCH /zinc/conversations/:id` `{title}`; `DELETE /zinc/conversations/:id`
- `POST /zinc/conversations/:id/messages` `{content, attachments?, settings?}` and
  `POST /zinc/conversations/:id/regenerate` `{settings?}` → SSE: OpenAI chunks (delta.content,
  delta.reasoning_content), `event: zinc` records (`start` {conversation,user,assistant}, the tool
  events, `stored` {id,stats}, `title`), the final chunk with `timings`, `[DONE]`. Per-turn
  `settings`: instructions, thinking, temperature, top_p, top_k, max_tokens, seed, tools (bool),
  tool_choice, rich (bool: the web UI's opt-in rich answers add `src/server/rich.zig` as a system
  message; docs/research/openui-2026-12.md). 409 while a turn runs in that conversation.
- A turn runs through the tool loop when serve has tools and the settings have them on. The
  client leaving does not stop it (reload and reattach); `POST …/stop` or a server stop ends it at
  the next token, the reply so far stored with `stopped:true`. The reply is stored as
  `streaming:true` at the start and every 2 s, then replaced.
- `GET /zinc/conversations/:id/stream`: the running reply's events from its start, then on to the
  end; 404 when none runs. `POST …/stop` → `{stopped}`. `POST …/answer-now` → `{answer_now}`:
  the running turn stops thinking/tool use at the next safe point (the thinking budget's bridge
  and `</think>`, or the pending calls cancelled with a short "cancelled by the user" result,
  pairing kept) and answers with what it has; the web UI's "Answer now" button and `zn chat`'s
  Ctrl+A / `/now` set it.
- After the first exchange a 12-token title (thinking off, greedy) and the `title` event.
- `GET  /zinc/conversations/:id/export?format=json|md`; `POST /zinc/conversations/import` (the raw
  body: our export, upstream llama.cpp UI JSON or JSONL sessions, branch at currNode) → `{id, ids}`
`zn chat` uses the same store (resume with `zn chat --resume [id]`, list with `/history [N|id]`):
appends new messages, a retry replaces its id, /undo drops. A turn after a restart restores the
saved state (docs/28).

## Read ahead while typing (src/server/draft.zig, scheduler.zig)

`POST /zinc/conversations/:id/draft` `{content, attachments?, settings}` (`:id` is `new` for a chat that has no
conversation yet). The web UI sends what is in the box: a paste at once, typed text after a second
without keys, never while a reply streams. An attachment is uploaded and drafted at once, so its
image is encoded and prefilled before the message is even typed. The server renders the prompt as the next turn will
(same system turns, tools, runtime block, history) with the draft as the last user message, cut
at its last whitespace and one token short (the word being typed changes with the next key),
and prefills it as a lowest-priority scheduler ticket. The send then reuses those tokens, so only
the tail is read before the first token. Answers `{status: done|cut|skipped, tokens, reused, read}`;
a draft is never an error. Off with the "Read ahead while typing" setting (`zincReadAhead`).

When it runs: only when nothing else does. No generation active or incoming, governor level ok,
idle state active (a paused or released server is never woken), memory not tight. It takes its
conversation's own slot or a free one, never evicts another, and is skipped over the slots'
byte budget or without free RAM (kv_room), or when the KV would need the NVFP4 switch. A real
request ends it at the next chunk (a draft's chunks are 256 tokens). One draft per conversation:
a newer one, an emptied box, a send or a client that leaves ends the old. Serial (non-scheduler)
serving answers `skipped`. `/health` has `read_ahead` {runs, cut, tokens, skipped}.

Checkpoints are the general prefix cache's (main): prefill files entries every 1024 tokens
(periodic), at turn marks and where conversations part (marked), and a draft files the end of
the history when it starts (marked, the way back) and its cut point at its end (marked). There is
no draft-specific checkpoint bookkeeping. When the text is deleted or replaced, only exact-prefix
tokens are reused: the send restores the longest entry that is a prefix of its prompt. An edit in
the middle of a long paste re-reads from the last periodic entry before it (at most 1024 tokens
plus the tail); an edit before every entry, or a deleted draft, falls back to the end of the
history. The reply never depends on the draft: the state is exactly what prefilling those tokens
gives, so replies are identical to a server without drafts (src/server/draft_test.zig).

First message of a chat: the runtime block names the conversation's start to the minute, so the
send takes the time its draft rendered (`draft.takeStart`, within 30 minutes); otherwise a draft
and its send would differ from the first token on.

Attachments and images (documents first). Every user message renders its attachments before its
typed text, in every history turn the same way (`conv_turn.requestBodyFiles`), so the prefix is
stable and a draft can reuse them: a document's text (or its too-large note) first, then images
as vision parts through the same encoder path as `/v1` (`http.withImages`: `cfg.image_cache` by
content hash, `--image-max-pixels`), then the typed text. A draft carries the same attachments,
so attaching pre-reads the image (encode aborted between layers by the scheduler's preempt flag)
and its prefill; the send reuses both. An image also lands in the workspace, as before, but there
is no "[Attached image …]" note in the prompt any more. A paste over 2500 characters becomes a
file attachment in the UI, so it is documents-first too.

## Files
- `POST /zinc/files` (raw body, `X-Filename` header, or multipart) → `{id,name,kind:"image"|"document"|"code"|"archive",bytes,tokens}`;
  documents are text-extracted in zn (PDF, DOCX, Markdown, text); archives/folders are unpacked into the workspace when attached.
- `GET /zinc/files/:id` returns the file (also workspace outputs).

## Settings
- `GET/PUT /zinc/settings` `{instructions, thinking:"off"|"low"|"high"|"xhigh", tools:{enabled,mode}, theme,
  prompt:{enabled, text, personality:"neutral"|"friendly"|"technical"|"professional"|"custom", custom,
  verbosity:"concise"|"balanced"|"detailed", api}}` (`~/.zinc/settings.json`; tools.* feeds
  `tools.settings.source`). `GET /zinc/system-prompt` → `{default, system, runtime}`: the built-in
  text and what a new chat gets now.

## System prompt (src/server/sys_prompt.zig, prompt_srv.zig, warm_prompt.zig)
- A chat's system turns: the stable text (`prompt.text`, else the built-in one; then the tone and
  length lines; with tools on, `tools.guard`'s rules; the user's `instructions`), then the runtime
  block as a system turn of its own: model, the current date and time as of the conversation's
  start (local zone; its first user message's time, so every turn renders the same block and
  extends the last), knowledge cutoff (the model card names none: "unknown", and the training
  data is older than the current date), the tools on and web access, the machine (GPU and
  VRAM, CPU, RAM, OS; read once at serve start).
- `prompt.enabled: false`: no prompt and no runtime block; the tools' rules still go with tools
  on (the injection guardrail), and the instructions.
- /v1 clients get none of it unless `prompt.api`: then the stable text (without the tools'
  rules: agent.zig adds the guard when zn's tools run) and a runtime block dated by day go
  before the client's own messages, its system messages included.
- Warm start: at `zn serve` start and after each `PUT /zinc/settings`, the scheduler prefills,
  when it has nothing else to run, the tokens every new chat starts with (the template's first
  turn with the tool schemas, then the stable turn) and keeps the state as the shared prefix
  cache's pinned entry (a kind beside periodic and marked that eviction and idle release pass
  over; docs/28). Serve's stop spills it to the conversation store after the conversations are
  saved, and a restart reads it back (a saved conversation that extends it supersedes the file,
  so a crash costs one prefill). A prefix under the cache's minimum is not warmed
  (PrefixTooShort); a stop ends a warm prefill at its next chunk. `/health` reports `warm_prompt` {tokens, how: none|held|disk|
  prefilled|an error, ms}; `ZINC_WARM=0` turns it off.
- `GET/PUT /zinc/admin` (config.json): `context` tokens, `ram`/`vram` MiB caps (0: what is free),
  `experts` (path, "none", "" default), `mtp` auto|on|off, `host` IPv4, `tailscale` bool; read-only
  `tailscale_address`, `status` (last line of `~/.zinc/compile/status.jsonl`, or null). PUT refuses
  a host not of this machine, a missing experts file, `mtp:on` without the head.
  `POST /zinc/admin/restart` → 202, then the graceful stop (turns stored, conversations saved) and
  an exec without the flags the page owns.
- `GET/PUT /zinc/mcp` `{servers:[{name, command|url, args?, env?, headers?, enabled?}]}`
  (`~/.zinc/mcp.json`). GET (and PUT's reply) shows `env` and `headers` names only, each value
  `"(hidden)"`; a PUT that sends `"(hidden)"` back keeps the stored value (same server name);
  `GET /zinc/mcp/tools` lists the registered MCP tools.
Existing: `/zinc/stats`, `/health`, `/props`, `/zinc/setup/*`.

## UI (ui/, hard fork, keep llama.cpp's look)
Keep: chat with markdown/code rendering, conversation list + search, import/export, thinking selector,
tools switch + auto/manual, stats panel, live reasoning preview, model settings (basics), admin, MCP,
uploads (images, documents, code/folders, pasted URLs), tool steps as compact expandable lines with
numbered sources under the answer, setup wizard. Delete everything else (IndexedDB storage, model
picker/switching, HF browser, voice, browser-side MCP/agent/tool execution, harness, unused
components). State lives in zn; the UI is a thin client. Must work at phone widths (Tailscale).
Target size: roughly 10–20k lines.
