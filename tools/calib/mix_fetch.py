#!/usr/bin/env python3
"""Download the calibration-mix sources (licensed text only) into DIR, with provenance.
usage: mix_fetch.py DIR [--tokens N] [--scale F]
Writes DIR/src.json (one record per file: path, license, url, note). --tokens N (default
131072, the measured winner) scales how much of each source is fetched, so the same tool
reaches 256K/512K tokens: multiplicities below. Resumable: a file already saved is skipped.
Fetched corpora stay out of git (see .gitignore); the in-repo calib/mix is the 40K seed."""
import argparse, json, os, sys, time, urllib.parse, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--tokens", type=int, default=131072)
ap.add_argument("--scale", type=float, default=None, help="fetch multiplier (default: tokens/131072)")
args = ap.parse_args()
SCALE = args.scale if args.scale is not None else max(1.0, args.tokens / 131072)

UA = {"User-Agent": "zinc-calib-fetch/1 (research; no contact)"}
out = args.out
SRC = os.path.join(out, "src.json")
recs = json.load(open(SRC)) if os.path.exists(SRC) else []  # resumable: a file already saved is skipped
have = {r["path"] for r in recs}


def get(url):
    for k in range(4):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
        except Exception as e:
            err = e
            time.sleep(5 + 15 * k)
    raise err


def save(rel, data, lic, url, note=""):
    time.sleep(1)
    p = os.path.join(out, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "wb").write(data if isinstance(data, bytes) else data.encode())
    recs.append({"path": rel, "license": lic, "url": url, "note": note})
    json.dump(recs, open(SRC, "w"), indent=1)


def wiki(lang, title, cat, lic, wiki_name="wikipedia"):
    host = f"{lang}.{wiki_name}.org"
    if any(r["path"].startswith(f"{cat}/{lang}-{wiki_name}-{title.replace(' ', '_').replace('/', '_')}.") for r in recs):
        return
    q = urllib.parse.urlencode({"action": "query", "prop": "extracts|revisions", "explaintext": 1, "rvprop": "ids",
                                "titles": title, "format": "json", "redirects": 1})
    j = json.loads(get(f"https://{host}/w/api.php?{q}"))
    pg = next(iter(j["query"]["pages"].values()))
    rev = pg["revisions"][0]["revid"]
    url = f"https://{host}/w/index.php?title={urllib.parse.quote(title.replace(' ', '_'))}&oldid={rev}"
    save(f"{cat}/{lang}-{wiki_name}-{title.replace(' ', '_').replace('/', '_')}.txt", pg["extract"], lic, url,
         "plain-text extract at this revision")


# encyclopedic prose (Wikipedia, CC BY-SA 4.0)
for t in ["Lighthouse", "Aqueduct (water supply)", "Coffee", "Photosynthesis", "Bering Strait", "Printing press",
          "Honey bee", "Suez Canal", "Medieval cuisine", "Glacier", "Hydroelectricity", "Opera"]:
    wiki("en", t, "enc", "CC BY-SA 4.0")
# more pages as the target grows (same license, same tool)
for t in ["Waterfall", "Volcano", "Library", "Bridge", "Clock", "Theatre", "Museum", "Garden", "Harbour", "Railway"]:
    if SCALE >= 2:
        wiki("en", t, "enc", "CC BY-SA 4.0")
# multilingual (Wikipedia, CC BY-SA 4.0)
for lang, t in [("de", "Leuchtturm"), ("fr", "Aqueduc"), ("es", "Café"), ("zh", "灯塔"), ("ja", "灯台"),
                ("ru", "Маяк"), ("pt", "Café"), ("it", "Acquedotto")]:
    wiki(lang, t, "multi", "CC BY-SA 4.0")
# news-style (Wikinews, CC BY 2.5): newest published articles
q = urllib.parse.urlencode({"action": "query", "list": "categorymembers", "cmtitle": "Category:Published", "cmlimit": 200,
                            "cmsort": "timestamp", "cmdir": "desc", "format": "json"})
mem = json.loads(get(f"https://en.wikinews.org/w/api.php?{q}"))["query"]["categorymembers"]
n = 0
for m in mem:
    if m["ns"] != 0:
        continue
    wiki("en", m["title"], "news", "CC BY 2.5", "wikinews")
    n += 1
    if n == int(8 * SCALE) or n == 40:
        break
# narrative (Project Gutenberg, public domain)
for pg, name in [(1661, "doyle-adventures-of-sherlock-holmes"), (1342, "austen-pride-and-prejudice"),
                 (2701, "melville-moby-dick"), (11, "carroll-alice"),
                 (84, "shelley-frankenstein"), (345, "dracula"), (98, "a-tale-of-two-cities"),
                 (174, "dorian-gray"), (1232, "the-prince"), (2600, "war-and-peace")]:
    if SCALE < 2 and pg not in (1661, 1342, 2701, 11):
        continue
    url = f"https://www.gutenberg.org/cache/epub/{pg}/pg{pg}.txt"
    if f"narr/{name}.txt" in have:
        continue
    save(f"narr/{name}.txt", get(url), "public domain (Project Gutenberg)", url, "full book; excerpted by mix_build")
# code (permissive licences), pinned to the last commit that touched the file
code = [
    ("python", "psf/requests", "src/requests/sessions.py", "Apache-2.0"),
    ("python", "pallets/flask", "src/flask/app.py", "BSD-3-Clause"),
    ("python", "encode/httpx", "httpx/_client.py", "BSD-3-Clause"),
    ("js", "expressjs/express", "lib/response.js", "MIT"),
    ("js", "lodash/lodash", "lodash.js", "MIT"),
    ("ts", "colinhacks/zod", "packages/zod/src/v3/types.ts", "MIT"),
    ("ts", "sindresorhus/p-queue", "source/index.ts", "MIT"),
    ("rust", "BurntSushi/ripgrep", "crates/searcher/src/searcher/mod.rs", "MIT OR Unlicense"),
    ("rust", "tokio-rs/tokio", "tokio/src/sync/mutex.rs", "MIT"),
    ("rust", "BurntSushi/memchr", "src/memmem/mod.rs", "MIT OR Unlicense"),
    ("c", "antirez/kilo", "kilo.c", "BSD-2-Clause"),
    ("c", "antirez/sds", "sds.c", "BSD-2-Clause"),
    ("cpp", "nlohmann/json", "include/nlohmann/json.hpp", "MIT"),
    ("cpp", "fmtlib/fmt", "include/fmt/ranges.h", "MIT"),
    ("go", "gin-gonic/gin", "gin.go", "MIT"),
    ("go", "spf13/cobra", "command.go", "Apache-2.0"),
    ("zig", "ziglang/zig", "lib/std/array_list.zig", "MIT"),
    ("zig", "ziglang/zig", "lib/std/hash_map.zig", "MIT"),
    ("zig", "ziglang/zig", "lib/std/fmt.zig", "MIT"),
    ("zig", "ziglang/zig", "lib/std/json/Scanner.zig", "MIT"),
    ("zig", "ziglang/zig", "lib/std/sort.zig", "MIT"),
    ("shell", "nvm-sh/nvm", "nvm.sh", "MIT"),
    ("shell", "ohmyzsh/ohmyzsh", "tools/install.sh", "MIT"),
    ("sql", "sqlfluff/sqlfluff", "test/fixtures/dialects/postgres/select.sql", "MIT"),
    ("sql", "lerocha/chinook-database", "ChinookDatabase/DataSources/Chinook_PostgreSql.sql", "MIT"),
]
CODE_EXTRA = [
    ("python", "django/django", "django/db/models/base.py", "BSD-3-Clause"),
    ("python", "pandas-dev/pandas", "pandas/core/frame.py", "BSD-3-Clause"),
    ("rust", "serde-rs/json", "src/value/mod.rs", "MIT OR Apache-2.0"),
    ("go", "spf13/viper", "viper.go", "MIT"),
    ("zig", "ziglang/zig", "lib/std/mem.zig", "MIT"),
    ("c", "redis/redis", "src/redis.c", "BSD-3-Clause"),
]
for lang, repo, path, lic in (code if SCALE < 4 else code + CODE_EXTRA):
    if any(r["path"] == f"code/{lang}/{repo.replace('/', '_')}-{os.path.basename(path)}" for r in recs):
        continue
    try:
        ref = json.loads(get(f"https://api.github.com/repos/{repo}/commits?per_page=1&path={urllib.parse.quote(path)}"))[0]["sha"]
        url = f"https://raw.githubusercontent.com/{repo}/{ref}/{path}"
        save(f"code/{lang}/{repo.replace('/', '_')}-{os.path.basename(path)}", get(url), lic, url, f"{repo}@{ref[:12]}")
    except Exception as e:
        print("skip", repo, path, e, file=sys.stderr)


def rows(ds, cfg, split, off, n):
    time.sleep(2)
    q = urllib.parse.urlencode({"dataset": ds, "config": cfg, "split": split, "offset": off, "length": n})
    return [r["row"] for r in json.loads(get(f"https://datasets-server.huggingface.co/rows?{q}"))["rows"]]


# chat: UltraChat 200k (MIT), 100 rows from far into the split, in blocks of 50
chat_blocks = [(30000, 90000)] if SCALE < 2 else [(30000, 90000, 120000, 150000, 3000, 6000)]
for off in chat_blocks:
    save(f"chat/ultrachat-{off}.json", json.dumps(rows("HuggingFaceH4/ultrachat_200k", "default", "train_sft", off, 50)),
         "MIT", "https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k", f"train_sft rows {off}-{off + 49}")
# math: MATH train (MIT) worked solutions; OpenR1-Math (Apache-2.0) with its reasoning traces
for cfg in ["algebra", "number_theory", "counting_and_probability", "geometry", "intermediate_algebra", "precalculus"]:
    save(f"math/hendrycks-{cfg}.json", json.dumps(rows("EleutherAI/hendrycks_math", cfg, "train", 100, 8)), "MIT",
         "https://huggingface.co/datasets/EleutherAI/hendrycks_math", f"{cfg} train rows 100-107")
for off in ((4000,) if SCALE < 2 else (4000, 20000, 60000, 100000)):
    save(f"math/openr1-{off}.json", json.dumps(rows("open-r1/OpenR1-Math-220k", "default", "train", off, 25)), "Apache-2.0",
         "https://huggingface.co/datasets/open-r1/OpenR1-Math-220k", f"default train rows {off}-{off + 24}")
# tools: Glaive function calling v2 (Apache-2.0)
for off in ((60000,) if SCALE < 4 else (60000, 80000, 100000)):
    save(f"tools/glaive-{off}.json", json.dumps(rows("glaiveai/glaive-function-calling-v2", "default", "train", off, 100)),
         "Apache-2.0", "https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2", f"train rows {off}-{off + 99}")
print(len(recs), "files")
