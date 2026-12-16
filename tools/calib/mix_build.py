#!/usr/bin/env python3
"""Build the balanced calibration mix from the files mix_fetch.py downloaded.
usage: mix_build.py SRCDIR TOKENIZER_JSON OUTDIR [--tokens N] [--targets FMT]
Writes OUTDIR/{prose,chat,code,math,tools,multi}.txt, OUTDIR/manifest.tsv (one row per
segment: category, kind, source, license, url, tokens, sha256 of the source file) and
OUTDIR/MANIFEST.md. Each file rotates its sub-types, so any prefix of it is mixed
(zn quant keeps the first tokens of each --text file). --tokens scales the per-file
targets proportionally (default 131072, the measured winner; docs/04). The corpus is
downloaded on demand by mix_fetch.py and not kept in git past the 40K-token seed."""
import argparse, hashlib, json, os, re, sys
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mixfmt import SYS, conv, preamble, call_xml

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("tokjson")
ap.add_argument("out")
ap.add_argument("--tokens", type=int, default=131072)
ap.add_argument("--targets", default="prose:3,chat:3,code:4,math:2,tools:2,multi:1",
                help="category:weight shares of --tokens (comma list)")
args = ap.parse_args()
src, tokjson, out = args.src, args.tokjson, args.out
tk = Tokenizer.from_file(tokjson)
meta = {r["path"]: r for r in json.load(open(os.path.join(src, "src.json")))}
ntok = lambda s: len(tk.encode(s).ids)
weights = dict(kv.split(":") for kv in args.targets.split(","))
wsum = sum(int(w) for w in weights.values())
TARGET = {c: int(args.tokens * int(w) / wsum) for c, w in weights.items()}
rows = []  # (category, kind, source path, license, url, tokens, sha256)
hashes = {}


def sha(p):
    if p not in hashes:
        try:
            hashes[p] = hashlib.sha256(open(os.path.join(src, p), "rb").read()).hexdigest()
        except OSError:
            hashes[p] = ""
    return hashes[p]


def seg(cat, kind, path, text):
    m = meta.get(path, {"license": "", "url": ""})
    rows.append((cat, kind, path, m["license"], m["url"], ntok(text), sha(path)))


def rd(p):
    return open(os.path.join(src, p), encoding="utf8", errors="replace").read()


def chunk(text, target, start=0.0):
    """Paragraph-aligned pieces of about `target` tokens, from `start` (a fraction) of the text on."""
    paras = [p for p in re.split(r"\n\s*\n", text[int(len(text) * start):]) if p.strip()]
    outp, cur, n = [], [], 0
    for p in paras:
        k = ntok(p)
        if k > 2 * target:  # an overlong paragraph: cut by lines
            lines, buf, bn = p.split("\n"), [], 0
            for ln in lines:
                buf.append(ln)
                bn += ntok(ln) + 1
                if bn >= target:
                    outp.append("\n".join(buf))
                    buf, bn = [], 0
            if buf:
                cur.append("\n".join(buf))
                n += bn
            continue
        cur.append(p)
        n += k
        if n >= target:
            outp.append("\n\n".join(cur))
            cur, n = [], 0
    if cur:
        outp.append("\n\n".join(cur))
    return outp


def interleave(streams):
    """Round-robin by relative position, so every prefix holds every stream."""
    items = [(i / len(s), j, x) for j, s in enumerate(streams) for i, x in enumerate(s)]
    return [x for _, _, x in sorted(items, key=lambda t: (t[0], t[1]))]


def fill(pieces, target):
    """Take pieces in order until the token target."""
    got, n = [], 0
    for kind, path, t in pieces:
        k = ntok(t)
        if n + k > target * 1.1 and got:
            continue
        got.append((kind, path, t))
        n += k
        if n >= target:
            break
    return got


def write(cat, pieces, sep="\n\n"):
    pieces = fill(pieces, TARGET[cat])
    for kind, path, t in pieces:
        seg(cat, kind, path, t)
    open(os.path.join(out, cat + ".txt"), "w", encoding="utf8").write(sep.join(t.strip("\n") for _, _, t in pieces) + "\n")


def files(sub):
    d = os.path.join(src, sub)
    return sorted(os.path.join(sub, f) for f in os.listdir(d)) if os.path.isdir(d) else []


def wiki_clean(t):
    t = re.split(r"\n== (?:See also|References|Notes|External links|Further reading|Sources|Bibliography|Footnotes|Citations)[^\n]*==", t)[0]
    t = re.sub(r"\n==+ [^\n]* ==+\n", "\n", t)  # heading lines add nothing
    return t.strip()


def gutenberg_body(t):
    a = t.find("*** START")
    a = t.find("\n", a) if a >= 0 else 0
    b = t.find("*** END")
    return t[a:b if b > 0 else len(t)]


os.makedirs(out, exist_ok=True)

# prose: encyclopedic, narrative, news, rotated
enc = interleave([[("enc", p, c) for c in chunk(wiki_clean(rd(p)), 450)[:2]] for p in files("enc")])
narr = interleave([[("narr", p, c) for c in chunk(gutenberg_body(rd(p)), 450, 0.25 + 0.1 * i)[:3]] for i, p in enumerate(files("narr"))])
news = interleave([[("news", p, c) for c in chunk(wiki_clean(rd(p)), 400)[:2]] for p in files("news")])
write("prose", interleave([enc, narr, news]))

# multilingual: the start of each language's article
write("multi", [("wiki-" + p.split("/")[1][:2], p, chunk(wiki_clean(rd(p)), 250)[0]) for p in files("multi")])

# code: round-robin over languages; the licence header is cut
LANGS = ["python", "js", "ts", "rust", "c", "cpp", "go", "zig", "shell", "sql"]


def strip_header(t):
    t = re.sub(r"\A(\s*(#!.*\n)?)(\s*(/\*.*?\*/|(//[^\n]*\n)+|(#[^\n]*\n)+)\s*)", r"\1", t, count=1, flags=re.S)
    return t


streams = [interleave([[(lang, p, c) for c in chunk(strip_header(rd(p)), 330, 0.2)[:3]] for p in files("code/" + lang)]) for lang in LANGS]
write("code", interleave(streams), sep="\n\n\n")

# chat: UltraChat, multi-turn
chat = []
for p in files("chat"):
    for r in json.load(open(os.path.join(src, p))):
        ms = r["messages"]
        if not (3 <= len(ms) <= 8) or sum(len(m["content"]) for m in ms) > 6000:
            continue
        chat.append(("ultrachat", p, conv(SYS, [(m["role"], m["content"].strip(), "", "") for m in ms])))
write("chat", chat, sep="\n")

# math: worked solutions (MATH) and reasoning traces (OpenR1-Math), as chat turns
math, trace = [], []
for p in files("math"):
    for r in json.load(open(os.path.join(src, p))):
        if "openr1" in p:
            g = [x for x, ok in zip(r["generations"], r["correctness_math_verify"]) if ok and x.count("</think>") == 1]
            if not g or ntok(g[0]) > 3000:
                continue
            th, _, ans = g[0].partition("</think>")
            th = th.replace("<think>", "", 1).strip()
            trace.append(("openr1", p, conv(SYS, [("user", r["problem"].strip(), "", ""), ("assistant", ans.strip(), th, "")])))
        elif ntok(r["solution"]) < 400:
            math.append(("hendrycks-math", p, conv(SYS, [("user", r["problem"].strip(), "", ""), ("assistant", r["solution"].strip(), "", "")])))
write("math", interleave([math, trace[:2]]), sep="\n")


def glaive(r):
    dec, tools, i = json.JSONDecoder(), [], r["system"].find("-\n") + 1
    while True:
        m = re.compile(r"\s*").match(r["system"], i)
        i = m.end()
        if i >= len(r["system"]):
            break
        t, i = dec.raw_decode(r["system"], i)
        tools.append(t)
    turns = []
    for part in re.split(r"\n\n\n(?=USER:|ASSISTANT:|FUNCTION RESPONSE:)", r["chat"].strip()):
        part = part.replace("<|endoftext|>", "").strip()
        role, _, text = part.partition(": ")
        if role == "USER":
            turns.append(("user", text, "", ""))
        elif role == "FUNCTION RESPONSE":
            turns.append(("tool", text, "", ""))
        else:
            if text.startswith("<functioncall>"):
                name = re.search(r'"name":\s*"([^"]+)"', text).group(1)
                a = re.search(r'"arguments":\s*\'(.*)\'\s*\}\s*$', text, re.S)
                turns.append(("assistant", "", "", call_xml(name, json.loads(a.group(1)) if a else {})))
            else:
                turns.append(("assistant", text, "", ""))
    if not tools or not any(t[0] == "user" for t in turns) or not any(t[3] for t in turns):
        return None
    return conv(preamble("You are a helpful assistant.", tools), turns)


tl = []
for gp in files("tools"):
    for r in json.load(open(os.path.join(src, gp))):
        try:
            c = glaive(r)
        except Exception:
            c = None
        if c and ntok(c) < 900:
            tl.append(("glaive", gp, c))
write("tools", tl, sep="\n")

with open(os.path.join(out, "manifest.tsv"), "w") as f:
    f.write("category\tkind\tsource\tlicense\turl\ttokens\tsha256\n")
    for r in rows:
        f.write("\t".join(map(str, r)) + "\n")
tot = {}
for r in rows:
    tot[r[0]] = tot.get(r[0], 0) + r[5]
lics = sorted({r[3] for r in rows if r[3]})
with open(os.path.join(out, "MANIFEST.md"), "w") as f:
    f.write("# Balanced calibration mix\n\n")
    f.write(f"Built by mix_fetch.py + mix_build.py --tokens {args.tokens} "
            f"(targets {args.targets}). Tokens: {sum(tot.values())} "
            f"({', '.join(f'{k} {v}' for k, v in sorted(tot.items()))}).\n")
    f.write(f"Licenses: {'; '.join(lics)}. Per-segment sources, licenses, URLs and "
            "source sha256 in manifest.tsv. Held-out KL sources are not used "
            "(mix_check.py is the 13-gram check).\n")
print(tot, sum(tot.values()))
