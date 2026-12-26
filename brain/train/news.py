"""news.py — the EXTERNAL knowledge source for the learning loop.

The brain's weights are frozen at training time: everything it knows came
from the static corpus. This module is the missing first box in the loop —

    external source -> fetch + clean -> VERIFY -> training buffer -> finetune

— pulling live, dated news from the web (Google News RSS, no API key) and
feeding ONLY cross-verified items into the experience buffer the pipeline
fine-tunes on, so each retrain can teach the brain things it did not know
before.

Verification — the honest part:
  * a story is kept ONLY when >= min_sources DISTINCT outlets report it —
    exact headline matches, or headlines sharing >= 60% of their significant
    words (outlets rewrite wires). That is corroborated reporting, not proof
    of truth: news is inherently uncertain. Every harvested answer is dated
    and names its sources, so the brain never presents stale reporting as
    current.
  * no model is involved: nothing the brain itself said is ever used to
    verify news. The source is outside the model, like the memory and code
    oracles.

Commands (wired into the CLI):
  python -m brain news fetch              fetch + verify, print, write nothing
  python -m brain news harvest            fetch + verify -> experience buffer
  python -m brain news memory             (re)build data/memory_news.pt from the log
  python -m brain news log                show what was harvested and when
"""

import argparse
import email.utils
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from brain.train.selflearn import EXPERIENCE_PATH, append_experience

DEFAULT_CONFIG = {
    "topics": ["artificial intelligence", "space exploration",
               "climate change", "global economy", "health research"],
    "max_per_topic": 25,
    "min_sources": 2,
    "max_harvest": 10,
    "language": "en",
    "timeout_s": 20,
}
NEWS_LOG = "data/news_log.json"        # audit: every verified story harvested
MEMORY_OUT = "data/memory_news.pt"     # the news memory brain (chat-time recall)
MEMORY_SRC = "data/memory_wiki.pt"     # source model to clone (pretrained weights)
LOG_CAP = 1000
MEMORY_CAP = 200                       # latest N log entries go into the memory

_RSS = ("https://news.google.com/rss/search?q={q}&hl={lang}&gl=US"
        "&ceid=US:{lang}")
_STRIP_SUFFIX = re.compile(r"\s+-\s+([A-Za-z0-9 &.'-]{1,40})$")
_NORM = re.compile(r"[^a-z0-9]+")
_STOP = frozenset("the a an and or but in on at to for of with as by from "
                  "is are was were be been it its their this that has have "
                  "had says said report reports new first more after over "
                  "under amid up down out off".split())


# ------------------------------------------------------------ config / log
def load_config(path):
    cfg = dict(DEFAULT_CONFIG)
    if os.path.exists(path):
        try:
            cfg.update(json.load(open(path, encoding="utf-8")))
        except Exception as exc:
            print(f"news: could not read {path}: {exc}")
    return cfg


def read_log(path=NEWS_LOG):
    if not os.path.exists(path):
        return []
    try:
        return json.load(open(path, encoding="utf-8"))
    except Exception:
        return []


def write_log(log, path=NEWS_LOG):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    json.dump(log[-LOG_CAP:], open(path, "w", encoding="utf-8"), indent=1)


# ------------------------------------------------------------ fetch / clean
def clean_title(title):
    """Google News titles often carry a trailing ' - Outlet'. Strip the
    suffix when it looks like an outlet name (short, no sentence end)."""
    title = re.sub(r"\s+", " ", title).strip()
    m = _STRIP_SUFFIX.search(title)
    if m and len(m.group(1)) <= 40:
        title = title[:m.start()].strip()
    return title


def parse_date(s):
    try:
        dt = email.utils.parsedate_to_datetime(s.strip())
        return dt.strftime("%Y-%m-%d")
    except Exception:
        return ""


def fetch_topic(topic, lang="en", max_items=25, timeout=20):
    """One topic -> raw items: {'topic', 'title', 'source', 'date'}."""
    url = _RSS.format(q=urllib.parse.quote(topic), lang=lang)
    root = ET.fromstring(_get(url, timeout))
    items = []
    for it in root.iter("item"):
        title = clean_title((it.findtext("title") or "").strip())
        source = (it.findtext("source") or "").strip()
        if not title or not source:
            continue
        items.append({"topic": topic, "title": title, "source": source,
                      "date": parse_date(it.findtext("pubDate") or "")})
        if len(items) >= max_items:
            break
    return items


def _get(url, timeout, retries=2):
    """GET with a retry on 429 (Google News rate-limits rapid hits)."""
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < retries:
                time.sleep(3 * (attempt + 1))
                continue
            raise
    raise urllib.error.HTTPError(url, 429, "too many requests", None, None)


def fetch_all(topics, lang="en", max_per_topic=25, timeout=20):
    items = []
    for t in topics:
        try:
            items.extend(fetch_topic(t, lang, max_per_topic, timeout))
        except Exception as exc:
            print(f"news: fetch failed for {t!r}: {exc}")
        time.sleep(2)          # politeness: don't hammer the RSS endpoint
    return items


def norm(text):
    """Case/punctuation-insensitive key for dedupe and corroboration."""
    return _NORM.sub("", text.lower())


# ------------------------------------------------------------- verification
def content_words(title):
    """Significant words of a headline — the fuzzy corroboration key."""
    return {w for w in _NORM.split(title.lower()) if len(w) >= 4
            and w not in _STOP}


def _overlap(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def cross_verify(items, min_sources=2):
    """The news oracle — corroboration by DISTINCT outlets, two tiers:
      1. exact: identical normalized headlines (wire stories reprinted
         verbatim) always corroborate;
      2. fuzzy: headlines sharing >= 60% of their significant content words
         (and >= 4 words) count as the same story — outlets rewrite wires.
    A story is kept ONLY when its cluster has >= min_sources distinct
    outlets. That is corroborated reporting, not proof of truth. Returns
    story dicts: {'topic', 'title', 'date', 'sources': [...]}."""
    exact = {}
    for it in items:
        key = norm(it["title"])
        if len(key) < 12:                       # too short to be a headline
            continue
        exact.setdefault(key, [])
        exact[key].append(it)

    clusters = []                               # {"words", "items"}
    for group in exact.values():
        words = content_words(group[0]["title"])
        for cl in clusters:
            if _overlap(cl["words"], words) >= 0.6 \
                    and len(cl["words"] & words) >= 4:
                cl["items"].extend(group)
                cl["words"] |= words
                break
        else:
            clusters.append({"words": words, "items": list(group)})

    stories = []
    for cl in clusters:
        by_src = {}
        for it in cl["items"]:
            by_src.setdefault(it["source"], it)
        if len(by_src) < min_sources:
            continue
        srcs = sorted(by_src.values(), key=lambda i: i["source"])
        stories.append({
            "topic": srcs[0]["topic"],
            "title": srcs[0]["title"],
            "date": max(s["date"] for s in srcs),
            "sources": [s["source"] for s in srcs],
        })
    return stories


# -------------------------------------------------------------- harvest
def fact_text(story):
    """The dated, attributed fact — what the brain learns to say. Includes
    the topic and 'news' so memory recall finds it by BM25."""
    srcs = ", ".join(story["sources"])
    return (f"Latest news on {story['topic']}: as of {story['date']}, "
            f"{story['title']} — reported by {srcs}.")


def make_block(story):
    return (f"Q: What is the latest news about {story['topic']}?\n"
            f"A: {fact_text(story)}\n\n")


def harvest(cfg_path="configs/news.json", max_harvest=None,
            log_path=NEWS_LOG):
    """Fetch -> verify -> append verified stories to the experience buffer.
    Returns the number of new Q/A pairs appended (0 offline / unverified).
    Never touches the model and never fails the caller (loop) on network
    errors."""
    cfg = load_config(cfg_path)
    items = fetch_all(cfg["topics"], cfg["language"],
                      cfg["max_per_topic"], cfg["timeout_s"])
    stories = cross_verify(items, cfg["min_sources"])
    if max_harvest:
        stories = stories[:max_harvest]
    if not stories:
        print(f"news: {len(items)} raw items, none cross-verified by "
              f"{cfg['min_sources']}+ outlets (offline or no corroboration)")
        return 0

    blocks = [make_block(s) for s in stories]
    added = append_experience(blocks)
    log = read_log(log_path)
    seen_blocks = {e["block"] for e in log}
    for s in stories:
        block = make_block(s)
        if block in seen_blocks:
            continue                        # already logged this story
        seen_blocks.add(block)
        log.append({"ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "date": s["date"], "topic": s["topic"],
                    "headline": s["title"], "sources": s["sources"],
                    "block": block})
    write_log(log, log_path)
    print(f"news: {len(items)} raw items -> {len(stories)} cross-verified "
          f"stories, {added} new Q/A pairs -> {EXPERIENCE_PATH}")
    for s in stories:
        print(f"  [{s['date']}] {s['title']} "
              f"({', '.join(s['sources'])})")
    return added


# --------------------------------------------------------------- memory
def build_memory(cfg_path="configs/news.json"):
    """(Re)build data/memory_news.pt: a news memory brain cloned from the
    pretrained wiki memory's model, seeded with the verified news log. Chat
    can consult it (--memory data/memory_news.pt) for 'latest news' recall
    without mixing news into the Wikipedia fact oracle."""
    from brain.model.memory_brain import MemoryBrain

    log = read_log()
    if not log:
        print(f"news memory: nothing harvested yet — run "
              f"'python -m brain news harvest' first")
        return 1
    if not os.path.exists(MEMORY_SRC):
        print(f"news memory: source {MEMORY_SRC} missing — cannot clone "
              f"its pretrained model")
        return 1

    wiki = MemoryBrain.load(MEMORY_SRC)
    m = wiki.model.cfg
    mem = MemoryBrain.new(wiki.tok, n_layer=m.n_layer, n_head=m.n_head,
                          n_embd=m.n_embd, block_size=m.block_size)
    mem.model.load_state_dict(wiki.model.state_dict())
    mem.model.eval()

    for e in log[-MEMORY_CAP:]:
        story = {"topic": e["topic"], "title": e["headline"],
                 "date": e["date"], "sources": e["sources"]}
        mem.learn(fact_text(story), steps=5)     # store + a few grad steps
    mem.save(MEMORY_OUT)
    print(f"news memory: {len(mem)} facts -> {MEMORY_OUT}")
    print(f"chat with it: python -m brain chat data/gpt_v2_ft.pt "
          f"--memory {MEMORY_OUT}")
    return 0


def show_log(limit=20):
    log = read_log()
    if not log:
        print("no news harvested yet — run 'python -m brain news harvest'")
        return
    print(f"{'date':<12} {'topic':<24} {'sources':<28} headline")
    for e in log[-limit:]:
        print(f"{e['date']:<12} {e['topic'][:24]:<24} "
              f"{', '.join(e['sources'])[:28]:<28} {e['headline'][:60]}")


# ------------------------------------------------------------------ CLI
def cmd_fetch(args):
    cfg = load_config(args.config)
    items = fetch_all(cfg["topics"], cfg["language"],
                      cfg["max_per_topic"], cfg["timeout_s"])
    stories = cross_verify(items, cfg["min_sources"])
    print(f"news: {len(items)} raw items, {len(stories)} cross-verified "
          f"stories ({cfg['min_sources']}+ distinct outlets)")
    for s in stories[:args.limit]:
        print(f"  [{s['date']}] {s['title']} ({', '.join(s['sources'])})")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="brain news",
        description="External knowledge source: live news -> verify -> "
                    "experience buffer -> the brain learns it.")
    ap.add_argument("--config", default="configs/news.json")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("fetch", help="fetch + verify, write nothing")
    sp.add_argument("--limit", type=int, default=15)
    sp.set_defaults(handler=cmd_fetch)

    sp = sub.add_parser("harvest",
                        help="fetch + verify -> append to the experience buffer")
    sp.add_argument("--limit", type=int, default=None,
                    help="max stories to harvest this run")
    sp.set_defaults(handler=lambda a: harvest(a.config, a.limit))

    sp = sub.add_parser("memory", help="(re)build the news memory brain")
    sp.set_defaults(handler=lambda a: build_memory(a.config))

    sp = sub.add_parser("log", help="show the harvest audit log")
    sp.add_argument("--limit", type=int, default=20)
    sp.set_defaults(handler=lambda a: show_log(a.limit))

    args = ap.parse_args(argv)
    args.handler(args)          # harvest returns a count, not an exit code
    return 0


if __name__ == "__main__":
    sys.exit(main())
