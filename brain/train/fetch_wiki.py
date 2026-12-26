"""Download ~300 well-written Wikipedia articles as plain text, for training.

Source: Wikimedia's daily "most-read" list (the top-1000 articles of a recent
day, which mix current topics with evergreen quality pages), fetched through
the MediaWiki extracts API as plain text. Citations and leftover markup are
stripped so the corpus is clean English prose.

Writes: data/wikipedia.txt (UTF-8, one article per block, blank-line separated)
"""

import json
import re
import threading
import time
import urllib.parse
import urllib.request

UA = {"User-Agent": "BrainTrainer/0.1 (educational experiment; m.idrizi@medacrew.com)"}
DEADLINE = 25               # hard wall-clock seconds per request

TARGET_CHARS = 2_000_000   # ~2 MB of prose: a few hundred articles
MAX_ARTICLES = 300
MAX_ARTICLE_CHARS = 12_000
OUT = "data/wikipedia.txt"
CHUNK = 1                  # the extracts API returns ONE extract per request
                           # when pages are large; more than one comes back empty
SLEEP = 0.3                # politeness delay between requests


def fetch(url):
    """GET + parse JSON, with a hard wall-clock deadline per request.

    urllib's own timeout only covers single socket operations, so a
    response that dribbles bytes can hang forever; the daemon thread
    guarantees the process always moves on.
    """
    result, error = {}, None

    def worker():
        nonlocal result, error
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=10) as r:
                result = json.load(r)
        except Exception as e:                      # noqa: BLE001
            error = e

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    t.join(DEADLINE)
    if t.is_alive():
        raise TimeoutError(f"request exceeded {DEADLINE}s: {url[:80]}")
    if error is not None:
        raise error
    return result


def most_read_titles():
    """Top article titles pooled from several recent days (deduplicated).

    One day's most-read list is skewed to that day's news; pooling ~6 days
    gives a mix of evergreen quality pages and current topics.
    """
    seen = {}
    for back in range(0, 6):
        day = time.gmtime(time.time() - back * 86400)
        url = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/top/"
               f"en.wikipedia/all-access/{day.tm_year}/{day.tm_mon:02d}/{day.tm_mday:02d}")
        try:
            data = fetch(url)
            for item in data["items"][0]["articles"]:
                title = item["article"].replace("_", " ")
                if title not in seen:                 # first (newest) day wins
                    seen[title] = back
            print(f"  day {day.tm_year}-{day.tm_mon:02d}-{day.tm_mday:02d}: "
                  f"{len(data['items'][0]['articles'])} titles, "
                  f"{len(seen)} unique so far")
        except Exception:
            continue
    if seen:
        return list(seen)
    # Fallback: random articles. Namespace 0 = real articles only.
    url = ("https://en.wikipedia.org/w/api.php?"
           + urllib.parse.urlencode({"action": "query", "list": "random",
                                     "rnnamespace": "0", "rnlimit": "500",
                                     "format": "json"}))
    print("Most-read lists unavailable; using random articles instead.")
    return [p["title"] for p in fetch(url)["query"]["random"]]


def fetch_extracts(titles):
    """Plain-text extract for up to CHUNK titles in one request."""
    params = {
        "action": "query", "format": "json", "formatversion": "2",
        "prop": "extracts", "explaintext": "1", "exlimit": "max",
        # no "exchars": it counts pre-stripped HTML chars, so the plain
        # text would come back ~10x shorter than asked (client caps below)
        "redirects": "1", "titles": "|".join(titles),
    }
    url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
    return fetch(url)["query"]["pages"]


def clean(text):
    text = re.sub(r"\[\d+\]", "", text)                       # [1] [12]
    text = re.sub(r"\[(citation needed|dubious|when|who|verify)\]",
                  "", text, flags=re.I)
    text = re.sub(r"\(\s*\)", "", text)                       # empty parens
    text = re.sub(r"\s+", " ", text)                          # squash whitespace
    return text.strip()


def main():
    titles = most_read_titles()
    seen, corpus = set(), []
    total = 0

    for i in range(0, min(len(titles), MAX_ARTICLES), CHUNK):
        chunk = [t for t in titles[i:i + CHUNK] if t not in seen]
        if not chunk:
            continue
        seen.update(chunk)
        try:
            pages = fetch_extracts(chunk)
        except Exception as e:
            print(f"  request failed ({e}); continuing")
            continue
        for page in pages:
            text = page.get("extract") or ""
            if not text or "may refer to" in text[:120]:
                continue                               # disambiguation pages
            text = clean(text[:MAX_ARTICLE_CHARS])
            if len(text) < 400:
                continue                               # stubs
            corpus.append(text)
            total += len(text)
            if len(corpus) % 10 == 0:
                print(f"  {len(corpus)} articles, {total:,} chars")
            if total >= TARGET_CHARS:
                break
        time.sleep(SLEEP)
        if total >= TARGET_CHARS:
            break

    if not corpus:
        raise SystemExit("no articles fetched — check internet connection")

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n\n".join(corpus) + "\n")

    print(f"\nWrote {OUT}: {len(corpus)} articles, {total:,} characters")


if __name__ == "__main__":
    main()