"""Tests for the external news source (brain/train/news.py).

The web is never touched: fetch is stubbed, and every test checks the parts
that must be right before the loop trusts a headline — cleaning, the
cross-source verification oracle, the harvest gate and the audit log.
"""

import json
import urllib.request

import brain.train.news as news

RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>t</title>
<item><title>AI robot wins world chess championship - TechDaily</title>
<source url="http://a.example">TechDaily</source>
<pubDate>Fri, 26 Dec 2025 12:00:00 GMT</pubDate></item>
<item><title>AI robot wins world chess championship - NewsWire</title>
<source url="http://b.example">NewsWire</source>
<pubDate>Fri, 26 Dec 2025 12:05:00 GMT</pubDate></item>
<item><title>Local cat parade delights crowd - TownPost</title>
<source url="http://c.example">TownPost</source>
<pubDate>Fri, 26 Dec 2025 13:00:00 GMT</pubDate></item>
</channel></rss>"""


def _stub_fetch(monkeypatch, items):
    monkeypatch.setattr(news, "fetch_all", lambda *a, **k: items)


# ------------------------------------------------------------ fetch / clean
def test_clean_title_strips_outlet_suffix():
    assert news.clean_title("AI robot wins - TechDaily") == "AI robot wins"
    assert news.clean_title("Plain headline") == "Plain headline"
    assert news.clean_title("  Spaces  - BBC ") == "Spaces"


def test_parse_date():
    assert news.parse_date("Fri, 26 Dec 2025 12:00:00 GMT") == "2025-12-26"
    assert news.parse_date("garbage") == ""


def test_fetch_topic_parses_rss(monkeypatch):
    class FakeResp:
        def read(self):
            return RSS.encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda url, timeout=None: FakeResp())
    items = news.fetch_topic("ai", max_items=10)
    assert len(items) == 3
    assert items[0]["title"] == "AI robot wins world chess championship"
    assert items[0]["source"] == "TechDaily"
    assert items[0]["date"] == "2025-12-26"


def test_norm_is_case_and_punctuation_insensitive():
    assert news.norm("AI Robot Wins!") == news.norm("ai robot wins")


# ------------------------------------------------------------- verification
def test_cross_verify_keeps_only_corroborated():
    items = [
        {"topic": "ai", "title": "AI robot wins world chess championship",
         "source": "TechDaily", "date": "2025-12-26"},
        {"topic": "ai", "title": "AI robot wins world chess championship",
         "source": "NewsWire", "date": "2025-12-26"},
        {"topic": "local", "title": "Local cat parade delights crowd",
         "source": "TownPost", "date": "2025-12-26"},
    ]
    stories = news.cross_verify(items, min_sources=2)
    assert len(stories) == 1
    s = stories[0]
    assert s["title"] == "AI robot wins world chess championship"
    assert s["sources"] == ["NewsWire", "TechDaily"]  # sorted
    assert s["topic"] == "ai"


def test_same_outlet_twice_is_not_corroboration():
    items = [
        {"topic": "ai", "title": "AI robot wins world chess championship",
         "source": "TechDaily", "date": "2025-12-26"},
        {"topic": "ai", "title": "AI robot wins world chess championship",
         "source": "TechDaily", "date": "2025-12-26"},
    ]
    assert news.cross_verify(items, min_sources=2) == []


def test_fuzzy_corroborates_rewritten_headlines():
    items = [
        {"topic": "ai", "title": "AI tool detects lung cancer in early scans",
         "source": "TechDaily", "date": "2025-12-26"},
        {"topic": "ai", "title": "AI tool detects lung cancer early, study finds",
         "source": "NewsWire", "date": "2025-12-26"},
        {"topic": "ai", "title": "Unrelated story about a local bakery opens",
         "source": "TownPost", "date": "2025-12-26"},
    ]
    stories = news.cross_verify(items, min_sources=2)
    assert len(stories) == 1
    assert "lung cancer" in stories[0]["title"]
    assert stories[0]["sources"] == ["NewsWire", "TechDaily"]


def test_generic_overlap_does_not_corroborate():
    items = [
        {"topic": "ai", "title": "AI robot makes history in surgery",
         "source": "TechDaily", "date": "2025-12-26"},
        {"topic": "ai", "title": "AI robot makes history in space mission",
         "source": "NewsWire", "date": "2025-12-26"},
    ]
    assert news.cross_verify(items, min_sources=2) == []


# -------------------------------------------------------------- harvest
def test_fact_text_is_dated_and_attributed():
    story = {"topic": "artificial intelligence",
             "title": "AI robot wins world chess championship",
             "date": "2025-12-26", "sources": ["NewsWire", "TechDaily"]}
    text = news.fact_text(story)
    assert "2025-12-26" in text
    assert "NewsWire" in text and "TechDaily" in text
    assert "artificial intelligence" in text


def test_make_block_format():
    story = {"topic": "artificial intelligence",
             "title": "AI robot wins world chess championship",
             "date": "2025-12-26", "sources": ["NewsWire", "TechDaily"]}
    block = news.make_block(story)
    assert block.startswith("Q: What is the latest news about "
                            "artificial intelligence?\nA: ")
    assert block.endswith("\n\n")


def test_harvest_appends_verified_only_and_logs(monkeypatch, tmp_path):
    _stub_fetch(monkeypatch, [
        {"topic": "ai", "title": "AI robot wins world chess championship",
         "source": "TechDaily", "date": "2025-12-26"},
        {"topic": "ai", "title": "AI robot wins world chess championship",
         "source": "NewsWire", "date": "2025-12-26"},
        {"topic": "local", "title": "Local cat parade delights crowd",
         "source": "TownPost", "date": "2025-12-26"},
    ])
    cfg = tmp_path / "news.json"
    cfg.write_text(json.dumps({"topics": ["ai", "local"], "min_sources": 2}))
    log_path = str(tmp_path / "news_log.json")

    captured = []
    monkeypatch.setattr(news, "append_experience",
                        lambda blocks, **k: captured.extend(blocks) or len(blocks))

    added = news.harvest(str(cfg), log_path=log_path)
    assert added == 1
    assert len(captured) == 1
    assert "AI robot wins world chess championship" in captured[0]
    assert "Local cat parade" not in captured[0]

    log = news.read_log(log_path)
    assert len(log) == 1
    assert log[0]["sources"] == ["NewsWire", "TechDaily"]
    assert log[0]["date"] == "2025-12-26"


def test_harvest_offline_is_safe(monkeypatch, tmp_path):
    monkeypatch.setattr(news, "fetch_all", lambda *a, **k: [])
    cfg = tmp_path / "news.json"
    cfg.write_text(json.dumps({"topics": ["ai"], "min_sources": 2}))
    log_path = str(tmp_path / "news_log.json")
    assert news.harvest(str(cfg), log_path=log_path) == 0
    assert news.read_log(log_path) == []


def test_append_experience_dedupes_news_blocks(tmp_path):
    from brain.train.selflearn import append_experience
    p = str(tmp_path / "exp.txt")
    story = {"topic": "ai", "title": "AI robot wins world chess championship",
             "date": "2025-12-26", "sources": ["NewsWire", "TechDaily"]}
    block = news.make_block(story)
    assert append_experience([block], path=p) == 1
    assert append_experience([block], path=p) == 0  # already in the buffer
