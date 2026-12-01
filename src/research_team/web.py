"""Offline 'web' for the scripted backend: a small fictional corpus with keyword search."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

from .types import Source

DATA = Path(__file__).resolve().parents[2] / "data"
STOP = set("a an and are as at be by can do does for from how in is it of on or the to what which with you your their they this that do need".split())


def tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 2}


class OfflineWeb:
    def __init__(self, path: Path = DATA / "corpus.json"):
        self.pages = {p["url"]: p for p in json.loads(path.read_text())}
        docs = [tokens(p["title"] + " " + p["text"]) for p in self.pages.values()]
        self.idf = {w: math.log(1 + len(docs) / sum(w in d for d in docs)) for d in docs for w in d}

    def score(self, query: str, text: str) -> float:
        """Shared words between query and text, rare words counting more (IDF)."""
        return sum(self.idf.get(w, 0.0) for w in tokens(query) & tokens(text))

    def search(self, query: str, k: int = 3) -> list[Source]:
        scored = [(self.score(query, p["title"] + " " + p["text"]), url) for url, p in self.pages.items()]
        scored = sorted((s for s in scored if s[0] > 0), key=lambda s: (-s[0], s[1]))
        return [Source(url, self.pages[url]["title"]) for _, url in scored[:k]]

    def fetch(self, url: str) -> str:
        return self.pages[url]["text"]
