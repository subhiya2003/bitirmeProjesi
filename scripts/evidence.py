# src/turkish_fake_news/evidence.py
"""
Retrieves real evidence for a claim from trusted Turkish sources.
Uses only free, no-auth APIs.
"""
from __future__ import annotations
import re
import time
from dataclasses import dataclass

import requests


TRUSTED_SOURCES = [
    "teyit.org",
    "aa.com.tr",          # Anadolu Ajansı
    "bbc.com/turkce",
    "trthaber.com",
    "ntv.com.tr",
]


@dataclass
class Evidence:
    snippet:    str
    source:     str
    url:        str
    relevance:  float   # 0-1


def extract_keywords(text: str, top_n: int = 6) -> str:
    """Simple keyword extraction — no external library needed."""
    stopwords = {
        "ve", "ile", "bir", "bu", "da", "de", "ki", "mi", "mu", "mü",
        "için", "olan", "olarak", "ise", "daha", "en", "çok", "var",
        "yok", "gibi", "kadar", "sonra", "önce", "her", "hiç", "ne",
    }
    words = re.findall(r'\b[a-züçşığöı]{4,}\b', text.lower())
    filtered = [w for w in words if w not in stopwords]
    # Return most frequent non-stopwords
    from collections import Counter
    common = Counter(filtered).most_common(top_n)
    return " ".join(w for w, _ in common)


def search_duckduckgo(query: str, max_results: int = 5) -> list[dict]:
    """
    DuckDuckGo Instant Answer API — completely free, no API key.
    """
    try:
        resp = requests.get(
            "https://api.duckduckgo.com/",
            params={
                "q":      query,
                "format": "json",
                "no_redirect": "1",
                "no_html":     "1",
                "skip_disambig": "1",
            },
            timeout=5,
            headers={"User-Agent": "TurkishFakeNewsDetector/1.0"},
        )
        data = resp.json()
        results = []
        
        # Abstract (main answer)
        if data.get("Abstract"):
            results.append({
                "snippet": data["Abstract"][:300],
                "source":  data.get("AbstractSource", "DuckDuckGo"),
                "url":     data.get("AbstractURL", ""),
            })
        
        # Related topics
        for topic in data.get("RelatedTopics", [])[:max_results]:
            if isinstance(topic, dict) and topic.get("Text"):
                results.append({
                    "snippet": topic["Text"][:300],
                    "source":  "DuckDuckGo",
                    "url":     topic.get("FirstURL", ""),
                })
        
        return results
    except Exception as e:
        print(f"[evidence] DuckDuckGo error: {e}")
        return []


def search_wikipedia_tr(query: str, max_results: int = 3) -> list[dict]:
    """Wikipedia Turkish search API — free, no auth."""
    try:
        resp = requests.get(
            "https://tr.wikipedia.org/w/api.php",
            params={
                "action":   "query",
                "list":     "search",
                "srsearch": query,
                "srlimit":  max_results,
                "format":   "json",
                "utf8":     1,
            },
            timeout=5,
        )
        results = []
        for item in resp.json().get("query", {}).get("search", []):
            # Strip HTML tags from snippet
            snippet = re.sub(r'<[^>]+>', '', item.get("snippet", ""))
            results.append({
                "snippet": snippet[:300],
                "source":  "Wikipedia TR",
                "url":     f"https://tr.wikipedia.org/wiki/{item['title'].replace(' ', '_')}",
            })
        return results
    except Exception as e:
        print(f"[evidence] Wikipedia error: {e}")
        return []


def retrieve_evidence(text: str, max_results: int = 5) -> list[Evidence]:
    """Main entry point. Returns ranked evidence for a claim."""
    keywords = extract_keywords(text, top_n=6)
    if not keywords:
        return []
    
    raw = []
    raw += search_wikipedia_tr(keywords, max_results=3)
    raw += search_duckduckgo(keywords,   max_results=3)
    
    if not raw:
        return []
    
    # Score relevance by keyword overlap
    kw_set = set(keywords.lower().split())
    scored = []
    for r in raw:
        snippet_words = set(r["snippet"].lower().split())
        overlap = len(kw_set & snippet_words) / max(len(kw_set), 1)
        scored.append(Evidence(
            snippet=r["snippet"],
            source=r["source"],
            url=r["url"],
            relevance=overlap,
        ))
    
    scored.sort(key=lambda x: x.relevance, reverse=True)
    return scored[:max_results]