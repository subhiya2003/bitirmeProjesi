# scripts/build_dataset.py
"""
Combines your existing dataset with public Turkish fake news sources.
Run this before retraining.
"""
from __future__ import annotations
import pandas as pd
import requests
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from turkish_fake_news.config import Paths, find_project_root
from turkish_fake_news.data import load_turkish_fake_news_dataset, preprocess_texts


def fetch_teyit_verified(limit: int = 500) -> pd.DataFrame:
    """
    Teyit.org is Turkey's leading fact-checking organization.
    Their public RSS/API gives verified real and fake news in Turkish.
    """
    import feedparser
    
    records = []
    
    # Teyit RSS — yanlış haberler (fake)
    fake_feed = feedparser.parse("https://teyit.org/feed/")
    for entry in fake_feed.entries[:limit]:
        text = entry.get("summary", "") or entry.get("title", "")
        if len(text) > 50:
            records.append({"text": text, "label": 1, "source": "teyit"})
    
    return pd.DataFrame(records)


def fetch_wikipedia_real(limit: int = 500) -> pd.DataFrame:
    """
    Wikipedia Turkish articles = factual, verified content.
    Uses Wikipedia API — no auth needed.
    """
    import wikipediaapi
    
    wiki = wikipediaapi.Wikipedia(
        language="tr",
        user_agent="TurkishFakeNewsDetector/1.0"
    )
    
    # Fetch random featured articles (high quality, verified)
    topics = [
        "Türkiye", "İstanbul", "Ankara", "Atatürk", "Osmanlı İmparatorluğu",
        "Bilim", "Teknoloji", "Sağlık", "Ekonomi", "Spor",
        "Türk_dili", "Anadolu", "Cumhuriyet", "Demokrasi", "Eğitim"
    ]
    
    records = []
    for topic in topics:
        page = wiki.page(topic)
        if page.exists():
            # Split into paragraphs — each is a "real" sample
            paragraphs = [p.strip() for p in page.text.split("\n") if len(p.strip()) > 100]
            for para in paragraphs[:limit // len(topics)]:
                records.append({"text": para[:512], "label": 0, "source": "wikipedia"})
    
    return pd.DataFrame(records)


def build_augmented_dataset(output_path: Path) -> pd.DataFrame:
    root  = find_project_root()
    paths = Paths(project_root=root)
    
    # Original dataset
    df_orig = preprocess_texts(load_turkish_fake_news_dataset(paths.dataset_clean))
    print(f"Original: {len(df_orig)} samples")
    
    dfs = [df_orig]
    
    # Teyit fact-checks
    try:
        import feedparser
        df_teyit = fetch_teyit_verified(limit=300)
        print(f"Teyit: {len(df_teyit)} samples")
        dfs.append(df_teyit)
    except ImportError:
        print("Install feedparser: pip install feedparser")
    
    # Wikipedia real news
    try:
        import wikipediaapi
        df_wiki = fetch_wikipedia_real(limit=300)
        print(f"Wikipedia: {len(df_wiki)} samples")
        dfs.append(df_wiki)
    except ImportError:
        print("Install wikipediaapi: pip install wikipedia-api")
    
    df_combined = pd.concat(dfs, ignore_index=True).drop_duplicates(subset="text")
    df_combined.to_csv(output_path, index=False)
    print(f"\nCombined dataset: {len(df_combined)} samples")
    print(df_combined["label"].value_counts())
    return df_combined


if __name__ == "__main__":
    out = Path("data/processed/augmented_dataset.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    build_augmented_dataset(out)