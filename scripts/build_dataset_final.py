# create_balanced_data.py
import feedparser
import wikipediaapi
import pandas as pd
import time

# ---------- FAKE / FACT-CHECKS from Teyit ----------
print("Fetching Teyit articles...")
feed = feedparser.parse("https://teyit.org/feed/")
fake_rows = []
for entry in feed.entries[:500]:
    title = entry.get("title", "")
    summary = entry.get("summary", "")
    text = (title + " " + summary).strip()
    # Only keep if long enough
    if len(text) < 60:
        continue
    # Determine label from tags
    tags = [t.term.lower() for t in entry.get("tags", [])]
    label = 1  # default fake
    if "doğru" in tags:
        label = 0  # real
    fake_rows.append({"text": text[:500], "label": label})

# ---------- REAL NEWS from Wikipedia Turkish ----------
print("Fetching Wikipedia real articles...")
wiki = wikipediaapi.Wikipedia(
    language="tr",
    user_agent="FakeNewsDetector/2.0"
)
topics = [
    "Türkiye", "İstanbul", "Ankara", "İzmir", "Atatürk",
    "Cumhuriyet", "Deprem", "Bilim", "Sağlık", "Ekonomi",
    "Osmanlı_İmparatorluğu", "Türk_Dili", "Spor", "Kitap",
    "Sanat", "Eğitim", "Enerji", "Ulaşım", "Tarım", "Turizm"
]
real_rows = []
for topic in topics:
    page = wiki.page(topic)
    if not page.exists():
        continue
    paragraphs = [p.strip() for p in page.text.split("\n") if len(p.strip()) > 100]
    for para in paragraphs[:5]:  # take up to 5 paragraphs per topic
        real_rows.append({"text": para[:500], "label": 0})
    time.sleep(1)  # be gentle to the API

# ---------- BALANCE ----------
print("Balancing...")
df = pd.DataFrame(fake_rows + real_rows)
df = df.drop_duplicates(subset="text")

n_fake = len(df[df.label == 1])
n_real = len(df[df.label == 0])
min_count = min(n_fake, n_real)
print(f"Before balancing: fake={n_fake}, real={n_real}. Keeping {min_count} each.")

df_fake = df[df.label == 1].sample(min_count, random_state=42)
df_real = df[df.label == 0].sample(min_count, random_state=42)

balanced_df = pd.concat([df_fake, df_real])
balanced_df = balanced_df.sample(frac=1, random_state=42)  # shuffle

balanced_df.to_csv("balanced_news.csv", index=False)
print(f"✅ Balanced dataset saved: {len(balanced_df)} samples")
print(balanced_df.label.value_counts())