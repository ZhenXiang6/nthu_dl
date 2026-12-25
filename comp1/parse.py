"""Parse raw HTML into structured fields + numeric features. Output: cache/parsed.pkl"""
import os
import re
from multiprocessing import Pool

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

DATA = os.path.expanduser(
    "~/.cache/kagglehub/competitions/2026-data-lab-cup-1-predicting-news-popularity-private")
CACHE = os.path.expanduser("~/.cache/nthu_dl")
os.makedirs(CACHE, exist_ok=True)

WORD = re.compile(r"[A-Za-z']+")


def parse(html):
    soup = BeautifulSoup(html, "lxml")
    r = {}
    info = soup.find(class_="article-info")
    byline = info.find(class_=re.compile("byline")) if info else None
    r["author"] = byline.get_text(" ", strip=True).lower() if byline else ""
    pub = info.find("a", href=re.compile("/publishers/")) if info else None
    r["publisher"] = pub.get_text(strip=True).lower() if pub else ""
    t = soup.find("time")
    r["datetime"] = t.get("datetime", "") if t else ""
    h1 = soup.find("h1")
    r["title"] = h1.get_text(" ", strip=True) if h1 else ""
    art = soup.find("article")
    r["channel"] = (art.get("data-channel") or "") if art else ""
    foot = soup.find("footer", class_="article-topics")
    topics = [a.get_text(strip=True).lower() for a in foot.find_all("a")] if foot else []
    r["topics"] = "|".join(topics)
    content = soup.find("section", class_=re.compile("article-content")) or art or soup
    text = content.get_text(" ", strip=True)
    r["text"] = text

    # structural counts
    r["n_img"] = len(soup.find_all("img"))
    r["n_iframe"] = len(soup.find_all("iframe"))
    r["n_youtube"] = html.count("youtube.com")
    r["n_video"] = html.count("video")
    r["n_figure"] = len(soup.find_all("figure"))
    r["n_slide"] = len(soup.find_all(class_="slide"))
    r["n_gallery"] = len(soup.find_all(class_="gallery"))
    r["n_tweet"] = len(soup.find_all(class_="twitter-tweet"))
    r["n_insta"] = len(soup.find_all(class_="instagram-media"))
    r["n_vine"] = len(soup.find_all(class_="vine-embed"))
    links = content.find_all("a") if content else []
    r["n_links"] = len(links)
    r["n_self_links"] = sum("mashable.com" in (a.get("href") or "") for a in links)
    r["n_p"] = len(soup.find_all("p"))
    r["n_h2"] = len(soup.find_all("h2"))
    r["n_h3"] = len(soup.find_all("h3"))
    r["n_li"] = len(soup.find_all("li"))
    r["n_blockquote"] = len(soup.find_all("blockquote"))
    r["n_strong"] = len(soup.find_all("strong"))
    r["n_script"] = len(soup.find_all("script"))
    r["n_topics"] = len(topics)
    r["html_len"] = len(html)
    r["has_bonus"] = int("bonus-content" in html)
    r["has_viral"] = int("viral-video" in html)
    r["has_see_also"] = int("see-also" in html)
    r["guest_author"] = int("guest-author" in html)
    r["hero"] = int("shift-to-hero" in html)

    words = WORD.findall(text.lower())
    tw = WORD.findall(r["title"].lower())
    r["n_words"] = len(words)
    r["n_unique"] = len(set(words))
    r["unique_ratio"] = len(set(words)) / (len(words) + 1)
    r["avg_word_len"] = np.mean([len(w) for w in words]) if words else 0
    r["title_words"] = len(tw)
    r["title_chars"] = len(r["title"])
    r["title_q"] = int("?" in r["title"])
    r["title_excl"] = int("!" in r["title"])
    r["title_digit"] = int(bool(re.search(r"\d", r["title"])))
    r["title_starts_digit"] = int(bool(re.match(r"\d", r["title"])))
    r["title_colon"] = int(":" in r["title"])
    r["title_upper_ratio"] = sum(c.isupper() for c in r["title"]) / (len(r["title"]) + 1)
    r["title_you"] = int(bool(re.search(r"\byou(r)?\b", r["title"].lower())))
    return r


def main():
    tr = pd.read_csv(os.path.join(DATA, "train.csv"))
    te = pd.read_csv(os.path.join(DATA, "test.csv"))
    df = pd.concat([tr, te], ignore_index=True)
    with Pool(max(1, os.cpu_count() - 2)) as p:
        rows = p.map(parse, df["Page content"].tolist(), chunksize=200)
    feat = pd.DataFrame(rows)
    feat.insert(0, "Id", df["Id"].values)
    feat.insert(1, "Popularity", df["Popularity"].values)  # NaN for test

    dt = pd.to_datetime(feat["datetime"], errors="coerce", utc=True)
    feat["year"] = dt.dt.year
    feat["month"] = dt.dt.month
    feat["dow"] = dt.dt.dayofweek
    feat["hour"] = dt.dt.hour
    feat["weekend"] = (feat["dow"] >= 5).astype(float)
    feat["ts"] = (dt - pd.Timestamp("2013-01-01", tz="UTC")).dt.total_seconds() / 86400
    feat.to_pickle(os.path.join(CACHE, "parsed.pkl"))
    print(feat.shape)
    print(feat.drop(columns=["text"]).head())


if __name__ == "__main__":
    main()
