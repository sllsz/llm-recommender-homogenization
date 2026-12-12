#!/usr/bin/env python3
"""
Step 1 of the SI 671 project: shrink Amazon Reviews 2023 Books (5-core, rating-only)
into a small, simulation-ready subset.

Input files (from https://amazon-reviews-2023.github.io, McAuley Lab, UCSD):
  Books.csv.gz           5-core rating-only file: user_id, parent_asin, rating, timestamp
  meta_Books.jsonl.gz    item metadata, one JSON object per line

Output folder (default: data_books/):
  ratings.csv   user, item, rating, ts      (integer ids, only catalog books)
  items.csv     item, asin, title, author, category, n_ratings
  stats.json    counts at every filtering step (used in the report)

Usage:
  python prep_amazon_books.py --ratings Books.csv.gz --meta meta_Books.jsonl.gz
"""
import argparse
import gzip
import json
import os
import re
import time
from collections import Counter

import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--ratings", default="Books.csv.gz")
p.add_argument("--meta", default="meta_Books.jsonl.gz")
p.add_argument("--out", default="data_books")
p.add_argument("--n_items", type=int, default=3000, help="catalog size: most-rated books with a usable title")
p.add_argument("--n_categories", type=int, default=15, help="keep this many top-level categories, the rest become 'Other'")
p.add_argument("--min_user_ratings", type=int, default=5, help="drop users with fewer catalog ratings than this")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
t0 = time.time()
stats = {}

# ---------------------------------------------------------------- ratings
print("Loading ratings (this can take a minute) ...", flush=True)
r = pd.read_csv(
    args.ratings,
    usecols=["user_id", "parent_asin", "rating", "timestamp"],
    dtype={"user_id": "string", "parent_asin": "string", "rating": "float32", "timestamp": "int64"},
)
stats["raw_ratings"] = int(len(r))
stats["raw_users"] = int(r["user_id"].nunique())
stats["raw_items"] = int(r["parent_asin"].nunique())
print(f"  {stats['raw_ratings']:,} ratings, {stats['raw_users']:,} users, {stats['raw_items']:,} books", flush=True)

item_counts = r["parent_asin"].value_counts()
# look up metadata for a pool a bit larger than the catalog, since some books lack a usable title
pool = list(item_counts.index[: int(args.n_items * 1.5)])
want = set(pool)

# ---------------------------------------------------------------- metadata
print("Scanning metadata for the books we need (several minutes for the full file) ...", flush=True)
asin_pat = re.compile(r'"parent_asin":\s*"([^"]+)"')
meta = {}
n_lines = 0
with gzip.open(args.meta, "rt", encoding="utf-8") as f:
    for line in f:
        n_lines += 1
        if n_lines % 500_000 == 0:
            print(f"  {n_lines:,} lines scanned, {len(meta):,} matches", flush=True)
        m = asin_pat.search(line)
        if not m or m.group(1) not in want:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        title = (d.get("title") or "").strip()
        author = d.get("author")
        if isinstance(author, dict):
            author = author.get("name") or ""
        elif not isinstance(author, str):
            author = ""
        cats = d.get("categories") or []
        cats = [c for c in cats if isinstance(c, str) and c.strip()]
        if cats and cats[0].strip().lower() == "books":
            cats = cats[1:]
        category = cats[0].strip() if cats else "Unknown"
        meta[m.group(1)] = {"title": title, "author": author.strip(), "category": category}
        if len(meta) == len(want):
            break
stats["meta_lines_scanned"] = n_lines
print(f"  matched {len(meta):,} of {len(want):,} candidate books", flush=True)


def clean_title(t, max_len=90):
    t = re.sub(r"\s+", " ", t).strip()
    return t if len(t) <= max_len else t[: max_len - 3].rstrip() + "..."


catalog = []
for a in pool:
    md = meta.get(a)
    if md is None or len(md["title"]) < 2:
        continue
    catalog.append(a)
    if len(catalog) == args.n_items:
        break
stats["catalog_items"] = len(catalog)

# ---------------------------------------------------------------- categories
cat_counts = Counter(meta[a]["category"] for a in catalog)
top = [c for c, _ in cat_counts.most_common() if c != "Unknown"][: args.n_categories]
stats["category_counts_before_grouping"] = dict(cat_counts.most_common())


def group_cat(c):
    if c == "Unknown":
        return "Unknown"
    return c if c in top else "Other"


# ---------------------------------------------------------------- restrict ratings
r = r[r["parent_asin"].isin(set(catalog))]
r = r.sort_values("timestamp").drop_duplicates(["user_id", "parent_asin"], keep="last")
uc = r["user_id"].value_counts()
r = r[r["user_id"].isin(uc.index[uc >= args.min_user_ratings])]
stats["catalog_ratings"] = int(len(r))
stats["catalog_users"] = int(r["user_id"].nunique())
per_user = r["user_id"].value_counts()
stats["users_with_20plus"] = int((per_user >= 20).sum())
stats["users_with_30plus"] = int((per_user >= 30).sum())

asin2id = {a: k for k, a in enumerate(catalog)}
users = sorted(r["user_id"].unique())
user2id = {u: k for k, u in enumerate(users)}
out_r = pd.DataFrame({
    "user": r["user_id"].map(user2id).astype(np.int32),
    "item": r["parent_asin"].map(asin2id).astype(np.int32),
    "rating": r["rating"].astype(np.float32),
    "ts": r["timestamp"].astype(np.int64),
})
out_r.to_csv(os.path.join(args.out, "ratings.csv"), index=False)

items = pd.DataFrame({
    "item": range(len(catalog)),
    "asin": catalog,
    "title": [clean_title(meta[a]["title"]) for a in catalog],
    "author": [meta[a]["author"] for a in catalog],
    "category": [group_cat(meta[a]["category"]) for a in catalog],
    "n_ratings": [int(item_counts[a]) for a in catalog],
})
items.to_csv(os.path.join(args.out, "items.csv"), index=False)
stats["category_counts"] = items["category"].value_counts().to_dict()
stats["seconds"] = round(time.time() - t0, 1)
with open(os.path.join(args.out, "stats.json"), "w") as f:
    json.dump(stats, f, indent=2)

# ---------------------------------------------------------------- summary to paste back
print("\n================ SUMMARY ================")
for k in ["raw_ratings", "raw_users", "raw_items", "catalog_items", "catalog_ratings",
          "catalog_users", "users_with_20plus", "users_with_30plus"]:
    print(f"{k:>20}: {stats[k]:,}")
print("\nCategories after grouping:")
for c, n in items["category"].value_counts().items():
    print(f"  {n:5d}  {c}")
print("\nSample books (most rated first):")
for _, row in items.head(8).iterrows():
    print(f"  [{row.category}] {row.title}  |  {row.author}  |  {row.n_ratings} ratings")
print("\nSample books (least rated in catalog):")
for _, row in items.tail(4).iterrows():
    print(f"  [{row.category}] {row.title}  |  {row.author}  |  {row.n_ratings} ratings")
print(f"\nDone in {stats['seconds']} s. Files written to {args.out}/")
