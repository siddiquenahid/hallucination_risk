"""Step 2: compute the question features (popularity, question type, famous namesake, recency).
Usage: python src/02_features.py [--dataset popqa] [--pageviews dump|api]"""
import argparse
import datetime as dt
import gzip
import json
import shutil
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

from common import CACHE, DATA, RELATION_PID, UA

TITLES_URL = "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-all-titles-in-ns0.gz"
DUMP_URL = ("https://dumps.wikimedia.org/other/pageview_complete/monthly/"
            "{y}/{y}-{m}/pageviews-{y}{m}-user.bz2")
PV_URL = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/"
          "all-access/user/{title}/monthly/{start}/{end}")
SPARQL = "https://query.wikidata.org/sparql"
MAX_NAMESAKES = 50   # same-name pages priced per subject; the uncapped count is kept too
REQ_PER_SEC = 10     # stay under the Wikimedia REST rate limit

session = requests.Session()
session.headers["User-Agent"] = UA


def last_full_month():
    first = dt.date.today().replace(day=1)
    prev = first - dt.timedelta(days=1)
    return prev.strftime("%Y%m01"), prev.strftime("%Y%m%d"), prev.strftime("%Y-%m")


# ---------------------------------------------------------------- same-name pages
def same_name_pages(names):
    """{name: [titles that are the name itself or 'name (qualifier)']} from the title list."""
    path = CACHE / "enwiki-all-titles.gz"
    if not path.exists():
        print("downloading the Wikipedia title list (109 MB, once) ...")
        req = urllib.request.Request(TITLES_URL, headers={"User-Agent": UA})
        with urllib.request.urlopen(req) as r, open(path, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
    found = {}
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        next(fh)
        for line in fh:
            title = line.rstrip("\n").replace("_", " ")
            if title in names:
                found.setdefault(title, []).append(title)
            elif title.endswith(")") and " (" in title and not title.endswith("(disambiguation)"):
                base = title[:title.rfind(" (")]
                if base in names:
                    found.setdefault(base, []).append(title)
    return found


# ---------------------------------------------------------------- monthly pageviews
def monthly_views_dump(titles, start):
    """{title: human views in one month}, streamed from Wikimedia's monthly pageview file."""
    cache_file = CACHE / f"pageviews_{start[:6]}.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    want = {t.replace(" ", "_") for t in titles if t not in cache}
    if not want:
        return cache
    url = DUMP_URL.format(y=start[:4], m=start[4:6])
    unzip = "lbzip2 -dc" if shutil.which("lbzip2") else "bzip2 -dc"
    print(f"streaming {url}\n  ({len(want):,} pages to find; this takes a while, about 1-2 hours)", flush=True)
    proc = subprocess.Popen(f"curl -sfL -A '{UA}' '{url}' | {unzip}", shell=True,
                            stdout=subprocess.PIPE, bufsize=1 << 20)
    found, in_en, n = {}, False, 0
    for raw in proc.stdout:
        n += 1
        if n % 20_000_000 == 0:
            print(f"  {n / 1e6:,.0f}M lines read{' (in en.wikipedia)' if in_en else ''}", flush=True)
        if not raw.startswith(b"en.wikipedia "):
            if in_en:
                break                       # past the English Wikipedia block
            continue
        in_en = True
        parts = raw.split(b" ", 5)
        title = parts[1].decode("utf-8", "replace")
        if title in want:
            found[title] = found.get(title, 0) + int(parts[4])
    proc.kill()
    proc.wait()
    if not in_en:
        raise RuntimeError(f"no en.wikipedia lines read from {url}; check the month and the connection")
    for t in want:
        cache[t.replace("_", " ")] = found.get(t, 0)
    cache_file.write_text(json.dumps(cache))
    print(f"  done: {len(found):,} of {len(want):,} pages had views", flush=True)
    return cache


def monthly_views_api(titles, start, end):
    """{title: views in one calendar month}; cached, fetched in parallel, 0 if no data."""
    cache_file = CACHE / f"pageviews_{start[:6]}.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    todo = [t for t in dict.fromkeys(titles) if t not in cache]

    lock, last = threading.Lock(), [0.0]

    def fetch(title):
        url = PV_URL.format(title=quote(title.replace(" ", "_"), safe=""), start=start, end=end)
        for attempt in range(10):
            with lock:                          # global pace: at most REQ_PER_SEC requests
                wait = 1 / REQ_PER_SEC - (time.time() - last[0])
                if wait > 0:
                    time.sleep(wait)
                last[0] = time.time()
            try:
                r = session.get(url, timeout=30)
            except requests.RequestException:
                time.sleep(min(60, 2 ** attempt))
                continue
            if r.status_code == 404:          # the API has no views for this page
                return title, 0
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(min(120, float(r.headers.get("Retry-After", 5 * 2 ** attempt))))
                continue
            r.raise_for_status()
            return title, sum(i["views"] for i in r.json().get("items", []))
        return title, None                    # failed: left out of the cache, never counted as 0

    for sweep in range(1, 4):                 # extra sweeps for pages that failed
        todo = [t for t in dict.fromkeys(titles) if t not in cache]
        if not todo:
            break
        print(f"pageviews (sweep {sweep}): {len(cache):,} cached, {len(todo):,} to fetch", flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i, (title, views) in enumerate(pool.map(fetch, todo), 1):
                if views is not None:
                    cache[title] = views
                if i % 1000 == 0 or i == len(todo):
                    cache_file.write_text(json.dumps(cache))
                    print(f"  {i:,}/{len(todo):,}", flush=True)
    missing = [t for t in dict.fromkeys(titles) if t not in cache]
    if missing:
        print(f"WARNING: no pageviews for {len(missing):,} pages after 3 sweeps; re-run to retry")
    return cache


# ---------------------------------------------------------------- recency
def start_years(rows):
    """{(subj_qid, pid, obj_qid): earliest start year of that Wikidata statement}."""
    cache_file = CACHE / "start_years.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    keys = [f"{s}|{p}|{o}" for s, p, o in rows if isinstance(s, str) and isinstance(o, str) and p]
    todo = [k for k in dict.fromkeys(keys) if k not in cache]
    print(f"Wikidata start dates: {len(cache):,} cached, {len(todo):,} to query")
    for b in range(0, len(todo), 150):
        batch = todo[b:b + 150]
        values = " ".join(f"(wd:{s} p:{p} ps:{p} wd:{o})" for s, p, o in (k.split("|") for k in batch))
        query = ("SELECT ?s ?pp ?o (MIN(YEAR(?start)) AS ?y) WHERE { VALUES (?s ?pp ?pps ?o) { "
                 + values + " } ?s ?pp ?st . ?st ?pps ?o . OPTIONAL { ?st pq:P580 ?start } } "
                 "GROUP BY ?s ?pp ?o")
        r = None
        for attempt in range(8):
            try:
                r = session.post(SPARQL, data={"query": query, "format": "json"}, timeout=120)
            except requests.RequestException:      # dropped connection, timeout
                r = None
                time.sleep(min(120, 5 * 2 ** attempt))
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(120, float(r.headers.get("Retry-After", 5 * 2 ** attempt))))
                r = None
                continue
            r.raise_for_status()
            break
        if r is None:                              # left uncached, so a re-run retries it
            print(f"  ! batch {b // 150 + 1} failed after retries; re-run step 2 to fill it in")
            continue
        found = {}
        for x in r.json()["results"]["bindings"]:
            key = "|".join([x["s"]["value"].rsplit("/", 1)[-1], x["pp"]["value"].rsplit("/", 1)[-1],
                            x["o"]["value"].rsplit("/", 1)[-1]])
            found[key] = int(x["y"]["value"]) if "y" in x else None
        for k in batch:
            cache[k] = found.get(k)          # None = no start date (or statement not found)
        cache_file.write_text(json.dumps(cache))
        print(f"  {min(b + 150, len(todo)):,}/{len(todo):,}", flush=True)
        time.sleep(1)
    return cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["popqa", "head_to_tail"], default="popqa")
    ap.add_argument("--limit", type=int, help="first N questions only")
    ap.add_argument("--pageviews", choices=["dump", "api"], default="dump",
                    help="monthly pageview file (default) or the rate-limited pageviews API")
    ap.add_argument("--sample", type=int, help="N random questions (all question types), for a test")
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)

    d = pd.read_csv(DATA / f"{args.dataset}.csv")
    if args.limit:
        d = d.head(args.limit)
    if args.sample:
        d = d.sample(min(args.sample, len(d)), random_state=0).reset_index(drop=True)
    start, end, month = last_full_month()
    print(f"{len(d):,} questions | pageviews from {month}")

    # famous namesake
    pages = same_name_pages(set(d.subj.astype(str)))
    cands = {}
    for subj, own in zip(d.subj.astype(str), d.s_wiki_title.astype(str)):
        cands[(subj, own)] = [t for t in pages.get(subj, []) if t != own]
    titles = set(d.s_wiki_title.astype(str))
    for c in cands.values():
        titles.update(c[:MAX_NAMESAKES])
    if args.pageviews == "dump":
        views = monthly_views_dump(sorted(titles), start)
    else:
        views = monthly_views_api(sorted(titles), start, end)

    own_views, max_other, n_same = [], [], []
    for subj, own in zip(d.subj.astype(str), d.s_wiki_title.astype(str)):
        c = cands[(subj, own)]
        own_views.append(views.get(own))       # None if the lookup failed
        max_other.append(max((views[t] for t in c[:MAX_NAMESAKES] if t in views), default=0))
        n_same.append(len(c))
    d["subj_monthly_views"] = pd.array(own_views, dtype="Int64")
    d["max_namesake_views"] = max_other
    d["n_same_name_pages"] = n_same
    d["famous_namesake"] = (d.max_namesake_views > d.subj_monthly_views).astype("Int64")

    # popularity
    if d.s_pop.isna().all():                 # Head-to-Tail: no pageviews in the data
        d["s_pop"] = d.subj_monthly_views
    d["log_pop"] = np.log10(d.s_pop.clip(lower=0) + 1)

    # question type
    d["question_type"] = d.prop.astype(str)

    # recency
    if "subj_qid" in d and d.subj_qid.notna().any():
        rows = [(s, RELATION_PID.get(p), o) for s, p, o in zip(d.subj_qid, d.prop, d.obj_qid)]
        years = start_years(rows)
        y = [years.get(f"{s}|{p}|{o}") if p else None for s, p, o in rows]
        d["start_year"] = pd.array(y, dtype="Int64")
    else:
        d["start_year"] = pd.array([None] * len(d), dtype="Int64")
    d["recency_years"] = dt.date.today().year - d.start_year
    d["recency_missing"] = d.recency_years.isna().astype(int)

    d.to_csv(DATA / f"features_{args.dataset}.csv", index=False)
    print(f"\nwrote data/features_{args.dataset}.csv")
    print(f"famous namesake: {d.famous_namesake.mean():.1%} of questions | "
          f">=1 same-name page: {(d.n_same_name_pages > 0).mean():.1%}")
    print(f"recency available: {(1 - d.recency_missing.mean()):.1%} of questions")


if __name__ == "__main__":
    main()
