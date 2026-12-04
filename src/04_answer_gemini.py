"""Step 4: Gemini 3.5 Flash-Lite answers every question through the Gemini API (key in GEMINI_API_KEY).
Usage: python src/04_answer_gemini.py [--limit 20]"""
import argparse
import re
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from common import CONFIDENCE_PROMPT, DATA, MODELS, PROMPT, answers_path, load_api_key

RETRYABLE = ("429", "RESOURCE_EXHAUSTED", "500", "503", "UNAVAILABLE", "DEADLINE")


def call(client, model, cfg, contents):
    for attempt in range(6):
        try:
            r = client.models.generate_content(model=model, config=cfg, contents=contents)
            return (r.text or "").strip(), None
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            if any(k in msg for k in RETRYABLE):
                time.sleep(min(120, 5 * 2 ** attempt))
                continue
            return None, msg
    return None, "gave up after retries"


def parse_probability(reply):
    """'0.85' -> 0.85; a percentage such as '85' or '85%' -> 0.85; no number -> None."""
    m = re.search(r"\d*\.?\d+", reply or "")
    if not m:
        return None
    p = float(m.group())
    return min(1.0, p / 100 if p > 1 else p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["popqa", "head_to_tail"], default="popqa")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--rpm", type=float, default=600.0, help="API requests per minute (all workers)")
    ap.add_argument("--workers", type=int, default=8, help="questions sent at the same time")
    ap.add_argument("--no-confidence", action="store_true", help="skip the confidence question")
    ap.add_argument("--key-name", help="which .env variable holds the key")
    args = ap.parse_args()

    from google import genai
    from google.genai import types

    key = load_api_key(args.key_name)
    if not key:
        raise SystemExit("No Gemini API key found in the environment or .env")
    client = genai.Client(api_key=key)
    model = MODELS["gemini"]
    cfg = types.GenerateContentConfig(temperature=0, max_output_tokens=64)
    conf_cfg = types.GenerateContentConfig(temperature=0, max_output_tokens=16)

    def answer_one(row):
        prompt = PROMPT.format(q=row.asked)
        answer, err = call(client, model, cfg, prompt)
        conf = None
        if answer is not None and not args.no_confidence:
            turns = [types.Content(role="user", parts=[types.Part(text=prompt)]),
                     types.Content(role="model", parts=[types.Part(text=answer or " ")]),
                     types.Content(role="user", parts=[types.Part(text=CONFIDENCE_PROMPT)])]
            reply, _ = call(client, model, conf_cfg, turns)
            conf = parse_probability(reply)
        return row, answer, conf, err

    d = pd.read_csv(DATA / f"{args.dataset}.csv")
    if args.limit:
        d = d.head(args.limit)
    passes = {"plain": d.assign(asked=d.question),
              "full_title": d[d.title_differs == 1].assign(asked=lambda x: x.q_full_title)}
    interval = 60.0 / args.rpm * (1 if args.no_confidence else 2)   # seconds between questions
    chunk_size = args.workers * 4

    with ThreadPoolExecutor(args.workers) as pool:
        for name, rows in passes.items():
            path = answers_path("gemini", args.dataset, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            done = set(pd.read_csv(path).dropna(subset=["answer"]).id) if path.exists() else set()
            todo = rows[~rows.id.isin(done)]
            print(f"{model} {name}: {len(done):,} done, {len(todo):,} to go", flush=True)
            failures, n, t_start = 0, 0, time.time()
            for start in range(0, len(todo), chunk_size):
                futures = []
                for row in todo.iloc[start:start + chunk_size].itertuples(index=False):
                    futures.append(pool.submit(answer_one, row))
                    time.sleep(interval)
                out = []
                for f in futures:
                    row, answer, conf, err = f.result()
                    if answer is None:
                        failures += 1
                        print(f"  ! {row.id}: {err[:200]}")
                        continue
                    failures = 0
                    out.append({"id": row.id, "asked": row.asked, "answer": answer, "confidence": conf,
                                "confidence_type": "verbalized_probability", "model": model})
                if out:
                    pd.DataFrame(out).to_csv(path, mode="a", header=not path.exists(), index=False)
                n += len(futures)
                rate = n / max(1e-9, time.time() - t_start) * 60
                print(f"  {n:,}/{len(todo):,} | {rate:.0f} questions/min | "
                      f"~{(len(todo) - n) / max(rate, 1e-9) / 60:.1f} h left", flush=True)
                if failures >= 3:
                    raise SystemExit("stopping after 3 failures in a row; re-run to resume")


if __name__ == "__main__":
    main()
