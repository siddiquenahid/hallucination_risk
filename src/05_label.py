"""Step 5: label every answer correct, hallucinated or abstained, and write the hand-check sheet.
Usage: python src/05_label.py [--dataset popqa]"""
import argparse

import pandas as pd

from common import ANSWERS, DATA, LABELED, label_answer, references

REVIEW_N = 300


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["popqa", "head_to_tail"], default="popqa")
    args = ap.parse_args()
    LABELED.mkdir(parents=True, exist_ok=True)

    feats = pd.read_csv(DATA / f"features_{args.dataset}.csv")
    models = sorted(p.name for p in ANSWERS.iterdir() if p.is_dir()) if ANSWERS.exists() else []
    if not models:
        raise SystemExit("no answers yet: run 03_answer_open.py or 04_answer_gemini.py first")

    review_parts = []
    for m in models:
        parts = []
        for pass_name in ("plain", "full_title"):
            f = ANSWERS / m / f"{args.dataset}_{pass_name}.csv"
            if f.exists():
                a = pd.read_csv(f).drop_duplicates("id", keep="last")
                cols = [c for c in ("id", "asked", "answer", "confidence", "confidence_type", "model")
                        if c in a]
                parts.append(feats.merge(a[cols], on="id")
                             .assign(**{"pass": pass_name}))
        if not parts:
            continue
        d = pd.concat(parts, ignore_index=True)
        d["label"] = [label_answer(a, references(r)) for a, r in zip(d.answer, d.possible_answers)]
        d.to_csv(LABELED / f"{m}_{args.dataset}.csv", index=False)
        plain = d[d["pass"] == "plain"]
        mix = plain.label.value_counts(normalize=True).reindex(["correct", "hallucinated", "abstained"])
        print(f"{m:7} {len(plain):>6,} plain answers | " +
              " | ".join(f"{k} {v:.1%}" for k, v in mix.fillna(0).items()))
        review_parts.append(plain.sample(min(REVIEW_N // 3, len(plain)), random_state=0)
                            .assign(model_key=m))

    review_file = LABELED / "review_300.csv"
    review = pd.concat(review_parts)[["model_key", "id", "question", "answer", "possible_answers", "label"]]
    review["your_label"] = ""
    if review_file.exists():                       # keep hand labels already entered
        old = pd.read_csv(review_file, dtype={"your_label": str}).dropna(subset=["your_label"])
        review = review.drop(columns="your_label").merge(
            old[["model_key", "id", "your_label"]], on=["model_key", "id"], how="left")
    review.to_csv(review_file, index=False)
    print(f"wrote {review_file.relative_to(LABELED.parent.parent)} "
          "(fill your_label with correct / hallucinated / abstained)")


if __name__ == "__main__":
    main()
