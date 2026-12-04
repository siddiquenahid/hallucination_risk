"""Step 7: check whether questions that every model hallucinates on are ambiguous.
Usage: python src/07_error_analysis.py [--dataset popqa]"""
import argparse

import pandas as pd

from common import LABELED, RESULTS

REVIEW_N = 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["popqa", "head_to_tail"], default="popqa")
    args = ap.parse_args()
    out = RESULTS / args.dataset
    out.mkdir(parents=True, exist_ok=True)

    files = sorted(LABELED.glob(f"*_{args.dataset}.csv"))
    if len(files) < 2:
        raise SystemExit("needs labeled answers from at least two models (run 05_label.py)")
    per_model, full = [], []
    for f in files:
        m = f.name[: -len(f"_{args.dataset}.csv")]
        d = pd.read_csv(f)
        per_model.append(d[d["pass"] == "plain"].set_index("id").label.rename(m))
        full.append(d[d["pass"] == "full_title"].set_index("id").label.rename(m))
    models = [s.name for s in per_model]
    labels = pd.concat(per_model, axis=1, join="inner")
    base = pd.read_csv(files[0])
    base = base[base["pass"] == "plain"].drop_duplicates("id").set_index("id").loc[labels.index]
    labels["n_hallucinated"] = (labels[models] == "hallucinated").sum(axis=1)
    k = len(models)

    full_labels = pd.concat(full, axis=1)
    fixed = ((labels[models] == "hallucinated") &
             (full_labels.reindex(labels.index)[models] == "correct")).sum(axis=1)
    groups = {f"all {k} models": labels.n_hallucinated == k,
              f"1 to {k - 1} models": labels.n_hallucinated.between(1, k - 1),
              "no model": labels.n_hallucinated == 0}

    lines = [f"# Error analysis on {args.dataset}", "",
             f"{len(labels):,} questions answered by all of: {', '.join(models)}.", "",
             "| hallucinated by | questions | famous namesake | title differs from name | "
             "median monthly pageviews | full title fixed at least one model |",
             "|---|---|---|---|---|---|"]
    for name, mask in groups.items():
        b, t = base[mask], labels[mask]
        has_full = b.title_differs == 1
        fixed_share = (fixed[mask][has_full] > 0).mean() if has_full.any() else float("nan")
        lines.append(f"| {name} | {mask.sum():,} | {b.famous_namesake.mean():.0%} | "
                     f"{b.title_differs.mean():.0%} | {b.s_pop.median():,.0f} | {fixed_share:.0%} |")

    top_types = base[groups[f"all {k} models"]].question_type.value_counts(normalize=True).head(5)
    lines += ["", f"Most common question types among questions all {k} models hallucinate on: " +
              ", ".join(f"{q} {v:.0%}" for q, v in top_types.items()) + ".", "",
              "The last column counts questions re-asked with their full Wikipedia title where at "
              "least one model went from hallucinated to correct, a sign that the plain question "
              "was ambiguous.", ""]

    review_file = out / "ambiguity_review.csv"
    pick = base[groups[f"all {k} models"]].sample(
        min(REVIEW_N, int(groups[f"all {k} models"].sum())), random_state=0)
    review = pick.reset_index()[["id", "question", "possible_answers", "s_wiki_title",
                                 "famous_namesake", "title_differs"]]
    for m in models:
        ans = pd.read_csv(LABELED / f"{m}_{args.dataset}.csv")
        ans = ans[ans["pass"] == "plain"].set_index("id").answer
        review[f"answer_{m}"] = review.id.map(ans)
    review["ambiguous"], review["note"] = "", ""
    if review_file.exists():
        old = pd.read_csv(review_file, dtype=str).fillna("")
        old = old[old.ambiguous.str.strip() != ""][["id", "ambiguous", "note"]]
        old["id"] = old.id.astype(review.id.dtype)
        review = review.drop(columns=["ambiguous", "note"]).merge(old, on="id", how="left")
        done = review.ambiguous.fillna("").str.strip().str.lower()
        other = review.note.fillna("").str.strip().str.lower().str.startswith("other entity")
        if (done != "").any():
            lines.append(f"Hand check: in {other.sum()} of {(done != '').sum()} reviewed questions, "
                         f"the wrong answers point to another entity with the same name.")
    review.to_csv(review_file, index=False)
    (out / "error_analysis.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out / 'error_analysis.md'} and {review_file.name} (fill `ambiguous` with yes / no)")


if __name__ == "__main__":
    main()
