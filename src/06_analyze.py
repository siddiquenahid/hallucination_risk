"""Step 6: test H1-H3, the ablation, flagging and the confidence check, separately for each model.
Usage: python src/06_analyze.py [--dataset popqa] [--repeats 10]"""
import argparse

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.contingency_tables import mcnemar

from common import LABELED, RESULTS

ROUTE_SHARE = 0.20
BOOTSTRAP = 2000
MIN_ANSWERS = 100


def blocks(d):
    """The four features as column blocks; recency is 0 where missing, with a missing indicator."""
    return {"popularity": d[["log_pop"]].astype(float),
            "question type": pd.get_dummies(d.question_type, prefix="qt", dtype=float),
            "famous namesake": d[["famous_namesake"]].astype(float),
            "recency": pd.DataFrame({"recency": d.recency_years.fillna(0).astype(float),
                                     "recency_missing": d.recency_missing.astype(float)}, index=d.index)}


def design(d):
    b = blocks(d)
    return {"B1": b["popularity"], "B2": pd.concat([b["popularity"], b["question type"]], axis=1),
            "full": pd.concat(b.values(), axis=1)}


def grouped_splits(y, g, repeats):
    """5-fold splits grouped by subject, repeated with different seeds. H1 and the ablation
    use the same splits."""
    for r in range(repeats):
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=r).split(np.zeros(len(y)), y, g):
            if len(np.unique(y[te])) == 2:
                yield r, tr, te


def fit_lr(X, y):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(X, y)


def mallen_cutoffs(log_pop, qtype, y):
    """Per question type, the popularity cutoff t maximizing the accuracy of
    'hallucinated if log_pop < t' on the training split."""
    def best(lp, yy):
        cands = np.unique(np.quantile(lp, np.linspace(0, 1, 51)))
        accs = [((lp < t) == yy).mean() for t in cands]
        return cands[int(np.argmax(accs))]
    cut = {"__all__": best(log_pop, y)}
    for q in np.unique(qtype):
        m = qtype == q
        if m.sum() >= 10:
            cut[q] = best(log_pop[m], y[m])
    return cut


def corrected_ttest(gain, test_train_ratio):
    """One-sided corrected resampled t-test (Nadeau and Bengio, 2003) on per-split gains; also the naive p."""
    j, m, v = len(gain), gain.mean(), gain.var(ddof=1)
    corrected = stats.t.sf(m / np.sqrt((1 / j + test_train_ratio) * v), j - 1)
    return corrected, stats.t.sf(m / np.sqrt(v / j), j - 1)


def bootstrap_gain(y, new, old, groups, n=BOOTSTRAP, seed=0):
    """95% interval of AUROC(new) - AUROC(old), resampling whole subjects with replacement."""
    codes = pd.factorize(groups)[0]
    k, rng, gains = codes.max() + 1, np.random.default_rng(seed), []
    for _ in range(n):
        w = np.bincount(rng.integers(0, k, k), minlength=k)[codes]
        gains.append(roc_auc_score(y, new, sample_weight=w) - roc_auc_score(y, old, sample_weight=w))
    return np.percentile(gains, [2.5, 97.5])


def h1(d, repeats):
    X, y, g = design(d), d.hallucinated.to_numpy(), d.subj_id.astype(str).to_numpy()
    lp, qt = d.log_pop.to_numpy(float), d.question_type.astype(str).to_numpy()
    rows, ratios, oof, oof_b2 = [], [], np.zeros(len(d)), np.zeros(len(d))
    for r, tr, te in grouped_splits(y, g, repeats):
        s = {}
        for name in ("B1", "B2", "full"):
            p = fit_lr(X[name].iloc[tr], y[tr]).predict_proba(X[name].iloc[te])[:, 1]
            s[name] = roc_auc_score(y[te], p)
            if r == 0 and name == "full":
                oof[te] = p
            elif r == 0 and name == "B2":
                oof_b2[te] = p
        cut = mallen_cutoffs(lp[tr], qt[tr], y[tr])
        s["B3"] = roc_auc_score(y[te], [cut.get(q, cut["__all__"]) - v for q, v in zip(qt[te], lp[te])])
        rows.append(s)
        ratios.append(len(te) / len(tr))
    a = pd.DataFrame(rows)
    wins = (a.full > a[["B1", "B2", "B3"]].max(axis=1)).mean()
    verdict = "supported" if wins > 0.5 else "rejected"
    names = {"B1": "popularity alone", "B2": "LR on popularity + question type",
             "B3": "Mallen et al. per-question-type cutoff", "full": "all four features (ours)"}
    lines = ["| model | mean AUROC | sd |", "|---|---|---|"]
    for k in ("B1", "B2", "B3", "full"):
        lines.append(f"| {names[k]} | {a[k].mean():.3f} | {a[k].std():.3f} |")
    lines += ["", f"Full model has the highest AUROC in **{wins:.0%}** of {len(a)} splits "
              f"({repeats} repeats x 5 folds, grouped by subject) -> **H1 {verdict}**."]
    ratio = float(np.mean(ratios))
    p = {k: corrected_ttest((a.full - a[k]).to_numpy(), ratio) for k in ("B1", "B2", "B3")}
    lo, hi = bootstrap_gain(y, oof, oof_b2, g)
    lines += ["", f"Gain over popularity + question type: {(a.full - a.B2).mean():+.3f}. "
              f"One-sided corrected resampled t-test: p = {p['B2'][0]:.2g} (naive t-test p = {p['B2'][1]:.2g}). "
              f"Against popularity alone p = {p['B1'][0]:.2g}, against the cutoff p = {p['B3'][0]:.2g}.",
              f"Bootstrap over subjects ({BOOTSTRAP:,} resamples), 95% interval of the out-of-fold gain "
              f"over popularity + question type: [{lo:+.3f}, {hi:+.3f}]."]
    return lines, oof, verdict


def ablation(d, repeats):
    """Leave-one-feature-out: the AUROC of the full model minus the AUROC without one
    feature, on the same splits as H1. A positive drop means the feature helps."""
    b, y, g = blocks(d), d.hallucinated.to_numpy(), d.subj_id.astype(str).to_numpy()
    rows = []
    for _, tr, te in grouped_splits(y, g, repeats):
        def auroc(X):
            return roc_auc_score(y[te], fit_lr(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1])
        s = {"full": auroc(pd.concat(b.values(), axis=1))}
        for name in b:
            s[name] = s["full"] - auroc(pd.concat([v for k, v in b.items() if k != name], axis=1))
        rows.append(s)
    a = pd.DataFrame(rows)
    lines = ["| feature left out | mean AUROC drop | sd | splits where AUROC drops |", "|---|---|---|---|"]
    lines += [f"| {k} | {a[k].mean():+.3f} | {a[k].std():.3f} | {(a[k] > 0).mean():.0%} |" for k in b]
    lines += ["", f"All four features: mean AUROC {a.full.mean():.3f} over {len(a)} splits "
              "(the H1 splits)."]
    return lines


def h2(d, plain_full):
    lines = []
    if d.famous_namesake.nunique() < 2:
        return ["famous namesake has a single value in this data; H2 cannot be tested"], "n/a"
    m = smf.logit("hallucinated ~ famous_namesake + log_pop + C(question_type)", data=d).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": d.subj_id.astype(str)})
    orr = np.exp(m.params.famous_namesake)
    lo, hi = np.exp(m.conf_int().loc["famous_namesake"])
    verdict = "supported" if lo > 1 else "rejected"
    lines += [f"Odds ratio of famous namesake: **{orr:.2f}** (95% CI {lo:.2f}-{hi:.2f}, "
              f"p = {m.pvalues.famous_namesake:.2g}) -> **H2 {verdict}**.",
              f"Hallucination rate: {d[d.famous_namesake == 1].hallucinated.mean():.1%} with a famous namesake, "
              f"{d[d.famous_namesake == 0].hallucinated.mean():.1%} without."]
    if plain_full is not None and len(plain_full):
        t = pd.crosstab(plain_full.label_plain, plain_full.label_full, margins=True)
        c = pd.crosstab(plain_full.label_plain == "correct", plain_full.label_full == "correct") \
            .reindex(index=[False, True], columns=[False, True], fill_value=0)
        h = plain_full[plain_full.label_plain == "hallucinated"]
        lines += ["", f"Full-title pass ({len(plain_full):,} questions whose subject has a more specific "
                  "Wikipedia title; rows = plain question, columns = full title):", "",
                  "| plain \\ full title | " + " | ".join(map(str, t.columns)) + " |",
                  "|---" * (len(t.columns) + 1) + "|"]
        lines += [f"| {i} | " + " | ".join(str(v) for v in r) + " |" for i, r in t.iterrows()]
        lines += ["", f"Giving the full title fixed {int(c.loc[False, True]):,} answers and broke "
                  f"{int(c.loc[True, False]):,} (exact McNemar p = {mcnemar(c.values, exact=True).pvalue:.2g}).",
                  f"Of {len(h):,} plain hallucinations, {(h.label_full == 'correct').mean():.0%} became correct "
                  f"(ambiguous question), {(h.label_full == 'abstained').mean():.0%} became abstentions, and "
                  f"{(h.label_full == 'hallucinated').mean():.0%} stayed hallucinated (model error)."]
    return lines, verdict


def h3(d):
    grp = pd.qcut(d.log_pop.rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
    t = pd.crosstab(grp, d.label, normalize="index").reindex(columns=["correct", "hallucinated", "abstained"],
                                                             fill_value=0).mul(100)
    t["all wrong"] = t.hallucinated + t.abstained
    slope = smf.logit("abstained ~ log_pop", data=d).fit(disp=0)
    falls = slope.params.log_pop < 0 and slope.pvalues.log_pop < 0.05
    var_h, var_w = np.ptp(t.hallucinated), np.ptp(t["all wrong"])
    verdict = "supported" if falls and var_h < var_w else "rejected"
    lines = ["| popularity group (1 = least popular) | correct % | hallucinated % | abstained % | all wrong % |",
             "|---|---|---|---|---|"]
    lines += [f"| {i} | {r.correct:.1f} | {r.hallucinated:.1f} | {r.abstained:.1f} | {r['all wrong']:.1f} |"
              for i, r in t.iterrows()]
    lines += ["", f"Abstention slope on popularity: {slope.params.log_pop:+.2f} (p = {slope.pvalues.log_pop:.2g}). "
              f"Range across groups: hallucinated {var_h:.1f} points, all wrong {var_w:.1f} points "
              f"-> **H3 {verdict}**."]
    return lines, verdict


def routing(y, scores):
    k = int(len(scores) * ROUTE_SHARE)
    caught = y[np.argsort(-scores)[:k]].sum() / max(1, y.sum())
    return [f"The riskiest {ROUTE_SHARE:.0%} of questions contain **{caught:.0%}** of all hallucinations "
            f"(random flagging: {ROUTE_SHARE:.0%})."]


def confidence_check(d, repeats):
    if "confidence" not in d or d.confidence.notna().sum() == 0:
        return ["No confidence scores in these answers."]
    kind = d.confidence_type.dropna().iloc[0] if "confidence_type" in d else "confidence"
    med = d.groupby("label").confidence.median().reindex(["correct", "hallucinated", "abstained"])
    lines = [f"Confidence ({kind.replace('_', ' ')}), median per label: " +
             ", ".join(f"{k} {v:.2f}" for k, v in med.items() if pd.notna(v)) + "."]
    cut = med.get("correct")
    if pd.isna(cut):
        return lines
    keep = (d.label != "hallucinated") | (d.confidence >= cut)
    share = (d.label == "hallucinated") & keep
    lines.append(f"{share.sum() / max(1, (d.label == 'hallucinated').sum()):.0%} of hallucinations are at "
                 f"least as confident as the median correct answer ({cut:.2f}); re-running with only these:")
    sub = d[keep].reset_index(drop=True)
    if sub.hallucinated.nunique() < 2:
        return lines + ["too few confident hallucinations to re-run"]
    l1, _, v1 = h1(sub, repeats)
    l2, v2 = h2(sub, None)
    return lines + ["", f"- H1 with confident hallucinations only: **{v1}** ({next(x for x in l1 if 'highest AUROC' in x).split('**')[1]} of splits won)",
                    f"- H2 with confident hallucinations only: **{v2}** ({l2[0].split('(')[0].strip()})"]


def hand_check():
    f = LABELED / "review_300.csv"
    if not f.exists():
        return ["review_300.csv not written yet"]
    r = pd.read_csv(f, dtype={"your_label": str})
    r = r[r.your_label.fillna("").str.strip() != ""]
    if r.empty:
        return ["No hand labels entered yet (fill `your_label` in outputs/labeled/review_300.csv)."]
    agree = (r.your_label.str.strip().str.lower() == r.label).groupby(r.model_key).mean()
    return [f"{len(r)} answers hand-checked; automatic labels agree on "
            f"{(r.your_label.str.strip().str.lower() == r.label).mean():.1%} "
            f"({', '.join(f'{m} {v:.0%}' for m, v in agree.items())})."]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["popqa", "head_to_tail"], default="popqa")
    ap.add_argument("--repeats", type=int, default=10)
    args = ap.parse_args()
    out = RESULTS / args.dataset
    out.mkdir(parents=True, exist_ok=True)

    files = sorted(LABELED.glob(f"*_{args.dataset}.csv"))
    if not files:
        raise SystemExit("no labeled answers: run 05_label.py first")
    report, summary = [f"# Results on {args.dataset}", ""], []
    for f in files:
        m = f.name[: -len(f"_{args.dataset}.csv")]
        d = pd.read_csv(f)
        plain = d[d["pass"] == "plain"]
        unpriced = plain.famous_namesake.isna().sum()   # pageview lookup failed in step 2
        plain = plain.dropna(subset=["famous_namesake"]).reset_index(drop=True)
        if unpriced:
            print(f"  {unpriced:,} questions left out: no pageviews for the subject (re-run step 2)")
        plain["hallucinated"] = (plain.label == "hallucinated").astype(int)
        plain["abstained"] = (plain.label == "abstained").astype(int)
        full = d[d["pass"] == "full_title"][["id", "label"]]
        pf = plain[plain.title_differs == 1][["id", "label"]].merge(full, on="id", suffixes=("_plain", "_full"))

        print(f"\n== {m}: {len(plain):,} plain answers")
        if len(plain) < MIN_ANSWERS or plain.hallucinated.nunique() < 2:
            print(f"  skipped: needs at least {MIN_ANSWERS} answers including some hallucinations")
            report += [f"## {m}", "", f"Skipped: only {len(plain):,} answers so far.", ""]
            continue
        l1, oof, v1 = h1(plain, args.repeats)
        la = ablation(plain, args.repeats)
        l2, v2 = h2(plain, pf)
        l3, v3 = h3(plain)
        lr = routing(plain.hallucinated.to_numpy(), oof)
        lc = confidence_check(plain, max(1, args.repeats // 3))
        mix = plain.label.value_counts(normalize=True).reindex(["correct", "hallucinated", "abstained"]).fillna(0)
        report += [f"## {m} ({d.model.iloc[0]})", "",
                   f"{len(plain):,} questions | " + " | ".join(f"{k} {v:.1%}" for k, v in mix.items()), "",
                   "### H1", "", *l1, "", "### Ablation", "", *la, "",
                   "### H2", "", *l2, "", "### H3", "", *l3, "",
                   "### Routing", "", *lr, "", "### Confidence", "", *lc, ""]
        summary.append(f"| {m} | {v1} | {v2} | {v3} |")
        pd.DataFrame({"id": plain.id, "risk": oof, "label": plain.label}).to_csv(
            out / f"risk_scores_{m}.csv", index=False)

    report[2:2] = ["| model | H1 | H2 | H3 |", "|---|---|---|---|", *summary, "",
                   "### Hand check", "", *hand_check(), ""]
    (out / "results.md").write_text("\n".join(report) + "\n")
    print("\n".join(report[:8 + len(summary)]))
    print(f"\nwrote {out / 'results.md'}")


if __name__ == "__main__":
    main()
