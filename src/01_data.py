"""Step 1: build the PopQA question set (14,264 questions); optionally convert Head-to-Tail.
Usage: python src/01_data.py [--head-to-tail FILE]"""
import argparse
import json
from pathlib import Path
from urllib.parse import unquote

import pandas as pd

from common import DATA

POPQA_URL = "https://huggingface.co/datasets/akariasai/PopQA/resolve/main/test.tsv"


def build_popqa():
    p = pd.read_csv(POPQA_URL, sep="\t")
    print(f"PopQA: {len(p):,} questions")
    p = p[p.subj.notna()].reset_index(drop=True)
    print(f"dropped rows with no subject -> {len(p):,} questions, {p.subj_id.nunique():,} subjects")
    out = pd.DataFrame({
        "id": p.id, "subj": p.subj, "subj_id": p.subj_id, "prop": p.prop,
        "question": p.question, "possible_answers": p.possible_answers, "s_pop": p.s_pop,
        "s_wiki_title": p.s_wiki_title.fillna(p.subj),
        "subj_qid": p.s_uri.str.rsplit("/", n=1).str[-1],
        "obj_qid": p.o_uri.str.rsplit("/", n=1).str[-1],
    })
    # Re-asking with the full title (proposal, H2 evaluation) applies only to questions
    # whose subject has a more specific Wikipedia title than its name.
    out["title_differs"] = (out.s_wiki_title != out.subj).astype(int)
    out["q_full_title"] = [q.replace(s, t, 1) if d else q for q, s, t, d in
                           zip(out.question, out.subj, out.s_wiki_title, out.title_differs)]
    return out


def build_head_to_tail(path):
    raw = json.loads(Path(path).read_text())
    rows = []
    for bucket in ("head", "torso", "tail"):
        for i, (entity, template, question, answer) in enumerate(raw.get(bucket, [])):
            title = unquote(str(entity).rsplit("/", 1)[-1]).replace("_", " ")
            rows.append({
                "id": f"h2t-{bucket}-{i}", "subj": title, "subj_id": title,
                "prop": str(template), "question": question,
                "possible_answers": json.dumps([str(answer)]), "s_pop": None,
                "s_wiki_title": title, "subj_qid": None, "obj_qid": None,
                "bucket": bucket, "title_differs": 0, "q_full_title": question,
            })
    out = pd.DataFrame(rows)
    print(f"Head-to-Tail (DBpedia): {len(out):,} questions "
          f"({out.bucket.value_counts().to_dict()})")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head-to-tail", help="JSON written by head_to_tail_dbpedia.py")
    args = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)

    popqa = build_popqa()
    popqa.to_csv(DATA / "popqa.csv", index=False)
    print(f"wrote data/popqa.csv | {popqa.title_differs.sum():,} questions will be re-asked "
          "with the full title")

    if args.head_to_tail:
        h = build_head_to_tail(args.head_to_tail)
        h.to_csv(DATA / "head_to_tail.csv", index=False)
        print("wrote data/head_to_tail.csv")


if __name__ == "__main__":
    main()
