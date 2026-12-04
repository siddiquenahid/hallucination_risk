"""Step 3: Qwen and Gemma answer every question (4-bit, greedy decoding, two T4 GPUs on Kaggle).
Usage: python src/03_answer_open.py --model qwen|gemma [--dry-run]"""
import argparse
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA, MODELS, PROMPT, answers_path

MAX_NEW_TOKENS = 24


def gpu_plan(torch, model_id, quantize):
    from huggingface_hub import HfApi
    n = torch.cuda.device_count()
    usable = [torch.cuda.get_device_properties(i).total_memory / 2**30 - 1.5 for i in range(n)]
    info = HfApi().model_info(model_id, files_metadata=True)
    disk = sum(x.size or 0 for x in info.siblings if x.rfilename.endswith(".safetensors")) / 2**30
    need = disk * (0.3 if quantize else 1.0)
    print(f"{n} GPU(s) | {sum(usable):.1f} GiB usable | {model_id} needs ~{need:.1f} GiB")
    if n == 0 or need > sum(usable):
        raise RuntimeError(f"{model_id} needs ~{need:.0f} GiB but only {sum(usable):.0f} GiB is usable. "
                           "On Kaggle choose Settings -> Accelerator -> GPU T4 x2.")
    return {i: f"{u:.1f}GiB" for i, u in enumerate(usable)}


def load_model(model_id):
    import torch
    from transformers import (AutoModelForCausalLM, AutoModelForImageTextToText,
                              AutoTokenizer, BitsAndBytesConfig)
    quantize = "bnb-4bit" not in model_id          # pre-quantized repos are loaded as they are
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {"device_map": "sequential", "max_memory": gpu_plan(torch, model_id, quantize)}
    if quantize:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    problem = None
    for cls in (AutoModelForCausalLM, AutoModelForImageTextToText):   # text-only first
        try:
            model, info = cls.from_pretrained(model_id, dtype=torch.float16,
                                              output_loading_info=True, **kw)
        except ValueError as e:
            if "Unrecognized configuration class" not in str(e):
                raise
            problem = e
            continue
        if info.get("missing_keys"):
            problem = RuntimeError(f"{cls.__name__} left {len(info['missing_keys'])} weights uninitialized")
            del model
            torch.cuda.empty_cache()
            continue
        print(f"loaded {model_id} as {type(model).__name__}")
        return tok, model.eval()
    raise RuntimeError(f"could not load {model_id}") from problem


class Answerer:
    def __init__(self, model_id, dry_run):
        self.dry_run = dry_run
        if not dry_run:
            self.tok, self.model = load_model(model_id)

    def chat(self, text):
        msgs = [{"role": "user", "content": text}]
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def __call__(self, questions):
        """-> list of (answer, confidence), confidence = mean probability of the answer's tokens"""
        if self.dry_run:
            rng = np.random.default_rng(len(questions))
            return [(str(rng.choice(["I don't know", "Paris", "Somebody Else"])), float(rng.uniform()))
                    for _ in questions]
        import torch
        enc = self.tok([self.chat(PROMPT.format(q=q)) for q in questions],
                       return_tensors="pt", padding=True).to(self.model.device)
        with torch.no_grad():
            g = self.model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                    output_scores=True, return_dict_in_generate=True,
                                    pad_token_id=self.tok.pad_token_id)
        new = g.sequences[:, enc.input_ids.shape[1]:]
        logp = self.model.compute_transition_scores(g.sequences, g.scores, normalize_logits=True)
        stop = {self.tok.pad_token_id, self.tok.eos_token_id}
        out = []
        for j in range(new.shape[0]):
            keep = torch.tensor([t not in stop for t in new[j].tolist()], device=logp.device)
            conf = logp[j][keep].float().mean().exp().item() if keep.any() else float("nan")
            text = re.sub(r"<think>.*?</think>", "", self.tok.decode(new[j], skip_special_tokens=True),
                          flags=re.S).strip()
            out.append((text.splitlines()[0].strip() if text else "", conf))
        return out


def load_done(path, resume_dirs):
    path.parent.mkdir(parents=True, exist_ok=True)
    # os.walk with followlinks: Kaggle mounts inputs as links, which Path.glob("**") does not follow
    paths = [path] + [Path(r) / path.name for d in resume_dirs if d.exists()
                      for r, _, files in os.walk(d, followlinks=True)
                      if path.name in files and Path(r).name == path.parent.name]
    frames = [pd.read_csv(p) for p in paths if p.exists()]
    if not frames:
        return pd.DataFrame(columns=["id", "asked", "answer", "model"])
    done = pd.concat(frames, ignore_index=True).drop_duplicates("id", keep="last")
    done.to_csv(path, index=False)                # carry earlier sessions' answers forward
    return done


def run_pass(answerer, rows, path, model_id, batch, deadline, resume_dirs):
    done = load_done(path, resume_dirs)
    todo = rows[~rows.id.isin(done.id)]
    todo = todo.iloc[np.argsort(todo.asked.str.len().to_numpy(), kind="stable")]  # less padding
    print(f"{path.name}: {len(done):,} done, {len(todo):,} to go", flush=True)
    i, t0 = 0, time.time()
    while i < len(todo):
        if time.time() > deadline:
            print("time budget reached; re-run with this output attached to continue")
            return False
        chunk = todo.iloc[i:i + batch]
        try:
            answers = answerer(list(chunk.asked))
        except Exception as e:  # noqa: BLE001
            if "out of memory" in str(e).lower() and batch > 1:
                import torch
                torch.cuda.empty_cache()
                batch //= 2
                print(f"  out of memory, batch size now {batch}")
                continue
            raise
        pd.DataFrame({"id": chunk.id.to_numpy(), "asked": chunk.asked.to_numpy(),
                      "answer": [a for a, _ in answers], "confidence": [c for _, c in answers],
                      "confidence_type": "token_probability", "model": model_id}).to_csv(
            path, mode="a", header=not path.exists(), index=False)
        i += len(chunk)
        if (i // len(chunk)) % 20 == 0 or i >= len(todo):
            rate = i / max(1e-9, time.time() - t0)
            print(f"  {i:,}/{len(todo):,} | {rate:.2f} q/s | ~{(len(todo) - i) / max(rate, 1e-9) / 3600:.1f} h left",
                  flush=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qwen", "gemma"], required=True)
    ap.add_argument("--dataset", choices=["popqa", "head_to_tail"], default="popqa")
    ap.add_argument("--limit", type=int, help="first N questions only (smoke test)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--hours", type=float, default=11.0, help="stop before Kaggle's 12 h limit")
    ap.add_argument("--resume-dir", type=Path, action="append", default=[Path("/kaggle/input")])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    model_id = MODELS[args.model]
    d = pd.read_csv(DATA / f"{args.dataset}.csv")
    if args.limit:
        d = d.head(args.limit)
    answerer = Answerer(model_id, args.dry_run)
    if not args.dry_run:
        check = answerer(["What is the capital of France?"])[0][0]
        assert "paris" in check.lower(), f"sanity check failed: {check!r}"
        print(f"sanity check passed: {check!r}")

    deadline = time.time() + args.hours * 3600
    passes = {"plain": d.assign(asked=d.question),
              "full_title": d[d.title_differs == 1].assign(asked=lambda x: x.q_full_title)}
    for name, rows in passes.items():
        if len(rows) and not run_pass(answerer, rows, answers_path(args.model, args.dataset, name),
                                      model_id, args.batch, deadline, args.resume_dir):
            break


if __name__ == "__main__":
    main()
