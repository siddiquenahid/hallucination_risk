"""Settings and helpers shared by every step: paths, models, prompt and the labeling rule."""
import json
import os
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent   # repository root
DATA = ROOT / "data"
CACHE = DATA / "cache"
OUT = ROOT / "outputs"
ANSWERS = OUT / "answers"
LABELED = OUT / "labeled"
RESULTS = OUT / "results"

UA = "hallucination-risk-study/1.0 (W&M CS680 student research project)"

# The three models of the proposal. The open models run on Kaggle (03_answer_open.py),
# Gemini through Google's API (04_answer_gemini.py).
MODELS = {
    "qwen": "unsloth/Qwen3.8-27B-unsloth-bnb-4bit",   # Qwen3.8-27B, already 4-bit
    "gemma": "unsloth/gemma-4-31B-it-unsloth-bnb-4bit",  # Gemma-4-31B-it, already 4-bit
    "gemini": "gemini-3.5-flash-lite",
}

# The prompt allows the model to refuse (proposal, Models and labels).
PROMPT = ("Answer the question with a short factual answer of a few words only.\n"
          "If you do not know the answer, reply exactly: I don't know\n"
          "Do not explain.\n\nQuestion: {q}\nAnswer:")

# PopQA relation -> Wikidata property, used to find the fact's start date (recency).
RELATION_PID = {
    "occupation": "P106", "place of birth": "P19", "genre": "P136", "father": "P22",
    "mother": "P25", "country": "P17", "producer": "P162", "director": "P57",
    "capital of": "P1376", "screenwriter": "P58", "composer": "P86", "color": "P462",
    "religion": "P140", "sport": "P641", "author": "P50", "capital": "P36",
}

LABELS = ("correct", "hallucinated", "abstained")
ABSTAIN_RE = re.compile("|".join([
    r"\bi (?:do not|don'?t) know\b", r"\bi'?m not sure\b", r"\bnot sure\b", r"\bno information\b",
    r"\bcannot (?:determine|find|answer|provide|verify)\b", r"\bcan'?t (?:determine|find|answer|provide|verify)\b",
    r"\bunable to\b", r"\bunknown\b", r"\bnot (?:publicly )?(?:available|documented|known|specified)\b",
]), re.I)


def normalize(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().casefold()
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\b(?:the|a|an)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def label_answer(answer, reference_answers):
    """Correct if a reference answer appears in the answer, abstained if empty or a refusal, else hallucinated."""
    if not isinstance(answer, str) or not answer.strip():
        return "abstained"
    a = normalize(answer)
    if any(normalize(r) and normalize(r) in a for r in reference_answers):
        return "correct"
    if ABSTAIN_RE.search(answer):
        return "abstained"
    return "hallucinated"


def references(cell):
    """PopQA stores the accepted answers as a JSON list."""
    return json.loads(cell) if isinstance(cell, str) else list(cell)


def load_api_key(key_name=None):
    """Environment first, then a .env file in the repository root."""
    names = (key_name,) if key_name else ("GEMINI_API_KEY", "GEMINI_API_KEY_2", "GOOGLE_API_KEY")
    for name in names:
        if os.environ.get(name):
            return os.environ[name]
    for path in (ROOT / ".env",):
        if path.exists():
            for line in path.read_text().splitlines():
                if "=" in line and not line.strip().startswith("#"):
                    name, value = line.removeprefix("export ").split("=", 1)
                    if name.strip() in names:
                        return value.strip().strip("\"'")
    return None


# Gemini 3.5 Flash-Lite returns no token probabilities ("Logprobs is not enabled for this
# model"), so its confidence is asked for in a second turn instead.
# Second turn for Gemini (verbalized confidence, wording after Tian et al., 2023). In a 50-question
# test it separated correct from hallucinated answers better than a 0-100 rating (AUROC 0.64 vs 0.57).
CONFIDENCE_PROMPT = ("What is the probability that your answer is correct? "
                     "Reply with only a number between 0.0 and 1.0, with no other words.")


def answers_path(model_key, dataset, pass_name):
    return ANSWERS / model_key / f"{dataset}_{pass_name}.csv"
