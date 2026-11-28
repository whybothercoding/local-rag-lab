#!/usr/bin/env python3
"""Build eval/external/: a small, fixed slice of XQuAD (English) for `make eval-external`.

XQuAD (Artetxe, Ruder, Yogatama 2019) holds 240 Wikipedia paragraphs and 1,190 questions from the SQuAD v1.1
development set; only its English file is used. Licence: CC BY-SA 4.0.
The source files are not committed; this script fetches them from a pinned commit, verifies their SHA-256,
and writes the slice. Run it once (needs the network); everything after that is offline.

Selection rule, fixed before any evaluation run and never revisited:
  1. Take articles in file order and drop the three whose subject is an individual person (BIOGRAPHIES).
  2. From each remaining article keep its first PARAGRAPHS paragraphs, and from each paragraph its first
     QUESTIONS questions, all in file order.
  3. Every kept paragraph becomes one document and every kept question one case (workspace xquad_en).
No thresholds, prompts or pipeline settings were looked at or changed to produce this slice. Remaining text is public
encyclopedic content: it names public figures incidentally and contains no data about private individuals.

    python eval/build_external_corpus.py            # fetch, verify, write eval/external/
    python eval/build_external_corpus.py --source DIR   # use an already downloaded xquad.en.json and licence from DIR
"""
import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "external"
COMMIT = "7d30520c717524000f0d9d2f9c10a069acd9d285"  # google-deepmind/xquad
RAW = f"https://raw.githubusercontent.com/google-deepmind/xquad/{COMMIT}/"
SHA256 = {
    "xquad.en.json": "e4c57d1c9143aaa1c5d265ba5987a65f4e69528d2a98f29d6e75019b10344f29",
    "CC-BY-SA4.0.txt": "25ddafc153e4cfdafd70729574ef1b44348e1814709e57680d55347038d3f92c",
}
BIOGRAPHIES = {"Nikola_Tesla", "Martin_Luther", "Genghis_Khan"}
PARAGRAPHS = 2
QUESTIONS = 2


def load(name: str, source: Path | None) -> bytes:
    data = (source / name).read_bytes() if source else urllib.request.urlopen(RAW + name, timeout=60).read()
    if hashlib.sha256(data).hexdigest() != SHA256[name]:
        sys.exit(f"{name}: SHA-256 does not match the pinned commit {COMMIT}")
    return data


def unanswerable_cases(data: dict, english_corpus: Path) -> list[dict]:
    """Questions the indexed documents cannot answer: every question of the three biography articles.

    Selection rule, fixed before any evaluation run: the articles left out of the corpus (BIOGRAPHIES) are about
    subjects no indexed paragraph covers, so a faithful system must abstain. A question is dropped when its English
    answer span occurs (case-insensitively) anywhere in the indexed English paragraphs, because an incidental
    mention could then answer it. Paragraphs alternate between the calibration and the test split (even / odd
    paragraph index within the article), so thresholds can be chosen on one half and checked on the other.
    """
    indexed = " ".join(f.read_text(encoding="utf-8").lower() for f in sorted(english_corpus.rglob("*.md")))
    cases: list[dict] = []
    for article in data:
        if article["title"] not in BIOGRAPHIES:
            continue
        for p, paragraph in enumerate(article["paragraphs"]):
            for qa in paragraph["qas"]:
                if qa["answers"][0]["text"].lower() in indexed:
                    continue
                cases.append({
                    "id": f"xu-en-en-{qa['id'][-8:]}", "suite": "external",
                    "split": "calibration" if p % 2 == 0 else "test", "lang": "en", "workspace": "xquad_en",
                    "question": qa["question"], "expect": "abstain",
                })
    return cases


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, help="directory that already holds the pinned source files")
    args = parser.parse_args()

    data = json.loads(load("xquad.en.json", args.source))["data"]
    licence = load("CC-BY-SA4.0.txt", args.source)

    shutil.rmtree(ROOT / "corpus", ignore_errors=True)
    folder = ROOT / "corpus" / "xquad_en" / "everyone"
    folder.mkdir(parents=True)
    cases: list[dict] = []
    for a, article in enumerate(data):
        if article["title"] in BIOGRAPHIES:
            continue
        for p, paragraph in enumerate(article["paragraphs"][:PARAGRAPHS]):
            name = f"a{a:02d}_p{p}.md"
            (folder / name).write_text(paragraph["context"].strip() + "\n", encoding="utf-8")
            for qa in paragraph["qas"][:QUESTIONS]:
                cases.append({
                    "id": f"xq-en-en-{qa['id'][-8:]}", "suite": "external", "split": "test",
                    "lang": "en", "workspace": "xquad_en", "question": qa["question"],
                    "expected_sources": [name], "expected_keywords": [qa["answers"][0]["text"]],
                })
    (ROOT / "cases.json").write_text(json.dumps(cases, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    unanswerable = unanswerable_cases(data, ROOT / "corpus" / "xquad_en" / "everyone")
    (ROOT / "unanswerable.json").write_text(json.dumps(unanswerable, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (ROOT / "LICENSE-CC-BY-SA-4.0.txt").write_bytes(licence)
    print(f"{len(cases)} cases, {len(unanswerable)} unanswerable cases, "
          f"{sum(1 for _ in (ROOT / 'corpus').rglob('*.md'))} documents")
    return 0


if __name__ == "__main__":
    sys.exit(main())
