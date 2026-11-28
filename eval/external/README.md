# External slice: XQuAD (English)

A fixed slice of a public benchmark, run separately with `make eval-external` (opt-in, not part of `make eval` or CI). It is reported, never gated, and no threshold, prompt or setting was changed after seeing it.

- **Source:** XQuAD, Artetxe, Ruder and Yogatama, "On the Cross-lingual Transferability of Monolingual Representations" (2019), <https://github.com/google-deepmind/xquad> at commit `7d30520c717524000f0d9d2f9c10a069acd9d285`. 240 Wikipedia paragraphs and 1,190 questions from the SQuAD v1.1 development set, professionally translated; parallel across languages.
- **Unanswerable cases (`unanswerable.json`):** every question of the three biography articles the slice leaves out, dropped if its English answer span occurs anywhere in the indexed English paragraphs; even paragraphs are the calibration split, odd ones the test split; 67 cases. Adapted material under the same licence. Run with `make eval-unanswerable`.
- **Licence:** CC BY-SA 4.0 ([LICENSE-CC-BY-SA-4.0.txt](LICENSE-CC-BY-SA-4.0.txt)). `corpus/` and `cases.json` are adapted material (paragraph texts split into files, questions and answer spans reformatted) and stay under that licence; the rest of the repository is Apache-2.0. Paragraphs and questions come from SQuAD v1.1 (CC BY-SA 4.0).
- **Language:** English only, like the system. Earlier versions also ran the German and Greek translations.
- **Provenance pipeline:** `python eval/build_external_corpus.py` downloads the source file from the pinned commit, checks its SHA-256 (listed in the script), applies the selection rule below and writes `corpus/` and `cases.json`. The source file is not committed.
- **Selection rule (fixed before any run):** articles in file order, minus the three about individual people (Nikola Tesla, Martin Luther, Genghis Khan); the first 2 paragraphs of each remaining article; the first 2 questions of each paragraph. That gives 90 paragraphs and 179 questions. The text is public encyclopedic content that names public figures incidentally; it holds no data about private individuals.
- **Metrics:** `context_recall` = the gold answer span is in the passages given to the model. Without `--llm` the lines are picked by a word-matching stand-in, so `answer_recall` says little about a model.

Results: [eval/README.md](../README.md#public-data).
