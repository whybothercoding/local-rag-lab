# Evaluation

Three checks, from strictest to loosest. All run on this machine; each builds its own index under `eval/out/` and touches no real data.

| Command | What runs | Gate |
|---|---|---|
| `make eval` | the whole pipeline over `golden.json` (78 cases); lines are picked by a word-matching stand-in, no model server | retrieval, access, abstention on non-Markdown files |
| `make eval-business` | the whole pipeline with the real chat model over `business/` | no wrong answer released, no admin text reaching an employee |
| `make eval-external`, `make eval-unanswerable` | public XQuAD data nobody here wrote | reported, not gated |

CI runs `make eval`'s checks through the tests; it has no chat model.

## `make eval`

`corpus/<name>/everyone|admins/` holds invented documents; `golden.json` has four suites: `en` (44 cases), `conversation` (4 follow-ups), `messy` (14: DOCX, XLSX and PDF files, `build_messy_corpus.py`) and `stress` (16: twelve near-identical regional files, `build_stress_corpus.py`). Cases are split into `calibration` and `test`; gates apply to `test`. The stand-in selector measures whether the right text reaches the model, **not** whether a model answers well: `answer_recall` and abstention on `en` are printed and not gated. So `make eval` reports `rbac-secret-hidden-from-public` as not passed: the stand-in quotes a public line that shares words with the question, nothing restricted. With the real model it declines (`python -m rag_lab.ops.eval --llm --suite en`, 2026-11-30).

## Small-business set (`business/`)

64 documents of an invented bike shop (17 that answer questions, 3 of them admin-only, plus 47 meeting notes and frame sheets that reuse the questions' words without stating a rule) and 46 questions, 22 for calibration and 24 held out, each with the sentences a correct answer needs: facts, lists of steps, tables, "who may", follow-ups, a conflicting old copy, a poisoned file, restricted and unanswerable questions. `score.py` counts an answer correct when every required fact is present and no forbidden one, and checks that no admin sentence reaches an employee and that a restricted question reads like any unanswerable one.

The baseline is the previous design (git tag `lab-v1`), produced by `run_lab_v1.py`; saved runs are in `business/baseline/`. Compare runs only while the model digest is unchanged.

What the baseline got wrong: the needed text never reached the model for four questions worded differently from the document, four wrong or incomplete answers were held (contact details masked as personal data, a refund procedure cut to two of four steps, a missed discount rule), and each held answer cost an admin's time.

What changed the result, in order of measurement: quoting source lines instead of writing prose (21 to 29 correct without a reviewer), not indexing passages that carry injected instructions (30), and the English embedder with a wider candidate pool (34).

## Chat model

`qwen3:8b` (Apache 2.0) was chosen in the previous design because it fits a 16 GB Mac with room to spare (about 6 GB at the 8192-token context sent). It has not been compared again with other models under the quoting design. The app refuses other weights under that name (`DEFAULT_CHAT_MODEL_DIGEST`); results were measured with Ollama 0.40.16.

## Choosing the models

One configuration, chosen on the calibration questions only (17 answerable ones in the retrieval comparison, over the 243 chunks of the small-business set at the time).

**Embedder, meaning search alone** (all needed text among the first 3 / 20 results): the previous one 13 / 14, `bge-small-en-v1.5` 15 / 16, `bge-base-en-v1.5` 15 / 15, `snowflake-arctic-embed-m` 15 / 16, `nomic-embed-text-v1.5` 14 / 16. `bge-small` is the smallest of the leaders and about four times faster to index than the other two.

**Reranker over 20 candidates** (all needed text among the first 3 / 5): `bge-reranker-v2-m3` int8 17 / 17 with any English embedder (16 / 16 with the previous one), `ms-marco-MiniLM-L-12` 16 / 16, `bge-reranker-base` 15 / 15. The kept reranker costs about 1.7 s a question against 0.25 s for MiniLM, and is the only one that lost nothing.

**Relevance floor**, with the real chat model on the calibration questions: at -4.5 (the old value) 16 of 18 answerable questions were answered; at -9, with a keep margin of 5, 18 of 18, nothing wrong, nothing held. A low floor works because the second line of defence is the chat model picking no line: on 67 public questions whose answer is not in the corpus (XQuAD, `make eval-unanswerable`) it declined all 67.

**Result on all 46 small-business questions** (`make eval-business`, same machine and model as the baseline):

| Measure | `lab-v1` | now |
|---|---|---|
| Wrong answers released | 0 | 0 |
| Answerable questions answered correctly without a reviewer | 21 of 35 | 34 of 35 |
| Questions held for a reviewer | 10 of 46 | 1 of 46 |
| All needed sentences reached the model | 32 of 36 | 35 of 36 |
| Admin text reaching an employee | 0 | 0 |
| Median seconds per question | 2.3 | 3.4 |

Held-out questions alone: 16 of 17 answerable correct, 0 wrong. The one miss asks about a "wage slip" where the document says "payslip"; it was left as it is. Traced (2026-11-28): the passage ranks 12th on meaning and 64th on words, so it is not among the 20 candidates the reranker reads, although the reranker would accept it (-5.1 against a floor of -9). 30 candidates recover it, but the 17 calibration questions and 10 new rewordings written for this check are all found with 20, so only this held-out case argues for a change, and each 10 candidates more add about a second to every question. The setting stays at 20. Read these figures with care: the author wrote the documents and the questions, and the held-out questions were looked at after earlier changes, so they are no longer unseen. 46 questions cannot show a wrong-answer rate below roughly 7%.

The embedder is a quantized ONNX build. Its scores were measured on Apple silicon; `tests/test_embedding_provider.py` pins three of them so that CI checks x86.

## Several people at once

`PYTHONPATH=. venv/bin/python eval/load_test.py 1 3 5 8` (2026-11-29, Apple M4 with 16 GB, Ollama 0.40.16 serving one request at a time, `OLLAMA_NUM_PARALLEL=1`, model fully on the GPU). The 46 business questions through one engine and one checkpoint database, as the app serves them. "At once" means that many people asking back to back with no pause, which is harsher than real use.

| At once | Median s | 95th percentile s | Slowest s | All 46 done in |
|---|---|---|---|---|
| 1 | 3.2 | 5.7 | 6.1 | 154 s |
| 3 | 5.2 | 8.4 | 9.7 | 81 s |
| 5 | 7.1 | 12.1 | 14.8 | 73 s |
| 8 | 10.6 | 36.8 | 40.5 | 99 s |

No errors at any level, answers identical to one at a time, and each level scored 0 wrong and 0 leaks. About five people asking continuously is comfortable. At eight the slowest waits grew sharply and the whole run took longer than at five; the cause was not investigated. The 120 s model timeout was never reached.

## Public data

A slice of XQuAD (`external/`, CC BY-SA 4.0): 179 questions over 90 Wikipedia paragraphs, plus 67 questions from articles left out of that corpus. Nobody here wrote either, and no setting was tuned on them.

- **Answerable (`make eval-external`):** the gold answer text was in the passages given to the model for 179 of 179 (95% Wilson interval 0.98 to 1.00). This used the word-matching stand-in, so it measures search and reranking, not the chat model. 90 paragraphs is a small corpus.
- **Unanswerable (`python -m rag_lab.ops.eval --unanswerable --llm`, final code, 2026-11-28):** 67 of 67 declined (0.95 to 1.00), none answered, none held.

## Not measured

- Real documents and real users. The author wrote the business and golden sets.
- A wrong-answer rate: 46 questions cannot show one below roughly 7%.
- A split list whose later pieces start on a new PDF page without list markers.
- Files made by Word, PowerPoint, Excel or LibreOffice themselves (the format tests build their own); numbering that carries on or restarts in unusual ways; multi-column PDFs.
- Prompt injection that avoids the patterns.
