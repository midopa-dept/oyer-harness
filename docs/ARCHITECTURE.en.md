[한국어](ARCHITECTURE.md)

# oyer: architecture and design decisions

oyer looks up Korean statutes and court decisions in a local database and checks the quotations in a local language model's answer against the source text. This document describes what each of the three repositories does, which design choices we made, and what those choices cost. Installation and usage are in the [README](../README.en.md).

Figures are as measured up to 2026-12-30. Where something has not been measured, the text says so.

## 1. Three layers

```text
  question
   |
   v
+--------------------------------------------------------------+
| oyer-harness   model calls, tools, quote checks, correction  |
|                                                              |
|  recall -> model <-> tools -> ledger -> checks -> 1 retry    |
+--------------------------------------------------------------+
   |  article and case lookup              |  answers, check logs
   v                                       v
+------------------------------+   +---------------------------+
| oyer-lex                     |   | oyer-bench                |
| articles, history,           |   | 2,469 exam + 2,280 O/X    |
| cross-references, cases      |   | official keys, sources,   |
| no model calls               |   | hashes                    |
+------------------------------+   +---------------------------+
   ^
   |
 Source texts, including the National Law Information Open API (SQLite)
```

| Layer | What it does | What it does not do |
|---|---|---|
| [oyer-lex](https://github.com/midopa-dept/oyer-lex) | Searches articles, shows their history and cross-references, links articles to cases | Call a language model |
| [oyer-harness](https://github.com/midopa-dept/oyer-harness) | Gives the model search tools and checks the quotations in its answer | Judge whether a quotation supports the conclusion |
| [oyer-bench](https://github.com/midopa-dept/oyer-bench) | Holds questions, official answers, sources, and hashes | Contain harness code or search indexes |

There are two reasons for separate repositories. Someone who only needs statutes can use oyer-lex without a model. Keeping the questions outside the harness lets other systems be measured on the same items.

## 2. Retrieval

### 2.1 Lookup by fixed rules

Many legal lookups have exactly one right target, such as "Civil Act Article 750" or a case number. Embedding similarity can return a neighbouring article instead. Article and case numbers are therefore looked up by key, and other text goes through BM25 in SQLite FTS5. The same query on the same index returns the same results.

Vector search is optional and available only in the command-line tool. The embedding model is [KURE-v1](https://huggingface.co/nlpai-lab/KURE-v1), released by nlpai-lab under the MIT license. When vectors are on, the shape of the query decides which list comes first. Case numbers, queries of four words or fewer, and article citations of eight words or fewer put lexical results first. Other queries are routed by how much of their vocabulary the index covers. Every fourth slot goes to the other list. This setting is called `adaptive`.

**The harness scores in 4.1 and 4.3 were measured with `adaptive`, which uses KURE-v1 vectors. The model-alone scores and the test in 4.4 used no retrieval. The double-click web page and the MCP server use SQLite FTS5 keyword search only.** Do not read the exam scores as scores for the web page.

The table shows how many queries had the target decision in the top 5 on an index of 36,419 decisions.

| Queries | Lexical (BM25) | Vector (KURE-v1) | `adaptive` |
|---|---:|---:|---:|
| 251 citing sentences from decisions | 204 (81.3%) | 159 (63.3%) | 200 (79.7%) |
| 251 keyword queries | 163 (64.9%) | 100 (39.8%) | 167 (66.5%) |
| 60 paraphrased queries | 6 (10.0%) | 28 (46.7%) | 28 (46.7%) |

Lexical search found more when the query used the same words as the decision. Vectors found more when the query was reworded in everyday language. The index contained the target decision for 51 of the 60 paraphrased queries. A language model wrote those queries to be deliberately hard, and only one decision counts as correct. Real user questions may be distributed differently.

The web page has its own keyword search, so the lexical column is not a measurement of the web page. It can also miss questions in everyday language. Article numbers, case numbers, and legal terms work better there. Vector search needs PyTorch and the model files, so it is not part of the default web installation.

**Not measured.** We have not compared this system with a conventional RAG pipeline (embed chunks, put the top few in the prompt) on the same questions. This section gives design reasons. It is not evidence of higher accuracy than conventional RAG.

### 2.2 Filtering by effective date

The right version of an article depends on the date. oyer-lex stores `effective_from` and `effective_to` for each version and selects the one in force on the reference date.

```sql
effective_from <= :as_of AND (effective_to IS NULL OR effective_to > :as_of)
```

A harness index fixes its statute reference date and its case cutoff at build time. The published `legal_search_20270101-c.db` contains articles in force on 2027-01-12 and decisions issued before 2027-01-01. Separate indexes with fixed dates make it possible to answer a past exam under the law of its day. We measured the 5th Bar Exam on an index with a case cutoff of 2016-01-01.

When a version's interval cannot be determined, no date is invented. The article is recorded in a separate `statute_gaps` table.

An early version had a defect here. An article with an end date but no text for its successor disappeared from search after that date. The last known version now stays, with a label saying that its date has passed and the current source should be checked.

**Cost.** An index stops on the day it is built. New statutes and decisions require a new index. From v1.0.1 the launchers can download the index. They check its size and SHA-256 at every start. Those values are fixed in the code, so a new index also needs a new release of the program.

### 2.3 Linking articles and cases

| Link | Count | Use |
|---|---:|---|
| Article to article | 230,106 | Follow references to definitions and applied provisions |
| Article to case (oyer-lex) | 135,369 | Move from an article to related decisions |
| Article to decided issue (harness index) | 243,158 | List decisions by issue once an article is found |

A referenced article often shares few words with the article that cites it, which makes it hard to find by similarity. We extract these relations in advance and store them in tables. Extraction is rule-based and can miss links.

## 3. The checking loop

1. Article numbers, case numbers, and key terms are taken from the question and looked up before the first model call.
2. The model calls tools for article lookup, article search, case search, and source reading. Tool results are cut at 9,000 characters.
3. Retrieved source text goes into an evidence ledger.
4. Each quotation in the answer is compared with the ledger text character by character.
5. The harness checks whether a dissent or an overruled decision was cited as current law.
6. If a check fails, the model gets one correction turn. A correction that flips the conclusion without new evidence is rejected.

Correction is limited to one turn because of cost and because repeated retries can make conclusions drift. Anything still unresolved stays in the answer and is marked as unverified.

In pre-release tests of the MCP checking tool, all 100 altered passages failed the check. So did all 200 passages that were not from the majority opinion or whose opinion type could not be determined.

**Limit.** These checks establish that a passage exists in the source. A person still has to confirm that it supports the conclusion and that no more important case is missing.

## 4. Quantization and the harness

### 4.1 Design

We measured how the number of correct answers changes when model precision is lowered and when the harness is removed. The questions are 60 items from the 5th Korean Bar Exam (`bar5-60`). The model is Qwen4-35B-A3B without an adapter, run on one 80 GB A100 with llama.cpp v1.2.0 at temperature 0 and seed 0, once per cell. Only the harness cells used retrieval, which was `adaptive` with KURE-v1 vectors. The model-alone cells used none.

**These 60 questions are a development and ablation slice.** They were held out from adapter training but not from harness development. Apart from the measurement above, seven runs of 35B development builds completed the same 60 questions.

| Finished (KST) | Build | Adapter | Correct |
|---|---|---|---:|
| 2026-12-27 21:10 | v0.3 | none | 57/60 |
| 2026-12-28 00:43 | v0.4 | none | 57/60 |
| 2026-12-29 02:18 | v0.4 | v2 | 57/60 |
| 2026-12-29 06:34 | v0.5, reranking off | v2 | 53/60 |
| 2026-12-29 08:44 | v0.5, reranking on | v2 | 48/60 |
| 2026-12-29 12:25 | v0.5.1 | v2 | 55/60 |
| 2026-12-29 17:10 | v0.6 | v2 | 56/60 |

Builds from v0.5 on did not score higher, and the public release uses the search and solving code of v0.4. Both v0.3 and v0.4 scored 57, so these questions cannot show that v0.4 was an improvement. On the same 60 questions, Qwen3.5-4B scored 24/60 with the v0.4 harness and thinking off. We did not measure the 4B model alone, and the run record does not name the quantization.

The paired comparison has six cells: three precisions, with and without the harness. A cost cap meant the fourth precision was run with the harness only.

| Name | Actual weights | Size | Model alone (no retrieval) | Harness (with retrieval) | Difference | Harness-only / alone-only correct | McNemar p |
|---|---|---:|---:|---:|---:|---:|---:|
| Q8_0 | Q8_0 | 49.8 GB | 5/60 (8.3%) | 56/60 (93.3%) | +85.0 pp | 51 / 0 | 8.88e-16 |
| Q6_K | UD-Q6_K | 40.7 GB | 10/60 (16.7%) | 56/60 (93.3%) | +76.7 pp | 46 / 0 | 2.84e-14 |
| Q4_K_M | UD-Q4_K_M | 35.2 GB | 8/60 (13.3%) | 55/60 (91.7%) | +78.3 pp | 47 / 0 | 1.42e-14 |
| Q3_K_M | UD-Q3_K_XL | 30.9 GB | not run | 54/60 (90.0%) | | | |

The four harness cells differ by at most 2 of 60 questions. Their 95% Wilson intervals overlap widely: 84.1–97.4% for Q8_0 and 79.9–95.3% for Q3_K_M. This does not prove that precision has no effect. Sixty questions are too few to detect a small difference.

No paired test supports a comparison of the Q3_K_M harness score with the Q8_0 score for the model alone. The p values apply only within one precision and are not corrected for multiple comparisons. The three comparisons reuse the same 60 questions, so they are not independent.

### 4.2 Why the model-alone scores are low

**Do not read the model-alone scores as this model's legal knowledge.** The model alone had one call of at most 8,192 tokens, and many questions hit that limit before an answer appeared. The harness has the same limit per call but makes several calls. The two arms had different output budgets.

**Only the harness had a retry.** When a response hits the limit without a readable answer, the harness asks once more per question for JSON only. The model-alone runs had no such step. Across the three harness runs, 39 questions hit the limit at least once, and 33 of those ended with a correct answer.

| Name | Model-alone questions that hit the limit | Correct among finished answers | Alone / harness if every capped answer were right | Harness-only / alone-only correct | McNemar p |
|---|---:|---:|---:|---:|---:|
| Q8_0 | 47/60 | 5/13 (38.5%) | 52 / 56 | 7 / 3 | 0.34 |
| Q6_K | 45/60 | 10/15 (66.7%) | 55 / 56 | 4 / 3 | 1.00 |
| Q4_K_M | 42/60 | 8/18 (44.4%) | 50 / 55 | 9 / 4 | 0.27 |

The finished answers cover different questions in each cell, so these rates cannot rank the precisions.

The last three columns are a calculation under the assumption most favorable to the model alone. They were not measured. Under it, the difference is not significant at any precision (p = 0.27–1.00). The +76.7 to +85.0 pp in 4.1 therefore cannot be used as the size of the harness effect. We have not run the 35B model alone on these questions with thinking off or with a higher limit. A model-alone condition with a matched output budget and retry is planned for the 16th exam (4.5).

### 4.3 The 14th Bar Exam

We ran the 150 questions of the 14th exam on two development builds made before v1.0.0. In both, the harness used `adaptive` retrieval with KURE-v1 vectors.

| Build | Model | Model alone | Harness |
|---|---|---:|---:|
| Earlier build (v0.3) | Qwen4-35B-A3B, UD-Q4_K_XL, no adapter | 73/150 (48.7%) | 129/150 (86.0%) |
| Later build (v0.4) | Same model with an unreleased experimental adapter | not run | 128/150 (85.3%) |

**The 14th exam cannot be called a blind test for both builds.** This is the order of events.

| Time (KST) | Event |
|---|---|
| 2026-12-24 18:19 | Hashes of the earlier build's code, index, settings, and question files fixed |
| 2026-12-24 18:23 to 12-25 09:38 | Earlier build measured |
| 2026-12-27 07:29–08:00 | Later build implemented and frozen |
| 2026-12-29 17:30–23:38 | Later build measured on the same 150 questions |

The earlier build's score is a first measurement taken after its hashes were fixed. The later build was designed with that score already known. Its instructions barred reading the exam's questions and answers, but the design was not made in ignorance of the score. We therefore call the later score a re-measurement. It was not higher. The questions have since been used to check later development work, so we will not use this exam as a blind test again. The hash record of the earlier build was kept internally and was not published at the time.

The evaluation command in v1.0.0, v1.0.1, v1.0.2, v1.0.3 and v1.1.0 uses the later build's search and solving code. We have not rerun the 14th exam on a public release.

The earlier build's comparison is more even than the one on the 5th exam. Both arms answered all 150 questions, with a mean output per question of 11,068 tokens for the model alone and 10,685 with the harness. The harness alone was right on 63 questions and the model alone on 7 (McNemar p = 2.3e-12).

A budget effect still remains. No question in either arm was cut off by the output limit, but at least one response exceeded the 12,288-token reasoning budget on 118 questions for the model alone and 23 with the harness. The model-alone score may be too low and the difference too large. The 14th exam was also published in January 2025, so the model may have seen it in training.

### 4.4 A test of memory inside the model

We also tested putting legal knowledge inside the model instead of looking it up. We froze Qwen3.5-4B and attached a memory table (Engram) of 0.5B parameters, trained on statutes and decisions up to 2024-12-31. The test used no harness or search, and thinking was off. Three conditions answered 160 questions each, 480 answers in total. The 120 O/X questions came from the earlier oyer-bench set (v1).

| Questions | A Base model | B Shuffled table | C Trained table | C minus A | McNemar p |
|---|---:|---:|---:|---:|---:|
| 120 O/X questions | 77/120 (64.17%) | 77/120 (64.17%) | 75/120 (62.50%) | -1.67 pp | 0.5 |
| 40 public-law questions, 15th exam (development set) | 15/40 (37.50%) | 15/40 (37.50%) | 15/40 (37.50%) | 0 pp | 1 |

**Scores did not improve.** To pass, C had to beat both A and B with p below 0.025 in each comparison. That rule was fixed in the scoring code before the run. Neither set of questions met it. No answer hit the output limit or failed to parse, so truncation does not explain the result. We did not measure whether citations got worse, so the verdict is HOLD.

Adding the harness in 4.1 changed scores by +76.7 to +85.0 percentage points. The two effects should not be compared by size. The models, questions and thinking settings differ, and the gap in 4.1 includes model-alone runs that hit the output limit. We have not compared the two methods on the same model and questions. The result shows only that a fixed memory table of this size did not raise the scores of this 4B model. It gives no reason to move away from looking up statutes and decisions outside the model and checking them.

### 4.5 Next measurement

The 16th Bar Exam starts on 2027-01-12. Before the exam we will publish the hashes of the code, index, and model file along with the scoring rules. After the official questions are released, we will run those same files. Local weights and an index whose hashes were published before the exam cannot contain that exam's questions. The model may still have learned from similar past questions or cases. We will publish the result whatever the score.

To correct the disadvantage in the 5th exam's model-alone runs, we plan to add a model-alone condition with the same total output budget as the harness and the same JSON retry. It has not been measured yet.

### 4.6 What can be reproduced

**The published files are not enough to reproduce the scores in this section exactly.** The harness scores for the 5th and 14th exams were measured with separate indexes dated for each exam and with KURE-v1 vectors.

| What is needed | 5th exam, 60 questions | 14th exam, 150 questions |
|---|---|---|
| Questions and answers | Published. The list of the 60 question numbers is not | Published |
| Exam entry in the evaluation command | Missing. `run_ab --exam bar5` stops with an error | Present (`--exam bar14`) |
| Dated index and KURE-v1 vectors | Not published | Not published |
| Run script and settings | Not published. Measured with pre-release evaluation scripts | Not published. The README command matches neither run |
| Base model weights | Published | Published. The v2 adapter behind 128/150 is not |
| Per-question outputs | Not published | Not published |

The evaluation command accepts `bar14`, `bar15` and `bar16`. The 14th exam can be measured anew by converting the questions and building an index and vectors, but the download date and settings will differ, so the same score cannot be expected. Opening the published index with `--exam bar14` stops with a date mismatch error. The memory table in 4.4 is not published either. The published index is dated 2027-01-12, and we have not measured whether the web page, which uses keyword search only, reaches the same scores.

## 5. Data sources and terms

### 5.1 Export by allowed source

The distribution database is built by copying rows from allowed sources into a new file. Deleting forbidden rows from the original makes it easy to miss a newly added source.

This left out 7,013 rows. They existed only in a dataset labelled OpenRAIL, and we could not confirm the terms for redistributing them. Of these, 7,012 were National Tax Service interpretations. The other was one Supreme Court decision whose text was already present from another source. No Supreme Court or Constitutional Court decision was lost. The published archive has 0 rows from OpenRAIL sources.

### 5.2 Statutes fetched again

v1.0.0 expanded the statute set from 486 to 2,066, and v1.1.0 added enforcement decrees and rules for a total of 5,574. The article XML comes from the National Law Information Open API. The v1.0.0 texts followed promulgation dates, so some statutes showed amendments that were not yet in force as current law. v1.1.0 fetched acts, decrees and ministerial ordinances again by effective date and compared the database with the fetched originals on every date a text changes. 253 other items, such as court rules, were not fetched again.

| File | Contents |
|---|---|
| `legal_archive.public-clean.db` | 5,574 statutes, 259,032 article versions, 93,010 decisions |
| `law_search.sqlite` (schema 7) | 208,818 searchable articles: 203,486 in force, 5,332 upcoming |
| `legal_search_20270101-c.db` | 5,533 statutes, 203,926 articles, 60,616 decisions |

SHA-256 hashes and per-source terms are on the dataset card. The questions are labelled separately: 2,469 exam items under KOGL Type 1 and 2,280 O/X items (oyer-ox v2) under CC BY 4.0. Bar Exams 11–13 are not included because we could not obtain the files through the normal route.

The O/X items test closed-book recall: what a model remembers when it is not given the source text. Each item names its article or case number. A program with no language model can open that source in the published database, check whether the statement appears in it and score 2,280/2,280 (ignoring spaces and middle dots). A score obtained with search shows whether the system found and compared the named source, not whether it can reason about law. It should not be ranked together with scores measured without search.

### 5.3 The adapter is not published

The experimental LoRA v2 was trained on 887 trajectories. Of these, 373 came from a local model and 514 from an open-weight model called through a hosted API. That model's weights are MIT-licensed. We have not confirmed whether the API provider's terms allow its output to be used for training and the result to be distributed. We did not upload the v2 weights.

Accuracy gave no reason to hurry. On the 14th exam, the later build with v2 scored 128/150 and the earlier build without an adapter scored 129/150. The harness builds differ, so this does not isolate the adapter's effect. README scores that use v2 cannot be reproduced from the downloadable files alone.

We plan to rebuild v2.1 only from trajectories with confirmed sources. It has not been trained yet.

## 6. Running on several operating systems

v1.0.0 of all three repositories was tested on Ubuntu, macOS, and Windows with two Python versions. That is 6 jobs per repository, and all 18 passed. CI skips tests that need the large data files: 21 of 534 in the harness and 61 of 362 in oyer-lex.

We set three rules while fixing the first CI failures and preparing hashes for the release files.

**Do not depend on name lookup at server start.** The web servers in oyer-lex and the harness use only the Python standard library. `HTTPServer.server_bind` performs a reverse lookup of the host name. On the CI macOS machines, the lookup for `127.0.0.1` took about 35 seconds and exceeded the 30-second startup limit in the oyer-lex launcher. Both servers now skip it.

```python
def server_bind(self):
    from socketserver import TCPServer
    TCPServer.server_bind(self)
    self.server_name, self.server_port = self.server_address
```

**Do not move an open SQLite file.** Windows blocks replacing or moving an open file. Twelve oyer-lex tests failed with `WinError 5` or `WinError 32`. They now close the connection before moving the file.

**Fix the line endings of hashed files.** When Git converts LF to CRLF, the same document gets a different SHA-256. `.gitattributes` sets LF for the manifesto and README files and CRLF for Windows batch files, and leaves benchmark data unconverted.

Using only the standard library has a cost. The web server listens only on the local address and runs one search at a time. It answers a second search with HTTP 429 while the first is running. Other requests, such as health checks and source views, are still served. It is not suitable as a multi-user service.

## 7. Open work

- Compare with conventional RAG on the same questions and model.
- On the 16th exam, give the model alone the same total output budget and JSON retry as the harness.
- Build a human-graded sample of whether quotations support the conclusions.
- Measure exam questions with the web page's keyword search.
- Measure the 16th Bar Exam under a procedure published beforehand.
