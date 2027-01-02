# Pre-registration: 16th Korean Bar Exam, multiple-choice section

Status: frozen values filled (measured 2027-01-02). To be committed, tagged and published before 2027-01-11. The exam starts on 2027-01-12.

- Harness v1.0.1 commit: `d1c8f212daa113dc8cb6ac6a6f04649895c86fa5`
- A document cannot contain its own commit hash. Use the tag `bar16-prereg` and the release record to identify this version.
- Machine-readable version: `registration.json`
- Korean version: `PREREGISTRATION_BAR16.md`. If the two documents disagree, `registration.json` takes precedence.

## 1. The question

When a public 35B model runs on a personal computer, does a harness that looks up Korean statutes and decisions and checks quotations raise its score? We compare it with two controls.

1. The same model answering alone, with **the same output-token ceiling** and the same number of format retries
2. A plain RAG setup that **retrieves once** from the same search index. Arm A can additionally open decisions by number in the decision archive

Our earlier measurements do not answer this. On the 14th exam the model alone scored 73/150 and the harness 129/150, but in 118 of the 150 standalone responses the total output was longer than the server's 12,288-token reasoning budget. We infer that reasoning was cut off at that budget in many of them. This is not an established fact: all 150 responses ended with `stop`, and reasoning tokens were not recorded separately. We cannot tell how much of the gap belongs to the harness. There was no RAG control. This registration is meant to close both holes.

## 2. What is frozen

| Item | Value |
|---|---|
| Exam | 16th Korean Bar Exam, 150 multiple-choice questions: public law 40, criminal law 40, civil law 70 |
| Dates | Decisions dated before 2027-01-01; statutes in force on 2027-01-12 |
| Exam settings `exams.json` | `f07253d57e23590af4ed3aeca847dac2d113267a2b03de627b95eb2c9ebd89bd` |
| Index | `legal_search_20270101-c.db`, 1,299,222,528 bytes, 330,018 chunks |
| Index SHA-256 | `a936b5847b04e24aca64e20fc6338036bdd8c113568aefcfbc8502ead2b67aaf` |
| Decision archive (Arm A only) | `legal_archive.full-acts.public-clean.db` |
| Decision archive SHA-256 | `48322e5cf78b6337ce332bcbcad8b2e782c06c69dba96c2d9abfcd9e9a3ecd81` |
| Encoder | `nlpai-lab/KURE-v1`, commit `713cb98d202144a8b153da9fe023a4304a7fd097` |
| Vector store `keys.db` SHA-256 | `f07c28a1695cf52b32eaa1a2c2a8b7d1680836e2daa1fd6e166cfaeac6811006` |
| 35B model file 1/2 | `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (`c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8`) |
| 35B model file 2/2 | `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` (`419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`) |
| 4B model | `Qwen3.5-4B-Q4_K_M.gguf` |
| 4B model SHA-256 | `00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4` |
| 35B inference server build and flags | `PolyStrata 0.1.66` (`v0.2.20-poly.12`, commit `461eeedf`, context 163,840), `--max-context 163840 --tail-skip 0 --vram-reserve-mib 1024 --engine strata --offline --no-api-key` |
| 4B inference server build and flags | `b12977-1579b0254` (`llama.cpp`, context 81,920), `--jinja -ngl 99 -c 81920 -ctk q8_0 -ctv q8_0 -np 1 -fa on -t 4 --metrics --no-webui --reasoning-format deepseek` |
| Harness | oyer-harness 1.0.1, source hash `33cf02404a5877d3de85143e3e6d83a05cfbe08ff06ada6524942297fb7dcfe5` |
| Controls and scorer | `bar16_eval_patch`, source hash `029c76a40c8b91a09afe9b2a373b8eee6ad93d77e381a963617aa7c24b029aa4` |

SHA-256 of the encoder files:

| File | SHA-256 |
|---|---|
| `model.safetensors` | `c18156e80caf8ff45eb84a24a853130c3bca03087ccb41b051f86e7556bae02c` |
| `config.json` | `852d42e020c7f989c2acaf30fc683b7f768e8c6d1ab17166e835442162bd825d` |
| `tokenizer.json` | `fb3c3b93c46fd5a8634e262e1b7de7da11a18b527aa2282b312952b692781dfd` |
| `tokenizer_config.json` | `b87c8703482b0300d3da30e201519aa641f6a450f5eb5bf1e624afbf70c74d80` |
| `special_tokens_map.json` | `8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835` |

The store's `keys.db` holds a hash for every shard, and the program checks the shards when it opens the store. If any chunk in the index has no vector, Arms A and C refuse to start.

## 3. Five arms

| Arm | Model | Setup | Retrieval |
|---|---|---|---|
| **A Harness (primary)** | 35B | v1.0.1 `classic`: repeated tool lookups, quotations checked against the source, one correction round | Lexical + vectors (`adaptive`) |
| **B Equal-budget standalone** | 35B | No material, no tools | None |
| **C One-shot RAG** | 35B | Material placed in the first request once. No tool loop, no quotation check, no decision archive | Same index, vectors and encoder as A |
| **D As downloaded** | 35B | v1.0.1 `guided` | Lexical only (`lexical`) |
| **E Small model** | 4B, thinking off | v1.0.1 `guided` | Lexical only (`lexical`) |

Common conditions: temperature 0, seed 0, one run per arm, no internet or live statute lookup, and a 1,800-second limit per response. Arms A–D use the same server started with the same flags.

### 3.1 Output budget

Arm A's profile, `qwen4_35b_classic` (`b329f7c736c795736180db899c90c5e276763a335f787cdd726cd7a396b05d82`), allows 8,192 tokens per response. A question takes at most eight responses: five in the tool loop, two for correction and one retry after a length stop. The ceiling is therefore 65,536 tokens per question.

Arms B and C may also spend up to 65,536 tokens per question. The first response may use 49,152. Up to five retries follow, each with at most 8,192 tokens and never more than what is left after the tokens already used. Even if the first response uses all 49,152 tokens, 8,192 remain for the first retry and 2,048 for each of the other four (49,152 + 8,192 + 4 × 2,048 = 65,536). Reasoning tokens count as output. Arm D has the same ceiling as A. Arm E follows the profile `bar16_e_qwen35_4b_nothink` (`235c892720d8331607bb327d6a32819ce1f7ed79bade2aa1e183767bc6d29c08`), with 2,048 tokens per response and at most 16,384 per question.

What is equal is the **ceiling**, not the amount spent. A model that finishes early leaves the rest unused. We will report the mean, median, maximum and total output tokens for every arm. A spends its budget in pieces of 8,192, while B and C can spend 49,152 at once, so B and C have the advantage for long uninterrupted reasoning. In retries after a long first response the advantage is with A, which always has 8,192 tokens for a retry.

The figure of 65,536 is the ceiling for one attempt at a question. It is not a ceiling on the physical total including requests resent after connection errors and repeated attempts. We report the number of such attempts and the tokens of their stored responses separately (section 7).

Reasoning length can be set in two places. In the **server's start-up options** we set no fixed reasoning budget for the 35B model. Under its default `answer_room` setting (on), the 35B engine (`PolyStrata 0.1.66`) wraps up reasoning at **three quarters (75%) of `max_tokens`** whenever a request sends no reasoning budget and `max_tokens` is at least 1,024, leaving one quarter (at least 512 tokens) for the answer (6,144 of 8,192 for Arm A; 36,864 of 49,152 for the first response of Arms B and C). This rule applies equally to Arms A–D. The **options sent with each request** differ by arm. A, B and C send no reasoning budget. D sends a budget of 1,536 tokens with every request (confirmed active on the 35B server, wrapping up at 1,536 tokens), and E sends 0 tokens with thinking off (confirmed active on the 4B server with zero thinking tokens). This is how `guided` works in v1.0.1. D and E therefore reason under different conditions from A, B and C. The context must be at least 81,920 tokens on both the 35B server and the 4B server (measured: 163,840 on 35B and 81,920 on 4B). Arm E does not need that much, but we use one threshold for all arms.

We chose `PolyStrata 0.1.66` for the 35B server because of throughput. On this personal computer (12 GB VRAM, 32 GB RAM), `llama.cpp b12977` runs 35B at 15.8–17.4 tok/s, so a 49,152-token first response in Arms B and C would exceed the 1,800-second timeout. `PolyStrata 0.1.66` runs at 46–81 tok/s so long responses finish well within the limit. Its embedded MTP speculative draft layer stays on by default (every drafted token is verified against the target model), route tail skipping is off (`--tail-skip 0`), and `temperature=0` with `seed=0` runs greedy decoding across all arms. The per-run `--expert-profile` flag points to a fresh nonexistent file for write-only usage logging (empty prior, unchanged placement); folder paths are omitted from the registered flags. Arm E uses `llama.cpp b12977-1579b0254`, which runs 4B at 81–88 tok/s.

### 3.2 Format retries

- After unreadable responses, B and C get as many chances to answer as A does when it calls no tools: five responses including the first request, or six if one of them hit the length limit. For A these are four turns of the tool loop and one correction. For B and C they are the first response and four format retries.
- If a response hits the length limit and has no readable answer, the model is asked for JSON only, once per question. The wording is character for character the one the harness uses.
- After any other unreadable response, the model is shown the answer format and asked again.
- The harness also accepts tool calls in reply to a retry, so its wording differs from that of B and C. A response that calls tools uses up one of A's chances. A gains one extra response only when it has found new source text, and it gets a separate correction round when an answer fails a check. These are not format retries. They are the harness features under comparison.
- The retry messages contain no hint about the answer. Arm B's first request is character for character the standalone request in v1.0.1.

### 3.3 Retrieval rules for Arm C

The queries are the full question, plus each statement in the box, or each option if there is no box. Each query retrieves five decisions and five articles, and the lists are merged by reciprocal rank fusion (k=60). From the top, up to 10 articles (500 characters each) and 20 decisions (1,500 characters each) are included within a total of 18,000 characters. On the 14th exam the harness saw a mean of 18,157 characters of material per question, and we sized Arm C to match. We chose these values without looking at answers or scores.

Arm C is not a deliberately weak control. Searching each statement separately is a better setup than common RAG. However, its settings were never tuned on scores, while the harness was developed on the 15th exam. This difference may favour A.

### 3.4 Commands

Each command runs once per subject. `S` is `public`, `criminal` or `civil`. The order is A, B, C, D, E.

```sh
python bar16.py harness --arm A --index "$INDEX" --vectors "$VECTORS" --encoder "$ENCODER" --archive "$ARCHIVE" --base-url "$URL" --questions "$DATA/bar16_${S}_questions.jsonl" --out-dir "runs/A/$S"
python bar16.py controls --arm B --base-url "$URL" --questions "$DATA/bar16_${S}_questions.jsonl" --out-dir "runs/B/$S"
python bar16.py controls --arm C --index "$INDEX" --vectors "$VECTORS" --encoder "$ENCODER" --base-url "$URL" --questions "$DATA/bar16_${S}_questions.jsonl" --out-dir "runs/C/$S"
python bar16.py harness --arm D --index "$INDEX" --base-url "$URL" --questions "$DATA/bar16_${S}_questions.jsonl" --out-dir "runs/D/$S"
python bar16.py harness --arm E --index "$INDEX" --base-url "$URL_4B" --questions "$DATA/bar16_${S}_questions.jsonl" --out-dir "runs/E/$S"
```

`harness` calls v1.0.1's `run_ab` only with the arguments in `registration.json`, and records the arm's name and the time limit in `launch.json` next to the results. `run_ab` labels the results of A, D and E all as `B`. That is not Arm B in this document. Control results are labelled `CTRL_B` and `CTRL_C`.

### 3.5 Registered settings and how they are checked

Every setting that each arm must leave in its run record is listed under `arms` in `registration.json`. The list covers the evidence check, the absence of an extra database or full-text index, previews, the number of turns, the time limit, the output budget and the retrieval rules. If any field differs, is missing or is not in the registration, the scorer stops before it opens the answer key. The prompts are fixed by these hashes.

| Arm | Prompt SHA-256 |
|---|---|
| A | `f74c6d90c362a34747535a477906c67b02198b04af5099682218b3682b5fdd1c` |
| B | `64fc7a6be293a643f2c9193ac6435350ecede31dbbc7a058f7dec517e7c68ae3` |
| C | `b21fb92297e4956fdc5e56a0421f6d86ccb1ea60ee58003281aac77ec99d424a` |
| D, E | `c5d5b55cbc131c97864e6d565dbfbf3bdc8d2aa8e93a5e64b5cabd5095827f3a` |

Before it selects the successful rows, the scorer checks the arm, exam and subject of every row, and it compares the output tokens of every single response with the registered limit. For A, D and E it uses the limits of the tool, final and correction phases. For B and C it recomputes the limit at that point from the tokens the earlier responses actually used. If the server did not report usage for even one response, the result is outside the registration. If a row is marked successful but holds no response at all, the file is neither sealed nor scored. A file whose last line does not end with a newline is treated as incompletely written and is neither sealed nor scored. The server address and start-up flags are not stored in the result files, so only the server record made at the freeze confirms them.

## 4. Hypotheses

There are two primary hypotheses, both two-sided.

- **H1**: Arms A and B differ in accuracy.
- **H2**: Arms A and C differ in accuracy.

We expect A to win both. For H1 we expect a gap to remain even if it shrinks a lot. We are not confident about H2.

There are four secondary comparisons. They are exploratory and will not support conclusions.

- A and D: the tool policy and vector search change together, so this cannot show which one matters.
- C and B: how much retrieved material helps when it is given once
- D and C: the setup as downloaded against RAG with vectors
- D and E: the model and its inference settings change together. Besides model size, the arms differ in the inference engine (PolyStrata and llama.cpp), the reasoning budget per request (1,536 and 0 tokens), whether thinking is on, and the response limit (8,192 and 2,048 tokens). The gap is not the effect of size.

## 5. Scoring and tests

### 5.1 Scoring one question

- **Strict score (primary)**: a question is correct only if the last `final_choice` that the model itself gave in the required JSON matches the key. JSON given in a retry or correction counts. The scorer reads the stored responses, which exclude hidden reasoning.
- **What counts as the required JSON**: the whole response must be a single standard JSON (RFC 8259) object, and `final_choice` must be an integer from 1 to 5. Only whitespace may surround it. We do not accept other text or code fences around the object, non-standard values such as `NaN`, unescaped line breaks inside strings, duplicate names, or numbers that are not integers, such as `"3"` or `③`. If the last answer fails this test, an earlier one is not used in its place. We find the last answer by position before we check its number. A `final_choice` of 6, a `final_choice` inside broken JSON, or an answer stated in prose is still the last answer. A response that only calls tools, or that ends without stating an answer, is not an answer, so we look at the one before it.
- **What counts as an answer in prose**: the scorer looks at form and does not interpret meaning. If an option number (such as `2번`, `②` or `두 번째`) appears in the same sentence as a word for answering, choosing or changing, the response states an answer, whatever the word order and even if the sentence is negative. "정답은 2번" and "2번이 정답" (both "the answer is 2") are treated alike. A number directly followed by `이`, `가`, `으로` or `이다` ("2번이 맞다", "2번으로 한다"), a sentence that ends in a number, and a line that holds only a number also count. A verdict on a single option, such as "2번은 옳다" ("option 2 is right"), does not. The function `says_answer` in `bar16_eval_patch/results.py` fixes the exact scope. This rule can only cancel an earlier answer. A number given in prose never counts as strictly correct.
- The solving programs read replies less strictly than this. In every arm, a reply they can read is not asked again, and if it is not standard JSON it counts as wrong in the strict score. We report the number of such questions for each arm. All 600 earlier results from the 14th and 15th exams (300 standalone, 300 harness) met this standard.
- **The program's final answer (also reported)**: the harness can reject a correction that changes a judgment without new evidence, and then compute the number itself or restore the first answer. Such a number is not the last one the model gave, so it does not enter the strict score. We report scores and comparisons based on the final answer separately, including answers read less strictly, with the number of questions the harness changed. In the 300 earlier harness results from the 14th and 15th exams the two numbers were always the same.
- An answer recovered from prose, an unreadable answer, an error, a timeout and a question that was not run all count as wrong. None are dropped.
- We will separately report a score that includes answers recovered from prose, and a comparison restricted to questions where both arms answered in JSON. That comparison also uses the number the model gave.
- For each arm we will report how many questions had any response at the length limit, how many of those were correct, and how many ended with a response at the limit.
- If the ministry credits every answer to a question, all arms get it right. If it accepts several answers, any of them is correct. We will cite the notice.

### 5.2 Tests

- We use the exact two-sided McNemar test on all 150 paired questions.
- The p-values of the two primary comparisons (A and B, A and C) are adjusted with Holm–Bonferroni at an overall level of 0.05. The number of comparisons is always two. If a whole arm is absent, its comparison is assigned p = 1 and stays in the adjustment.
- A confirmatory verdict is given only after A, B and C have run all 150 questions with the registered settings. A question that was attempted and failed counts as run, and as wrong. If any question has no record of an attempt, or an arm is absent, we give descriptive statistics only and write "no verdict".
- Differences are reported in percentage points with a 95% interval (Agresti–Min), and each arm's accuracy with a 95% Wilson interval.
- The four secondary comparisons get their own Holm adjustment under the same rule and are labelled exploratory.
- We will report every result by subject: public, civil and criminal law. The per-subject p-values are unadjusted, for reference only, and will not support conclusions.

### 5.3 What this sample can detect

The table gives the probability of passing the first threshold (0.025) with 150 questions.

| Only A correct / only the control correct | Difference | Power |
|---|---:|---:|
| 42% / 5% | 37 pp | 100% |
| 25% / 5% | 20 pp | 99% |
| 20% / 5% | 15 pp | 93% |
| 15% / 5% | 10 pp | 66% |
| 10% / 5% | 5 pp | 19% |

One exam can easily miss a difference smaller than 10 points. We will not describe a non-significant result as "the same".

## 6. What we will say for each outcome

These sentences are fixed before the results are known.

| Outcome | What we will say |
|---|---|
| A significantly higher in both H1 and H2 | The harness scored higher than the model alone on an equal budget and higher than one-shot RAG |
| A significantly higher in H1 only | It scored higher than the model alone. We found no evidence that it beats one-shot RAG |
| A significantly higher in H2 only | It scored higher than RAG. With equal budgets we found no evidence that it beats the model alone |
| Neither significant | We found no evidence that the harness is better |
| B or C significantly higher | That control scored higher than the harness. The title will say so |
| Any of A, B or C incomplete | The primary comparison was not finished. We will not say the harness is better or worse |

We will publish whatever the scores are and keep the same title format. We will not write "passed the bar exam" on the strength of a multiple-choice score.

## 7. Rules for running and reporting

1. When the papers are released, we download only the question papers, record their hashes and convert them with `bar16.py questions`, which does not read the answer key. If we fix a conversion error by hand, we list every change.
2. Subjects run in the order public, criminal, civil, with A, B and C back to back for each subject. D and E follow.
3. After the papers are released we do not change prompts, profiles, retrieval settings, code or the index. If a defect stops the code, we publish the fix and the reason, and report that result separately as outside the registration.
4. If a request fails with a connection error or timeout, the program resends it up to twice. A question that still fails is attempted once more at the end. Tokens produced by failed requests cannot be counted. So, apart from the final result for each question, we report for every arm the attempts, errors, unreadable responses and the tokens of stored responses, including attempts that were discarded. B and C keep the responses received before a failure, but the v1.0.1 runner does not keep them for A, D and E. We report the number of such errors separately and do not compare costs between arms from these totals. If a run stops because of a usage limit or a configuration error, the responses to the question in progress are not kept in any arm. We do not pick wrong answers and rerun them. An interrupted run keeps the finished questions and continues. Resuming also retries questions left as failed, so we report the largest number of attempts at any one question.
5. When all five arms have finished, `bar16.py seal` hashes each result file together with its settings. We publish that list and only then open the key. The scorer stops if a file was changed or left out after sealing. We do not stop early on interim scores.
6. Scores from the provisional key are labelled provisional. When the final key is published we score again and show both.
7. We report all five arms, including null results, losses, format failures, errors, timeouts, and tokens and time per question. An arm that has not finished by 2027-01-31 is reported as incomplete with the results so far.

## 8. Known limits

- **Dates.** This document and its hashes are published before the exam, so the frozen model files and index cannot contain its questions. The model may still have learned from similar older questions.
- **The key may already be public.** The provisional key can be released together with the questions. We do not claim that our answers were produced before the key was public. The published code and logs show that the key is not given to the model.
- **One exam, one run.** This is a single pass over 150 questions. Even at temperature 0, answers can vary with the server and hardware. The result does not transfer directly to other exams or to legal practice.
- **The harness was developed; the controls are new.** The harness was revised on the 15th exam and has seen the 14th twice. The controls have had no such tuning.
- **A against D.** Policy and retrieval differ together, so the gap is not the effect of vectors.
- **Multiple-choice scores.** A quotation that matches its source does not make a conclusion right. We do not measure the accuracy of free-form answers.

## 9. Earlier results

All of these used development builds from before v1.0.0. The harness runs used KURE-v1 vectors. The standalone runs used no material. They are not forecasts for this setup.

| Exam | Model | Alone | Harness | Conditions |
|---|---|---:|---:|---|
| 14th, 150 questions | Qwen4-35B-A3B UD-Q4_K_XL | 73 | 129 | 118 standalone responses had a total output above 12,288 tokens. That reasoning was cut off is an inference |
| 15th, 150 questions (development set) | Same | 68 | 142 | The harness was developed on this exam |
| 15th, public law, 40 questions (development set) | Qwen3.5-4B Q4_K_M, thinking off | 10 | 25 | With vector search |

On the 14th exam the harness could use 16,384 tokens per response. This profile allows 8,192. On that run 35 questions had a response longer than 8,192 tokens, so more responses may be cut off this time.

## 10. Checks before the freeze

To be done between 2027-01-02 and 01-11.

- [x] Fill the 13,131 missing chunk vectors in a copy of the vector store and confirm coverage of 330,018/330,018 (done 2026-12-31).
- [x] Measure the hashes of the 35B and 4B model files directly on the inference server and record the server builds, context lengths and path-free flags (done 2027-01-02).
- [x] Confirm that the 35B server has no fixed reasoning budget. The preflight check splits the start-up flags as a shell would and fails if it cannot read them. Confirmed that the 35B server accepts D's 1,536-token per-request reasoning budget (done 2027-01-02).
- [x] Run five questions from the 15th exam (public 1 and 2, criminal 1 and 2, civil 1) end to end through all five arms on the real servers. Only this step uses `--exam bar15` and the index for the 15th exam. Look at format, tokens, time and cut-offs, not at scores (done 2027-01-02: 25 questions, 0 errors, all five arms passed token-limit checks, 20/20 strict JSON on A–D).
- [x] In this smoke test, check that Arm B's first responses do not all stop near 12,288 tokens (done 2027-01-02: 20,883–37,071 tokens, no 12,288 cut-off, 3/4 proportional cap at 36,864 tokens confirmed).
- [x] Recompute the expected time for each arm from the smoke test (done 2027-01-02; 150-question linear / subject-weighted estimates: A 11.6h/9.6h, B 20.1h/18.3h, C 7.8h/6.3h, D 4.9h/5.4h, E 2.1h/2.0h; total ~42–46 h).
- [x] Fill in the blanks and rewrite the two manifests with `python bar16.py manifest` (done 2027-01-02).
- [x] `python bar16.py preflight --freeze` passes every check. It needs the index, vectors, encoder, decision archive and server record, and fails if any is missing. Only the record measured on the inference server counts for the hashes of the two models and the server settings. The same file on another machine does not replace it. It also checks the values in both language versions and the manifests (done 2027-01-02).
- [ ] Commit, tag, and publish only the files listed in `SHA256SUMS.public` on GitHub Releases and Hugging Face. Record both publication times.
