[한국어](README.md)

# oyer-harness

This program answers questions about Korean law on your own computer and checks that the statutes and precedents it quotes really appear in the source text.

**If you only want to read statutes and precedents, without AI, start with [oyer-lex](https://github.com/midopa-dept/oyer-lex).**

> **Rent on Public Law Is Prohibited.**<br>
> Law is law only when it can be read. [Read the manifesto →](MANIFESTO.en.md)

## Your first five minutes

Download time is extra. You do not need to write any code. The program's screen and messages are in Korean, so the labels are translated below. Start with a computer that has at least 16 GB of memory. On macOS, check About This Mac in the Apple menu. On Windows, check Settings → System → About.

1. **Install**
   - Install [Python](https://www.python.org/downloads/) 3.11 or later. On Windows, turn on **Add python.exe to PATH** at the bottom of the first installer screen. The launcher needs it to find Python.
   - Install [LM Studio](https://lmstudio.ai/). This app runs AI models on your own computer.
   - Open [this repository](https://github.com/midopa-dept/oyer-harness), choose **Code → Download ZIP** and unzip the file.
2. **Start**
   - In LM Studio's Discover tab, find and download `Qwen3.5-4B` (about 3 GB). With 48 GB of memory or more, you can also use the larger model under Choosing a model below.
   - In the My Models tab, click the gear next to the model and set **Context Length** to **16384**. If it is too small, questions and sources are cut off without warning.
   - Load the model and turn on **Start server** in the Developer tab.
   - In the unzipped folder, double-click `start-mac.command` on macOS or `start-windows.bat` on Windows. The first time, it asks whether to download the file of statutes and precedents (about 1.5 GB). Press **Enter** and it downloads the file and checks it for damage.
3. **Ask**
   - Your browser opens. If the top left shows **로컬 연결됨** (connected), the model is connected.
   - Enter `무권대리와 표현대리는 어떻게 다른가요?` (How does unauthorized agency differ from apparent authority?) and press **검색 시작** (search).
   - A quotation card marked **원문 확인** (found in source) means that passage is in the source text. Press **원문 보기** (view source) to read what comes before and after it.

A conclusion can be wrong even when its quotations are right. Read the source before you use an answer in your work. To stop the program, press Ctrl+C in the launcher window or close it.

### If you get stuck

- **macOS blocks the launcher.** Open System Settings → Privacy & Security → **Open Anyway** (Gatekeeper). Do this only for files you downloaded from this repository.
- **Windows says it protected your PC.** Choose **More info → Run anyway** (SmartScreen). Again, do this only for files from this repository.
- **The download stopped.** Double-click the launcher again. After a lost connection, it resumes. If the file was damaged, it has already been deleted and the download starts over.
- **The computer has no internet access.** On another computer, open the [file list](https://huggingface.co/datasets/midopa-dept/oyer-lex-db/tree/main/v1.1.0) and press the download button next to `legal_search_20270101-c.db`. Put the file in the `data` folder inside the unzipped folder. Create the folder if it is missing. You also need to bring over and install Python, LM Studio and a model.
- **The page shows 모델 대기 중 (waiting for a model).** Check that LM Studio has a model loaded and its server is on, then press **다시 찾기** (search again).
- **The browser does not open.** If the launcher window shows `http://127.0.0.1:8797/`, open that address yourself. If it does not, the program has not started, so follow the message in that window.

For any other message, see Launcher messages below. That is all you need to get started. The rest covers choosing a model, exam scores and developer commands. [Architecture and design decisions](docs/ARCHITECTURE.en.md) explains how it was built and where it falls short.

## Reading the screen

- **일반 검색** (general) gives a conclusion and reasons. **쟁점 학습** (study) gives issues and review questions. **원고·피고·판사 대립** (adversarial) gives both sides and a judge's view.
- **인용 제외** (quotation excluded) means the passage could not be confirmed in the source. If no source was confirmed, the page warns you not to rely on the answer.
- The web UI searches by keyword. Article numbers, case numbers and legal terms work best.

## Choosing a model

| Computer memory (RAM) | Model to try first | File size | Score measured with a pre-release build |
|---|---|---:|---|
| 16 GB | `Qwen3.5-4B` Q4_K_M | about 2.7 GB | 40 public-law questions, Bar 15 (development set): 10/40 alone (no search), 31/40 with the harness<br>60 questions, Bar 5 (development use): 24/60 with the harness, thinking off (quantization not recorded for this run) |
| 48 GB or more | `Qwen4-35B-A3B` Q4_K_M | about 36 GB | 60 questions, Bar 5 (development use): 8/60 alone (no search), 55/60 with the harness (UD-Q4_K_M) |

All scores come from evaluation code, not from the web UI. Only the harness scores used KURE-v1 search. The model-alone scores used no search. The run record for the 4B score of 24/60 does not name the quantization, meaning how the file was compressed, so it cannot be read as a Q4_K_M score. The 4B score of 31/40 had thinking on, meaning the model reasons at length before it answers. With thinking off, it scored 25/40 on the same questions. We did not measure the 4B model alone on Bar 5. The two rows used different settings, so the gap is not explained by model size alone. The model-alone scores include questions that hit the output limit before an answer was finished (24/40 and 42/60). Smaller models make more mistakes, so always read the source.

- **B** means a billion parameters, a measure of model size. Larger models need more memory.
- **GGUF** is the model file format that LM Studio and Ollama read. **Q4_K_M** says how much the file was compressed. If LM Studio lists several files, choose Q4_K_M.
- **VRAM** is the memory on a graphics card. To run on a GPU, check that it comfortably exceeds the model file size.

Context Length is how much the model reads at once. Set it to at least 16,384 tokens in LM Studio. Ollama needs `num_ctx >= 16384`. Add `PARAMETER num_ctx 16384` to a Modelfile, rebuild the model and select the new one. With a default of 4096, input may be cut without warning from the first question. The web UI looks for local servers on ports 1234, 11434 and 8080. If you changed the LM Studio port, set it back to 1234 in the Developer tab.

## Launcher messages

| Message | Meaning | What to do |
|---|---|---|
| 배포한 파일과 다릅니다 | The file differs from the published index. | It is incomplete or from another version. Move it out of `data` and start again to download it. |
| 받은 파일의 SHA-256 이 다릅니다 | The download was damaged and has been deleted. | Start again to download from the beginning. If it repeats, try another network. |
| 배포한 색인이 아니어서 자동으로 쓰지 않습니다 | `data` contains another `legal_search` file, which is not used. | Move it elsewhere if you do not need it. The published index still works. |
| 링크입니다, 보통 파일이 아닙니다, 내장 디스크로 옮기고 | The folder or file is a link, or the disk cannot save safely. | Keep the unzipped folder on the internal disk and make `data` a real folder. |
| 인터넷 주소가 아닌 곳을 가리켜 멈췄습니다 | The download host did not resolve to a public internet address. | Sign in to the public Wi-Fi, turn off the VPN and start again. |
| 프록시를 쓰지 않습니다 | The downloader does not use proxies. | On an office or school network, download with a browser and put the file in `data`. |
| SQLite 전문 검색(FTS5)을 지원하는 Python | Python 3.11 or later with SQLite FTS5 is missing. | Install Python again from python.org. |
| 다른 프로그램이 이 포트를 사용 중입니다 | Another program is using the port. | Close it or restart the computer. |

## Search index

This document describes v1.1.0. The launcher downloads `legal_search_20270101-c.db`, which contains 60,616 precedents, 5,533 statutes (203,926 provisions as of 2027-01-12) and 0 OpenRAIL records. The program uses only the Python standard library, so there is no `pip install`. Your Python must include SQLite full-text search (FTS5).

- **Upgrading from an earlier version:** Close the program, move the old `legal_search_20270101-c.db` out of `data`, and run `oyer download-db`. The file name has not changed, so the new file isn't downloaded while the old one is there. Run `oyer download-db --verify` to check that you have the new file. If you gave the MCP server another path with `--index`, replace that file yourself. That path is not checked automatically.
- The launcher and `oyer web` check the size and SHA-256 of this file every time they start, including a file you copied in yourself. If they differ, the file is not opened and stays where it is.
- The launcher downloads one fixed file from [oyer-lex-db](https://huggingface.co/datasets/midopa-dept/oyer-lex-db). It accepts only HTTPS and Hugging Face hosts (`huggingface.co`, `*.huggingface.co`, `*.hf.co`) and checks on every connection that the address is a public IP. It ignores proxy settings. The published index is 1,489,920,000 bytes.
- An interrupted download stays in a `.part` file and resumes next time. If the SHA-256 does not match, the downloaded file is deleted. The downloader never writes through linked folders or files.
- Hugging Face receives your IP address and the program version during the download. No questions are sent.
- To use an index you built yourself, name it with `OYER_WEB_INDEX` or `oyer web --index`. The program then says that it was not compared with the published file. The MCP server also opens the file you name without comparing it.
- To turn the download prompt off, set `OYER_NO_AUTO_DOWNLOAD=1` or add `--no-download` to `oyer web`, `start-mac.command` or `start-windows.bat`.
- Nothing is downloaded automatically where no one can answer the prompt, such as CI. Run `oyer download-db` yourself if you need it. That command downloads even when `OYER_NO_AUTO_DOWNLOAD` is set. `oyer download-db --verify` checks an existing file without a network connection. Messages show the path below `data/`, not the full path. Add `--show-path` to see the full path.

## Connecting AI apps (oyer-mcp)

$0 oyer-mcp opens the same index read-only. It requires no GPU or model account. The MCP server does not download the index, so run a launcher first. Add the following entry to Claude Desktop or Cursor. In Codex or OpenCode, use the same command, arguments and environment variable in the local stdio server settings.

Copy one example and adjust the absolute paths to your Python executable and extracted folder. Keep forward slashes on Windows.

**macOS**

```json
{
  "mcpServers": {
    "oyer": {
      "command": "/usr/local/bin/python3",
      "args": ["-B", "-S", "-P", "-X", "utf8", "-m", "oyer_harness.mcp_server", "--index", "/Applications/oyer-harness/data/legal_search_20270101-c.db"],
      "env": {"PYTHONPATH": "/Applications/oyer-harness/src"}
    }
  }
}
```

**Windows**

```json
{
  "mcpServers": {
    "oyer": {
      "command": "C:/Python313/python.exe",
      "args": ["-B", "-S", "-P", "-X", "utf8", "-m", "oyer_harness.mcp_server", "--index", "C:/oyer-harness/data/legal_search_20270101-c.db"],
      "env": {"PYTHONPATH": "C:/oyer-harness/src"}
    }
  }
}
```

Search with `statute_query` or `precedent_search`, open the text with `read_source` and check quotations with `audit_citations`. When nothing is found, the `note` field says why: no act was found under that name, only its name is held with no text in force on the reference date, or the article number does not match. Less common short names may not be recognized, so try the official name.

## Developer CLI

From the project root, create a virtual environment and start the web server. The shell examples use macOS or Linux. Press Ctrl+C to stop the server.

```sh
uv venv --python 3.13
uv pip install -e '.[index]'
. .venv/bin/activate
oyer download-db
oyer web --deadline 600
```

### Build an index

Skip this step if you have the prebuilt index. To build one for Bar 16, use a fresh data directory.

```sh
export OYER_DATA_ROOT="$PWD/local-data"
oyer init --exam bar16
oyer doctor --exam bar16
```

`oyer init` does not download the OpenRAIL source, because we could not confirm its redistribution terms. To use it anyway, add `--include-openrail`, and keep the flag when resuming. Do not share that data or an index built from it. Without `LAW_GO_KR_OC`, initialization skips official statute collection. Check coverage with `oyer doctor` and rebuild with `oyer index`.

### Ask a question

Start a local server on port 8080 with the model alias from the `qwen4` profile. `--local-only` limits connections to this machine and allowed private networks.

```sh
oyer ask "무권대리와 표현대리는 어떻게 다른가요?" --mode qa --profile qwen4 --local-only --index data/legal_search_20270101-c.db
```

Use `qa` for conclusions and reasons, `study` for issues and review questions, or `adversarial` for opposing arguments and a judge’s assessment. Rejected quotations remain in `unverified_quotes`.

The CJK guard allows one rewrite of Korean prose containing Japanese kana or selected simplified characters. The rewrite must preserve citations and confidence without increasing the number of unverified quotations. Disable it with `--no-cjk-guard`. Optional `--cjk-logit-bias bias.json` affects all generated text, including quotations. Build the bias table with the server’s tokenizer.

### Compare and score models

Set `QUESTIONS`, `INDEX`, `VECTORS` and `ENCODER` to the question file, exam-specific index, vector store and encoder. Vector retrieval needs `.[index,dense]`. Use a fresh output directory for each run. Supply the answer key only to the scorer.

```sh
python -m oyer_harness.run_ab --exam bar14 --policy classic --profile qwen4 \
  --questions "$QUESTIONS" --index "$INDEX" --vectors "$VECTORS" \
  --encoder "$ENCODER" --retrieval adaptive --out-dir runs/bar14
python -m oyer_harness.score_ab --run-dir runs/bar14 \
  --questions "$QUESTIONS" --answers "$ANSWERS"
```

The `classic` policy is the default multi-turn tool loop and uses `--retrieval adaptive`, which mixes SQLite lexical search with KURE-v1 vector search. For 4B–9B models, `guided` adds tools and a reasoning budget to the harness arm. Decisions dated on or after the exam cutoff are excluded.

This command is an example for your own measurements. Its settings differ from the runs behind the scores below. See What you can reproduce for what works today.

## Benchmarks

The scores below come from multiple-choice exams and O/X questions. They do not measure free-form accuracy in the web UI or CLI.

- **150 questions, 14th Korean Bar Exam:** the downloadable `Qwen4-35B-A3B` (UD-Q4_K_XL) got 73 right alone and 129 (86.0%) with the harness. The harness alone was right on 63 questions and the model alone on 7. Both answered all 150 questions, with a mean output per question of 11,068 tokens for the model alone and 10,685 with the harness. This was the first run of a pre-release build. The model-alone score may be low because of its reasoning budget.
- **60 questions, 5th Korean Bar Exam (development use):** read this only as a comparison of quantizations. With the harness, four quantizations of the same model got 56 (93.3%) for Q8_0 and UD-Q6_K, 55 (91.7%) for UD-Q4_K_M and 54 (90.0%) for UD-Q3_K_XL.

### Pre-release measurements

These scores come from two development builds made before v1.0.0. In this table, the **earlier build** is internal version v0.3 and the **later build** is v0.4. They are not scores for the public releases v1.0.0, v1.0.1, v1.0.2, v1.0.3 or v1.1.0.

| Exam | Build | Model | Model alone | With harness |
|---|---|---|---:|---:|
| Bar 14 | Earlier build, first run | Qwen4-35B-A3B UD-Q4_K_XL | 73/150 (48.7%) | 129/150 (86.0%) |
| Bar 14 | Earlier build, first run | DeepSeek V4.1 Flash | 94/150 (62.7%) | 140/150 (93.3%) |
| Bar 14 | Later build, rerun | Qwen4-35B-A3B-oyer-v2 (unpublished adapter) | Not measured | 128/150 (85.3%) |
| Bar 14 | Later build, rerun | DeepSeek V4.1 Flash | Not measured | 137/150 (91.3%) |
| Bar 5, 60 questions | Later build | Qwen4-35B-A3B | Not measured | 57/60 (95.0%) |

- **Order of measurement.** On 2026-12-24 we fixed the hashes of the earlier build's code, index and questions, then ran Bar 14 for the first time. That record was internal and was not published at the time. Only this run was blind, in the sense that the questions had not been used to develop the harness. The later build was made on 12-27 with the total and per-subject scores already known. It was run on the same questions on 12-29, so that rerun was not blind. The scores did not improve.
- **Model training.** Bar 14 was published in January 2025, so the models may have seen it in pretraining. Bar 15 was the development set. The 60 Bar 5 questions were not blind either.
- **Bar 5 is a development slice.** These 60 questions were held out only from adapter training. We used them repeatedly to compare and choose builds. Seven development runs with the 35B model completed all 60 questions and scored 57, 57, 57, 53, 48, 55 and 56. The 57/60 in the table is the second of them. Qwen3.5-4B scored 24/60 with the harness and thinking off, and that run record does not name the quantization. The Modal runs below are separate.
- **Model-alone score.** In the local Bar 14 run, the model-alone response exceeded the 12,288-token reasoning budget on 118 questions. With the harness, 23 questions had at least one such response. The model-alone score may be too low and the gap too large.
- **Quotations.** In the earlier build's local run, 611 of 612 quotations matched the retrieved source text. A matching quotation can still support a wrong conclusion.
- **Environment.** Local models ran on a 12 GB GPU with PolyStrata. DeepSeek ran through an external API. The indexes and vectors dated for past exams are not published.

### Search in the exams and in the web UI

The **harness scores** for Bar 5 and Bar 14 used `adaptive` search with [KURE-v1](https://huggingface.co/nlpai-lab/KURE-v1) embeddings by nlpai-lab (MIT). The model-alone scores and the Kaggle test below used no search. The double-click web UI and the MCP server use SQLite FTS5 keyword search only. We have not measured exam scores with the web UI.

On 60 queries paraphrased into everyday language, the target decision was in the top 5 for 6 with BM25 keyword search and 28 with KURE-v1. This was measured on an evaluation index of 36,419 decisions, not on the web UI. In the web UI, article numbers, case numbers and legal terms work better. The full table is in [Architecture](docs/ARCHITECTURE.en.md).

### Modal results for Bar 5 (`bar5-60`)

We ran Qwen4-35B-A3B without LoRA on an A100 80 GB GPU using vanilla `llama.cpp` v1.2.0. The harness used the later build's search and solving code with KURE-v1 vectors. File sizes include a separate `IQ4_NL` Engram. The Q3_K_M row used `UD-Q3_K_XL` weights.

**Do not read the gaps in this table as the size of the harness effect.** The questions are the development slice described above, and the standalone runs had two disadvantages.

- The standalone model had **one turn and at most 8,192 output tokens per question**. The harness could use multiple turns.
- When a response hit the cap without a readable answer, the harness asked once more for JSON only. The standalone runs had no such retry.

Of the 60 standalone questions, 42–47 hit the cap without an answer. All of them counted as wrong.

| Row | Actual weights | Size | Standalone | With harness | Gain | Harness only / standalone only | McNemar p |
|---|---|---:|---:|---:|---:|---:|---:|
| Q8_0 | Q8_0 | 49.8 GB | 5/60 (8.3%) | 56/60 (93.3%) | +85.0%p | 51/0 | 8.88e-16 |
| Q6_K | UD-Q6_K | 40.7 GB | 10/60 (16.7%) | 56/60 (93.3%) | +76.7%p | 46/0 | 2.84e-14 |
| Q4_K_M | UD-Q4_K_M | 35.2 GB | 8/60 (13.3%) | 55/60 (91.7%) | +78.3%p | 47/0 | 1.42e-14 |
| Q3_K_M | UD-Q3_K_XL | 30.9 GB | Not run | 54/60 (90.0%) | – | – | – |

Across the three paired rows, there were 0/180 standalone-only wins on matching questions and weights. This counts the same 60 questions three times, not 180 different questions. Each condition ran once. The two-sided exact p-values are unadjusted for multiple comparisons. We reached the $28 budget cap before starting the Q3_K_M standalone run.

| Standalone | Hit the 8,192-token cap | Accuracy on completed answers | Standalone / harness out of 60 if every capped answer were right | McNemar p in that case |
|---|---:|---:|---:|---:|
| Q8_0 | 47/60 | 5/13 (38.5%) | 52 / 56 | 0.34 |
| Q6_K | 45/60 | 10/15 (66.7%) | 55 / 56 | 1.00 |
| Q4_K_M | 42/60 | 8/18 (44.4%) | 50 / 55 | 0.27 |

The last two columns are a calculation under the assumption most favorable to the standalone model, not a measurement. Under it, no quantization shows a statistically significant difference (p = 0.27–1.00). We have not run the 35B model alone on Bar 5 with thinking off or with a higher cap. For Bar 16, we plan a standalone condition with the same total output budget as the harness and the same JSON retry.

### Kaggle 4B Legal Engram

We attached a fixed memory table (Engram) of 0.5B parameters, trained on statutes and precedents, to Qwen3.5-4B. Scores did not improve. This test used no harness or search, with thinking turned off. The 120 O/X questions came from the earlier oyer-bench set (v1).

| Questions | A Base model | B Shuffled table | C Trained table |
|---|---:|---:|---:|
| 120 O/X questions | 77/120 | 77/120 | 75/120 |
| 40 public-law questions, Bar 15 (development set) | 15/40 | 15/40 | 15/40 |

On O/X, C differed from A by -1.67 percentage points (p = 0.5). No response hit the output limit. Citation regression was not measured, so the verdict is on hold. In an earlier run with thinking on, 75/103 questions hit the 4,096-token limit and the comparison could not be finished. Accuracy in that run was 18/28 (64.3%) on completed answers and 18/103 (17.5%) overall. [Architecture](docs/ARCHITECTURE.en.md) explains why this cannot be compared directly with the harness results.

### What you can reproduce

**The published files are not enough to reproduce the exam scores in this document exactly.** This is what works today.

| Goal | Today | How, and with what limits |
|---|---|---|
| Check that your index is the published file | Works | `oyer download-db --verify` |
| Run this repository's tests | Works | `python -I -B -m unittest discover -s tests`. Tests that need external files are skipped. |
| Make a new measurement on Bar 14 | Needs preparation | Convert the questions with `oyer_adapter.py` from [oyer-bench](https://github.com/midopa-dept/oyer-bench), build an index with `oyer init --exam bar14`, add KURE-v1 vectors, then run `run_ab`. Downloading statute text requires `LAW_GO_KR_OC`. The index and settings will differ, so scores may differ too. We have not tested this procedure from start to finish. |
| Measure Bar 5 | Not possible | `run_ab` accepts only `bar14`, `bar15` and `bar16`. `--exam bar5` stops with an unknown-exam error. |
| Reproduce the scores in the tables exactly | Not possible | The files listed below are not published. |

The exam questions, harness code and base model weights are public. The dated indexes and KURE-v1 vectors for Bar 5 and Bar 14, the list of the 60 Bar 5 question numbers, the pre-release evaluation scripts and run settings, and the per-question outputs are not. The 128/150 on Bar 14 also used an unpublished adapter. The published index is dated 2027-01-12 and cannot be used for past exams. With `--exam bar14`, the program refuses it because the dates differ.

## Related Repositories

| Repository | Purpose |
|---|---|
| [oyer-lex](https://github.com/midopa-dept/oyer-lex) | Read Korean statutes and decisions without AI |
| [oyer-bench](https://github.com/midopa-dept/oyer-bench) | Evaluate answers to Korean law questions |
| [oyer-lex-db](https://huggingface.co/datasets/midopa-dept/oyer-lex-db) | Download the search index |
| [oyer-bench dataset](https://huggingface.co/datasets/midopa-dept/oyer-bench) | Download the evaluation questions |

The 2,280 statute and precedent O/X questions in oyer-bench (oyer-ox v2) test closed-book recall: what a model remembers when it is not given the source text. Each question names its article or case number. A program with no language model can open that source in the database, check whether the statement appears in it and score 2,280/2,280. Do not read scores obtained with search as legal reasoning ability, and do not rank them together with closed-book scores.

## Notes and Limitations

- Use this tool for search and study. It does not provide legal advice. Review Article 109 of the Korean Attorney-at-Law Act (변호사법 제109조) before using it for paid legal services. Web checks allow some punctuation and spacing differences. MCP requires literal quotations. Review the legal interpretation and application separately.
- The web UI uses SQLite lexical search and can miss paraphrases. The latest decision date for each court does not imply complete coverage. Check warnings for future provisions and overruled decisions.
- Each search has a 300-second deadline. Set `--deadline` or `OYER_WEB_DEADLINE` to a positive number of seconds up to 3600. Fractions are allowed. The flag takes precedence. Expiry returns HTTP 504.
- The web server keeps no search history. It contacts Hugging Face only to download the index. Connected model servers and apps may log or forward questions and excerpts and may charge fees.
- The [Manifesto](MANIFESTO.en.md) expresses the project's philosophy and goals. It is not a measurement or a license. Code is licensed under [AGPL-3.0-or-later](LICENSE) only. This license does not prohibit paid use. If you distribute the code or offer a modified version as a network service, you must make the source available to its users. If the Manifesto's description differs, the LICENSE governs. See [NOTICE](NOTICE) for data terms. `oyer export-vectors` excludes original texts. Review any voluntary `oyer donate` contribution before sending.
