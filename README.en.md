[한국어](README.md)

# oyer-harness

Double-click to search Korean law and check citations locally (`oyer web`), search original texts in your AI app with $0 oyer-mcp, or evaluate models from the CLI (`oyer init`, `oyer ask`, `run_ab`, `score_ab`).

> **Rent on Public Law Is Prohibited.**<br>
> Law is law only when it can be read. [Read the manifesto →](MANIFESTO.en.md)

- On the 14th Korean Bar multiple-choice exam with harness v0.4, the local 35B scored 128/150 = 85.3% and DeepSeek scored 137/150 = 91.3%.
- Of the local model’s 622 quotations, 618 matched the source text (618/622 = 99.4%).
- The web UI and $0 oyer-mcp use only the Python standard library. No `pip install` needed.

![oyer-harness local legal search UI with verbatim citation verification drawer](docs/screenshot-web.png)

Local web preview connected to `legal_search_20270101-c.db`, with LM Studio and `Qwen4-35B-A3B` selected.

The [Manifesto](MANIFESTO.en.md) expresses the project’s philosophy. Only [AGPL-3.0-or-later](LICENSE) governs use, modification and distribution of the code.

## Quickstart

Unzip v1.0.0. You need Python 3.11 or later with SQLite full-text search (FTS5) and enough memory for your model.

1. Download `legal_search_20270101-c.db` from [oyer-lex-db](https://huggingface.co/datasets/midopa-dept/oyer-lex-db). Create a `data/` folder beside the launchers and put the file there. The release index contains 60,616 precedents, 2,007 statutes (96,137 provisions as of 2027-01-12) and 0 OpenRAIL records. Keep just one search index in the folder. No index build is required.
2. Load a GGUF model that fits your machine, such as `unsloth/Qwen4-35B-A3B-GGUF`, in LM Studio or Ollama and start its local OpenAI-compatible server.
3. Double-click the launcher below and leave its window open. If the browser does not open automatically, visit [the search page](http://127.0.0.1:8797/).

With 16 GB RAM, start with a 4B or 9B GGUF. With 48 GB or more, try a 35B Q4_K_M. Check free VRAM for GPU inference and allow extra memory for long contexts.

For Ollama, set `num_ctx >= 16384`. Add `PARAMETER num_ctx 16384` to the Modelfile, rebuild and select that model. A 4096-token default can silently truncate the first prompt. In LM Studio, set the context length to at least 16,384 tokens too.

| macOS | Windows 10/11 |
|---|---|
| **`start-mac.command`** | **`start-windows.bat`** |
| If Gatekeeper blocks it, choose System Settings → Privacy & Security → Open Anyway. | If SmartScreen blocks it, choose More info → Run anyway. |

**Check the publisher and SHA-256 checksums first.** Allow only a file you trust.

Select the server and model, enter a question and click **검색 시작**. Use **원문 보기** on a citation to read the surrounding text. If the model is missing, check the server port (1234, 11434 or 8080) and click **다시 찾기**.

## oyer-mcp

$0 oyer-mcp opens the same index read-only. It requires no GPU or model account. Add the following entry to Claude Desktop or Cursor. In Codex or OpenCode, use the same command, arguments and environment variable in the local stdio server settings.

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

Search with `statute_query` or `precedent_search`, open the text with `read_source` and check quotations with `audit_citations`.

## Developer CLI

From the project root, create a virtual environment and start the web server. The shell examples use macOS or Linux. Press Ctrl+C to stop the server.

```sh
uv venv --python 3.13
uv pip install -e '.[index]'
. .venv/bin/activate
oyer web --index data/legal_search_20270101-c.db --deadline 600
```

### Build an index

Skip this step if you have the prebuilt index. To build one for Bar 16, use a fresh data directory.

```sh
export OYER_DATA_ROOT="$PWD/local-data"
oyer init --public-clean --exam bar16
oyer doctor --public-clean --exam bar16
```

`--public-clean` excludes OpenRAIL sources. Keep the flag when resuming. Without `LAW_GO_KR_OC`, initialization skips official statute collection. Check coverage with `oyer doctor` and rebuild with `oyer index`.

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

The `classic` policy uses the v0.4 tool loop with `--retrieval adaptive`. For 4B–9B models, `guided` adds tools and a reasoning budget to the harness arm. Decisions dated on or after the exam cutoff are excluded.

## Benchmarks

Bar 14 was a blind holdout for harness development. The models may have seen public questions during pretraining. Bar 15 was the development set. Multiple-choice scores do not measure free-form accuracy in the web UI or CLI.

| Exam and version | Model | Model alone | With harness |
|---|---|---:|---:|
| Bar 14 v0.4 | Qwen4-35B-A3B-oyer-v2 | Unreported | 128/150 (85.3%) |
| Bar 14 v0.4 | DeepSeek V4.1 Flash | Unreported | 137/150 (91.3%) |
| Bar 14 v0.3 | Qwen4-35B-A3B Q4_K_XL | 73/150 (48.7%) | 129/150 (86.0%) |
| Bar 14 v0.3 | DeepSeek V4.1 Flash | 94/150 (62.7%) | 140/150 (93.3%) |
| Bar 5 v0.4 holdout60 | Qwen4-35B | Unreported | 57/60 (95.0%) |

The Bar 14 v0.4 local run used PolyStrata on a 12 GB GPU. Of its quotations, 618/622 (99.4%) matched the originals. DeepSeek ran through an external API. Bar 5 v0.4 holdout60 used 28 civil, 16 public and 16 criminal law questions with `zero_tool`, `auto_borrowed`, `shelf2_preview` and `shelf3`.

### Modal results for Bar 5 (`bar5-60`)

We ran Qwen4-35B-A3B without LoRA on an A100 80 GB GPU using vanilla `llama.cpp` v1.2.0. File sizes include a separate `IQ4_NL` Engram. The Q3_K_M row used `UD-Q3_K_XL` weights.

The standalone model had **one turn and at most 8,192 output tokens per question**. The harness could use multiple turns. Unanswered questions counted as wrong, so the gaps reflect the different output budgets as well as tool use.

| Row | Actual weights | Size | Standalone | With harness | Gain | Harness only / standalone only | McNemar p |
|---|---|---:|---:|---:|---:|---:|---:|
| Q8_0 | Q8_0 | 49.8 GB | 5/60 (8.3%) | 56/60 (93.3%) | +85.0%p | 51/0 | 8.88e-16 |
| Q6_K | UD-Q6_K | 40.7 GB | 10/60 (16.7%) | 56/60 (93.3%) | +76.7%p | 46/0 | 2.84e-14 |
| Q4_K_M | UD-Q4_K_M | 35.2 GB | 8/60 (13.3%) | 55/60 (91.7%) | +78.3%p | 47/0 | 1.42e-14 |
| Q3_K_M | UD-Q3_K_XL | 30.9 GB | Not run | 54/60 (90.0%) | – | – | – |

Across the three paired rows, there were 0/180 standalone-only wins on matching questions and weights. Each condition ran once. The two-sided exact p-values are unadjusted for multiple comparisons. We reached the $28 budget cap before starting the Q3_K_M standalone run.

| Standalone | Hit the 8,192-token cap | Accuracy on completed answers |
|---|---:|---:|
| Q8_0 | 47/60 | 5/13 (38.5%) |
| Q6_K | 45/60 | 10/15 (66.7%) |
| Q4_K_M | 42/60 | 8/18 (44.4%) |

### Kaggle 4B Legal Engram

The initial thinking-mode run hit the 4,096-token cap on 75/103 questions. Accuracy was 18/28 (64.3%) on completed answers and 18/103 (17.5%) overall. The session timed out before arms B and C. We deferred the non-thinking evaluation to v1.1.

## Related Repositories

| Repository | Purpose |
|---|---|
| [oyer-lex](https://github.com/midopa-dept/oyer-lex) | Read Korean statutes and decisions |
| [oyer-bench](https://github.com/midopa-dept/oyer-bench) | Evaluate Korean legal reasoning |
| [oyer-lex-db](https://huggingface.co/datasets/midopa-dept/oyer-lex-db) | Download the search index |

## Notes and Limitations

- Use this tool for search and study. It does not provide legal advice. Review Article 109 of the Korean Attorney-at-Law Act (변호사법 제109조) before using it for paid legal services. Web checks allow some punctuation and spacing differences. MCP requires literal quotations. Review the legal interpretation and application separately.
- The web UI uses SQLite lexical search and can miss paraphrases. The latest decision date for each court does not imply complete coverage. Check warnings for future provisions and overruled decisions.
- Each search has a 300-second deadline. Set `--deadline` or `OYER_WEB_DEADLINE` to a positive number of seconds up to 3600. Fractions are allowed. The flag takes precedence. Expiry returns HTTP 504.
- The web server keeps no search history. Connected model servers and apps may log or forward questions and excerpts and may charge fees.
- Code is licensed under [AGPL-3.0-or-later](LICENSE). See [NOTICE](NOTICE) for data terms. `oyer export-vectors` excludes original texts. Review any voluntary `oyer donate` contribution before sending.
