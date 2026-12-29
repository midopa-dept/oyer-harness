[English](README.en.md)

# oyer-harness

더블클릭으로 로컬 법률 검색·근거 검증(`oyer web`)을 열고, AI 앱에서 $0 oyer-mcp로 원문을 찾거나 개발자 CLI(`oyer init`, `oyer ask`, `run_ab`, `score_ab`)로 모델을 평가할 수 있습니다.

> **법전과 판례에 월세를 금한다.**<br>
> 법은 읽을 수 있을 때 비로소 법이다. [선언문 전문 →](MANIFESTO.md)

- 제14회 변호사시험 선택형에서 v0.4 하네스와 함께 로컬 35B는 128/150 = 85.3%, DeepSeek는 137/150 = 91.3%를 맞혔습니다.
- 로컬 35B가 인용한 622개 구절 중 618개가 원문과 일치했습니다(618/622 = 99.4%).
- 웹과 $0 oyer-mcp는 Python 표준 라이브러리만 사용합니다. `pip install`이 필요 없습니다.

![oyer-harness 로컬 웹 법률 검색과 원문 인용 대조 화면](docs/screenshot-web.png)

`legal_search_20270101-c.db`를 연결하고 LM Studio에서 `Qwen4-35B-A3B`를 선택한 로컬 웹 화면 예시입니다.

[선언문](MANIFESTO.md)은 프로젝트의 철학을 설명합니다. 코드의 이용·수정·배포 조건은 [AGPL-3.0-or-later](LICENSE)만 따릅니다.

## 빠른 시작

v1.0.0 압축을 풀고 SQLite 전문 검색(FTS5)을 지원하는 Python 3.11 이상과 모델을 실행할 메모리를 준비하세요.

1. [oyer-lex-db](https://huggingface.co/datasets/midopa-dept/oyer-lex-db)에서 `legal_search_20270101-c.db`를 내려받으세요. 실행 파일 옆에 `data/` 폴더를 만들고 파일을 넣으세요. 배포용 색인에는 판례 60,616건과 법령 2,007개의 조문 96,137개(2027-01-12 기준)가 있습니다. OpenRAIL 자료는 0건입니다. 색인을 만들 필요가 없습니다. 폴더에는 검색 색인을 하나만 두세요.
2. LM Studio나 Ollama에서 기기에 맞는 GGUF 모델(예시 `unsloth/Qwen4-35B-A3B-GGUF`)을 불러오고 OpenAI 호환 로컬 서버를 켜세요.
3. 아래 파일을 두 번 누르고 실행 창을 열어 두세요. 브라우저가 자동으로 열리지 않으면 [검색 화면](http://127.0.0.1:8797/)을 여세요.

RAM 16 GB에서는 4B 또는 9B GGUF, 48 GB 이상에서는 35B Q4_K_M부터 시도하세요. GPU에서 실행한다면 여유 VRAM을 확인하세요. 문맥이 길수록 메모리가 더 필요합니다.

Ollama에서는 `num_ctx >= 16384`로 설정하세요. Modelfile에 `PARAMETER num_ctx 16384`를 넣고 모델을 다시 만든 뒤 그 모델을 선택하세요. 기본값이 4096이면 첫 질문부터 입력이 경고 없이 잘릴 수 있습니다. LM Studio에서도 문맥 길이를 16,384토큰 이상으로 설정하세요.

| macOS | Windows 10/11 |
|---|---|
| **`start-mac.command`** | **`start-windows.bat`** |
| Gatekeeper가 차단하면 시스템 설정 → 개인정보 보호 및 보안 → 그래도 열기를 선택하세요. | SmartScreen이 차단하면 추가 정보 → 실행을 선택하세요. |

경고가 뜨면 **배포처와 SHA-256 체크섬을 먼저 확인하세요.** 신뢰할 수 있는 파일만 허용하세요.

서버와 모델을 선택하고 질문을 쓴 뒤 **검색 시작**을 누르세요. 인용 카드에서 **원문 보기**를 누르면 구절 앞뒤를 읽을 수 있습니다. 모델이 보이지 않으면 로컬 서버의 포트(1234, 11434, 8080)를 확인하고 **다시 찾기**를 누르세요.

## oyer-mcp

$0 oyer-mcp는 위 색인을 읽기 전용으로 엽니다. GPU나 모델 계정이 필요 없습니다. Claude Desktop과 Cursor의 MCP 설정에 아래 항목을 추가하세요. Codex와 OpenCode에서는 같은 명령, 인자와 환경 변수를 로컬 stdio 서버 설정에 입력하세요.

운영체제에 맞는 예시 하나를 복사하고 Python 실행 파일과 압축을 푼 폴더의 절대 경로를 맞추세요. Windows 경로에도 /를 쓰세요.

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

`statute_query`와 `precedent_search`로 검색하고 `read_source`로 원문을 읽으세요. `audit_citations`로 인용한 구절을 대조할 수 있습니다.

## 개발자 CLI

프로젝트 루트에서 다음 명령으로 가상 환경을 만들고 웹 서버를 실행하세요. 아래 명령은 macOS와 Linux 셸 기준입니다. 웹 서버를 종료하려면 Ctrl+C를 누르세요.

```sh
uv venv --python 3.13
uv pip install -e '.[index]'
. .venv/bin/activate
oyer web --index data/legal_search_20270101-c.db --deadline 600
```

### 색인 만들기

배포용 색인을 사용하면 이 단계를 건너뛰세요. 직접 만들려면 새 자료 폴더에서 제16회 기준으로 초기화하세요.

```sh
export OYER_DATA_ROOT="$PWD/local-data"
oyer init --public-clean --exam bar16
oyer doctor --public-clean --exam bar16
```

`--public-clean`은 OpenRAIL 출처를 제외합니다. 이어받을 때도 같은 옵션을 붙이세요. `LAW_GO_KR_OC`가 없으면 공식 조문 수집을 건너뜁니다. ‘조문 없음, 판례만 됨’이 표시되면 수록 범위를 확인하세요. 색인을 다시 만들 때는 `oyer index`를 사용하세요.

### 질문과 한국어 교정

8080 포트에서 `qwen4` 프로필의 모델 별칭으로 로컬 서버를 켜세요. `--local-only`는 이 기기와 허용된 사설망으로 연결을 제한합니다.

```sh
oyer ask "무권대리와 표현대리는 어떻게 다른가요?" --mode qa --profile qwen4 --local-only --index data/legal_search_20270101-c.db
```

`qa`는 결론과 이유를, `study`는 쟁점과 복습 질문을, `adversarial`은 양쪽 주장과 판사의 판단을 제시합니다. 검증을 통과하지 못한 구절은 `unverified_quotes`에 남습니다.

CJK guard는 한국어 본문에 섞인 일본어 가나와 일부 간체자 표현을 한 번 교정합니다. 인용과 확신도를 유지하고 미검증 인용이 늘지 않아야 수정본을 채택합니다. `--no-cjk-guard`로 교정을 끌 수 있습니다. `--cjk-logit-bias bias.json`은 인용을 포함한 생성 전체에 적용하므로 서버와 같은 토크나이저로 만든 표를 사용하세요.

### 모델 비교와 채점

문항 파일, 회차별 색인, 벡터 저장소, 부호기 경로를 각각 `QUESTIONS`, `INDEX`, `VECTORS`, `ENCODER`에 지정하세요. 벡터 검색에는 `.[index,dense]`가 필요합니다. 실행마다 새 출력 폴더를 사용하고 정답 파일(`ANSWERS`)은 채점할 때만 지정하세요.

```sh
python -m oyer_harness.run_ab --exam bar14 --policy classic --profile qwen4 \
  --questions "$QUESTIONS" --index "$INDEX" --vectors "$VECTORS" \
  --encoder "$ENCODER" --retrieval adaptive --out-dir runs/bar14
python -m oyer_harness.score_ab --run-dir runs/bar14 \
  --questions "$QUESTIONS" --answers "$ANSWERS"
```

`classic`은 v0.4 도구 루프와 `--retrieval adaptive`를 사용합니다. 4B~9B용 `guided`는 하네스를 쓰는 실험군에 도구와 추론 예산을 추가합니다. 회차별 상한일 당일과 이후에 선고된 판례는 제외합니다.

## 벤치마크

제14회는 하네스를 고정한 뒤 채점한 블라인드 홀드아웃입니다. 모델은 공개 기출을 사전학습에서 보았을 수 있습니다. 제15회는 개발 세트입니다. 아래 선택형 점수로 웹 검색이나 자유 서술의 정확도를 판단할 수 없습니다.

| 시험과 버전 | 모델 | 모델 단독 | 하네스 사용 |
|---|---|---:|---:|
| 제14회 v0.4 | Qwen4-35B-A3B-oyer-v2 | 미표기 | 128/150 (85.3%) |
| 제14회 v0.4 | DeepSeek V4.1 Flash | 미표기 | 137/150 (91.3%) |
| 제14회 v0.3 | Qwen4-35B-A3B Q4_K_XL | 73/150 (48.7%) | 129/150 (86.0%) |
| 제14회 v0.3 | DeepSeek V4.1 Flash | 94/150 (62.7%) | 140/150 (93.3%) |
| 제5회 v0.4 holdout60 | Qwen4-35B | 미표기 | 57/60 (95.0%) |

제14회 v0.4에서 로컬 35B는 12 GB GPU와 PolyStrata로 실행했습니다. 원문과 일치한 인용은 618/622개(99.4%)입니다. DeepSeek는 외부 API로 측정했습니다. 제5회 v0.4 holdout60은 민사법 28문항, 공법 16문항, 형사법 16문항에 `zero_tool`, `auto_borrowed`, `shelf2_preview`, `shelf3` 설정을 사용했습니다.

### Modal에서 측정한 제5회 60문항(`bar5-60`)

Modal의 A100 80 GB에서 vanilla `llama.cpp` v1.2.0으로 Qwen4-35B-A3B를 실행했습니다. LoRA는 사용하지 않았습니다. 파일 크기에는 별도 `IQ4_NL` Engram이 포함됩니다. Q3_K_M 행에서 실제로 사용한 가중치는 `UD-Q3_K_XL`입니다.

모델 단독 실행은 **문항당 한 번, 최대 8,192토큰**으로 제한했습니다. 하네스는 여러 번 응답할 수 있어 출력 예산이 다릅니다. 무응답을 오답으로 채점했으므로 점수 차이에는 단독 실행에서 답을 끝내지 못한 영향이 포함됩니다.

| 구분 | 실제 가중치 | 크기 | 모델 단독 | 하네스 사용 | 차이 | 하네스만 정답 / 단독만 정답 | McNemar p |
|---|---|---:|---:|---:|---:|---:|---:|
| Q8_0 | Q8_0 | 49.8 GB | 5/60 (8.3%) | 56/60 (93.3%) | +85.0%p | 51/0 | 8.88e-16 |
| Q6_K | UD-Q6_K | 40.7 GB | 10/60 (16.7%) | 56/60 (93.3%) | +76.7%p | 46/0 | 2.84e-14 |
| Q4_K_M | UD-Q4_K_M | 35.2 GB | 8/60 (13.3%) | 55/60 (91.7%) | +78.3%p | 47/0 | 1.42e-14 |
| Q3_K_M | UD-Q3_K_XL | 30.9 GB | 미실행 | 54/60 (90.0%) | – | – | – |

같은 문항과 가중치로 비교한 180쌍 중 모델 단독으로만 맞힌 경우는 0/180입니다. 각 조건을 한 번씩 실행했습니다. p값은 다중 비교를 보정하지 않은 양측 정확 검정 결과입니다. Q3_K_M은 예산 상한 28달러에 도달해 단독 실행을 시작하지 못했습니다.

| 모델 단독 | 8,192토큰에 도달한 문항 | 답을 끝낸 문항의 정답률 |
|---|---:|---:|
| Q8_0 | 47/60 | 5/13 (38.5%) |
| Q6_K | 45/60 | 10/15 (66.7%) |
| Q4_K_M | 42/60 | 8/18 (44.4%) |

### Kaggle 4B Legal Engram

첫 추론 모드 실행에서 75/103문항이 4,096토큰 한도에 걸렸습니다. 답을 끝낸 문항의 정답률은 18/28 (64.3%), 전체 정답률은 18/103 (17.5%)입니다. 시간 제한으로 B·C 조건은 실행하지 못했습니다. 추론 모드를 끈 재평가는 v1.1로 미뤘습니다.

## 관련 저장소

| 저장소 | 용도 |
|---|---|
| [oyer-lex](https://github.com/midopa-dept/oyer-lex) | 한국 법령과 판례 열람 |
| [oyer-bench](https://github.com/midopa-dept/oyer-bench) | 한국 법률 추론 평가 |
| [oyer-lex-db](https://huggingface.co/datasets/midopa-dept/oyer-lex-db) | 검색 색인 다운로드 |

## 참고 및 한계

- 검색과 학습을 위한 도구입니다. 답변은 법률 자문이 아닙니다. 유료 법률사무에 이용하기 전 변호사법 제109조를 확인하세요. 웹은 일부 문장부호와 공백 차이를 허용하고 MCP는 원문 그대로의 인용만 인정합니다. 해석과 적용은 별도로 확인하세요.
- 웹은 SQLite로 단어를 검색하므로 표현이 다르면 근거를 놓칠 수 있습니다. 마지막 선고일은 법원별 수록 범위만 나타냅니다. 시행 전 조문과 변경된 판례의 경고를 확인하세요.
- 웹 검색 한 건의 제한 시간은 기본 300초입니다. `--deadline` 또는 `OYER_WEB_DEADLINE`에 0초 초과 3600초 이하의 값을 입력하세요. 소수도 허용하며 명령행 옵션이 우선합니다. 시간을 넘기면 HTTP 504를 반환합니다.
- 웹 서버는 검색 기록을 저장하지 않습니다. 연결한 모델 서버와 앱은 질문이나 발췌문을 기록하거나 외부로 보낼 수 있으며 별도 요금이 발생할 수 있습니다.
- 코드에는 [AGPL-3.0-or-later](LICENSE)를 적용합니다. 자료별 조건은 [NOTICE](NOTICE)를 확인하세요. `oyer export-vectors`는 원문을 제외합니다. `oyer donate`로 결과를 공유할 때는 보내기 전에 내용을 확인하세요.
