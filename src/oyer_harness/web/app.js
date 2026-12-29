"use strict";
const el = id => document.getElementById(id);
const token = document.querySelector('meta[name="oyer-token"]').content;
const labels = {
  conclusion: "결론", reasoning: "이유", key_issues: "쟁점", statute_vs_precedent: "조문과 판례",
  plaintiff_view: "원고", defendant_view: "피고", judge_synthesis: "판사",
  exceptions_or_caveats: "예외와 유의점", check_questions: "복습 질문"
};
const reasons = {
  unknown_source: "색인에서 출처를 찾지 못했습니다.",
  not_consulted: "이번 검색에서 읽지 않은 원문입니다.",
  quote_empty: "인용 구절이 비어 있습니다.",
  quote_too_short: "구절이 너무 짧아 대조할 수 없습니다.",
  not_law_source: "법정·다수 의견과 구분해야 하는 구절입니다.",
  quote_mismatch: "원문에 같은 구절이 없습니다."
};
let servers = [];
let busy = false;
let detecting = false;

function add(parent, tag, text = "", cls = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  if (cls) node.className = cls;
  parent.append(node);
  return node;
}

async function request(path, data) {
  const options = data ? {
    method: "POST", headers: {"Content-Type": "application/json", "X-Oyer-Token": token},
    body: JSON.stringify(data)
  } : {};
  let response, body;
  try {
    response = await fetch(path, {...options, redirect: "error", cache: "no-store"});
    body = await response.json();
  } catch {
    throw new Error("검색 서버와 연결이 끊겼습니다. 실행 창을 확인하세요.");
  }
  if (!response.ok) throw new Error(body.error || "요청을 처리하지 못했습니다.");
  return body;
}

function controls() {
  const ready = Boolean(el("model").value);
  el("submit").disabled = busy || detecting || !ready || !el("question").value.trim();
  el("refresh").disabled = busy || detecting;
  el("server").disabled = busy || detecting || !servers.length;
  el("model").disabled = busy || detecting || !ready;
  el("guide").hidden = ready || detecting;
  el("status").textContent = detecting ? "서버 확인 중" : ready ? "로컬 연결됨" : "모델 대기 중";
  el("status").className = ready && !detecting ? "badge good" : "badge";
}

function chooseServer() {
  const server = servers[el("server").selectedIndex];
  el("model").replaceChildren();
  for (const model of server?.models || []) add(el("model"), "option", model).value = model;
  if (!el("model").length) add(el("model"), "option", "모델 없음").value = "";
  controls();
}

async function refresh() {
  detecting = true;
  controls();
  el("progress").textContent = "";
  el("server").replaceChildren();
  servers = [];
  try {
    const info = await request("/api/health");
    const dates = Object.entries(info.court_dates || {}).map(([court, day]) => court + " ~" + day);
    el("meta").textContent = dates.length ? "수록 판례의 마지막 선고일 · " + dates.join(" · ") : "수록 판례 없음";
    el("biasOption").hidden = !info.cjk_bias_loaded;
    servers = (await request("/api/detect-llm")).servers;
    for (const s of servers) add(el("server"), "option", s.name).value = s.base_url;
    const ready = servers.findIndex(s => s.models.length);
    if (ready >= 0) el("server").selectedIndex = ready;
  } catch (error) {
    el("progress").textContent = error.message;
  } finally {
    detecting = false;
    if (!servers.length) add(el("server"), "option", "서버 없음").value = "";
    chooseServer();
  }
}

async function openSource(key) {
  el("sourceTitle").textContent = key;
  el("source").textContent = "원문을 읽고 있습니다.";
  el("drawer").showModal();
  el("drawer").scrollTop = 0;
  try {
    const result = await request("/api/source?key=" + encodeURIComponent(key));
    if (el("sourceTitle").textContent === key) {
      el("source").textContent = result.warning ? "⚠ " + result.warning + "\n\n" + result.text : result.text;
    }
  } catch (error) {
    if (el("sourceTitle").textContent === key) el("source").textContent = error.message;
  }
}

function render(result) {
  const answer = el("answer"), cites = el("citations");
  answer.replaceChildren();
  cites.replaceChildren();
  el("workspace").hidden = false;
  el("confidence").hidden = result.parse_failed;
  for (const [name, warning] of Object.entries(result.statute_warnings || {})) {
    add(answer, "p", name + " · " + warning, "warn");
  }
  if (result.parse_failed) {
    add(answer, "p", "모델 응답에서 최종 답(JSON)을 읽지 못했습니다. 출력 길이 한도에 걸렸거나 형식이 어긋났을 수 있습니다.", "warn");
    el("totals").textContent = "대조할 답변 없음";
    el("resultTitle").focus();
    return;
  }
  const confidence = {high: "높음", medium: "보통", low: "낮음"};
  el("confidence").textContent = "모델 확신도 " + confidence[result.confidence];
  if (!result.grounded) {
    add(answer, "p", result.abstained ? "근거를 확인하지 못해 답변을 보류했습니다." :
      "원문으로 확인된 근거가 없습니다. 이 답변을 판단에 사용하지 마세요.", "warn");
  } else if (!result.all_verified) {
    add(answer, "p", "일부 검사 항목을 통과하지 못했습니다. 원문과 답변을 대조하세요.", "warn");
  }
  for (const [key, value] of Object.entries(result.answer || {})) {
    if (!Object.hasOwn(labels, key)) continue;
    const block = add(answer, "section", "", "part");
    add(block, "h3", labels[key]);
    if (Array.isArray(value)) {
      const list = add(block, "ol");
      for (const item of value) {
        if (typeof item === "string") add(list, "li", item);
        else add(add(list, "li", item.question), "p", item.answer);
      }
    } else add(block, "p", value || "내용 없음");
  }
  if (result.cjk_guard_triggered) {
    add(answer, "p", result.cjk_guard_accepted ? "한국어 표현 교정 후 인용을 다시 확인했습니다." :
      "교정 결과를 채택하지 않아 원래 답변을 표시합니다.", "note");
  }
  const verified = result.answer?.citations || [];
  el("totals").textContent = "확인 " + verified.length + " · 제외 " + result.unverified_quotes.length;
  for (const item of verified) {
    const card = add(cites, "section", "", "card");
    add(card, "span", item.level === "normalized" ? "확인 · 문장부호 정규화" : "원문 확인", "badge good");
    add(card, "h3", item.source_key);
    if (item.warning) add(card, "p", item.warning, "warn");
    if (item.opinion) add(card, "p", item.opinion, "warn");
    if (item.overruled_by?.length) add(card, "p", "판례 변경 · " + item.overruled_by.join(", "), "warn");
    add(card, "blockquote", item.quote);
    add(card, "p", item.relevance);
    add(card, "button", "원문 보기").onclick = () => openSource(item.source_key);
  }
  for (const item of result.unverified_quotes) {
    const card = add(cites, "section", "", "warn");
    add(card, "h3", "인용 제외 · " + (item.source_key || "출처 없음"));
    add(card, "blockquote", item.quote);
    add(card, "p", reasons[item.reason] || "원문에서 이 구절을 확인할 수 없습니다.");
  }
  el("resultTitle").focus();
}

el("ask").onsubmit = async event => {
  event.preventDefault();
  if (busy || el("submit").disabled) return;
  const form = el("ask");
  const data = {question: el("question").value, mode: form.elements.mode.value,
    model: el("model").value, base_url: el("server").value,
    use_cjk_guard: el("guard").checked, use_cjk_bias: el("bias").checked};
  busy = true;
  controls();
  el("workspace").hidden = true;
  for (const input of form.querySelectorAll("input,textarea")) input.disabled = true;
  el("progress").textContent = "원문을 찾아 모델의 답변과 대조하고 있습니다…";
  try {
    const result = await request("/api/ask", data);
    render(result);
    el("progress").textContent = data.model + " · " + result.elapsed_s + "초";
  } catch (error) {
    el("progress").textContent = error.message;
  } finally {
    busy = false;
    for (const input of form.querySelectorAll("input,textarea")) input.disabled = false;
    controls();
  }
};
el("close").onclick = () => el("drawer").close();
el("server").onchange = chooseServer;
el("refresh").onclick = refresh;
el("question").oninput = () => {
  el("count").textContent = el("question").value.length + " / 4,000";
  controls();
};
refresh();
