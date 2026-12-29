// Offline DOM stub for the shipped browser script. Run with node tests/test_web_dom.js.
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const root = path.join(__dirname, "../src/oyer_harness/web");
class Element {
  constructor() {
    this.children = [];
    this.value = "";
    this.hidden = false;
  }
  append(node) { this.children.push(node); }
  replaceChildren() { this.children = []; }
  focus() { this.focused = true; }
}
const page = fs.readFileSync(path.join(root, "index.html"), "utf8");
const ids = Object.fromEntries([...page.matchAll(/id="([^"]+)"/g)].map(m => [m[1], new Element()]));
const document = {
  getElementById: id => ids[id],
  createElement: () => new Element(),
  querySelector: () => ({content: ""})
};
const context = vm.createContext({document, fetch: async () => ({ok: true, json: async () => ({servers: [], court_dates: {"대법원": "2026-10-30", "헌법재판소": "2026-11-26"}})})});
const startup = vm.runInContext(fs.readFileSync(path.join(root, "app.js"), "utf8"), context);
startup.then(() => {
  ids.citations.append(new Element());
  context.render({answer: null, parse_failed: true, grounded: false});
  assert.equal(ids.workspace.hidden, false);
  assert.equal(ids.confidence.hidden, true);
  assert.equal(ids.citations.children.length, 0);
  assert.equal(ids.answer.children.length, 1);
  assert.equal(ids.answer.children[0].className, "warn");
  assert.match(ids.answer.children[0].textContent, /최종 답\(JSON\).*출력 길이.*형식/);
  context.render({answer: {}, parse_failed: false, confidence: "low", grounded: false,
                  abstained: true, unverified_quotes: []});
  assert.equal(ids.confidence.hidden, false);
  assert.match(ids.answer.children[0].textContent, /답변을 보류/);
  assert.match(ids.meta.textContent, /대법원 ~2026-10-30 · 헌법재판소 ~2026-11-26/);
  context.render({grounded: true, all_verified: true, unverified_quotes: [],
                  statute_warnings: {"법 제1조": "시행 전"}, answer: {citations: [{warning: "시행 전"}]}});
  assert.match(ids.answer.children[0].textContent, /시행 전/);
  assert.ok(ids.citations.children[0].children.some(item => item.textContent === "시행 전"));
  console.log("DOM parse failure and abstention checks passed");
});
