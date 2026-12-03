const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const source = fs.readFileSync(path.join(__dirname, '../web/app.js'), 'utf8');
function context() {
  const elements = new Map();
  const document = {
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, {
        classList: {add(){}, remove(){}}, addEventListener(){}, value: '',
        textContent: '', innerHTML: '', appendChild(){}, disabled: false
      });
      return elements.get(id);
    },
    querySelectorAll(){ return []; },
    createElement(){ return {}; },
  };
  const ctx = vm.createContext({ document, console, Date, setInterval, clearInterval });
  // Browser event handlers and automatic fetches are not needed for these tests.
  vm.runInContext(source.slice(0, source.indexOf('searchButton.addEventListener("click", search);')), ctx);
  return ctx;
}
test('PDF backend evidence_used and query are normalized, including report export', () => {
  const ctx = context();
  vm.runInContext(`lastAnswer = normalizeSearchResponse({query:'Q', answer:'A', citations:[], evidence_used:[{paper_title:'P',page_number:2,text:'Passage'}], evidence_strength:'strong'}, 'fallback'); renderAnswer(lastAnswer);`, ctx);
  assert.equal(vm.runInContext('lastAnswer.question', ctx), 'Q');
  assert.equal(vm.runInContext('lastAnswer.evidence.length', ctx), 1);
});
test('legacy evidence key and empty evidence are valid', () => {
  const ctx = context();
  assert.equal(vm.runInContext(`normalizeSearchResponse({answer:'No evidence',citations:[],evidence:[]},'Q').evidence.length`, ctx), 0);
});
test('missing evidence and verification response are not silent abstentions', () => {
  const ctx = context();
  assert.throws(() => vm.runInContext(`normalizeSearchResponse({answer:'A',citations:[]},'Q')`, ctx), /evidence array/);
  assert.throws(() => vm.runInContext(`normalizeSearchResponse({verdict:'SUPPORT',sources:[]},'Q')`, ctx), /unexpected response/);
});
test('HTTP errors and HTML error pages are reported separately', async () => {
  const ctx = context();
  ctx.response = {ok:false,status:503,headers:{get:()=> 'application/json'},json:async()=>({detail:'Models unavailable'})};
  await assert.rejects(vm.runInContext('readApiResponse(response)',ctx), /Models unavailable \(HTTP 503\)/);
  ctx.response = {ok:false,status:502,headers:{get:()=> 'text/html'}};
  await assert.rejects(vm.runInContext('readApiResponse(response)',ctx), /HTTP 502 instead of JSON/);
});
test('errors clear the previous export', () => {
  const ctx = context();
  vm.runInContext(`lastAnswer={answer:'old'}; showError('bad response');`, ctx);
  assert.equal(vm.runInContext('lastAnswer',ctx), null);
  assert.equal(vm.runInContext('strengthBadge.textContent',ctx),'Request error');
  assert.equal(vm.runInContext('document.getElementById("copyButton").disabled',ctx),true);
});
