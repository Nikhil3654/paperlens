const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../web/qasper.js'), 'utf8');
const html = fs.readFileSync(path.join(__dirname, '../web/index.html'), 'utf8');

function element() {
  return {
    value: '', textContent: '', dataset: {}, disabled: false, checked: false,
    hidden: false, children: [], events: {},
    addEventListener(name, fn) { this.events[name] = fn; },
    append(...nodes) { this.children.push(...nodes); },
    appendChild(node) { this.children.push(node); },
    replaceChildren() { this.children = []; this.textContent = ''; },
  };
}

function setup({ ready = true, index = true, error = false, passage = {} } = {}) {
  const elements = new Map();
  const calls = [];
  const classes = new Set();
  const document = {
    body: { classList: { toggle(name, yes) { if (yes) classes.add(name); else classes.delete(name); } } },
    getElementById(id) { if (!elements.has(id)) elements.set(id, element()); return elements.get(id); },
    createElement() { return element(); },
  };
  const fetch = async (url, options) => {
    calls.push({ url, options });
    let status = 200, data;
    if (url === '/api/qasper/status') data = { ready, index_prepared: index, paper_count: 2, chunk_count: 10 };
    else if (url === '/api/qasper/papers') data = { papers: [{ paper_id: 'paper-a', title: '<img src=x onerror=evil()>' }, { paper_id: 'paper-b', title: 'Study B' }] };
    else if (url === '/api/qasper/search') {
      status = error ? 503 : 200;
      data = error ? { detail: 'Index unavailable' } : { task: 'passage_retrieval', results: [{
        paper_id: 'paper-a', paper_title: '<script>bad</script>',
        citation: 'Study A — Methods, paragraph 3', text: '<img src=x onerror=alert(1)>',
        ...passage,
      }] };
    } else throw Error(`Unrecognized URL: ${url}`);
    return { ok: status < 400, status, headers: { get: () => 'application/json' }, json: async () => data };
  };
  vm.runInNewContext(source, { document, fetch, console });
  return { elements, calls, classes };
}

async function activate(ui) {
  const collection = ui.elements.get('paperlensCollection');
  collection.value = 'qasper';
  collection.events.change();
  await new Promise((resolve) => setImmediate(resolve));
  await new Promise((resolve) => setImmediate(resolve));
}

test('QASPER controls are linked without replacing the original PDF interface', () => {
  for (const name of ['paperlensCollection', 'qasperWorkspace', 'qasperPaper', 'qasperQuestion',
    'qasperMode', 'qasperRerank', 'qasperSearchButton', 'qasperResults']) {
    assert.ok(html.includes(`id="${name}"`));
  }
  assert.ok(html.includes('id="paperList"'));
  assert.ok(html.includes('/static/qasper.js'));
  assert.ok(html.includes('/static/library.js'));
});

test('switching to QASPER reads status and paper list; text never parsed as HTML', async () => {
  const ui = setup();
  await activate(ui);
  assert.equal(ui.elements.get('qasperSearchButton').disabled, false);
  assert.ok(ui.classes.has('qasper-active'));
  assert.equal(ui.elements.get('qasperPaper').children[1].textContent, '<img src=x onerror=evil()>');
  assert.deepEqual(ui.calls.map((x) => x.url), ['/api/qasper/status', '/api/qasper/papers']);
  const collection = ui.elements.get('paperlensCollection');
  collection.value = 'pdf';
  collection.events.change();
  assert.equal(ui.elements.get('qasperWorkspace').hidden, true);
  assert.equal(ui.classes.has('qasper-active'), false);
});

test('scoped QASPER search sends exact paper ID and renders section citation', async () => {
  const ui = setup();
  await activate(ui);
  ui.elements.get('qasperPaper').value = 'paper-a';
  ui.elements.get('qasperQuestion').value = 'How are experiments evaluated?';
  ui.elements.get('qasperMode').value = 'semantic';
  ui.elements.get('qasperRerank').checked = true;
  await ui.elements.get('qasperSearchButton').events.click();
  const call = ui.calls.find((x) => x.url === '/api/qasper/search');
  assert.ok(call);
  const body = JSON.parse(call.options.body);
  assert.equal(body.paper_id, 'paper-a');
  assert.equal(body.search_mode, 'semantic');
  assert.equal(body.rerank, true);
  assert.equal(body.top_k, 5);
  const card = ui.elements.get('qasperResults').children[0];
  assert.equal(card.children[0].textContent, '1. <script>bad</script>');
  assert.equal(card.children[1].textContent, 'Study A — Methods, paragraph 3');
  assert.equal(card.children[2].textContent, '<img src=x onerror=alert(1)>');
});

test('unavailable dataset or missing index does not allow search', async () => {
  for (const options of [{ ready: false }, { ready: true, index: false }]) {
    const ui = setup(options);
    await activate(ui);
    assert.equal(ui.elements.get('qasperSearchButton').disabled, true);
    assert.equal(ui.calls.some((c) => c.url === '/api/qasper/search'), false);
  }
});

test('validation and failed search never display fabricated evidence', async () => {
  const ui = setup({ error: true });
  await activate(ui);
  ui.elements.get('qasperQuestion').value = '';
  await ui.elements.get('qasperSearchButton').events.click();
  assert.equal(ui.calls.some((c) => c.url === '/api/qasper/search'), false);
  ui.elements.get('qasperQuestion').value = 'Question';
  await ui.elements.get('qasperSearchButton').events.click();
  assert.equal(ui.elements.get('qasperResults').children.length, 0);
  assert.match(ui.elements.get('qasperFeedback').textContent, /Index unavailable/);
  assert.equal(ui.elements.get('qasperFeedback').dataset.state, 'error');
});
