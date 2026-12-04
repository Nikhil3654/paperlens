const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const librarySource = fs.readFileSync(path.join(__dirname, '../web/library.js'), 'utf8');
const appSource = fs.readFileSync(path.join(__dirname, '../web/app.js'), 'utf8');
const indexHtml = fs.readFileSync(path.join(__dirname, '../web/index.html'), 'utf8');

function makeElement() {
  return {
    value: '', textContent: '', className: '', dataset: {}, disabled: false,
    files: [], children: [], events: {},
    addEventListener(name, callback) { this.events[name] = callback; },
    append(...children) { this.children.push(...children); },
    appendChild(child) { this.children.push(child); },
    replaceChildren() { this.children = []; this.textContent = ''; },
  };
}
function createUi({ listing = [], uploadResult = { title: 'New research paper' }, uploadStatus = 201 } = {}) {
  const elements = new Map();
  const calls = [];
  const document = {
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, makeElement());
      return elements.get(id);
    },
    createElement() { return makeElement(); },
  };
  let paperRefreshes = 0;
  let statusRefreshes = 0;
  const fetch = async (url, options) => {
    calls.push({ url, options });
    const upload = url.endsWith('/upload');
    return {
      ok: upload ? uploadStatus < 400 : true,
      status: upload ? uploadStatus : 200,
      headers: { get: () => 'application/json; charset=utf-8' },
      json: async () => upload
        ? (uploadStatus < 400 ? uploadResult : { detail: 'Duplicate PDF' })
        : { uploads: listing, summary: { ready: true } },
    };
  };
  class FormData {
    constructor() { this.entries = []; }
    append(name, value) { this.entries.push([name, value]); }
  }
  const context = vm.createContext({
    document, fetch, FormData,
    loadPapers: async () => { paperRefreshes += 1; },
    loadStatus: async () => { statusRefreshes += 1; },
  });
  vm.runInContext(librarySource, context);
  return {
    elements, calls,
    get paperRefreshes() { return paperRefreshes; },
    get statusRefreshes() { return statusRefreshes; },
  };
}

test('library page integrates a separate import script and does not modify search IDs', () => {
  for (const name of ['libraryPdf', 'libraryToken', 'libraryUploadButton', 'libraryUploadStatus', 'libraryUploadList', 'paperList']) {
    assert.match(indexHtml, new RegExp(`id="${name}"`));
  }
  assert.ok(indexHtml.indexOf('/static/library.js') > indexHtml.indexOf('/static/app.js'));
});

test('uploaded document titles are rendered as plain text', async () => {
  const ui = createUi({ listing: [{ document_id: 'abc', title: '<img src=x onerror=alert(1)>' }] });
  await new Promise((resolve) => setImmediate(resolve));
  const row = ui.elements.get('libraryUploadList').children[0];
  assert.equal(row.children[0].textContent, '<img src=x onerror=alert(1)>');
  assert.equal(ui.calls[0].url, '/api/library');
});

test('valid upload sends file and session-only token, then refreshes paper choices', async () => {
  const ui = createUi();
  const file = { name: 'paper.pdf', size: 1000 };
  ui.elements.get('libraryPdf').files = [file];
  ui.elements.get('libraryToken').value = 'secret-token';
  await ui.elements.get('libraryUploadButton').events.click();
  const call = ui.calls.find((c) => c.url === '/api/library/upload');
  assert.ok(call);
  assert.equal(call.options.method, 'POST');
  assert.equal(call.options.headers['X-PaperLens-Upload-Token'], 'secret-token');
  assert.equal(call.options.body.entries[0][1], file);
  assert.equal(ui.paperRefreshes, 1);
  assert.equal(ui.statusRefreshes, 1);
  assert.equal(ui.elements.get('libraryUploadStatus').dataset.state, 'success');
  assert.equal(ui.elements.get('libraryPdf').value, '');
});

test('missing token or invalid extension is rejected before upload', async () => {
  const ui = createUi();
  const pdf = ui.elements.get('libraryPdf');
  pdf.files = [{ name: 'paper.exe', size: 100 }];
  ui.elements.get('libraryToken').value = 'secret';
  await ui.elements.get('libraryUploadButton').events.click();
  assert.equal(ui.elements.get('libraryUploadStatus').dataset.state, 'error');
  pdf.files = [{ name: 'paper.pdf', size: 100 }];
  ui.elements.get('libraryToken').value = '';
  await ui.elements.get('libraryUploadButton').events.click();
  assert.equal(ui.elements.get('libraryUploadStatus').dataset.state, 'error');
  assert.equal(ui.calls.filter((c) => c.url.endsWith('/upload')).length, 0);
});

test('duplicate upload shows the server error without showing success', async () => {
  const ui = createUi({ uploadStatus: 409 });
  ui.elements.get('libraryPdf').files = [{ name: 'paper.pdf', size: 1000 }];
  ui.elements.get('libraryToken').value = 'secret';
  await ui.elements.get('libraryUploadButton').events.click();
  assert.match(ui.elements.get('libraryUploadStatus').textContent, /Duplicate PDF/);
  assert.equal(ui.elements.get('libraryUploadStatus').dataset.state, 'error');
  assert.equal(ui.paperRefreshes, 0);
});

test('search UI escapes document titles and extracted text from arbitrary PDF content', () => {
  const context = vm.createContext({});
  vm.runInContext(appSource.slice(0, appSource.indexOf('const sampleQuestions =')), context);
  assert.equal(vm.runInContext('escapeHtml(`<script>alert("x")</script>`)', context), '&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;');
  assert.match(appSource, /\$\{escapeHtml\(chunk\.text\)\}/);
  assert.match(appSource, /\$\{escapeHtml\(paper\)\}/);
});
