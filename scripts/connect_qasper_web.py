"""Integrate QASPER routes and UI into the current PaperLens checkout safely.

Usage: python -m scripts.connect_qasper_web --check / --apply
This updates only api/main.py, web/index.html, src/qasper_search.py.
No file changes are made unless ALL edits can be validated.
"""
from __future__ import annotations

import argparse
from pathlib import Path

QASPER_UI = '        <section class="panel qasper-source-switch">\n          <div class="section-head"><h2>Research collection</h2></div>\n          <label for="paperlensCollection">Choose the source to search</label>\n          <select id="paperlensCollection">\n            <option value="pdf">My PDF library</option>\n            <option value="qasper">QASPER research papers (pilot)</option>\n          </select>\n          <p class="side-note" id="collectionDescription">Ask questions using the original and uploaded PDFs, with page citations.</p>\n        </section>\n\n        <section id="qasperWorkspace" class="panel qasper-workspace" hidden>\n          <div class="section-head">\n            <h2>Search QASPER papers</h2>\n            <span class="tiny-label" id="qasperStatus">Not loaded</span>\n          </div>\n          <p class="side-note">This collection retrieves relevant source passages; it does not generate final answers.</p>\n          <div class="qasper-field">\n            <label for="qasperPaper">Paper scope</label>\n            <select id="qasperPaper"><option value="">All QASPER papers</option></select>\n          </div>\n          <div class="qasper-field">\n            <label for="qasperQuestion">Research question</label>\n            <textarea id="qasperQuestion" maxlength="500" placeholder="What evaluation metrics are used in these papers?"></textarea>\n          </div>\n          <div class="qasper-mode-row">\n            <label for="qasperMode">Retrieval</label>\n            <select id="qasperMode">\n              <option value="hybrid">Hybrid (FAISS + BM25)</option>\n              <option value="semantic">Semantic (FAISS)</option>\n            </select>\n            <label class="qasper-check"><input id="qasperRerank" type="checkbox" /> Rerank evidence</label>\n          </div>\n          <div class="actions"><button id="qasperSearchButton" type="button" class="primary" disabled>Find passages</button></div>\n          <p id="qasperFeedback" class="side-note" role="status" aria-live="polite"></p>\n          <div class="qasper-results" id="qasperResults" aria-label="Retrieved research passages"></div>\n        </section>\n\n'


def load(path: Path):
    data = path.read_bytes()
    bom = data.startswith(b"\xef\xbb\xbf")
    content = data[3:].decode("utf-8") if bom else data.decode("utf-8")
    newline = "\r\n" if b"\r\n" in data else "\n"
    return content.replace("\r\n", "\n"), newline, bom


def encode(content: str, newline: str, bom: bool) -> bytes:
    return (b"\xef\xbb\xbf" if bom else b"") + content.replace("\n", newline).encode("utf-8")


def update_main(source: str) -> str:
    if 'from api.qasper_routes import create_qasper_router' not in source:
        anchor = 'from api.paper_service import PaperLensService\n'
        if source.count(anchor) != 1:
            raise ValueError('Cannot find expected api.paper_service import in api/main.py')
        source = source.replace(anchor, 'from api.qasper_routes import create_qasper_router\n' + anchor, 1)
    if 'app.include_router(create_qasper_router())' not in source:
        # Router must be registered before static mount. Preserve verification and upload routers.
        anchor = 'app.mount("/static",'
        if source.count(anchor) != 1:
            raise ValueError('Cannot find expected FastAPI static mount in api/main.py')
        source = source.replace(anchor, 'app.include_router(create_qasper_router())\n\n' + anchor, 1)
    return source


def update_index(source: str) -> str:
    stylesheet = '  <link rel="stylesheet" href="/static/qasper.css" />'
    if '/static/qasper.css' not in source:
        if source.count('</head>') != 1:
            raise ValueError('Cannot find unique </head> in web/index.html')
        source = source.replace('</head>', stylesheet + '\n</head>', 1)
    has_switch = 'id="paperlensCollection"' in source
    has_workspace = 'id="qasperWorkspace"' in source
    if has_switch != has_workspace:
        raise ValueError('Partial QASPER UI detected; inspect web/index.html before retrying')
    if not has_switch:
        import re
        match = re.search(r'(?m)^(\s*)<section class="composer panel">', source)
        if not match:
            raise ValueError('Cannot find PDF composer panel in web/index.html')
        source = source[:match.start()] + QASPER_UI + source[match.start():]
    script_tag = '  <script src="/static/qasper.js"></script>'
    if '/static/qasper.js' not in source:
        if source.count('</body>') != 1:
            raise ValueError('Cannot find unique </body> in web/index.html')
        source = source.replace('</body>', script_tag + '\n</body>', 1)
    return source


def update_search(source: str) -> str:
    old_sig = 'top_k: int = 5, paper_id: str | None = None, rerank: bool = False):'
    new_sig = ('top_k: int = 5, paper_id: str | None = None, rerank: bool = False,\n'
               '                loaded_bundle=None):')
    if 'loaded_bundle=None' not in source:
        if source.count(old_sig) != 1:
            raise ValueError('QASPER query_pilot signature differs; do not modify blindly')
        source = source.replace(old_sig, new_sig, 1)
    old_body = '    corpus, full_index, vectors, model, cache_hit = load_or_build_index(root)'
    new_body = ('    corpus, full_index, vectors, model, cache_hit = (\n'
                '        load_or_build_index(root) if loaded_bundle is None else loaded_bundle\n'
                '    )')
    if 'load_or_build_index(root) if loaded_bundle is None else loaded_bundle' not in source:
        if source.count(old_body) != 1:
            raise ValueError('QASPER index loading code differs; do not modify blindly')
        source = source.replace(old_body, new_body, 1)
    return source


def run(check: bool, root: Path) -> None:
    required = ['api/qasper_routes.py', 'web/qasper.js', 'web/qasper.css',
                'src/qasper_search.py', 'api/main.py', 'web/index.html']
    missing = [path for path in required if not (root / path).is_file()]
    if missing:
        raise SystemExit('Required files missing: ' + ', '.join(missing))
    edits = [
        ('api/main.py', update_main),
        ('web/index.html', update_index),
        ('src/qasper_search.py', update_search),
    ]
    planned = []
    for name, func in edits:
        path = root / name
        before, newline, bom = load(path)
        after = func(before)
        planned.append((path, before, after, newline, bom))
    for path, before, after, _, _ in planned:
        print(f'{"CHANGE" if before != after else "ALREADY OK"}: {path.relative_to(root)}')
    if check:
        print('All integration anchors verified; nothing changed.')
        return
    for path, before, after, newline, bom in planned:
        if before != after:
            path.write_bytes(encode(after, newline, bom))
    print('QASPER integration edits applied. Review git diff before committing.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    run(args.check, Path.cwd())
