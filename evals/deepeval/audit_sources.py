"""Extract PDF pages for independent reference generation, without Chroma."""
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / 'insurance-docs'
OUT = Path(__file__).parent / 'datasets' / 'expanded'


def extract(entry):
    source = DOCS / entry['file']
    digest = sha256(source.read_bytes()).hexdigest()
    path = OUT / 'pages' / (digest + '.json')
    if not path.exists():
        pages = [' '.join((page.extract_text() or '').split()) for page in PdfReader(source).pages]
        path.write_text(json.dumps(pages, ensure_ascii=False))
    else:
        pages = json.loads(path.read_text())
    return dict(entry, sha256=digest, actual_pages=len(pages), readable=sum(bool(p) for p in pages),
                uin_found=any(entry['uin'] in p for p in pages) if entry.get('uin') else None)


if __name__ == '__main__':
    (OUT / 'pages').mkdir(parents=True, exist_ok=True)
    entries = [e for path in sorted((DOCS / '_manifest').glob('*.json')) for e in json.loads(path.read_text())]
    assert sorted(e['file'] for e in entries) == sorted(p.name for p in DOCS.glob('*.pdf'))
    with ProcessPoolExecutor(5) as pool:
        audit = list(pool.map(extract, entries))
    (OUT / 'audit.json').write_text(json.dumps(audit, indent=2))
    print(len(audit), 'documents', sum(e['actual_pages'] for e in audit), 'pages')
