"""Offline checks for allocation, source integrity, split leakage and generated cases."""
import json
import re
from hashlib import sha256

from audit_sources import OUT, DOCS


def validate():
    audit = json.loads((OUT / 'audit.json').read_text())
    index = {row['file']:row for row in audit}
    assert len(index) == len(audit) == 64
    assert all(row['actual_pages'] == row['pages'] for row in audit)
    assert all(sha256((DOCS / name).read_bytes()).hexdigest() == row['sha256']
               for name, row in index.items())
    pilot_file = OUT.parent / 'acko_goldens.json'  # an earlier 10-question pilot, if present
    pilot = json.loads(pilot_file.read_text()) if pilot_file.exists() else []
    excluded = {(r['additional_metadata']['source'],r['additional_metadata']['page']) for r in pilot}
    insurers, products, passages, questions = set(), set(), set(), set()
    for split, size, count in [('development',120,11), ('test',80,8)]:
        folder = OUT / split
        tasks = json.loads((folder / 'references.json').read_text())
        assert len(tasks) == size == len({t['id'] for t in tasks})
        refs = [ref for t in tasks for ref in t['refs']]
        names = {r['insurer'] for r in refs}
        assert len(names) == count and not names & insurers
        insurers.update(names)
        for t in tasks:
            assert len(t['refs']) == (2 if t['category'] in ('multi-section','comparison') else 1)
            assert len(set(r['insurer'] for r in t['refs'])) == (2 if t['category']=='comparison' else 1)
            for ref in t['refs']:
                name = ref['source']
                assert (name, ref['page']) not in excluded
                assert all(ref[k]==index[name][k] for k in ('insurer','uin','product','doc_type','sha256'))
                pages = json.loads((OUT / 'pages' / (ref['sha256']+'.json')).read_text())
                assert ref['text'] and ref['text'] in pages[ref['page']-1]
                assert ref['text'] not in passages
                passages.add(ref['text'])
                products.add((ref['insurer'],ref['product']))
        print(split,len(tasks),'cases',len(names),'insurers',len(refs),'references')
        file = folder / 'goldens.json'
        if file.exists():
            from deepeval.dataset import Golden, EvaluationDataset
            rows = [Golden.model_validate(r) for r in json.loads(file.read_text())]
            assert len(EvaluationDataset(goldens=rows).goldens) == size
            for t,row in zip(tasks,rows,strict=True):
                assert row.additional_metadata['id']==t['id']
                assert row.context == [r['text'] for r in t['refs']]
                question = re.sub(r'\W+', '', row.input.casefold())
                assert question and question not in questions and row.expected_output.strip()
                questions.add(question)
            print('DeepEval loaded',len(rows),'goldens')
    assert len(products)==29 and len(insurers)==19
    print(len(passages),'distinct passages,',len(questions),'assembled questions')


if __name__ == '__main__':
    validate()
