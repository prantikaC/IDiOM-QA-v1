"""Toughest question groups in the 580 set (500 + 80 Hindi/Bengali translations). Gemma judge, % scored 2.
Translations inherit labels from source_qid. run: cd rag_www_docaware && python ../www_submission/www_paper/stats/tough_580.py"""
import json, glob, csv, sys, collections
from pathlib import Path
sys.path.insert(0, '.')
from common import read_jsonl
HERE = Path(__file__).resolve().parent
Q = {}
for bd in ['rag_batches', 'rag_batches_proposed', 'rag_batches_proposed_nq16', 'rag_batches_tabs', 'rag_batches_multilingual']:
    for f in sorted(glob.glob(bd + '/*.jsonl')):
        for q in read_jsonl(f): q['batch'] = Path(f).stem; Q[q['qid']] = q
for fn in ['labels_added_items.csv', 'labels_hard_items.csv']:
    for r in csv.DictReader(open(HERE / fn, encoding='utf-8')):
        Q[r['qid']]['answer_type'] = r['info_need']; Q[r['qid']]['reasoning'] = r['reasoning']
for q in Q.values():
    if q['answerable'] and q.get('scope') not in ('Single-document', 'Multi-document'):
        q['scope'] = 'Multi-document' if len({e['om'] for e in q['evidence']}) > 1 else 'Single-document'
for q in Q.values():
    if q.get('source_qid'):
        s = Q[q['source_qid']]
        for k in ['answer_type', 'reasoning', 'scope']: q[k] = s.get(k)
        q['long'] = s['batch'].startswith('batch0long'); q['src_batch'] = s['batch']
    else:
        q['long'] = q['batch'].startswith('batch0long'); q['src_batch'] = q['batch']
    q['lang'] = q.get('language', 'english')
kind = {o: v[0] for o, v in json.load(open(HERE / 'indic_by_om.json')).items()}
ids = json.load(open('work_tabs/reports/set500_qids.json'))['kept'] + [q for q in Q if q[:3] in ('HI-', 'BN-')]
S = ['naive_text', 'naive_vision', 'hybrid_text', 'hybrid_vision', 'graph_text', 'graph_vision', 'search_r1_text', 'vrag_vision', 'closedbook_text', 'oracle_text', 'oracle_vision']
SP = S[:6]; M = ['qwen3.5-2b', 'qwen3.5-4b', 'qwen3.5-9b', 'qwen3.5-27b-fp8']
J = {}
for w in ['work', 'work_proposed', 'work_proposed_nq16', 'work_tabs', 'work_multilingual']:
    for m in M:
        for s in S:
            for r in read_jsonl(f'{w}/judge/{s}_{m}.jsonl'): J[(r['qid'], m, s)] = r['correctness'] == 2
def nom(q):
    n = len({e['om'] for e in q['evidence']}); return '1 notice' if n == 1 else '2 notices' if n == 2 else '3-4 notices' if n <= 4 else '5+ notices'
def scan(q):
    k = {kind.get(e['om'], '?') for e in q['evidence']}; return 'all born-digital' if k == {'digital'} else 'some scanned/mixed'
def src(q):
    b = q['src_batch']; return 'hard (proposed/tabs)' if ('proposed' in b or 'tab' in b) else 'main'
G = [('Language', lambda q: q['lang']), ('Answerability', lambda q: 'answerable' if q['answerable'] else 'unanswerable'),
     ('Scope', lambda q: q['scope'] if q['answerable'] else None), ('Reasoning', lambda q: q['reasoning'] if q['answerable'] else None),
     ('Info need', lambda q: q['answer_type']), ('Evidence pages', lambda q: ('>4 pages' if q['long'] else '<=4 pages') if q['answerable'] else None),
     ('Gold notices', lambda q: nom(q) if q['answerable'] else None), ('Evidence source', lambda q: scan(q) if q['answerable'] else None),
     ('Origin', src)]
rows = []
for gname, f in G:
    groups = collections.defaultdict(list)
    for i in ids:
        v = f(Q[i])
        if v not in (None, '', '—'): groups[v].append(i)
    for v, L in groups.items():
        a = lambda m, s: 100 * sum(J[(i, m, s)] for i in L) / len(L)
        sp27 = [a(M[3], s) for s in SP]
        rows.append((gname, v, len(L), sum(sp27) / 6, max(sp27), a(M[3], 'search_r1_text'), a(M[3], 'vrag_vision'), max(a(M[3], s) for s in S[9:]),
                     *[sum(a(m, s) for s in SP) / 6 for m in M[:3]]))
print(f"{'group':16}{'value':24}{'n':>5}{'27B SPmean':>11}{'SPbest':>7}{'S-R1':>6}{'VRAG':>6}{'Gold':>6}{'9B SP':>7}{'4B SP':>7}{'2B SP':>7}")
for g in [x[0] for x in G]:
    for r in sorted([r for r in rows if r[0] == g], key=lambda r: r[3]):
        print(f"{r[0]:16}{str(r[1]):24}{r[2]:5}{r[3]:11.1f}{r[4]:7.1f}{r[5]:6.1f}{r[6]:6.1f}{r[7]:6.1f}{r[10]:7.1f}{r[9]:7.1f}{r[8]:7.1f}")
    print()
print('== toughest groups overall (n>=15), by 27B single-pass mean')
for r in sorted([r for r in rows if r[2] >= 15], key=lambda r: r[3])[:12]:
    print(f"  {r[0]}: {r[1]} (n={r[2]}) 27B SP {r[3]:.1f} best {r[4]:.1f} gold {r[7]:.1f}")
