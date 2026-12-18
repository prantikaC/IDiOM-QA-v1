"""Corpus statistics and Analysis-paragraph numbers for the 580-question set (500 + 80 Hindi/Bengali translations; translations inherit labels from source_qid), with the 552 set as a check.
500 set = 634 (552 main + 82 hard) minus the 134 easiest (RAG runs scored 2 of 32, then mean credit; Gemma judge),
ids in rag_www_docaware/work_tabs/reports/set500_qids.json. Labels: run batches, plus stats/labels_added_items.csv
(21 added items) and stats/labels_hard_items.csv (78 hard items; labels added 2026-12-18).
run: cd rag_www_docaware && python ../www_submission/www_paper/stats/stats_500.py"""
import json, glob, csv, sys, re, statistics as st
from pathlib import Path
sys.path.insert(0, '.')
from s08_eval_retrieval import score
from common import read_jsonl
HERE = Path(__file__).resolve().parent
W = ['work', 'work_proposed', 'work_proposed_nq16', 'work_tabs', 'work_multilingual']
BD = ['rag_batches', 'rag_batches_proposed', 'rag_batches_proposed_nq16', 'rag_batches_tabs', 'rag_batches_multilingual']
Q = {}
for bd in BD:
    for f in sorted(glob.glob(bd + '/*.jsonl')):
        for q in read_jsonl(f):
            q.setdefault('batch', Path(f).stem); Q[q['qid']] = q
for fn in ['labels_added_items.csv', 'labels_hard_items.csv']:
    for r in csv.DictReader(open(HERE / fn, encoding='utf-8')):
        Q[r['qid']]['answer_type'] = r['info_need']; Q[r['qid']]['reasoning'] = r['reasoning']
for q in Q.values():
    if q.get('source_qid'):
        for k in ['answer_type', 'reasoning', 'scope']: q[k] = Q[q['source_qid']].get(k)
        q['batch'] = Q[q['source_qid']]['batch'] if Q[q['source_qid']]['batch'].startswith('batch0long') else q['batch']
for q in Q.values():
    if q['answerable'] and q.get('scope') not in ('Single-document', 'Multi-document'):
        q['scope'] = 'Multi-document' if len({e['om'] for e in q['evidence']}) > 1 else 'Single-document'
pages = [json.loads(l) for l in open('work/pages.jsonl')]
page_om = {p['pid']: p['om'] for p in pages}; OMS = set(page_om.values())
page_om['CSIR-HRDG_Fellowship_09_12_2021#p1'] = 'CSIR-HRDG_Fellowship_09_12_2021'  # NQ-16 gold page (isolated run; not one of the 268)
body = {}
for bd in BD:
    for q in Q.values():
        for e in q['evidence']: body[e['om']] = e['pdf'].split('/')[1]
S = ['naive_text', 'naive_vision', 'hybrid_text', 'hybrid_vision', 'graph_text', 'graph_vision', 'search_r1_text', 'vrag_vision', 'closedbook_text', 'oracle_text', 'oracle_vision']
SP = S[:6]; M = ['qwen3.5-2b', 'qwen3.5-4b', 'qwen3.5-9b', 'qwen3.5-27b-fp8']
J = {}; A = {}
for w in W:
    for m in M:
        for s in S:
            for r in read_jsonl(f'{w}/judge/{s}_{m}.jsonl'): J[(r['qid'], m, s)] = r['correctness']
    for s in S:
        for r in read_jsonl(f'{w}/answers/{s}_qwen3.5-27b-fp8.jsonl'):
            if 'answer' in r: A.setdefault(s, {})[r['qid']] = r
sets = json.load(open('work_tabs/reports/set500_qids.json'))
SETS = {'552': [q for q in Q if Q[q]['batch'].startswith('batch') and q in {k for (k, m, s) in J} and not any(q in read_jsonl(f'{bd}/{Path(f).name}') for bd in [] for f in [])], '500': sets['kept']}
SETS['552'] = [q for q in Q if not any(x in Q[q]['batch'] for x in ['proposed', 'tab']) and not Q[q].get('source_qid')]
SETS['580'] = sets['kept'] + [q for q in Q if Q[q].get('source_qid')]
del SETS['500']
rng = lambda v: f"{min(v):.0f}-{max(v):.0f}"
def acc(ids, m, s): return 100 * sum(J[(i, m, s)] == 2 for i in ids) / len(ids)
for name, ids in SETS.items():
    qs = [Q[i] for i in ids]; an = [q for q in qs if q['answerable']]
    print(f'\n######## {name}: n={len(qs)}')
    c = lambda k, L: {x: sum(q.get(k) == x for q in L) for x in sorted({q.get(k) for q in L}, key=str)}
    print('answerable', len(an), 'unanswerable', len(qs) - len(an), 'scope', c('scope', an))
    print('info need (all)', c('answer_type', qs)); print('reasoning (answerable)', c('reasoning', an))
    no = [len({e['om'] for e in q['evidence']}) for q in an]
    print(f'OMs per answerable mean {st.mean(no):.1f} max {max(no)}')
    print('>4 gold pages', sum(sum(len(e['pages']) for e in q['evidence']) > 4 for q in an), ' batch0long answerable', sum(q['batch'].startswith('batch0long') for q in an))
    cov = {e['om'] for q in qs for e in q['evidence']} & OMS; cova = {e['om'] for q in an for e in q['evidence']} & OMS
    print('gold covers notices (all items / answerable):', len(cov), len(cova), 'of', len(OMS))
    print('multi-body questions', sum(len({body[e['om']] for e in q['evidence']}) > 1 for q in qs), 'answerable', sum(len({body[e['om']] for e in q['evidence']}) > 1 for q in an))
    ds = sorted(q['date_asked'] for q in qs if q.get('date_asked'))
    print('languages', c('language', qs)); print('as-of', ds[0], ds[-1], 'in 2025:', sum(d.startswith('2025') for d in ds))
    wc = lambda t: len(re.findall(r'\S+', t))
    print(f"q words {st.mean(wc(q['question']) for q in qs):.1f}  gold words {st.mean(wc(q['gold_answer']) for q in qs):.1f}")
    # ---- analysis (27B)
    gold = {}
    for q in an:
        ev = q['evidence']; dated = [e for e in ev if e['issue_date']]
        gold[q['qid']] = {'oms': {e['om'] for e in ev}, 'pages': {f"{e['om']}#p{n}" for e in ev for n in e['pages']}, 'latest': max(dated, key=lambda e: e['issue_date'])['om'] if dated else None}
    allshown = {}; pr = {}; cp = {}; dm = {}
    for s in S[:8]:
        rows = [A[s][i] for i in gold]
        for sub, g in [('all', gold), ('multi', {k: v for k, v in gold.items() if Q[k]['scope'] == 'Multi-document'}), ('long', {k: v for k, v in gold.items() if Q[k]['batch'].startswith('batch0long')})]:
            x = score([r for r in rows if r['qid'] in g], g, page_om, read=True)
            allshown[(s, sub)] = 100 * x['OM_All@read']; pr[(s, sub)] = 100 * x.get('Page_R@read', 0)
            if sub == 'all': cp[s] = 100 * x['cite_OM_precision']; dm[s] = 100 * x['printed_date_correct']; pr[(s, 'pages')] = x['pages_read']
        # every gold page shown, long items
        g = {k: v for k, v in gold.items() if Q[k]['batch'].startswith('batch0long')}
        allp = [float(g[r['qid']]['pages'] <= set(r.get('pids') or [])) for r in rows if r['qid'] in g]
        pr[(s, 'longall')] = 100 * sum(allp) / len(allp)
    print('every gold OM shown, single-pass', rng([allshown[(s, 'all')] for s in SP]), 'search', round(allshown[('search_r1_text', 'all')]), 'vrag', round(allshown[('vrag_vision', 'all')]),
          '| pages read search %.1f vrag %.1f' % (pr[('search_r1_text', 'pages')], pr[('vrag_vision', 'pages')]))
    print('multi-doc every gold OM shown: single-pass mean', round(st.mean(allshown[(s, 'multi')] for s in SP)), 'search', round(allshown[('search_r1_text', 'multi')]), 'vrag', round(allshown[('vrag_vision', 'multi')]))
    print('long items every gold page shown: single-pass', rng([pr[(s, 'longall')] for s in SP]), 'agents', rng([pr[(s, 'longall')] for s in S[6:8]]))
    for m in M: print(f'  single-pass accuracy {m}: {rng([acc(ids, m, s) for s in SP])}  max {max(acc(ids, m, s) for s in SP):.1f}')
    print('27B gold docs', [round(acc(ids, M[3], s), 1) for s in S[9:]], 'closed-book', round(acc(ids, M[3], 'closedbook_text'), 1))
    grp = {'single': [q['qid'] for q in an if q['scope'] == 'Single-document'], 'multi': [q['qid'] for q in an if q['scope'] == 'Multi-document'],
           'long': [q['qid'] for q in an if q['batch'].startswith('batch0long')], 'enum': [q['qid'] for q in an if q['reasoning'] == 'Enumerative']}
    for k, v in grp.items():
        print(f'  27B {k:6} n={len(v):3} single-pass {rng([acc(v, M[3], s) for s in SP])}  gold {rng([acc(v, M[3], s) for s in S[9:]])}  search {acc(v, M[3], S[6]):.0f} vrag {acc(v, M[3], S[7]):.0f}')
    print('citation precision', rng(cp.values()), ' printed date correct', rng(dm.values()))
