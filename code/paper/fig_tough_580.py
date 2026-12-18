"""Values for the TikZ bar chart (Figure: 27B RAG systems on the toughest groups of the 580 set) and the
per-reader numbers quoted in the text. Writes stats/tough_580_bars.csv and prints pgfplots coordinates.
run: cd rag_www_docaware && python ../www_submission/www_paper/stats/fig_tough_580.py"""
import runpy, io, contextlib, csv
from pathlib import Path
HERE = Path(__file__).resolve().parent
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(str(HERE / 'tough_580.py'))
Q, J, ids, S, M = g['Q'], g['J'], g['ids'], g['S'], g['M']
CATS = [('All', lambda q: True),
        ('5+ notices', lambda q: q['answerable'] and len({e['om'] for e in q['evidence']}) >= 5),
        ('$>$4 pages', lambda q: q['answerable'] and q['long']),
        ('Hindi', lambda q: q['lang'] == 'hindi'), ('Bengali', lambda q: q['lang'] == 'bengali'),
        ('Enumer.', lambda q: q['answerable'] and q['reasoning'] == 'Enumerative'),
        ('Compar.', lambda q: q['answerable'] and q['reasoning'] == 'Comparative'),
        ('Multi-doc.', lambda q: q['answerable'] and q['scope'] == 'Multi-document'),
        ('Infer.', lambda q: q['answerable'] and q['reasoning'] == 'Inferential')]
ALL = S[:8] + ['oracle_text', 'oracle_vision']
V = {}
for c, f in CATS:
    L = [i for i in ids if f(Q[i])]
    V[c] = (len(L), {(m, s): 100 * sum(J[(i, m, s)] for i in L) / len(L) for m in M for s in ALL})
with open(HERE / 'tough_580_bars.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['group', 'n', 'reader'] + ALL)
    for c, (n, d) in V.items():
        for m in M: w.writerow([c, n, m] + [f'{d[(m, s)]:.1f}' for s in ALL])
m = 'qwen3.5-27b-fp8'
for s in S[:8]:
    print(s, ' '.join(f'({c},{V[c][1][(m, s)]:.1f})' for c in V))
print('gold best', ' '.join(f'({c},{max(V[c][1][(m, "oracle_text")], V[c][1][(m, "oracle_vision")]):.1f})' for c in V))
print('n', {c: V[c][0] for c in V})
for mm in M:
    sp = lambda c: sum(V[c][1][(mm, s)] for s in S[:6]) / 6
    print(mm, 'single-pass mean', ' '.join(f'{c}={sp(c):.0f}' for c in V), '| best', ' '.join(f'{c}={max(V[c][1][(mm, s)] for s in S[:8]):.0f}' for c in V))
