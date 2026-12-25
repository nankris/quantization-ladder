"""Recompute figure endpoints without rewriting the archived image."""
from pathlib import Path
root=Path(__file__).resolve().parents[1]
p=root/'plain-rtn-check/make_figure.py'
s=p.read_text().split('scorers=')[0]
s=s.replace("import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt",'')
s=s.replace("open(here/'figure_data.json','w')", "open(here.parent/'verification/figure_data.recomputed.json','w')")
exec(compile(s,str(p),'exec'),{'__file__':str(p)})
import json
assert json.loads((root/'plain-rtn-check/figure_data.json').read_text())==json.loads((root/'verification/figure_data.recomputed.json').read_text())
print('Figure data reproduced exactly')
