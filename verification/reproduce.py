"""Recompute earlier summaries without modifying archived outputs."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='2'
os.environ['TOKENIZERS_PARALLELISM']='false'
from pathlib import Path
import json, time
root=Path(__file__).resolve().parents[1]
for folder, script in [('scoring-sensitivity','analyze.py'),('plain-rtn-check','analyze_rtn.py'),('calibration-uncertainty','analyze.py')]:
    dest=root/'verification/reproduction'/folder
    dest.mkdir(parents=True,exist_ok=True)
    path=root/folder/script
    source_path=root/'verification/calibration_original.py' if folder=='calibration-uncertainty' else path
    code=source_path.read_text()
    if folder=='scoring-sensitivity':
        code=code.replace("out=Path(__file__).resolve().parent",f"out=Path({str(dest)!r})")
    elif folder=='plain-rtn-check':
        code=code.replace("(here/'summary.json').write_text",f"(Path({str(dest)!r})/'summary.json').write_text")
    else:
        code=code.replace("out=Path(__file__).resolve().parent",f"out=Path({str(dest)!r})")
    t=time.monotonic()
    exec(compile(code,str(path),'exec'),{'__file__':str(path),'__name__':'__main__'})
    print('REPRODUCED',folder,round(time.monotonic()-t,3),flush=True)
