"""Rerun the frozen mock evaluations only. No credentials or API calls."""
import json, shutil, subprocess, sys, hashlib
from pathlib import Path
from datetime import datetime
from lab.bench import fixed
root=Path.cwd()
out=root/'runs'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
assert fixed()==json.loads(Path('results/freeze.json').read_text())['inputs']
original=json.loads(Path('snapshot.json').read_text())['sha256']
for p in [*original,*fixed(),'results/freeze.json','analyze.py']:
    src=Path(p)
    if p in original:assert hashlib.sha256(src.read_bytes()).hexdigest()==original[p]
    dest=out/src
    dest.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(src,dest)
seed=json.loads(Path('results/final.jsonl').open(encoding='utf8').readline())['seed']
print(out,flush=True)
for args in [['-m','lab.controls'],['-m','lab.bench','paired'],['-m','lab.bench','final',str(seed)],['-m','lab.cold'],['analyze.py']]:
    subprocess.run([sys.executable,*args],cwd=out,check=True)
for stage,n in dict(controls=144,paired=1392,final=2784,cold=288).items():
    def answers(where):
        rows=[json.loads(x) for x in (where/'results'/f'{stage}.jsonl').read_text(encoding='utf8').splitlines()]
        assert len(rows)==n and all(x['ok'] for x in rows)
        return {(r['group'],r['method'],r['i'],r['rep']):[r.get('case'),r.get('actual'),r.get('final'),r.get('accepted')] for r in rows}
    assert answers(root)==answers(out)
print('matched 4608 trials, outputs and acceptance counts',flush=True)
