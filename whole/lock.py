import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
from .plan import schedule
def checksum(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def config():
    assert all(checksum(k)==v for k,v in json.loads(Path('snapshot.json').read_text())['sha256'].items())
    files=['whole/run.py','whole/opt.py','whole/plan.py','whole/lock.py','snapshot.json']
    return dict(inputs={f:checksum(f) for f in files},plan={s:schedule(s) for s in ('main','marathon')},
        primary='P3: within-model off minus combo paired wall time incl. graph, final text and verifier',
        secondary='ready includes event-driven scheduling and evidence binding; compare with combo for speculative increment',
        checks='strict fixture, full log coverage, one patch, post-patch disk verification, named role trace; no exclusions on failure',
        probe='35step supplemental only. Not pooled.')
if __name__=='__main__':
    with Path('whole/frozen.json').open('x') as f:json.dump(dict(at=datetime.now(timezone.utc).isoformat(),**config()),f,indent=2)
