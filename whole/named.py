"""Separate sensitivity check. Make the existing four named roles explicit for Luna."""
from .run import Bench,batch,W,L,D,h,now,json,Path
from .lock import config,checksum
import sys
APPEND=("\nDelegate exactly one wave with four named roles: explorer, analyzer, patcher and verifier. "
        "Make verifier depend only on patcher using depends_on, and leave disk verification to that specialist. "
        "Do not perform the specialists' work in the root.")
PLAN=[(L,mode,i,W) for i,order in enumerate([['off','ready','combo'],['combo','ready','off']],1) for mode in order]
def settings():
    return dict(extra=APPEND,inputs={k:checksum(k) for k in ['whole/named.py','whole/frozen.json']},plan=PLAN)
def main():
    p=Path('whole/named.json')
    if sys.argv[1]=='freeze':
        with p.open('x') as f:json.dump(dict(at=now(),**settings()),f,indent=2)
        return
    assert json.loads(json.dumps(settings()))=={k:v for k,v in json.loads(p.read_text()).items() if k!='at'}
    assert json.loads(json.dumps(config()))=={k:v for k,v in json.loads(Path('whole/frozen.json').read_text()).items() if k!='at'}
    old=Bench.fixture
    def explicit(self,tag):
        spec=old(self,tag)
        spec.user_prompt+=APPEND
        return spec
    Bench.fixture=explicit
    batch('named',PLAN)
if __name__=='__main__':main()
