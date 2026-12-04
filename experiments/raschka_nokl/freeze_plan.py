import argparse
import json
import hashlib
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    for key in ('name','parent','parent_sha','pool','precision'):
        p.add_argument(key)
    a=p.parse_args()
    root=Path(__file__).resolve().parent
    seq=['recovery_train.py','precision_master.py','reward_recovery.py','independent_terminal_oracle.py',
         'reward_verified.py','reward_scoped.py']
    spec=dict(name=a.name,parent=a.parent,parent_sha256=a.parent_sha,pool=a.pool,pool_sha256=sha(root/'data'/a.pool),
       precision=a.precision,code={name:sha(root/name) for name in seq},
       sampling=dict(lanes=8,group_size=2,complete_mixed_only=True,temperature=0.8,top_p=.9,max_gen=512),
       update='Frozen policy for two distinct contributing sources. Equal source weight, then equal complete mixed pair weight, then Raschka mean over the two sequence terms. Flush odd last source once.',
       selector='Choose FP32-master for continuation when old37 answerable, false refusals, non-natural are each within 1 of fullb. Otherwise use guarded BF16 if it passes. Compare final on fresh13 once, gains >=2 net across >=2 relations and retain old37. Fullb stays until further validation.')
    output=root/'plans'/(a.name+'.json')
    output.parent.mkdir(exist_ok=True)
    with output.open('x',encoding='utf8') as stream:
        json.dump(spec,stream,indent=2)
    print(a.name,sha(output))


if __name__=='__main__':
    main()
