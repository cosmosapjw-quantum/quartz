import torch,json,sys,hashlib
from pathlib import Path
root=Path(sys.argv[1])
store=Path(sys.argv[2])/'models'
sets=[x for f in root.glob('G02/raw/*/trial.*/fits.jsonl') if (f.parent/'exit').read_text().strip()=='0' for x in map(json.loads,f.open())]
assert len(sets)==len({x['ckpt_sha256'] for x in sets})==81
active=set();teacher=0
for row in sets:
    f=store/row['ckpt_path']
    assert hashlib.sha256(f.read_bytes()).hexdigest()==row['ckpt_sha256']
    z=torch.load(f,map_location='cpu',weights_only=True)
    assert z['cfg']['seed']==row['seed'] and z['model_state_dict'] and all(torch.isfinite(x).all() for x in z['model_state_dict'].values())
    teacher+=int(z['cfg']['teacher_free'] is True)
    active.add(row['metrics']['n_active_value_families'])
assert teacher==81 and active=={7}
print(json.dumps(dict(count=len(sets),active=sorted(active),teacher_free=teacher)))
