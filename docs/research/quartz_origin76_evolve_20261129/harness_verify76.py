from plan76 import D,T,read,sha
import hashlib,json
r=read(D/'HARNESS_RECEIPT.json')
assert sha(D/'evolve76.py')==r['driver_sha256']
for f,h in r['canonical'].items():
 v=read(D/f)
 if f.startswith('FITNESS'):v={k:{'cases':x['cases']} for k,x in v.items()}
 b=json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
 assert hashlib.sha256(b).hexdigest()==h,(f,hashlib.sha256(b).hexdigest())
 print(f,'MATCH')
print('GA adapter exact bytes; all six compact data canonical hashes MATCH')
