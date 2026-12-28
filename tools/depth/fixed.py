"""Compare two releases at identical path counts, excluding timing observations."""
import hashlib
import subprocess
import json
import sys
from pathlib import Path


def rows(binary,tables,g,plan):
    cmd=[binary,'--depth-study','arena',g,'580122','1',
         str(Path(tables)/(g+'-291201.table')),'7000','4','96',plan]
    records=[]
    for line in subprocess.check_output(cmd).splitlines():
        row=json.loads(line)
        del row['load_wall'],row['load_cpu']
        for t in row['trace']:
            assert t['sims']==96 and not t['late']
            for f in ['prep','wall','cpu']:
                del t[f]
        records.append(row)
    return records


def run(a,b,tables):
    for game in ('g15','o8'):
        for plan in ('native','value','layers'):
            one=rows(a,tables,game,plan)
            two=rows(b,tables,game,plan)
            if one!=two:
                raise ValueError((game,plan,'different moves or search counters'))
            print(game,plan,len(one),sum(len(r['trace']) for r in one),
                  hashlib.sha256(json.dumps(one,sort_keys=True).encode()).hexdigest())


if __name__=='__main__':
    run(*sys.argv[1:])
