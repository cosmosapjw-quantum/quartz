"""Derive version-only replication drivers. Change input identities and output paths, keep scoring rules."""
from pathlib import Path
import hashlib,json
t=Path(str(Path.cwd())+'_run')
s=t/'scripts'
new=hashlib.sha256((t/'bins/rc-v12').read_bytes()).hexdigest()
old='7aa1b611e1bc5712513133ffbabad318a9c843a09c0935d2497df3c9ba1a6d12'
assert new!=old
names='m03_partition.sh m03_partition_score.py c06_rerun.sh c06_python.sh c06_server.sh c07_rules.sh c07_run.sh c07_live.sh c07_summary.py p8_inputs.py p8_collect.sh p8_score.py p8_shared.sh c08_p8_report.py independent5.sh independent5_score.py independent5_run.sh independent5_finish.py p8_gate.sh c08_search_gate.py p8_split_audit.py g01_direct5.py g01_direct5.sh g01_suites5.py g01_suites5.sh g02_env6.sh g02_fit6.py g02_generate6.py g02_run6.sh recheck_wire.py'.split()
for name in names:
    orig=(s/name).read_text()
    txt=orig.replace(old,new).replace('clean-v12','rc-v12').replace('tt-v12','rc-v12').replace('a704a52a713e84d087c5ce83d6df2b6898f04f8f','2cf67f9b14be72e47a03e8064bb44ad38b49ecad')
    for src in names:
        txt=txt.replace('/'+src,'/rc_'+src)
    for node in ['C06','C07','C08','M03','G01','G02']:
        for a in (2,3,5,6):
            txt=txt.replace(f'attempt-{a}/{node}',f'attempt-7/{node}')
    if name=='c07_summary.py':
        txt=txt.replace('Attempt 2 CPU/GPU, chess and Othello independently checked. Only engine dependencies changed in sparse checkout.','Fresh release CPU, GPU and external rerun.').replace("B='removed',rc=False","B='opt-in reserve only',rc=True")
    if name=='m03_partition_score.py':
        txt=txt.replace("attempt-7/C08/inputs.json","attempt-7/M03/bindings.json")
    if name=='p8_shared.sh' or name=='independent5_run.sh':
        txt=txt.replace('.sh" 5 ','.sh" 7 ').replace('    kill -0 "$pid" || exit 75\n    test -z','    sleep 3\n    kill -0 "$pid" || exit 75\n    test -z')
    if name=='p8_inputs.py':txt=txt.replace("files+=list((t/'scripts').glob('c08*'))","files+=list((t/'scripts').glob('rc_*'))+list((t/'scripts').glob('c08*'))")
    if name=='p8_split_audit.py':
        txt=txt.replace("w.parent/'C03/raw/bank.json'","t/'attempt-5/C03/raw/bank.json'").replace("'attempt-7/C08/raw','attempt-4/M03/raw'","'attempt-3/C08/raw','attempt-4/M03/raw'").replace("'attempt-7/M03/raw',","'attempt-5/M03/raw','attempt-5/C08/raw','attempt-7/M03/raw',").replace("if 'attempt-5' in str(p)","if 'attempt-5' in str(p) or 'attempt-7' in str(p)")
    if name=='recheck_wire.py':txt=txt.replace("a=t/'attempt-5'","a=t/'attempt-7'")
    assert txt!=orig,name
    if name.endswith('.py'):compile(txt,name,'exec')
    (s/('rc_'+name)).write_text(txt)
