import subprocess,json,sys
def run(binpath,h,op=0,bad=None):
    p=subprocess.Popen([binpath,'--server'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,bufsize=1)
    def send(x):
        p.stdin.write(json.dumps(x)+'\n');p.stdin.flush()
    try:
        send(dict(cmd='research_gomoku7_origin75',history=h,cap=6,quartz=True,cache=True,allocation=3))
        seen=[];calls=0
        while True:
            s=p.stdout.readline()
            assert s,'native EOF'
            r=json.loads(s)
            if r.get('type')=='k47_eval':
                calls+=1;l=r['legal'];send(dict(cmd='k47_eval_reply',id=r['id'],a=r['a'],b=r['b'],p=r['p'],prior=[1/len(l)]*len(l),value=0.0))
            elif r.get('type')=='origin75_prefix':
                seen.append(r);send(bad if bad is not None else dict(cmd='origin75_choice',op=op))
            else:break
        assert len(seen)==1,('missing resident prefix',r)
        if bad is not None:assert 'error' in r;return
        assert 'error' not in r and r['resident75']['prefix']==seen[0] and r['resident75']['op']==op
        assert calls==r['physical_nn'] and r['visits']==4+(0 if op==0 or op>=7 else 1 if op<=3 else 2)
        assert r['physical_nn']-seen[0]['physical']<=(0 if op==0 or op>=7 else 1 if op<=3 else 2)
        return r
    finally:
        if p.poll() is None:
            try:send(dict(cmd='quit'));p.stdin.close();p.wait(timeout=5)
            except (BrokenPipeError,subprocess.TimeoutExpired):p.kill();p.wait()
def main():
    path=sys.argv[1]
    h=[12,17,31,10]
    r=run(path,h)
    assert r['resident75']['prefix']['pair_ok']
    ms=[r['resident75']['prefix']['incumbent'],*dict(r['resident75']['prefix']['targets']).values()]
    for i,m in enumerate(ms):
        one=run(path,h,1+i);two=run(path,h,4+i);fr=run(path,h,7+i)
        assert one['allocation65']['steps']==two['allocation65']['steps'][:5]
        assert one['typed75']['paths']==two['typed75']['paths'][:5]
        assert two['resident75']['schedule']==[m,m]
        assert fr['typed75']['frontier']['target']==m and fr['typed75']['frontier']['nodes']<=192
        assert fr['allocation65']['steps']==r['allocation65']['steps'] and fr['physical_nn']==r['physical_nn']
        assert len(fr['typed75']['frontier']['replies'])==49-len(h)-1
    for bad in [dict(cmd='origin75_choice',op=10),dict(cmd='wrong',op=0),dict(cmd='origin75_choice',op=0,extra=1)]:run(path,h,bad=bad)
    print('resident protocol passed',r['resident75']['prefix']['targets'])
if __name__=='__main__':main()
