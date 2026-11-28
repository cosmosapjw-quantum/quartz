import subprocess,json,sys
def run(binpath,h,op=0,bad=None):
    p=subprocess.Popen([binpath,'--server'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,bufsize=1)
    def send(x):
        p.stdin.write(json.dumps(x)+'\n');p.stdin.flush()
    try:
        send(dict(cmd='research_gomoku7_origin70',history=h,cap=5,quartz=True,cache=True,allocation=3))
        seen=[];calls=0
        while True:
            s=p.stdout.readline()
            assert s,'native EOF'
            r=json.loads(s)
            if r.get('type')=='k47_eval':
                calls+=1;l=r['legal'];send(dict(cmd='k47_eval_reply',id=r['id'],a=r['a'],b=r['b'],p=r['p'],prior=[1/len(l)]*len(l),value=0.0))
            elif r.get('type')=='origin70_prefix':
                seen.append(r);send(bad if bad is not None else dict(cmd='origin70_choice',op=op))
            else:break
        assert len(seen)==1,('missing resident prefix',r)
        if bad is not None:assert 'error' in r;return
        assert 'error' not in r and r['resident70']['prefix']==seen[0] and r['resident70']['op']==op
        assert calls==r['physical_nn'] and r['visits']==4+int(op!=0)
        assert r['physical_nn']-seen[0]['physical']<=int(op!=0)
        return r
    finally:
        if p.poll() is None:
            try:send(dict(cmd='quit'));p.stdin.close();p.wait(timeout=5)
            except (BrokenPipeError,subprocess.TimeoutExpired):p.kill();p.wait()
def main():
    path=sys.argv[1]
    h=[12,17,31,10]
    r=run(path,h)
    for op,m in r['resident70']['prefix']['targets']:run(path,h,op)
    for bad in [dict(cmd='origin70_choice',op=7),dict(cmd='wrong',op=0),dict(cmd='origin70_choice',op=0,extra=1)]:run(path,h,bad=bad)
    print('resident protocol passed',r['resident70']['prefix']['targets'])
if __name__=='__main__':main()
