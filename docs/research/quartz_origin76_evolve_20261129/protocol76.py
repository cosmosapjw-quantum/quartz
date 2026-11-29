import subprocess,json,sys
H=[12,17,31,10]
def run(binpath,visits=8,genes=(),cmd='research_gomoku7_origin76',bad=None):
 p=subprocess.Popen([binpath,'--server'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,bufsize=1)
 def send(x):p.stdin.write(json.dumps(x)+'\n');p.stdin.flush()
 try:
  send(dict(cmd=cmd,history=H,cap=16 if cmd.endswith('76') else 6,quartz=True,cache=True,allocation=3))
  seen=None;calls=0
  while True:
   line=p.stdout.readline();assert line,'native EOF';r=json.loads(line)
   if r.get('type')=='k47_eval':
    calls+=1;ll=r['legal'];weights=[1+(i%7) for i in ll];s=sum(weights)
    v=((r['a']+3*r['b'])%17-8)/16
    send(dict(cmd='k47_eval_reply',id=r['id'],a=r['a'],b=r['b'],p=r['p'],prior=[w/s for w in weights],value=v))
   elif r.get('type') in ('origin76_prefix','origin75_prefix'):
    assert seen is None;seen=r
    send(bad if bad is not None else dict(cmd='origin76_choice',visits=visits,genes=list(genes),anchor=r['incumbent']) if cmd.endswith('76') else dict(cmd='origin75_choice',op=0))
   else:break
  assert seen is not None,('missing resident prefix',r)
  if bad is not None:assert 'error' in r;return
  assert 'error' not in r and r['physical_nn']==calls
  assert r['visits']==(visits if cmd.endswith('76') else 4)
  return r
 finally:
  if p.poll() is None:
   try:send(dict(cmd='quit'));p.stdin.close();p.wait(timeout=5)
   except (BrokenPipeError,subprocess.TimeoutExpired):p.kill();p.wait()
def main(new,old):
 a=run(new,4);b=run(old,4,cmd='research_gomoku7_origin75')
 assert a['allocation65']==b['allocation65'] and a['cache_receipt']==b['cache_receipt']
 assert a['resident76']['paths']==b['typed75']['paths']
 p=run(new,12)
 assert p['allocation65']['steps'][:4]==a['allocation65']['steps']
 assert len(p['resident76']['paths'])==12
 q=run(new,12,['NOVEL'])
 assert q['allocation65']['steps'][:4]==a['allocation65']['steps']
 pre=q['resident76']['prefix'];es={m:n for m,n,w,p in pre['edges']}
 assert es[q['allocation65']['steps'][4][0]]==0
 for genes in (['CLIP','SHRINK','FISH'],['PRIOR','RESID'],['FRONT','FOCUS'],['VOTE','RETAIN']):
  r=run(new,16,genes);assert r['resident76']['choice']['genes']==genes and r['visits']==16
 for bad in (dict(cmd='origin76_choice',visits=17,genes=[],anchor=0),dict(cmd='origin76_choice',visits=8,genes=['garbage'],anchor=0),dict(cmd='origin76_choice',visits=8,genes=['FISH','FISH'],anchor=0)):
  run(new,bad=bad)
 print('actual resident76 protocol, cap4 parity, novel, transforms, invalid input passed')
if __name__=='__main__':main(*sys.argv[1:])
