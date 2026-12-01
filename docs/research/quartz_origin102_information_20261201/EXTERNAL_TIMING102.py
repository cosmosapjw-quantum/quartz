"""Serial post-arena timings. Inputs are fixed Origin101 roots and one released binary per route."""
from paths102 import *
import collections as C
import statistics
import time

class Pipe:
    def __init__(self,stream):
        self.stream=stream;self.count=0
    def __getattr__(self,k):return getattr(self.stream,k)
    def write(self,data):
        self.count+=len(data.encode() if isinstance(data,str) else data);return self.stream.write(data)
    def readline(self):
        line=self.stream.readline();self.count+=len(line.encode() if isinstance(line,str) else line);return line

class ReadCounter:
    def __init__(self,original,fd):
        self.original=original;self.fd=fd;self.count=0
    def __getattr__(self,k):return getattr(self.original,k)
    def read(self,fd,n):
        data=self.original.read(fd,n)
        if fd==self.fd:self.count+=len(data)
        return data

def measure(server,j,fn,rap=False,engine=None):
    arms=("IFULL100","SEQ100");out=[]
    server.p.stdin=Pipe(server.p.stdin)
    if rap:
        original=engine.os;reader=ReadCounter(original,server.p.stdout.fileno());engine.os=reader
    else:
        server.p.stdout=Pipe(server.p.stdout);reader=server.p.stdout
    try:
        for rep in (-1,0,1,2,3):
            order=arms if rep%2==0 else arms[::-1]
            rows={}
            for arm in order:
                start_in,start_out=server.p.stdin.count,reader.count
                row=fn(arm);receipt=row["receipt"] if rap else row;z=receipt.get("resident100",{})
                n=z.get("forced_visits",0)
                rows[arm]=dict(arm=arm,root=j["id"],family=j["family"],rep=rep,move=row["move"],
                        calls=row["calls"],forced_visits=n,base_visits=row["visits"],early=z.get("early",False),
                        python_cpu_ns=row["python_cpu_ns"],rust_cpu_ns=row["rust_cpu_ns"],
                        external_cpu_ns=row["external_cpu_ns"],wall_ns=row["wall_ns"],
                        wire_write=server.p.stdin.count-start_in,wire_read=reader.count-start_out)
            assert rows[arms[0]]["move"]==rows[arms[1]]["move"]
            assert 0<=rows[arms[0]]["calls"]-rows[arms[1]]["calls"]<=2
            if rep>=0:out.extend(rows[a] for a in order)
    finally:
        server.p.stdin=server.p.stdin.stream
        if rap:engine.os=original
        else:server.p.stdout=server.p.stdout.stream
    return out

def main():
    lane=sys.argv[1]
    assert all((D/name).is_file() for name in ("MULTILOCK102.json","RAPFILOCK102.json","NN_LOCK102.json"))
    for path,digest in read(D/"EXTERNAL_TIMING_FREEZE102.json")["files"].items():
        assert sha(path)==digest,path
    work=RUN/"external"/"timing";work.mkdir(exist_ok=True)
    rows=[]
    if lane=="rapfi":
        import rapfi102 as r
        r.check()
        jobs=read(P101/"PLAN101.json")["rapfi"]
        with r.Server() as s:
            for i in (0,4,8,12):
                j=jobs[i]
                rows.extend(measure(s,j,lambda a:r.move(s,j["opening"],j,a),True,r.E))
    else:
        import multi102 as m
        assert lane in m.LANES
        m.check_freeze()
        jobs=read(P101/"MULTIPLAN101.json")["lanes"][lane]["jobs"]
        loc=work/lane;loc.mkdir(exist_ok=True);os.chdir(loc)
        with m.Quartz(lane,tag="timing") as s:
            for i in (0,4):
                j=jobs[i]
                rows.extend(measure(s,j,lambda a:s.query(j["h"],j,a)))
    summary={}
    for a in ("IFULL100","SEQ100"):
        rr=[x for x in rows if x["arm"]==a];summary[a]={k:sum(x[k] for x in rr) for k in
                 ("calls","forced_visits","wall_ns","python_cpu_ns","rust_cpu_ns","external_cpu_ns","wire_write","wire_read")}
        summary[a]["median_wall_ns"]=statistics.median(x["wall_ns"] for x in rr)
    write(D/f"EXTERNAL_TIMING_{lane}102.json",dict(lane=lane,rows=rows,totals=summary,timing_source=sha(Path(__file__)),
          repetitions_per_arm=4,warmups_per_arm=1,source_scope="Fixed Origin101 openings; role-interleaved sequential wall and component CPU; replay only, no fresh games.",
          wire_scope="Python/native JSON-line bridge reads+writes including result receipts; external evaluator internal IPC and thread scheduling are outside byte counts."))
    print("EXTERNAL_TIMING102",lane,len(rows),flush=True)

if __name__=="__main__":main()
