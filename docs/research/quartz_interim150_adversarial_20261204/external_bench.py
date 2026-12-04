#!/usr/bin/env python3
"""Interim150 external games: benchmark transport only, frozen engine/model code.

Uses existing Rust chess referee and existing Python Go/Gomoku adapters.
No search algorithm, game rule, model weights or training code is changed.
"""
from pathlib import Path
import argparse, collections, hashlib, json, os, re, select, subprocess, sys, time, traceback
import numpy as np

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
OLD_RUN = ROOT.parent / "quartz_origin150_direct_decision_run_20261204"
RUN = ROOT.parent / "quartz_interim150_adversarial_run_20261204" / "external"
BIN = OLD_RUN / "mcts_demo150"
OLD_DOC = ROOT / "docs/research/quartz_origin150_direct_decision_20261204"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OLD_DOC))
from quartz import qipc
from quartz.game_adapters import GoGameAdapter, GomokuGameAdapter
from rapfi150_teacher import query_one as rapfi_query

ENV = dict(os.environ, QUARTZ_DISABLE_QIPC_SHM="1", QUARTZ_DISABLE_NN_CACHE="1",
           QUARTZ_NO_COMPILE="1", QUARTZ_DISABLE_ASYNC_PIPELINE="1",
           OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
for _k in list(ENV):
    if _k.startswith(("QUARTZ_ORIGIN", "QUARTZ_MEMORY", "QUARTZ14", "QUARTZ150_")):
        ENV.pop(_k)
ENG = json.loads((OLD_DOC / "ENGINES150.json").read_text())["external"]
RAPFI_DIR = ROOT.parent / "quartz_external_engines_20261120/rapfi_release_250615/unpacked"
RAPFI_EXE = RAPFI_DIR / "pbrain-rapfi-linux-clang-avx2"
COMMON = dict(iters=16, n_threads=1, batch_size=1, batch_timeout_us=1,
              halt_mode="fixed", c_puct=2.0, prior_refresh_rate=0.0,
              root_only_shaping=False, vl_mode="off")
ARMS = {"baseline": dict(COMMON, search_profile="baseline", meta_cert=0),
        "candidate_transfer": dict(COMMON, search_profile="quartz", meta_cert=23)}
LANES = ["chess", "chess960", "go9_cn", "go9_jp", "go13_cn", "go13_jp",
         "go19_cn", "go19_jp", "gomoku15_free", "gomoku15_std"]
BLOCKED = {
    "hex5_MoHex": "No existing arbitrary-history native Hex5 query/server; frozen hetero CLI cannot play an external opponent.",
    "gravity_connect4_Pons": "No existing arbitrary-history native C4 query/server; do not invent a new MCTS.",
    "go5_cn_GNUgo": "Main native server does not dispatch Go5.",
    "go9_kr_GNUgo": "GNU Go has no matching Korean rules contract; Japanese substitution excluded.",
    "go13_kr_GNUgo": "GNU Go has no matching Korean rules contract; Japanese substitution excluded.",
    "go19_kr_GNUgo": "GNU Go has no matching Korean rules contract; Japanese substitution excluded.",
    "gomoku15_renju_Rapfi": "Existing Python referee treats every empty cell as legal; no generic native apply/legal endpoint; native/external forbidden-move parity unresolved.",
    "gomoku15_omok_Rapfi": "No frozen external Rapfi matching Omok rules configuration.",
    "gomoku15_caro_Rapfi": "No frozen external Rapfi matching Caro rules configuration.",
}

def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def write(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")

def cells():
    out = []
    for lane in LANES:
        for opening in range(2):
            for own_black in (True, False):
                for arm in ARMS:
                    out.append(dict(id=f"{lane}_o{opening}_{'black' if own_black else 'white'}_{arm}",
                                    lane=lane, opening=opening, own_black=own_black, arm=arm,
                                    cap=120 if lane.startswith(("go", "chess")) and not lane.startswith("gomoku") else 225,
                                    seed=1609000 + LANES.index(lane)*100 + opening))
    return out

def plan():
    locks = {str(BIN): sha(BIN), str(Path(__file__)): sha(__file__),
             str(ROOT/"quartz/qipc.py"): sha(ROOT/"quartz/qipc.py"),
             str(ROOT/"quartz/game_adapters.py"): sha(ROOT/"quartz/game_adapters.py"),
             str(OLD_DOC/"rapfi150_teacher.py"): sha(OLD_DOC/"rapfi150_teacher.py")}
    for k in ("stockfish", "gnugo"):
        z = ENG[k]
        assert sha(z["path"]) == z["sha256"]
        locks[z["path"]] = z["sha256"]
    for p in [RAPFI_EXE, RAPFI_DIR/"config.toml", RAPFI_DIR/"model210901.bin",
              *sorted(RAPFI_DIR.glob("mix9svq*.bin.lz4"))]:
        locks[str(p)] = sha(p)
    for lane in LANES:
        p = OLD_RUN/"models"/lane/"1507"/"B.bin"
        locks[str(p)] = sha(p)
    return dict(schema="quartz_interim150_external_v1", source_commit="7730cae3b7e15756ede88cab3986d4306997f013",
                arms=ARMS, cells=cells(), blocked=BLOCKED, locks=locks,
                budgets=dict(native_iterations=16, stockfish_nodes=512, gnugo_level=1,
                             rapfi_ms=100, wall_seconds_per_game=60),
                openings=dict(chess=[["e2e4","e7e5","g1f3","b8c6"],["d2d4","d7d5","c2c4","e7e6"]],
                              chess960_indices=[137,731],
                              go="opening0 center/left-neighbor; opening1 (2,2)/(n-3,n-3), exactly two legal initial plies",
                              gomoku15=[[112,111],[96,128]]),
                scope="80 actual matched external-opponent games; frozen B1507 same weights per native arm; generic quartz/meta23 partial transfer, not historical A1/C3LI outside Gomoku7. No new algorithm/model/rule development.",
                limitations=["Chess dense callback aliases differ from native SmallNet at duplicated legal policy ids; same-weight transport variant.",
                             "Go referee is existing Python project adapter; native per-move search reconstructs serialized board/ko/capture/pass, not full superko history. Illegal recommendations are incompatibility, never silently replaced.",
                             "Go official final_score is diagnostic; project-adapter and external score differences remain explicit.",
                             "No cost equality between external engines and native MCTS; controlled comparison is baseline vs candidate against same fixed opponent, colors and opening.",
                             "Timeouts/ply limits are censored, rule incompatibility and runtime failures remain separate."])

class SmallCallback:
    def __init__(self, path):
        raw = Path(path).read_bytes()
        assert raw[:8] == b"QZ139MLP"
        dim, h, n = np.frombuffer(raw[8:20], dtype="<u4").tolist()
        assert (dim,h)==(256,32)
        self.n=n
        v=np.frombuffer(raw[20:],dtype="<f4").copy(); i=0
        def take(shape):
            nonlocal i
            k=int(np.prod(shape)); z=v[i:i+k].reshape(shape); i+=k; return z
        self.w1=take((32,256)); self.b1=take((32,))
        self.wp=take((n,32)); self.bp=take((n,)); self.wv=take((32,)); self.bv=take((1,))[0]
        assert i==v.size
        self.hashes={}; self.rows=0
    def mapping(self,n):
        if n not in self.hashes:
            ids=[]; signs=[]
            for i in range(n):
                k=(i+0x9e3779b97f4a7c15)&((1<<64)-1)
                k=((k^(k>>30))*0xbf58476d1ce4e5b9)&((1<<64)-1)
                k=((k^(k>>27))*0x94d049bb133111eb)&((1<<64)-1)
                k^=k>>31
                ids.append(k%256); signs.append(1 if k>>63==0 else -1)
            self.hashes[n]=(np.asarray(ids),np.asarray(signs,dtype=np.float32))
        return self.hashes[n]
    def __call__(self, req):
        na,x,*_=req
        assert na==self.n
        x=np.asarray(x,dtype=np.float32)
        assert np.isfinite(x).all()
        ids,signs=self.mapping(len(x)); y=np.zeros(256,dtype=np.float32)
        np.add.at(y,ids,x*signs)
        y/=np.float32(np.sqrt(max(1,np.count_nonzero(x)/256)))
        h=np.maximum(self.w1@y+self.b1,0)
        z=self.wp@h+self.bp
        p=np.exp(z-z.max()).astype(np.float32)
        val=float(np.tanh(self.wv@h+self.bv))
        self.rows+=1
        return p,val

class Native:
    def __init__(self, lane, log):
        self.log=Path(log).open("wb")
        self.proc=subprocess.Popen([str(BIN),"--server"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                   stderr=self.log,env=ENV,bufsize=0,cwd=ROOT)
        self.net=SmallCallback(OLD_RUN/"models"/lane/"1507"/"B.bin")
        self.lane=lane
    def request(self, obj, deadline):
        qipc.proc_write_json_line(self.proc,obj)
        before=self.net.rows
        while True:
            remaining=deadline-time.monotonic()
            if remaining<=0: raise TimeoutError("game wall cap")
            kind,data=qipc.proc_read_message(self.proc,timeout_s=min(10,remaining))
            if kind=="json":
                if data is None: continue
                if "error" in data: raise RuntimeError(data)
                return data,self.net.rows-before
            if kind!="frame": raise RuntimeError(("NATIVE_EOF",self.proc.poll()))
            fk,payload=data
            if fk==qipc.QIPC_EVAL_REQ:
                p,v=self.net(qipc.unpack_qipc_eval_req(payload))
                qipc.proc_write_qipc_frame(self.proc,qipc.QIPC_EVAL_RESP,qipc.pack_qipc_eval_resp(p,v))
            elif fk==qipc.QIPC_BATCH_EVAL_REQ:
                rs=qipc.unpack_qipc_batch_eval_req(payload)
                pv=[self.net(r) for r in rs]
                qipc.proc_write_qipc_frame(self.proc,qipc.QIPC_BATCH_EVAL_RESP,
                                          qipc.pack_qipc_batch_eval_resp([z[0] for z in pv],[z[1] for z in pv]))
            else: raise RuntimeError(("UNSUPPORTED_NATIVE_FRAME",fk))
    def close(self):
        try:
            qipc.proc_write_json_line(self.proc,dict(cmd="quit")); self.proc.wait(timeout=1)
        except Exception:
            self.proc.kill(); self.proc.wait()
        self.log.close()

class Lines:
    def __init__(self,argv,log,cwd=None):
        self.err=Path(str(log)+".stderr").open("wb")
        self.proc=subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                   stderr=self.err,bufsize=0,cwd=cwd,env=ENV)
        self.buf=b""; self.log=[]
    def send(self,s):
        self.log.append("> "+s)
        self.proc.stdin.write((s+"\n").encode());self.proc.stdin.flush()
    def line(self,deadline):
        while b"\n" not in self.buf:
            remaining=deadline-time.monotonic()
            if remaining<=0: raise TimeoutError("external game wall cap")
            rd,_,_=select.select([self.proc.stdout],[],[],remaining)
            if not rd: raise TimeoutError("external read deadline")
            b=os.read(self.proc.stdout.fileno(),65536)
            if not b: raise RuntimeError(("EXTERNAL_EOF",self.proc.poll()))
            self.buf+=b
        a,self.buf=self.buf.split(b"\n",1)
        s=a.decode(errors="replace").strip();self.log.append(s);return s
    def until(self,fn,deadline):
        out=[]
        while True:
            s=self.line(deadline);out.append(s)
            if fn(s):return out
    def close(self,cmd="quit"):
        try:self.send(cmd);self.proc.wait(timeout=1)
        except Exception:self.proc.kill();self.proc.wait()
        self.err.close()

class GTP:
    def __init__(self,lane,log,deadline):
        n=int(lane[2:].split("_")[0]);rule="--chinese-rules" if lane.endswith("_cn") else "--japanese-rules"
        self.p=Lines([ENG["gnugo"]["path"],"--mode","gtp",rule,"--level","1","--seed","16090"],log,RUN)
        self.id=0;self.n=n
        for s in ["name",f"boardsize {n}","clear_board","komi 7.5"]:self.cmd(s,deadline)
    def cmd(self,s,deadline):
        self.id+=1;self.p.send(f"{self.id} {s}")
        lines=[]
        while True:
            x=self.p.line(deadline)
            if x=="":break
            lines.append(x)
        raw="\n".join(lines)
        if not raw.startswith("="+str(self.id)):raise ValueError(("GTP_ERROR",s,raw))
        return raw[len(str(self.id))+1:].strip()
    def coord(self,a):
        return "pass" if a==self.n*self.n else "ABCDEFGHJKLMNOPQRSTUVWXYZ"[a%self.n]+str(a//self.n+1)
    def parse(self,s):
        if s.lower()=="resign":return None
        if s.lower()=="pass":return self.n*self.n
        m=re.fullmatch(r"([A-Za-z])(\d+)",s);assert m,s
        return (int(m[2])-1)*self.n+"ABCDEFGHJKLMNOPQRSTUVWXYZ".index(m[1].upper())
    def close(self):self.p.close()

def chess_game(c,native,deadline,log):
    lane=c["lane"]; is960=lane=="chess960"
    req=dict(cmd="chess_state",game=lane)
    if is960:req["chess960_index"]=[137,731][c["opening"]]
    s,_=native.request(req,deadline)
    init_fen=s["fen"]
    h=[]
    if not is960:
        for m in [["e2e4","e7e5","g1f3","b8c6"],["d2d4","d7d5","c2c4","e7e6"]][c["opening"]]:
            assert m in s["legal_moves"]
            s,_=native.request(dict(cmd="chess_apply",game=lane,fen=s["fen"],chess_history_hashes=s["history_hashes"],move_uci=m),deadline);h.append(m)
    fish=Lines([ENG["stockfish"]["path"]],log,RUN)
    moves=[];out=dict(initial_fen=init_fen,opening_uci=h.copy(),referee="native chess_state/chess_apply",
                      evaluator_variant="frozen B1507 dense-QIPC same-weight transport; possible typed-action alias difference")
    try:
        fish.send("uci");fish.until(lambda x:x=="uciok",deadline)
        for x in ["setoption name Threads value 1","setoption name Hash value 16",
                  "setoption name UCI_Chess960 value "+("true" if is960 else "false"),"isready"]:fish.send(x)
        fish.until(lambda x:x=="readyok",deadline)
        while not s["terminal"] and len(h)<c["cap"]:
            own=(s["side_to_move"]=="w")==c["own_black"];before=time.monotonic_ns()
            if own:
                r,rows=native.request(dict(cmd="search_nn",game=lane,fen=s["fen"],chess_history_hashes=s["history_hashes"],
                                           seed=c["seed"],**ARMS[c["arm"]]),deadline)
                m=r["best_move_uci"];receipt=dict(native=r,physical_rows=rows)
            else:
                # Full UCI move history preserves repetition for ordinary chess.
                fish.send("position fen "+init_fen+(" moves "+" ".join(h) if h else ""))
                fish.send("go nodes 512")
                ans=fish.until(lambda x:x.startswith("bestmove "),deadline)
                m=ans[-1].split()[1];receipt=dict(external=ans,requested_nodes=512)
            if m not in s["legal_moves"]:
                out.update(status="RULE_INCOMPATIBLE",reason="native/UCI legal or Chess960 castling notation mismatch",
                           incompatible_move=m,legal=s["legal_moves"]);break
            moves.append(dict(ply=len(h),own=own,move=m,wall_ns=time.monotonic_ns()-before,**receipt))
            h.append(m)
            s,_=native.request(dict(cmd="chess_apply",game=lane,fen=s["fen"],chess_history_hashes=s["history_hashes"],move_uci=m),deadline)
        else:
            out["status"]="TERMINAL" if s["terminal"] else "CENSORED_PLY"
            if s["terminal"]:out["native_wdl"]=s["outcome_white"]*(1 if c["own_black"] else -1)
        out.update(moves=moves,history=h,final_native_state=s)
        return out
    finally:
        write(Path(str(log)+".wire.json"),fish.log);fish.close()

def board_game(c,native,deadline,log):
    lane=c["lane"]; isgo=lane.startswith("go") and not lane.startswith("gomoku")
    if isgo:
        n=int(lane[2:].split("_")[0]);chinese=lane.endswith("_cn")
        s=GoGameAdapter(n,7.5,scoring="area" if chinese else "territory",
                        ruleset="chinese" if chinese else "japanese")
        h=[(n//2)*n+n//2,(n//2)*n+n//2-1] if c["opening"]==0 else [2*n+2,(n-3)*n+n-3]
    else:
        n=15;s=GomokuGameAdapter(15,5,variant=lane);h=[[112,111],[96,128]][c["opening"]].copy()
    for a in h:
        assert a in s.legal_moves() and not s.is_terminal();s.apply_move(a)
    out=dict(opening=h.copy(),referee="existing quartz.game_adapters."+type(s).__name__,
             evaluator_variant="frozen B1507 native-planes signed hash via dense QIPC; unique placement/pass action ids")
    gnu=GTP(lane,log,deadline) if isgo else None
    moves=[]
    try:
        if gnu:
            for i,a in enumerate(h):gnu.cmd(f"play {'black' if i%2==0 else 'white'} {gnu.coord(a)}",deadline)
        while not s.is_terminal() and len(h)<c["cap"]:
            if time.monotonic()>=deadline:raise TimeoutError("game wall cap")
            own=(s.current_player()==0)==c["own_black"]
            before=time.monotonic_ns()
            if own:
                req=dict(cmd="search_nn",game=lane,board=list(s._board),player=s._player,seed=c["seed"],**ARMS[c["arm"]])
                if isgo:req.update(go_ruleset=s._ruleset,go_scoring=s._scoring,go_komi=s._komi,go_allow_suicide=False,
                                    passes=s._passes,ko_point=s._ko_point if s._ko_point is not None else -1,
                                    black_caps=s._black_caps,white_caps=s._white_caps)
                r,rows=native.request(req,deadline);a=int(r["best_move"])
                receipt=dict(native=r,physical_rows=rows)
            elif gnu:
                color="black" if s.current_player()==0 else "white"
                raw=gnu.cmd("genmove "+color,deadline);a=gnu.parse(raw);receipt=dict(external=raw,level=1)
                if a is None:
                    out.update(status="TERMINAL_RESIGN",native_wdl=1,reason="external resigned")
                    break
            else:
                rule=0 if lane=="gomoku15_free" else 1
                rr=rapfi_query(RAPFI_EXE,RAPFI_DIR,h,rule,100,hard_deadline_s=min(10,max(.01,deadline-time.monotonic())))
                receipt=dict(external=rr)
                if rr["status"]!="OK":raise RuntimeError(("Rapfi",rr))
                a=rr["flat_action"]
            legal=s.legal_moves()
            if a not in legal:
                out.update(status="RULE_INCOMPATIBLE",reason="engine move outside existing project referee legal actions",
                           incompatible_move=a,legal=legal)
                break
            color="black" if s.current_player()==0 else "white"
            if gnu and own:gnu.cmd(f"play {color} {gnu.coord(a)}",deadline)
            moves.append(dict(ply=len(h),own=own,move=a,wall_ns=time.monotonic_ns()-before,**receipt))
            s.apply_move(a);h.append(a)
        else:
            if s.is_terminal():
                w=s.outcome_for_black()
                out["status"]="TERMINAL_VOID" if w is None else "TERMINAL"
                if w is not None:out["native_wdl"]=float(w)*(1 if c["own_black"] else -1)
                if gnu and time.monotonic()<deadline:
                    try:out["gnu_final_score"]=gnu.cmd("final_score",deadline)
                    except Exception as e:out["gnu_final_score_error"]=repr(e)
            else:out["status"]="CENSORED_PLY"
        out.update(moves=moves,history=h,final_board=s._board,player=s._player,
                   final_terminal=s.is_terminal(),rule_state=dict(passes=getattr(s,"_passes",None),
                   ko_point=getattr(s,"_ko_point",None),black_caps=getattr(s,"_black_caps",None),
                   white_caps=getattr(s,"_white_caps",None)))
        return out
    finally:
        if gnu:
            write(Path(str(log)+".wire.json"),gnu.p.log);gnu.close()

def run_one(c):
    p=RUN/(c["id"]+".json")
    if p.exists():return json.loads(p.read_text())
    native=None;started=time.monotonic();deadline=started+60
    try:
        native=Native(c["lane"],RUN/(c["id"]+".native.stderr"))
        ans=chess_game(c,native,deadline,RUN/c["id"]) if c["lane"].startswith("chess") else board_game(c,native,deadline,RUN/c["id"])
    except TimeoutError as e:
        ans=dict(status="CENSORED_TIMEOUT",error=repr(e),traceback=traceback.format_exc())
    except Exception as e:
        ans=dict(status="EXECUTION_FAILED",error=repr(e),traceback=traceback.format_exc())
    finally:
        rows=native.net.rows if native else 0
        if native:native.close()
    ans.update(cell=c,wall_seconds=time.monotonic()-started,physical_rows_total=rows)
    write(p,ans)
    print("EXTERNAL_GAME",c["id"],ans["status"],ans.get("native_wdl"),round(ans["wall_seconds"],2),flush=True)
    return ans

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--plan",action="store_true")
    ap.add_argument("--run",action="store_true")
    ap.add_argument("--plan-sha")
    ap.add_argument("--cell")
    a=ap.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    if a.plan:
        p=RUN/"PLAN.json"
        if p.exists():assert json.loads(p.read_text())==plan()
        else:write(p,plan())
        print(json.dumps(dict(plan=str(p),sha=sha(p),cells=len(cells()),blocked=BLOCKED),indent=2))
        return
    if not a.run or not a.plan_sha:raise SystemExit("Use --plan, then --run --plan-sha HASH after parent freeze.")
    p=RUN/"PLAN.json";assert p.exists() and sha(p)==a.plan_sha
    P=json.loads(p.read_text())
    for f,h in P["locks"].items():assert sha(f)==h,("INPUT_CHANGED",f)
    cs=[x for x in P["cells"] if a.cell is None or x["id"]==a.cell]
    assert cs
    for c in cs:run_one(c)
    out=[json.loads(p.read_text()) for p in RUN.glob("*.json") if p.name not in ("PLAN.json","SUMMARY.json") and not p.name.endswith(".wire.json")]
    write(RUN/"SUMMARY.json",dict(plan_sha=a.plan_sha,results=out,statuses=dict(collections.Counter(x["status"] for x in out)),
                                blocked=P["blocked"],scope=P["scope"]))
if __name__=="__main__":main()
