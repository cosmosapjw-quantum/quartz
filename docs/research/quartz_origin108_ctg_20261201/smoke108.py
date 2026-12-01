from paths108 import *
import runtime108 as rt
def main(lane):
    if lane=="rapfi":j=dict(read(P107/"RAPFIPLAN107.json")["jobs"][0],lane=lane)
    else:j=read(P107/"MULTIPLAN107.json")["lanes"][lane]["jobs"][0]
    with rt.Session(lane,"smoke/"+lane) as s:
        h=s.opening(j);a=s.move(h,j,"SEQ",audit=True);b=s.move(h,j,"SKIP",audit=True);c=s.move(h,j,"CTG",models={lane:dict(rows=[],config=None)},audit=True)
        rt.paircheck(lane,a,b);assert (a["move"],a["calls"],a["visits"])==(c["move"],c["calls"],c["visits"])
        out=dict(lane=lane,queries=3,calls=sum(v["calls"] for v in (a,b,c)),seq=a["calls"],skip=b["calls"],moves=[a["move"],b["move"],c["move"]],exposed=rt.expose(a),scope="Historical root, same paid base, no-model CTG exactly reference.")
        write(D/f"SMOKE108_{lane}.json",out);print(out,flush=True)
if __name__=="__main__":main(sys.argv[1])
