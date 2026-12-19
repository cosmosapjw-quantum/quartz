"""Run Origin174 checks. Select the existing locked research test target for exact unit tests."""
import inspect,os,json,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from tools.quartz174 import parity as p
out=Path(os.environ["QUARTZ_TRIAL"])
if sys.argv[1]=="wire":
    net,sha,key=p.load_checkpoint_file(Path(sys.argv[2]))
    assert sha==p.digest(Path(sys.argv[2]))
    data=p.check_9lane_wire_and_tier_parity(net,sha,key)
    assert len(data["lanes"])==9 and data["tier_1_12_48_cuda_graph_max_abs_err"]<=1e-4
    (out/"tier.json").write_text(json.dumps(data,indent=2))
else:
    for fn in [p.verify_9lane_perspective_and_key169_v174,p.verify_g_prod_01_and_02_live]:
        src=inspect.getsource(fn)
        assert src.count('["cargo", "test",')==1 and src.count("env=cargo_env,")==1
        src=src.replace('["cargo", "test",','["git","research","cargo","test","--locked","--offline",').replace("env=cargo_env,","env=os.environ.copy(),")
        (out/(fn.__name__+".py")).write_text(src)
        ns=vars(p).copy()
        exec(compile(src,fn.__name__,"exec"),ns)
        data=ns[fn.__name__]()
        (out/(fn.__name__+".json")).write_text(json.dumps(data,indent=2))
