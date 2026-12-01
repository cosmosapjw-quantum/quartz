"""Runtime-only amendment: execute untouched tail shards using the frozen worker."""
import multi103 as m
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from paths103 import *
import os
ORDER=[(lane,s) for lane in ("go9","chess","go5","hex7_mohex","hex_mohex","hex7_rollout","hex_rollout") for s in range(8)]
def run():
    m.check_freeze()
    # Only start last two rollout lanes, in reverse order while earlier lanes have
    # a large backlog. The original queue reuses complete verified locks.
    done=[]
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context("spawn")) as pool:
        for i in range(55,39,-2):
            batch=[]
            for lane,s in (ORDER[i],ORDER[i-1]):
                idx=ORDER.index((lane,s))
                earlier=sum(not m.lane_lock(l,k).exists() for l,k in ORDER[:idx])
                path=m.lane_path(lane,s);partial=Path(str(path)+".partial")
                if earlier<16 or partial.exists() or m.lane_lock(lane,s).exists():continue
                assert not path.exists()
                batch.append((lane,s))
            if not batch:break
            futures=[pool.submit(m.worker,l,s) for l,s in batch]
            for (l,s),f in zip(batch,futures):
                result=f.result();done.append(dict(lane=l,shard=s,receipt=result))
                print("AUX103",l,s,result["counts"],flush=True)
    write(RUN/"AUX_SCHEDULE103_RECEIPT.json",dict(scope="Same frozen worker/plan, no new games; original runner verifies and reuses completed locks. Tail-only; up to two nice auxiliary workers.",results=done))
if __name__=="__main__":
    run()
