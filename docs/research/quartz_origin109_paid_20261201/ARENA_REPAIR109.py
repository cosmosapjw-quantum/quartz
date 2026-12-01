from experiment109 import *
# Old wrapper passes controller model to opponent BASE moves. Its legacy model_for
# expects a lane map, whereas paid109 uses a feature/mask dict. BASE does not use it.
oldmove=Session.move
def fixed(self,h,j,arm,models=None,audit=False):
    return oldmove(self,h,j,arm,models if arm=="ADAPT" else None,audit)
Session.move=fixed
if __name__=="__main__":
    lockcheck("ARENAFREEZE109_attempt1.json")
    freeze("ARENAFREEZE109.json",[Path(f) for f in read(D/"ARENAFREEZE109_attempt1.json")["files"]]+[D/"ARENA_REPAIR109.py",D/"ARENAFREEZE109_attempt1.json"])
    arena()
