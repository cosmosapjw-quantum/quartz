from pathlib import Path
import sys
D=Path(__file__).resolve().parent;ROOT=D.parents[2];P88=D.parent/'quartz_origin88_rescue_20261129';P87=D.parent/'quartz_origin87_prefix_20261129';P86=D.parent/'quartz_origin86_contrast_20261129';P85=D.parent/'quartz_origin85_evidence_20261129';P84=D.parent/'quartz_origin84_kg_20261129';P83=D.parent/'quartz_origin83_action_20261129';P82=D.parent/'quartz_origin82_fullcost_20261129';P81=D.parent/'quartz_origin81_bayes_20261129';P80=D.parent/'quartz_origin80_continuation_20261129';P78=D.parent/'quartz_origin78_voc_20261129';T=ROOT.parent/'quartz_origin89_native_run_20261130'
for p in (P88,P87,P86,P85,P84,P83,P82,P81,P80,P78):sys.path.insert(0,str(p))
from plan80 import read,sha,family,quiet
