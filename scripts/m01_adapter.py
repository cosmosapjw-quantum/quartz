#!/usr/bin/env python
"""Scripted AutoSim adapter. No remote agent or inference service."""
import json, os, re, sys
from pathlib import Path
prompt=sys.stdin.read()
call=os.environ.get("AUTOSIM_INTERNAL_AGENT_CALL")
ids=re.findall(r'quartz_block_cost-v[0-9]+',prompt)
obs=re.findall(r'quartz_block_cost-o-[0-9a-f]+',prompt)
parent=ids[0] if ids else None
if call=='selection':
    print('### DESCRIPTION\nUse the persistence forecast as a parent and fit a residual correction.\n### SELECTION\nFirst measured block predicts later costs.\n### PARENT\n'+(parent or 'none')+'\nSelect the available CPU cost trace model.')
elif call=='summary':
    print('The forecast uses the first measured block. Its validation score measures block cost error, not deadline compliance.')
else:
    scale=QUARTZ_SCALE if parent else 1.0
    Path('simulation.py').write_text((f"# PARENT: {parent}\n" if parent else "") + f"""import numpy as np

def rollout(initial_window, scalars, dt, n_steps):
    return np.full((n_steps,1), float(initial_window[-1,0])*{scale!r})
""")
    Path('proposal.json').write_text(json.dumps(dict(parentSimulationIds=[parent] if parent else [],
        observationIds=obs[:1],hypothesis='Measured initial block cost predicts later block cost.',
        change='Use first block persistence' if not parent else 'Fit a multiplicative closure to train residuals',
        expectedChanges={'valRmse':'decrease'})))
