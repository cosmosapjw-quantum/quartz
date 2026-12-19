"""HardBudget data admission. Errors remain in the attempted count and prevent a complete-case score."""
import math
def check(row,sha,observer,scope,ident):
    if 'failure' in row or 'timeout' in row: raise ValueError('failed or timed out')
    r=row['response']
    q=row['request']
    if {'timeout','error','error_code','visit_probs'} & r.keys():raise ValueError('response')
    if r['evaluator_loaded'] is not True or r['evaluator_sha256']!=sha or r['weights_digest']!=int(sha[:16],16):raise ValueError('weights')
    if r['observer_sha256']!=observer or row['binary']!=ident:raise ValueError('identity')
    if {'fixed':'fixed_v5eb','quartz_prod':'quartz_prod'}.get(q['controller_mode'])!=r['controller_mode'] or r['clock']!='wall' or r['budget_scope']!=scope or r['budget_us']!=8000:raise ValueError('contract')
    if scope=='request' and r['budget_reserve_us']!=1250:raise ValueError('reserve')
    if type(r['block0_overrun'])!=bool or type(r['deadline_miss'])!=bool:raise ValueError('flag')
    for k in ('wall_ms','request_wall_ms','block0_ms','prefetch0_ms','root_value'):
        if type(r[k]) not in (float,int) or not math.isfinite(r[k]) or (k!='root_value' and r[k]<0):raise ValueError('field '+k)
    for k in ('chosen_idx','sims_total','blocks','gpu_blocks','search_budget_us'):
        if type(r[k])!=int or r[k]<0:raise ValueError('counter '+k)
    if not 0<row['rtt_ns']<=row['e2e_ns']:raise ValueError('clock')
