"""A single inexpensive, proof-admissible challenger outside old GEOM shortlist."""
import options95 as op
def challenger(s,b):
    assert s['k']==0 and b in s['safe']
    e={z[0]:z for z in s['edges'] if z[0] in s['safe']}
    g=dict(s['geometry']);bd={z[0]:z[1:] for z in s['bounds']}
    shortlist={b,s['incumbent']}|set(sorted(e,key=lambda a:(-e[a][3],a))[:3])|set(sorted(e,key=lambda a:(-sum(g[a][:6]),-e[a][3],a))[:2])
    pool=[a for a in e if a not in shortlist and bd[a][1]>bd[b][0] and bd[a][1]>-1]
    if not pool:return None
    # Favor fewer opponent immediate wins/forks, then more own threats.
    return max(pool,key=lambda a:(-g[a][3],-g[a][5],g[a][0],g[a][2],g[a][1],-g[a][4],e[a][3],-a))
