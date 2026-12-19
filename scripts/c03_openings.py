"""Bind exact opening lists independently of generator seed, model and clock."""
import json,hashlib
def identity(lane,moves):
    if not isinstance(moves,list) or not isinstance(lane,str) or not lane:raise ValueError('invalid key')
    if any(type(m)!=(str if lane=='chess' else int) for m in moves):raise ValueError('wrong codec')
    return hashlib.sha256(json.dumps([lane,moves],separators=(',',':')).encode()).hexdigest()
def check_splits(roles):
    ids={}
    for role,keys in roles.items():
        if role not in ('exploration','training','confirmation'):raise ValueError('unknown role')
        for lane,moves in keys:
            h=identity(lane,moves)
            if ids.setdefault(h,role)!=role:raise ValueError('opening reused across roles '+h)
    return len(ids)
