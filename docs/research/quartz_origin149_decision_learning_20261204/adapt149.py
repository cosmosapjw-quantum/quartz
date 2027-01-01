from checkpoint149 import *

o = D.parent / "quartz_origin148_value_learning_20261204"
# Copy prior working experiment infrastructure. Preserve historical file identities explicitly.
names = (
    "metrics",
    "run",
    "model",
    "train",
    "external",
    "rapfi",
    "diagnostic",
    "gradient",
    "trust",
    "fit",
    "balanced",
    "profile",
    "search_audit",
    "learning_audit",
    "gradient_audit",
    "trust_audit",
    "value_audit",
    "value",
    "probe",
)
for name in names:
    s = (o / (name + "148.py")).read_text()
    for x in (
        "checkpoint",
        "PLAN",
        "ENGINES",
        "metrics",
        "model",
        "mcts_demo",
        "hetero",
        "STOP",
        "FIT",
        "FREEZE",
        "TRAIN",
        "SELECTION",
        "VALIDATE",
        "EXTERNAL",
        "DIAGNOSTIC",
        "RAPFI_EXTERNAL",
        "rapfi",
        "gradient_audit",
        "trust_audit",
        "search_audit",
        "learning_audit",
        "value_audit",
        "gradient",
        "trust",
        "value",
        "train",
        "fit",
        "GRADIENT",
        "TRUST",
        "VALUE",
        "BALANCED",
        "BALANCED_PLAN",
        "BALANCED_GRADIENT",
        "BALANCED_TRUST",
        "ALLOC",
        "PROFILE",
        "PROBE",
        "QUARTZ",
        "external",
        "run",
        "RUN_CALIBRATION",
    ):
        s = s.replace(x + "148", x + "149")
    s = (
        s.replace("}148.json", "}149.json")
        .replace("loss148", "loss149")
        .replace("step148", "step149")
    )
    if name == "run":
        s = s.replace(
            '"QUARTZ149_ALLOC","QUARTZ149_PROFILE_ARM"',
            '"QUARTZ148_ALLOC","QUARTZ148_PROFILE_ARM","QUARTZ149_ALLOC","QUARTZ149_PROFILE_ARM"',
        )
        # Reduce transient memory of raw lane validation and nested tasks. All23 retained.
    if name == "model":
        s = s.replace(
            '{"B","OS","OX","LX","TL","CA","M0"}',
            '{"B","OS","OX","LX","TL","CA","DV","M0"}',
        ).replace(
            '("OS","OX","LX","TL","CA","M0")', '("OS","OX","LX","TL","CA","DV","M0")'
        )
        s = s.replace(
            ' ex=ts["CA"]["interior144"]',
            ' assert ts["DV"]["expansion145"]==ts["CA"]["expansion145"] and ts["DV"]["interior144"]==ts["CA"]["interior144"] and ts["DV"]["facts"]==ts["CA"]["facts"] and ts["DV"]["bounds"]==ts["CA"]["bounds"] and ts["DV"]["encoded_bytes"]==ts["CA"]["encoded_bytes"]\n ex=ts["DV"]["interior144"]',
        )
        s = s.replace('ex=ts["CA"]["expansion145"]', 'ex=ts["DV"]["expansion145"]')
    if name == "train":
        s = s.replace(
            "from value149 import step149",
            "from value149 import step149\nfrom decision149 import Guard,build_inner",
        )
        s = s.replace('["teachers143"]["CA"]', '["teachers143"]["DV"]')
        s = s.replace(
            '("J","E","X","P","S","S5","U","G","T","R","L","K","EA","XA")',
            '("J","E","X","P","S","S5","U","G","T","R","L","K","H","M","EA","XA")',
        )
        s = s.replace(
            '("B","OS","OX","M0","LX","TL","CA")',
            '("B","OS","OX","M0","LX","TL","CA","DV")',
        )
        s = s.replace(
            'tr=getrows("train");cal=getrows("calibration");out={};models={};choices={}',
            'tr=getrows("train");cal=getrows("calibration");out={};models={};choices={};decisions={};hist=read(D/"HISTORY149.json")["model"]',
        )
        s = s.replace(
            'it=tensor_records(records(inner,"B"),n)',
            'it=tensor_records(records(inner,"B"),n);decisions[lane]=build_inner(inner,lane);guard=Guard(it,decisions[lane])',
        )
        s = s.replace(
            "stats=dict(rows=len(rs),inner=len(inner),",
            'stats=dict(rows=len(rs),inner=len(inner),decision_rows=len(guard.rows),decision_exact=sum(r["source"]!="verified_native_interval" for r in decisions[lane]),decision_wall_ns=sum(r["reference_wall_ns"] for r in decisions[lane]),',
        )
        s = s.replace(
            'if a in ("L","K"):\n      z=step149(net,rt,at,it,P["lr"],a,state);',
            'if a in ("L","K","H","M"):\n      z=step149(net,rt,at,it,P["lr"],a,state,hist if a=="H" else None,guard if a=="M" else None);',
        )
        s = s.replace(
            ' write(D/"TRAIN149.json",dict(value_sha=',
            ' write(D/"INNER_DECISION149.json",dict(lanes=decisions,scope=P["decision"]))\n write(D/"TRAIN149.json",dict(value_sha=',
        )
        s = s.replace(
            '("TRAIN149","SELECTION149","STOP149","ALLOC149")',
            '("TRAIN149","SELECTION149","STOP149","ALLOC149","HISTORY149","INNER_DECISION149")',
        )
        s = s.replace(
            "L/K inner validation-controlled update",
            "L/K/H/M inner validation-controlled update, H historical conditional feasibility, M exact paired interval regret guard",
        )
    if name == "value":
        s = s.replace(
            "from trust149 import step147",
            "from trust149 import step147\nfrom historical149 import predict",
        )
        s = s.replace(
            "def step149(net,rt,at,it,eta,mode,state):",
            "def step149(net,rt,at,it,eta,mode,state,historical=None,guard=None):",
        )
        s = s.replace('assert mode in ("L","K")', 'assert mode in ("L","K","H","M")')
        s = s.replace(
            "inner_gradients=0,aux_gradients=0)",
            "inner_gradients=0,aux_gradients=0,historical_probability=None,historical_support=None,historical_skip=False,decision=None,decision_count=0)",
        )
        s = s.replace('if mode=="K":', 'if mode in ("K","H","M"):')
        s = s.replace(
            "  alphas=[alpha] if alpha>0 else []",
            """  alphas=[alpha] if alpha>0 else []
  if mode=="H" and alpha>0:
   prob,support=predict(historical,out);skip=support and prob<=.5
   out.update(historical_probability=prob,historical_support=support,historical_skip=skip)
   if skip:alphas=[]
  if mode=="M":out["decision_count"]=len(guard.rows)""",
        )
        s = s.replace(
            " accepted=False\n with torch.no_grad():",
            " accepted=False\n base_probs=guard.prob(net) if guard is not None and guard.rows and alphas else []\n with torch.no_grad():",
        )
        s = s.replace(
            '   out["trials"].append([a,rr,aa,vv,ok])',
            """   if mode=="M" and guard.rows:
    out["decision"]=guard.compare(base_probs,guard.prob(net));ok=ok and out["decision"]["upper"]<=TOL
   out["trials"].append([a,rr,aa,vv,ok])""",
        )
    if name == "diagnostic":
        s = s.replace(
            '(("S","P"),("K","L"),("L","R"),("XA","EA"))',
            '(("S","P"),("H","K"),("M","K"),("XA","EA"))',
        )
        s = s.replace(
            "S/P soft support, K/L one-shot vs grid, L/R inner control, XA/EA same-state matched Adam.",
            "S/P soft support, H/K historical feasibility, M/K robust decision guard, XA/EA same-state matched Adam.",
        )
    if name == "balanced":
        s = s.replace('["teachers143"]["CA"]', '["teachers143"]["DV"]')
        s = s.replace("rng=random.Random(14891)", "rng=random.Random(14991)")
        # Fix only the actual historical path; generic replacement may have renamed file under prior directory.
        s = s.replace(
            "quartz_origin147_trust_region_learning_20261204/BALANCED_PLAN147.json",
            "quartz_origin147_trust_region_learning_20261204/BALANCED_PLAN147.json",
        )
        a = " cases={};visited=set()"
        s = s.replace(
            a,
            ' prior3=read(ROOT/"docs/research/quartz_origin148_value_learning_20261204/BALANCED_PLAN148.json")\n for z in prior3["train"]+prior3["test"]:\n  seen_board.add(board(z["history"]));seen_f.add(tuple(feature(z["history"])))\n'
            + a,
        )
    if name == "profile":
        s = s.replace('("TL","CA")', '("CA","BV","DV")')
        s = s.replace(
            '  a,b=[z for z in out if z["lane"]==l]\n  if a["status"]!=b["status"] or a["status"]!="PASS":continue',
            '  a,b,c=[z for z in out if z["lane"]==l]\n  if any(z["status"]!="PASS" for z in (a,b,c)):continue',
        )
        s = s.replace("x,y=get(a),get(b);ks=", "x,y,z=get(a),get(b),get(c);ks=")
        s = s.replace(
            "  parity.append(dict(lane=l,roots=len(x),cap=256))",
            '  for u,v in zip(x,z):assert u["family"]==v["family"] and u["history"]==v["history"] and all(u["receipt"][k]==v["receipt"][k] for k in ks)\n  parity.append(dict(lane=l,roots=len(x),cap=256,arms=["CA","BV","DV"]))',
        )
    if name == "probe":
        s = s.replace("len(rows)==24", "len(rows)==96")
        s = s.replace(
            'elif l=="gravity_connect4" and (r["family"]-1488500)%3==2:',
            'elif l=="gravity_connect4" and len(r["history"])>=28:',
        )
        s = s.replace(
            "values=vv,source=source,error=failure,regret=",
            "values=vv,source=source,error=failure,regret=",
        )
        s = s.replace(
            "Pons late gravity roots only",
            "Pons late gravity roots only; late Hex <=6 remaining cells; actual reachable history",
        )
    if name == "search_audit":
        s = s.replace('["teachers143"]["CA"]', '["teachers143"]["DV"]')
        s = s.replace(
            '("OS","OX","LX","TL","CA","M0")', '("OS","OX","LX","TL","CA","DV","M0")'
        )
        s = s.replace(
            '    c["stream_fact_parity"]+=1',
            '    assert ts["DV"]["facts"]==ts["CA"]["facts"] and ts["DV"]["expansion145"]==ts["CA"]["expansion145"] and ts["DV"]["interior144"]==ts["CA"]["interior144"]\n    c["stream_fact_parity"]+=1',
        )
        s = s.replace('{"M0","OS","TL","CA"}', '{"OS","CA","BV","DV"}')
        s = s.replace(
            "assert same(ts[arm],q)", 'assert same(ts["CA" if arm=="BV" else arm],q)'
        )
        s = s.replace(
            'assert ar["TL"]["expansion145"]==ar["CA"]["expansion145"] and ar["TL"]["encoded_bytes"]==ar["CA"]["encoded_bytes"]',
            'assert ar["CA"]["expansion145"]==ar["BV"]["expansion145"]==ar["DV"]["expansion145"] and ar["CA"]["interior144"]==ar["BV"]["interior144"]==ar["DV"]["interior144"]',
        )
        s = s.replace(
            '(("OS","M0"),("TL","OS"),("CA","TL"))',
            '(("CA","OS"),("BV","CA"),("DV","BV"),("DV","CA"))',
        )
    if name == "learning_audit":
        s = s.replace('["teachers143"]["CA"]', '["teachers143"]["DV"]')
        s = s.replace('len(f["model_hashes"])==828', 'len(f["model_hashes"])==920')
        s = s.replace(
            '("J","E","X","P","S","S5","U","G","T","R","L","K","EA","XA")',
            '("J","E","X","P","S","S5","U","G","T","R","L","K","H","M","EA","XA")',
        )
        s = s.replace(
            'z["teacher"]["CA"]["evals"]==z["teacher"]["OX"]',
            'z["teacher"]["CA"]["evals"]==z["teacher"]["DV"]["evals"]==z["teacher"]["OX"]',
        )
        s = s.replace('("K","D"),("X","B")', '("K","D"),("H","K"),("M","K"),("X","B")')
        s = s.replace(
            'rr["L"]==rr["K"]==rr["XA"]', 'rr["L"]==rr["K"]==rr["H"]==rr["M"]==rr["XA"]'
        )
    if name == "value_audit":
        # Retain independent actual replay for original L/K. New H/M audit is separate.
        s = s.replace(
            "rows=[json.loads(x) for x in path.open()];by=",
            'rows=[json.loads(x) for x in path.open() if json.loads(x)["arm"] in ("L","K")];by=',
        )
        s = s.replace(
            "   for a,ss in rs.items():\n    v=by[l,seed,a]",
            '   for a,ss in rs.items():\n    if a in ("H","M"):continue\n    v=by[l,seed,a]',
        )
    if name == "trust_audit":
        # Prior path references remain historical.
        pass
    if name == "rapfi":
        assert "PLAN149.json" in s and "assert len(out)==9" in s
    (D / (name + "149.py")).write_text(s)
(D / "rapfi149_teacher.py").write_text((o / "rapfi148_teacher.py").read_text())
for name in ("x1", "nn7_"):
    s = (
        (o / (name + "148.py"))
        .read_text()
        .replace("checkpoint148", "checkpoint149")
        .replace("mcts_demo148", "mcts_demo149")
        .replace("x1_leaf148", "x1_leaf149")
        .replace("x1_memory148", "x1_memory149")
        .replace("ENGINES148", "ENGINES149")
        .replace("NN7_148", "NN7_149")
        .replace("sel[148%len(sel)]", "sel[149%len(sel)]")
    )
    (D / (name + "149.py")).write_text(s)
