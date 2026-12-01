"""Record measured costs without new strength observations or mass changes."""
from paths102 import *
import copy

def main():
    target = D/"MATHHARNESS102.json"
    s = read(target)
    assert s["history"][-1]["stage"] == "102:C07"
    nn,ext = read(D/"TIMING102.json"),read(D/"EXTERNAL_TIMING102.json")
    integration = read(D/"INTEGRATION102.json")
    assert nn["raw_queries"] == 672 and nn["measured_queries"] == 504
    assert ext["measured_queries"] == 144 and ext["total_queries_including_warmups"] == 180
    assert nn["independent_strength_observations"] == 0 and ext["zero_strength_credit"]
    assert all(z["exit_code"]==0 for z in ext["lanes"].values())
    assert len(integration["checks"]) == 2 and all(z["exit_code"]==0 for z in integration["checks"])
    assert sha(nn["raw"]["path"]) == nn["raw"]["sha256"]
    for name,digest in ext["file_hashes"].items():
        path = Path(name)
        assert sha(path if path.is_absolute() else D/path) == digest
    source = {name:sha(D/name) for name in ("TIMING102.json","EXTERNAL_TIMING102.json",
                                         "TIMING_EXECUTION102.json","INTEGRATION102.json")}
    eid = "102:cost:"+hashlib.sha256(json.dumps(source,sort_keys=True).encode()).hexdigest()
    ids = [v if isinstance(v,str) else v["id"] for v in s["origin102_updates"]]
    assert eid not in ids and not any(x.startswith("102:cost:") for x in ids)
    prior_masses,prior_bank = copy.deepcopy(s["masses"]),copy.deepcopy(s["bank"])
    cost = dict(evidence=eid,sources=source,nn_raw_queries=672,nn_measured_queries=504,
        external_total_queries=180,external_measured_queries=144,independent_strength_observations=0,
        nn_means=nn["summaries"]["arms"],
        nn_contrasts={k:nn["summaries"]["contrasts"][k] for k in (
             "FIXED_FULL-CAL_PRIOR","KG_FULL-CAL_PRIOR","KG_FULL-FIXED_FULL")},
        external_deltas={lane:z["seq_minus_full"] for lane,z in ext["lanes"].items()},
        limitations=["NN24historicalfamilies cover checkpoints41/101 only, repeated roots do not add strength evidence.",
                     "External18historical lane positions; Hex evaluator twins share openings. CPU/wall signs are workload-specific.",
                     "Physical-call savings do not alone establish end-to-end latency savings or original P2/A1."],
        scope="Measured cost ledger; frozen candidate and prior mass weights unchanged.")
    s["measured_cost102"] = cost
    s["origin102_updates"].append(dict(id=eid,kind="measured_cost_only",independent_observations=0))
    assert s["masses"] == prior_masses and s["bank"] == prior_bank
    write(target,s)
    write(D/"COST_LEDGER102.json",dict(**cost,source_sha=sha(__file__),raw_masses_unchanged=True,
                                    bank_unchanged=True,bank_sum=sum(s["bank"].values())))
    print("COST_LEDGER102",eid,sha(D/"COST_LEDGER102.json"),flush=True)

if __name__ == "__main__":
    main()
