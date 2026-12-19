set -euo pipefail
source "${PWD}_run/scripts/rc_g02_env6.sh"
s=$t/scripts
py=./venv/bin/python
"$py" -B -c 'import sys,json;assert json.load(open(sys.argv[1]))["c08_pass"]' "$t/attempt-7/C08/confirmation.json"
mkdir -p "$root/raw"
modelstore=/mnt/extdrive/QuartzResearch/quartz_v12_convergence_backups/models
mountpoint -q /mnt/extdrive
test "$(df -B1 --output=avail /mnt/extdrive | tail -1)" -gt 1000000000
guide=$(echo "$u"/assets/models/fit171*.pt)
if test ! -e "$root/raw/positions.json";then cp "$t/tmp/positions3.json" "$root/raw/positions.json";fi
cmp "$t/tmp/positions3.json" "$root/raw/positions.json"
rununit(){
    test ! -e "$u/tmp/quiet_gate.lock" || exit 75
    for delay in {1..180};do
        peers=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
        test -n "$peers" || break
        sleep 5
    done
    test -z "$peers" || exit 75
    name=$1
    shift
    tools/release/run_v12.sh "$root/raw" "$name" gpu "$py" -B "$@"
    echo "$name done"
}
for i in 1 2 3 4 0;do rununit self$i "$s/rc_g02_generate6.py" "$encoder" "$guide" "$root/raw/positions.json" "$i";done
rununit paired "$s/rc_g02_fit6.py" "$modelstore" "$guide" paired
next=$("$py" -B -c 'import sys,json,pathlib; r=[x["ckpt_path"] for f in pathlib.Path(sys.argv[1]).glob("trial.*/fits.jsonl") if (f.parent/"exit").read_text().strip()=="0" for x in map(json.loads,f.open()) if x["head"]=="mean" and x["generator"]=="quartz" and x["panel"]==1 and x["seed"]==2026121791]; assert len(r)==1; print(r[0])' "$root/raw/paired")
for i in 5 6;do rununit self$i "$s/rc_g02_generate6.py" "$encoder" "$modelstore/$next" "$root/raw/positions.json" "$i";done
rununit multi "$s/rc_g02_fit6.py" "$modelstore" "$guide" multi
