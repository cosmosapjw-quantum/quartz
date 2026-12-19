set -euo pipefail
t=${PWD}_run
s=$t/scripts
y=$t/attempt-7
g=$y/G01
h=$y/G02
py=./venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if test "$1" = arena;then
    for n in 2 14 192;do
        bash "$s/rc_g01_direct5.sh" "$n" >"$t/tmp/v7direct$n.log" 2>&1
        "$py" -B "$s/g01_direct_score5.py" "$g" "$n" > "$t/tmp/v7direct$n.score"
        "$py" -B "$s/g01_work.py" "$g" "$n"
        if test "$n" = 2;then bash "$s/rc_g01_suites5.sh" 0;fi
    done
    bash "$s/rc_g01_suites5.sh" 1 2 3 4
    exit
fi
if test "$1" = G01;then
    "$py" -B "$s/rc_bind.py" G01
    "$py" -B -c 'import json,sys;assert json.load(open(sys.argv[1]))["c08_pass"]' "$y/C08/confirmation.json"
    mkdir -p "$g/raw"
    "$py" -B "$s/g01_monitor.py" "$g" &
    mpid=$!
    trap 'touch "$g/raw/end-monitor"; wait "$mpid"' EXIT
    "$py" -B "$s/gpu_ticket.py" bash "$t/tmp/rcgames" arena
    bash "$s/rc_g01_suites5.sh" 5 6
    wait "$mpid"
    trap - EXIT
    CUDA_VISIBLE_DEVICES='' "$py" -B "$s/g01_score5.py" "$g"
    exit
fi
if test "$1" = G02;then
    "$py" -B "$s/rc_bind.py" G02
    cp "$t/attempt-6/G02/exclusions.json" "$h/"
    cat "$t/attempt-6/G02/design.md" >"$h/replicated.md"
    "$py" -B "$s/gpu_ticket.py" bash "$s/rc_g02_run6.sh"
    "$py" -B "$s/g02_score.py" "$h" /mnt/extdrive/QuartzResearch/quartz_v12_convergence_backups/models
    exit
fi
exit 2
