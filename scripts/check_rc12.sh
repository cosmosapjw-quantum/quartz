set -euo pipefail
t=${PWD}_run
s=$t/scripts
y=$t/attempt-7
e=$PWD/../quartz_v12_convergence_evidence_20261215
b=/mnt/extdrive/QuartzResearch/quartz_v12_convergence_backups
py=./venv/bin/python
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ $1 == C09 ]];then
    bash "$s/review12.sh"
    "$py" -B "$s/league12.py" "$y/G01" "$y/G02" >"$y/C09/league.json"
    bash "$s/rc_step.sh" C09 'G01 and G02 attempt 7' C10 'Replay request-level evidence, controls, evaluation labels, panel ancestry and BT. Review all raw manifests and repeat the CPU and contract tests.' 'review12.sh and league12.py'
    set -- C10
fi
if [[ $1 == C10 ]];then
    bash "$s/package12.sh"
    bash "$s/rc_step.sh" C10 C09 A01 'Freeze the exact server, model digests, observers, Cargo SBOM, license files and installation guide.' 'package12.sh'
    set -- A01
fi
if [[ $1 == A01 ]];then
    "$py" -B "$s/rc_bind.py" A01
    "$py" -B "$s/restore_check.py" "$b" "$e" >"$y/A01/restore-c10.json"
    bash "$s/rebuild12.sh"
    set -- audit
fi
if [[ $1 == audit ]];then
    CUDA_VISIBLE_DEVICES='' "$py" -B "$s/weights12.py" "$y" "$b" >"$y/A01/raw/weights.json"
    "$py" -B "$s/audit12.py"
    exit
fi
