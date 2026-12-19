set -eu
t=${PWD}_run
w=$t/attempt-4/C08
s=$t/scripts
for b in d171a d174a d174b d171b;do test -f "$w/raw/$b/done";done
dest=$w/analysis/primary
mkdir -p "$dest"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
./venv/bin/python -B "$s/c08_p8_score.py" "$w" "$dest"
./venv/bin/python -B "$s/c08_p8_check.py" "$dest"
./venv/bin/python -B "$s/c08_p8_tail.py" "$dest"
./venv/bin/python -B "$s/c08_p8_report.py" "$w"
./venv/bin/python -B "$s/c08_size.py" "$w"
