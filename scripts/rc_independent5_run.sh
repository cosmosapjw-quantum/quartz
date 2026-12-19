set -eu
t=${PWD}_run
s=$t/scripts
w=$t/attempt-7/C08
c=$w/confirm
read -ra seeds < <(./venv/bin/python -B -c 'import json,sys;print(*json.load(open(sys.argv[1]))["seeds"])' "$w/sample_lock.json")
quiet_window(){
    for i in {1..120};do
        if awk '$1<=12{ok=1}END{exit !ok}' /proc/loadavg && test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" && test ! -e "$PWD/../quartz_v110_release_20261215_run/tmp/quiet_gate.lock"; then return 0;fi
        sleep 5
    done
    return 75
}
for model in 171 174;do
    quiet_window
    bash "$s/rc_independent5.sh" 7 "independent$model" "$model" "${seeds[@]}"
    sleep 3
done
quiet_window
bash "$s/rc_p8_gate.sh"
