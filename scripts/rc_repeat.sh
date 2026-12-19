set -eu
t=${PWD}_run
s=$t/scripts
py=./venv/bin/python
if [[ $1 == M03 ]];then
    "$py" -B "$s/gpu_ticket.py" bash "$s/rc_mid.sh" policy
    bash "$s/rc_step.sh" M03 'M01 and M02 attempt 7' C06 'Rerun 5400 paired reserve comparisons on the shipping bytes. Keep the default unchanged.' 'rc_mid.sh policy'
    set -- C06
fi
if [[ $1 == C06 ]];then
    bash "$s/rc_mid.sh" regression
    bash "$s/rc_step.sh" C06 M03 C07 'Full Rust, Foundry, contract, Python, server, replay and legacy cross-checks on 1.2.0.' 'rc_mid.sh regression'
    set -- C07
fi
if [[ $1 == C07 ]];then
    bash "$s/rc_mid.sh" rules
    bash "$s/rc_step.sh" C07 C06 C08 'Recount virtual parity, CPU and GPU, live tier and controller checks, fixed work and game rules on 1.2.0.' 'rc_mid.sh rules'
fi
