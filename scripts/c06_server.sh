set -eu
t=${PWD}_run
export Q173_BIN=$t/bins/clean-v12 Q173_RUN167=$t/attempt-1/C06/raw/legacy Q173_RUN=$t/attempt-2/C06/raw
export PYTHONPATH=$(echo "$PWD"/docs/research/quartz_origin173*/)
"$Q173_BIN" --version > "$Q173_RUN/version"
./venv/bin/python -B - <<'PY'
import json, engines_and_server173 as e
r=e.run_server_g_prod_05()
(e.RUN/'server.json').write_text(json.dumps(r,indent=2))
assert r["passed"]
PY
