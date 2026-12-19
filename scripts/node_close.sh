#!/bin/bash
# Close one plan node: publish the receipt and the small artifacts on the evidence branch, push the evidence
# and research branches and confirm the remote SHAs, refresh the external backup (two bundles and one
# latest.zip of the run directory: new copies are restore-checked before they replace the previous ones),
# then append the push and backup results to the append-only journal, commit and push it.
#   node_close.sh NODE ATTEMPT "commit summary"
set -euo pipefail
Q=$HOME/quantum/research; S=$Q/quartz_v12_convergence_20261215; E=$Q/quartz_v12_convergence_evidence_20261215
RUN=${S}_run; B=/mnt/extdrive/QuartzResearch/quartz_v12_convergence_backups
EB=evidence/quartz-v1.2-convergence-20261215; RB=research/quartz-v1.2-convergence-20261215
V110=d62739947d4f12ec414b863e4608133bcf973ce9
NODE=$1; K=$2; MSG=$3
SRC=$RUN/attempt-$K/$NODE; DST=$E/runs/v12conv/attempt-$K/$NODE
test -f $SRC/receipt.json
mkdir -p $DST $B/manifests
find $SRC -maxdepth 1 -type f -size -2049k -exec cp {} $DST/ \;
( cd $SRC && find . -type f -print0 | sort -z | xargs -0 sha256sum ) > $DST/raw_manifest.sha256
mkdir -p $E/scripts && cp $RUN/scripts/*.py $RUN/scripts/*.sh $E/scripts/ 2>/dev/null || true
if grep -rIl -- "$HOME" $DST $E/scripts; then echo "home path found in evidence, not committed"; exit 4; fi
git -C $E add runs/v12conv/attempt-$K/$NODE scripts
git -C $E diff --cached --quiet || git -C $E commit -q -m "evidence(v12conv attempt-$K/$NODE): $MSG"
git -C $E push -q origin $EB
EV=$(git -C $E rev-parse HEAD)
test "$EV" = "$(git -C $E ls-remote origin refs/heads/$EB | cut -f1)"
git -C $S push -q origin $RB
RS=$(git -C $S rev-parse HEAD)
test "$RS" = "$(git -C $S ls-remote origin refs/heads/$RB | cut -f1)"
# External backup: build new copies, verify them, then replace the previous ones.
git -C $S bundle create -q $B/research.bundle.new $V110..$RB
git -C $E bundle create -q $B/evidence.bundle.new $EB
git -C $S bundle verify -q $B/research.bundle.new
git -C $E bundle verify -q $B/evidence.bundle.new
cd $RUN
# NPZ is itself a ZIP. Store immutable arrays separately and restore by digest.
mkdir -p "$B/arrays"
find attempt-* -type f -name '*.npz' -print0 | sort -z | xargs -0 -r sha256sum > arrays.sha256
while read -r hash path; do
    if ! test -f "$B/arrays/$hash.npz"; then
        cp "$path" "$B/arrays/$hash.tmp"
        cmp "$path" "$B/arrays/$hash.tmp"
        mv "$B/arrays/$hash.tmp" "$B/arrays/$hash.npz"
    fi
    cmp "$path" "$B/arrays/$hash.npz"
done < arrays.sha256
FILES=$(find scripts attempt-* arrays.sha256 -type f ! -name "*.tmp" ! -name '*.npz' | sort)
rm -rf $B/staging && mkdir -p $B/staging
~/.local/bin/research-storage zip $B/staging/latest.zip $FILES > /dev/null
T=$(mktemp -d $RUN/tmp/restore.XXXX)
echo "$FILES" | xargs sha256sum > $T/src.sha256
( cd $T && unzip -q $B/staging/latest.zip -d tree && cd tree && sha256sum -c --quiet ../src.sha256 )
( cd "$T/tree"
  while read -r hash path; do
      mkdir -p "$(dirname "$path")"
      cp "$B/arrays/$hash.npz" "$path"
  done < arrays.sha256
  if test -s arrays.sha256; then sha256sum --quiet -c arrays.sha256; fi )
NF=$(echo "$FILES" | wc -l)
git clone -q --bare $B/evidence.bundle.new $T/ev.git
test "$(git -C $T/ev.git rev-parse $EB)" = "$EV"
rm -rf $T
mv -f $B/research.bundle.new $B/research.bundle
mv -f $B/evidence.bundle.new $B/evidence.bundle
mv -f $B/staging/latest.zip $B/latest.zip && rm -rf $B/staging
cp $DST/raw_manifest.sha256 $B/manifests/attempt-${K}_${NODE}.sha256
( cd $B && sha256sum research.bundle evidence.bundle latest.zip > MANIFEST.sha256 )
RBS=$(sed -n 1p $B/MANIFEST.sha256 | cut -c1-64); EBS=$(sed -n 2p $B/MANIFEST.sha256 | cut -c1-64); ZS=$(sed -n 3p $B/MANIFEST.sha256 | cut -c1-64)
# Journal: push results and backup digests, appended after the fact (no self-hash cycle).
mkdir -p $E/journal
printf '{"node":"%s","attempt":%s,"evidence_commit":"%s","research_commit":"%s","remote_verified":true,"backup":{"dir":"extdrive:QuartzResearch/quartz_v12_convergence_backups","research_bundle_sha256":"%s","evidence_bundle_sha256":"%s","latest_zip_sha256":"%s","latest_zip_files":%s,"restore_verified":true},"free_bytes_root":%s,"ts_utc":"%s"}\n' \
  "$NODE" "$K" "$EV" "$RS" "$RBS" "$EBS" "$ZS" "$NF" "$(df -B1 --output=avail / | tail -1 | tr -d ' ')" "$(date -u +%FT%TZ)" >> $E/journal/ledger.jsonl
git -C $E add journal/ledger.jsonl
git -C $E commit -q -m "journal(v12conv attempt-$K/$NODE): pushed $EV and $RS, backup verified"
git -C $E push -q origin $EB
test "$(git -C $E rev-parse HEAD)" = "$(git -C $E ls-remote origin refs/heads/$EB | cut -f1)"
echo "closed $NODE attempt $K evidence $EV research $RS zip_files $NF"
