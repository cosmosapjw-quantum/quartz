#!/usr/bin/env bash
# Final step after every queue has finished: report tables for all strata,
# the meta unit tests on the M1 build, then the evidence package and ledger.
set -u
cd "$(dirname "$0")/../.."
for q in queue_dev1 queue_dev2 queue_confirm queue_ext queue_ext2 queue_ext3; do
  grep -q QUEUE_DONE .p2logs/$q.log || { echo "$q not done"; exit 1; }
done
grep -q QUEUE2_DONE .p2logs/queue_m1.log || { echo "queue_m1 not done"; exit 1; }
grep -q QUEUE2_DONE .p2logs/queue_transfer.log || { echo "queue_transfer not done"; exit 1; }
# dev1 / dev2 / confirm reports were produced as soon as those queues finished.
for s in dev1 dev2 confirm; do [ -f results_p2/report_$s.md ] || scripts/p2/final_reports.sh $s; done
scripts/p2/final_reports.sh m1 ext transfer > .p2logs/final_reports.log 2>&1
CARGO_TARGET_DIR=$PWD/target_m1 nice -n 5 ~/.cargo/bin/cargo test --release --bin mcts_demo meta:: \
  > .p2logs/test_meta_m1.log 2>&1
tail -3 .p2logs/test_meta_m1.log
bash scripts/p2/package_evidence.sh > .p2logs/package_evidence.log 2>&1
tail -1 .p2logs/package_evidence.log
echo FINALIZE_DONE
