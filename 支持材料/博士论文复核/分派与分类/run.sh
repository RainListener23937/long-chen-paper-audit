#!/bin/sh
set -eu
cd "$(dirname "$0")"
python_bin="${PYTHON:-python3}"
(cd 公平调度 && "$python_bin" -B fairness.py && "$python_bin" -B late_events.py)
(cd 空闲资源 && "$python_bin" -B three_idle.py)
(
    cd 逐步调度
    for name in weights alternatives routing50 paired50 migration_pairs matching10 strict_dominance transfer
    do
        "$python_bin" -B "$name.py"
    done
    "$python_bin" -B ten.py 末两项
)
(cd 轮转 && "$python_bin" -B rr_check.py)
(cd 分类 && "$python_bin" -B knn_flow.py)
(cd 平方和 && "$python_bin" -B entropy_order.py)
(cd 三项原始数 && "$python_bin" -B verify_rounding.py)
if [ "${1:-}" = all ]; then
    work=$(mktemp -d)
    trap 'rm -f "$work/audit"; rmdir "$work"' EXIT
    (cd 三项原始数 && "${CXX:-clang++}" -std=c++17 -O3 -Wall -Wextra audit.cpp -o "$work/audit" && "$work/audit" && "$python_bin" -B verify_exact.py)
fi
