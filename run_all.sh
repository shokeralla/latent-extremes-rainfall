#!/bin/sh
# Reproduce every table and figure of the manuscript.
# Full run: about 1.5 h on two CPU cores (simulation ~1 h, application ~25 min).
# QUICK=1 sh run_all.sh runs a small version (minutes) to check that everything works;
# its numbers are NOT the published ones.
set -e
cd "$(dirname "$0")"
if [ "${QUICK:-0}" = 1 ]; then R=40; R2=20; B=99; export NBOOT=50 NBOOT_SHAPE=10; else R=2000; R2=1000; B=999; fi
JOBS=${JOBS:-2}

python3 code/prepare_data.py                 # data/raw/*.csv.gz -> data/daily_wide_1981_2024.csv.gz
python3 code/descriptive.py > /dev/null      # Section 2, Table 2

gcc -O3 -o sim/ttcsim sim/ttcsim.c -lm       # simulation engine (Section 6.4, Table 7)
mkdir -p sim/out
cat > sim/jobs.txt <<JOBS_END
S1_rerank 1 $R $B 24 125 1 0.95 101 1 0 0 0
S1_fixed 1 $R $B 24 125 1 0.95 102 0 0 0 0
S2_pair 2 $R $B 24 125 1 0.95 103 1 0 0 0
S3_factor 3 $R $B 24 125 1 0.95 104 1 0 0 0
S4_negv 4 $R $B 24 125 1 0.95 105 1 0 0 0
S5_nearzero 5 $R $B 24 125 1 0.95 106 1 0 0 0
S6_phi05 1 $R $B 24 125 1 0.95 107 1 0.5 0 0
S6_phi08 1 $R $B 24 125 1 0.95 108 1 0.8 0 0
S6_phi08_fixed 1 $R $B 24 125 1 0.95 109 0 0.8 0 0
S6_phi095 1 $R $B 24 125 1 0.95 110 1 0.95 0 0
S7_space 1 $R2 $B 24 125 6 0.95 111 1 0 0.5 0
S7_hetero 1 $R2 $B 24 125 6 0.95 112 1 0 0.5 1
S8_laplace 8 $R $B 24 125 1 0.95 113 1 0 0 0
S9_gumbel 9 $R $B 24 125 1 0.95 114 1 0 0 0
S10_n96_u95 1 $R2 $B 96 125 1 0.95 115 1 0 0 0
S10_n96_u98 1 $R2 $B 96 125 1 0.98 116 1 0 0 0
S1_u98 1 $R $B 24 125 1 0.98 117 1 0 0 0
S11_zero 6 $R $B 24 125 1 0.95 118 1 0 0 0
JOBS_END
xargs -P "$JOBS" -L 1 sh -c './sim/ttcsim $1 $2 $3 $4 $5 $6 $7 $8 $9 ${10} ${11} ${12} > sim/out/$0.csv' < sim/jobs.txt
python3 code/summarise_sim.py > /dev/null

python3 code/application.py                  # Section 7, Tables 8-11
python3 code/application_checks.py           # audit checks (per-site at low thresholds, weights, ties, split)
python3 code/shape_checks.py > /dev/null     # GPD shapes, 999 bootstrap samples (Table 7)
python3 code/lag_check.py > /dev/null
python3 code/gauge_quality.py > /dev/null
python3 tests/test_core.py
python3 code/figures.py                      # Figures 1-3
python3 code/target_sigma.py > /dev/null      # finite-threshold targets and coverage (Table 6)
python3 code/tables.py > results/tables_preview.txt

# Theory checks (Tables 4-6 and numbers quoted in Sections 3-4); slower, several minutes each
if [ "${THEORY:-1}" = 1 ]; then
  for f in verify checks3 finite annual_T annual_seasonal esssup boundary_check; do
    python3 code/theory/$f.py > results/theory_$f.txt
  done
fi
echo "done: see results/ and figures/"
