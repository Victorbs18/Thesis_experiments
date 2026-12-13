#!/bin/bash
# ACSIncome with one-hot categorical features (dataset ACSIncomeOneHot), per-trial splits:
# the same sweep as the original ACSIncome per-trial run (6 algorithms x 20 hparam seeds x 3 trials,
# test env 9 = MI), only the feature encoding differs.
#
# On the vast.ai machine, after
#   git clone --recurse-submodules https://github.com/Victorbs18/Thesis_experiments.git && cd Thesis_experiments
#   (environment from environment.yaml; folktables downloads the census files into ./data)
# run:  bash run_acs_onehot_vast.sh smoke   then   bash run_acs_onehot_vast.sh full
#
# Memory: the one-hot data is ~2.8 GB (float32) and per-trial mode keeps 3 split copies, so each process
# needs ~10-12 GB of RAM at peak and ~2-3 GB of GPU memory. PARALLEL processes run at once (default 3;
# use 6 on a machine with >= 96 GB RAM).
set -e
PARALLEL=${PARALLEL:-3}
ALGOS="ERM IRM VREx GroupDRO CORAL DANN"
mkdir -p logs

if ! grep -q "ACSIncomeOneHot" DomainBed/domainbed/hparams_registry.py; then
    (cd DomainBed && git apply ../domainbed_changes.patch)
    echo "applied domainbed_changes.patch"
fi

case "$1" in
  smoke)
    python main.py --dataset ACSIncomeOneHot --split_mode per_trial --n_hparams 1 --n_trials 2 --n_steps 50 \
        --algorithms ERM --output_dir ./smoke_onehot
    echo "smoke run done: check that the env lines show 798 features and that records.json was written"
    ;;
  full)
    i=0
    for a in $ALGOS; do
        nohup python main.py --dataset ACSIncomeOneHot --split_mode per_trial --n_hparams 20 --n_trials 3 \
            --test_env 9 --algorithms $a --output_dir ./results_acs_onehot/$a --save_models \
            > logs/acs_onehot_$a.log 2>&1 &
        i=$((i + 1))
        if [ $((i % PARALLEL)) -eq 0 ]; then wait; fi
    done
    wait
    tar czf results_acs_onehot.tar.gz results_acs_onehot logs/acs_onehot_*.log
    echo "done: results_acs_onehot.tar.gz"
    ;;
  *)
    echo "usage: bash run_acs_onehot_vast.sh smoke|full   (PARALLEL=6 for 6 processes at once)"
    ;;
esac
