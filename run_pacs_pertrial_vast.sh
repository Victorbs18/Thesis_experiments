#!/bin/bash
# PACS, test env 1 (cartoon), per-trial splits: 6 algorithms x 20 hparam seeds x 3 trials, for one backbone
# (resnet50 or clip). Same hparams, steps and transforms as the single-split PACS runs; the only difference
# is that every trial uses its own 80/20 split (trial 0 = the old single split).
#
# On the vast.ai machine, after
#   git clone --recurse-submodules https://github.com/Victorbs18/Thesis_experiments.git && cd Thesis_experiments
#   (environment from environment.yaml)
# run:
#   bash run_pacs_pertrial_vast.sh data                  download PACS into ./data/PACS (once)
#   bash run_pacs_pertrial_vast.sh smoke resnet50        2 short runs, checks the pipeline
#   bash run_pacs_pertrial_vast.sh full resnet50         the sweep (then: full clip)
#
# Predictions, probabilities, test features and labels are saved; model weights are not (ResNet-50 weights
# would be ~35 GB per sweep). PARALLEL processes run at once (default 6: all algorithms together).
set -e
PARALLEL=${PARALLEL:-6}
ALGOS="ERM IRM VREx GroupDRO CORAL DANN"
DATA=${DATA:-./data/PACS}
BACKBONE=${2:-resnet50}
mkdir -p logs

check_data() {
    for d in art_painting:2048 cartoon:2344 photo:1670 sketch:3929; do
        n=$(find "$DATA/${d%%:*}" -type f | wc -l)
        if [ "$n" != "${d##*:}" ]; then echo "$DATA/${d%%:*}: $n images, expected ${d##*:}"; exit 1; fi
    done
    echo "PACS data ok ($DATA)"
}

case "$1" in
  data)
    pip install -q gdown
    python -c "import sys; sys.path.insert(0, 'DomainBed'); from domainbed.scripts.download import download_pacs; download_pacs('./data')"
    check_data
    ;;
  smoke)
    check_data
    python main.py --dataset PACS --backbone $BACKBONE --data_dir $DATA --split_mode per_trial \
        --n_hparams 1 --n_trials 2 --n_steps 20 --test_env 1 --algorithms ERM --output_dir ./smoke_pacs
    echo "smoke run done: check the 'per-trial split' line and that records.json and env*_trial*_labels.npy exist"
    ;;
  full)
    check_data
    i=0
    for a in $ALGOS; do
        nohup python main.py --dataset PACS --backbone $BACKBONE --data_dir $DATA --split_mode per_trial \
            --n_hparams 20 --n_trials 3 --test_env 1 --algorithms $a \
            --output_dir ./results_pacs_pertrial/$BACKBONE/$a > logs/pacs_pertrial_${BACKBONE}_$a.log 2>&1 &
        i=$((i + 1))
        if [ $((i % PARALLEL)) -eq 0 ]; then wait; fi
    done
    wait
    tar czf results_pacs_pertrial_$BACKBONE.tar.gz results_pacs_pertrial/$BACKBONE logs/pacs_pertrial_${BACKBONE}_*.log
    echo "done: results_pacs_pertrial_$BACKBONE.tar.gz"
    ;;
  *)
    echo "usage: bash run_pacs_pertrial_vast.sh data | smoke [resnet50|clip] | full [resnet50|clip]"
    ;;
esac
