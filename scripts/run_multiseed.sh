#!/bin/bash
# Repeat the main experiments with extra random seeds (42 already exists) to measure run-to-run variance,
# then finish the full 12-epoch RetinaNet run. Strictly sequential: this laptop cannot hold two CUDA jobs.
cd "$(dirname "$0")/.."
P=venv/Scripts/python
for s in 1 2 3; do
  $P experiments/train_classifier.py --archs resnet18 --seed $s > outputs/logs/cls_resnet18_seed$s.log 2>&1; echo "cls seed $s exit $?"
  $P experiments/train_classifier.py --archs resnet18 --add_synthetic 5 --seed $s > outputs/logs/cls_plus_synth_seed$s.log 2>&1; echo "cls+synth seed $s exit $?"
  $P experiments/train_unet.py --epochs 40 --seed $s > outputs/logs/unet_seed$s.log 2>&1; echo "unet seed $s exit $?"
  $P experiments/train_reading_order.py --epochs 20 --seed $s > outputs/logs/ro_seed$s.log 2>&1; echo "ro seed $s exit $?"
done
cp outputs/logs/det_retinanet_train.log outputs/logs/det_retinanet_partial_run1.log
$P experiments/train_detector.py --arch retinanet --epochs 12 > outputs/logs/det_retinanet.log 2>&1; echo "retinanet exit $?"
