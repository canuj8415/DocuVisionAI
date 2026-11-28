#!/bin/bash
# Runs all training experiments sequentially (GPU). Logs in outputs/logs/.
cd "$(dirname "$0")/.."
P=venv/Scripts/python
$P experiments/train_classifier.py > outputs/logs/classifier.log 2>&1; echo "classifier exit $?"
$P experiments/train_classifier.py --archs resnet18 --add_synthetic 5 > outputs/logs/classifier_plus_synth.log 2>&1; echo "plus_synth exit $?"
$P experiments/select_classifier.py > outputs/logs/select_classifier.log 2>&1; echo "select exit $?"
$P experiments/train_unet.py --epochs 40 > outputs/logs/unet.log 2>&1; echo "unet exit $?"
$P experiments/train_reading_order.py --epochs 20 > outputs/logs/reading_order.log 2>&1; echo "reading_order exit $?"
$P experiments/train_vae.py --epochs 60 > outputs/logs/vae.log 2>&1; echo "vae exit $?"
$P experiments/train_detector.py --arch fasterrcnn --epochs 16 > outputs/logs/det_fasterrcnn.log 2>&1; echo "fasterrcnn exit $?"
$P experiments/train_detector.py --arch retinanet --epochs 12 > outputs/logs/det_retinanet.log 2>&1; echo "retinanet exit $?"
