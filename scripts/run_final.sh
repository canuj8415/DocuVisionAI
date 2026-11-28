#!/bin/bash
# Final consolidation run after the review fixes (strictly sequential: one CUDA job at a time).
cd "$(dirname "$0")/.."
P=venv/Scripts/python
retry() {  # retry a command up to 3 times (Windows out-of-memory kills caused by other applications)
  local name=$1; shift
  for a in 1 2 3; do "$@" && { echo "$name ok (attempt $a)"; return 0; }; echo "$name failed (attempt $a)"; sleep 20; done
  return 1
}
$P scripts/generate_synthetic_docs.py > outputs/logs/gen_synthetic.log 2>&1; echo "synthetic regenerated exit $?"
$P scripts/generate_synthetic_docs.py --validation-only >> outputs/logs/gen_synthetic.log 2>&1; echo "synthetic validation exit $?"
retry "cls+synth seed42" bash -c "$P experiments/train_classifier.py --archs resnet18 --add_synthetic 5 > outputs/logs/classifier_plus_synth.log 2>&1"
for s in 1 2 3; do
  retry "cls+synth seed$s" bash -c "$P experiments/train_classifier.py --archs resnet18 --add_synthetic 5 --seed $s > outputs/logs/cls_plus_synth_seed$s.log 2>&1"
  [ -f outputs/classification/classification_results.json ] && grep -q "\"resnet18_seed$s\"" outputs/classification/classification_results.json || \
    retry "cls seed$s" bash -c "$P experiments/train_classifier.py --archs resnet18 --seed $s > outputs/logs/cls_resnet18_seed$s.log 2>&1"
  [ -f outputs/segmentation/unet_results_seed$s.json ] || retry "unet seed$s" bash -c "$P experiments/train_unet.py --epochs 40 --seed $s > outputs/logs/unet_seed$s.log 2>&1"
  [ -f outputs/reading_order/reading_order_results_seed$s.json ] || retry "ro seed$s" bash -c "$P experiments/train_reading_order.py --epochs 20 --seed $s > outputs/logs/ro_seed$s.log 2>&1"
done
retry "vae" bash -c "$P experiments/train_vae.py --epochs 60 > outputs/logs/vae.log 2>&1"
retry "fasterrcnn re-eval" bash -c "$P experiments/train_detector.py --arch fasterrcnn --epochs 16 --eval_only outputs/logs/det_fasterrcnn.log > outputs/logs/det_fasterrcnn_eval.log 2>&1"
retry "select classifier" bash -c "$P experiments/select_classifier.py > outputs/logs/select_classifier.log 2>&1"
retry "e2e test" bash -c "$P experiments/eval_end_to_end.py --n_cord 50 --n_inv 50 > outputs/logs/eval_end_to_end.log 2>&1"
retry "e2e validation" bash -c "$P experiments/eval_end_to_end.py --split validation --n_cord 100 --n_inv 50 > outputs/logs/eval_end_to_end_validation.log 2>&1"
echo "FINAL CHAIN DONE"
