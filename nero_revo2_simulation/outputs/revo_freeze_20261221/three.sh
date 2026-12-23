set -eu
P=../grasp_simulation/.venv/bin/python
F=outputs/revo_freeze_20261221
B=outputs/revo_review_20261221
A=outputs/revo_power_20261221
"$P" -B scripts/run_three_layer_benchmark.py --scenarios single_clear --target-object box --seeds 8 --generator adapter --adapter-ckpt "$A/expanded/best.pt" --vlm-mode rule --nbv-mode adaptive --max-side-views-target 1 --count 32 --passes 2 --topk 16 --diffusion-seed 110 --strength .5 --guidance-scale 3 --revo-opposition-gate --revo-contact-profile "$B/pilot/contact.json" --approach-mode vertical --output "$F/three.json"
