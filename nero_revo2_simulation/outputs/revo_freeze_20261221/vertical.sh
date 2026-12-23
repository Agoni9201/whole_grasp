set -eu
P=../grasp_simulation/.venv/bin/python
F=outputs/revo_freeze_20261221
B=outputs/revo_review_20261221
"$P" -B scripts/run_sim_closed_loop.py --family single_side_occluded --scene-seed 16 --target-object cup --generator E2 --checkpoint "$B/pilot/best.pt" --guidance-scale 3 --strength .5 --count 32 --passes 2 --topk 16 --seed 216 --revo-opposition-gate --revo-contact-profile "$B/pilot/contact.json" --revo-recovery-view --approach-mode vertical --output "$F/vertical_cli.json"
