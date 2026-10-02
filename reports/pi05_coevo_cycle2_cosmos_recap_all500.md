# Cycle 2 RECAP on all LIBERO-10 Cosmos-Policy dataset episodes

This ablation uses **all 500** episodes in
`datasets/nvidia--LIBERO-Cosmos-Policy/all_episodes` for LIBERO-10:
376 successful, 124 failed, and 137,752 frames. These are regenerated LIBERO
demonstrations, not autonomous Cosmos-Policy rollouts. The previous matched
Cosmos-data arm used 353 episodes (283 successful, 70 failed; 96,338 frames).

Keep the same Cycle 2 starting checkpoint, action chunk and advantage lookahead
16, Evo task-relative failure cost 1, exact top-40% labels on failed frames of
each task, four-GPU global batch 64, and 5,340 updates. Thus the primary
comparison has equal training compute, not equal epochs or data composition.
The all-500 advantage thresholds must be recomputed; labels from the 353-episode
selection are not reused. Existing Cosmos latent/value caches are validated
and reused, with only the 147 missing episodes generated. The run script is
`toolkits/cosmos_recap/run_pi05_coevo_cycle2_cosmos_recap_all500.sh` and the
training config is `examples/sft/config/pi05_coevo_cycle2_cosmos_recap_all500.yaml`.

Compare against the Cycle 2 baseline, the 353-episode Cosmos-data arm, and the
353-episode self-rollout arm using the same seeds 195–198 and 50 trials per
task. This ablation changes both source size and success/failure balance, so a
gain would not isolate either factor.
