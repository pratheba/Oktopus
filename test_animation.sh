

python tools/offline_tentacle_motion_0051.py \
  --handle-npz Pack3MDataset/oktopus_9_v1/handle/std_handle.npz \
  --curve t7 \
  --deform-avatar oktopus=Pack3MDataset/oktopus_9_v1/mesh.ply \
  --moving boot=inference/4M/test_adapt_oktopus_boots_t7_dcsdd_r512/oktopus_9_v1/ours/0_ours_direct_boots_1_v1_boot.ply \
  --motion straighten \
  --root-hold 0.12 \
  --avatar-root-blend-end 0.30 \
  --full-bend 0.85 \
  --frames 15 \
  --output inference/4M/animation/demo_t7_straighten_512
