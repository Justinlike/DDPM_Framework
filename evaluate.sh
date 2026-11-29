python evaluate_fixed_patches.py \
  --config conf/config-jct_epoch_trainer_Img256_Batch2.yaml \
  --checkpoint output/jct_overfit_four_patch_continue60/checkpoint/checkpoint-last.ckpt \
  --groups conf/evaluate_fixed_patches.example.yaml \
  --output output/eval_four_patches_4000 \
  --device cuda