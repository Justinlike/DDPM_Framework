WANDB_MODE=offline CUDA_VISIBLE_DEVICES=2 accelerate launch \
--num_processes 1 --num_machines 1 --mixed_precision "no" --dynamo_backend "no" main.py \
--config /data/jzk/DDPM_Framework/conf/test_jct_wunet_data5.yaml
# main experiment: --config /data/jzk/DDPM_Framework/conf/config-jct_unet.yaml
# --config /data/jzk/DDPM_Framework/conf/config-jct_latent_unet_epoch.yaml
# --config /data/jzk/DDPM_Framework/conf/config-jct_latent_unet.yaml
# --config /data/jzk/DDPM_Framework/conf/config-jct_grid_z_no_flip.yaml
# --config /data/jzk/DDPM_Framework/conf/config-jct_epoch_trainer_Img256_Batch2.yaml
# --config /data/jzk/DDPM_Framework/conf/config-jct_latent_unet.yaml
# --config /data/jzk/DDPM_Framework/conf/config-jct_unet.yaml
# --config /data/jzk/DDPM_Framework/conf/config-jct_Img256_Batch2.yaml
# --config /data/jzk/DDPM_Framework/conf/config-jct.yamlß
# --config /data/jzk/DDPM_Framework/conf/config-jct_unet.yaml