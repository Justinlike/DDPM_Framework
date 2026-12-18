CUDA_VISIBLE_DEVICES=1 accelerate launch \
--num_processes 1 --num_machines 1 --mixed_precision "no" --dynamo_backend "no" --num_cpu_threads_per_process 10 main.py \
--config /data/jzk/NCCT2CCTA/DDPM_Framework/conf/config-jct_latent_dit_E50_B1_L1e5_LD.yaml
# config-jct_latent_dit_test config-jct_latent_dit_E50_B1_L1e5_LD
# --config /data/jzk/NCCT2CCTA/DDPM_Framework/conf/config-jct_latent_wunet_E50_B1_L4e5_LD.yaml
# --config /data/jzk/DDPM_Framework/conf/config-jct_latent_unet.yaml
# --config /data/jzk/DDPM_Framework/conf/config-jct_grid_z_no_flip.yaml
# --config /data/jzk/DDPM_Framework/conf/config-jct_epoch_trainer_Img256_Batch2.yaml
# --config /data/jzk/DDPM_Framework/conf/config-jct_latent_unet.yaml
# --config /data/jzk/DDPM_Framework/conf/config-jct_unet.yaml
# --config /data/jzk/DDPM_Framework/conf/config-jct_Img256_Batch2.yaml
# --config /data/jzk/DDPM_Framework/conf/config-jct.yamlß
# --config /data/jzk/DDPM_Framework/conf/config-jct_unet.yaml