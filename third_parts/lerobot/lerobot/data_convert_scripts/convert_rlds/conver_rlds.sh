source /home/xavierzeng/workspace/miniconda3/bin/activate rldf2lerobot
cd /home/xavierzeng/workspace/code/lerobot/lerobot/data_convert_scripts/convert_rlds


# droid 1.0.1
CUDA_VISIBLE_DEVICES=0
python convert_rlds2lerobot.py \
    --raw-path /home/xavierzeng/workspace/mnt/4090_4gpu_2/droid/1.0.1 \
    --root-path /home/xavierzeng/workspace/mnt/4090_4gpu_2/droid \
    --dataset-repo-id lerobot_so3_data_15hz \
    --use-videos \
    --image-writer-processes 20 \
    --image-writer-threads 20 \
    --debug \
    --resume \
    # --push-to-hub
