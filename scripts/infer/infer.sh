export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.4}"

BASE_DIR=/home/baifuhuang
JOB_NAME=baifu_workspace
MODEL_DIR=checkpoint-20000
DATASET_NAME="${DATASET_NAME:-astribot}"
CFG_BETA="${CFG_BETA:-1.5}"
DENOISE_NUM_STEPS="${DENOISE_NUM_STEPS:-5}"
RTC_DELAY="${RTC_DELAY:-0}"
PORT="${PORT:-8000}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-eager}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"
# SERVER_TYPE="${SERVER_TYPE:-sync}" # async
SERVER_TYPE="${SERVER_TYPE:-async}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
source "$REPO_ROOT/scripts/common/conda.sh"
conda_activate_env

# CHECKPOINT_DIR="${BASE_DIR}/${JOB_NAME}/${MODEL_DIR}" # 
# CHECKPOINT_DIR="/mnt/nfs_share/temp-data/S1_data/processed_data/cognition/ckpt/pi05/tea_bag_0228_pi05_20260228_1207/checkpoint-50000"
# CHECKPOINT_DIR="/mnt/nfs_share/temp-data/S1_data/processed_data/cognition/ckpt/pi05/touching_soft_objcet_pi05_20260228_1115/checkpoint-20000"
# CHECKPOINT_DIR="/mnt/nfs_share/temp-data/S1_data/processed_data/cognition/ckpt/pi05/make_coffee_1_0228_pi05_20260228_1838/checkpoint-100000"
# CHECKPOINT_DIR="/mnt/nfs_share/temp-data/S1_data/processed_data/cognition/ckpt/pi05/make_coffee_pi05_20260225_1718/checkpoint-20000"
# CHECKPOINT_DIR="/mnt/nfs_share/temp-data/S1_data/processed_data/cognition/ckpt/pi05/hitting_ball_into_go_pi05_20260303_1035/checkpoint-20000"
# CHECKPOINT_DIR="/mnt/nfs_share/temp-data/S1_data/processed_data/cognition/ckpt/pi05/press_three_buttons_pi05_20260304_1734/checkpoint-20000"
# CHECKPOINT_DIR="/mnt/nfs_share/temp-data/S1_data/processed_data/cognition/ckpt/pi05/my_train_pi05_new/checkpoint-20000"
# CHECKPOINT_DIR="/mnt/nfs_share/temp-data/S1_data/processed_data/cognition/ckpt/pi05/my_train_pi05/checkpoint-20000"
# CHECKPOINT_DIR="/mnt/nfs_share/temp-data/S1_data/processed_data/cognition/ckpt/pi05/my_train_rot_pi05/checkpoint-20000"
# CHECKPOINT_DIR="/mnt/nfs_share/temp-data/S1_data/processed_data/cognition/ckpt/pi05/my_train_rot_pi05/checkpoint-3000"
# CHECKPOINT_DIR="/mnt/nfs_share/temp-data/S1_data/processed_data/cognition/ckpt/pi05/powm_rot_mask/checkpoint-3000"
# CHECKPOINT_DIR="/mnt/nfs_share/temp-data/S1_data/processed_data/cognition/ckpt/pi05/powm_rot_mask/checkpoint-2000"
# CHECKPOINT_DIR="/mnt/nfs_share/temp-data/S1_data/processed_data/cognition/ckpt/pi05/shirt_folding_0304_1_pi05_20260304_1046/checkpoint-50000"
# CHECKPOINT_DIR="/mnt/nfs_share/temp-data/S1_data/processed_data/cognition/ckpt/pi05/fold_clothes_pi05_20260306_1124/checkpoint-100000"
# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/S1_data/processed_data/cognition/ckpt/pi05/unpack_the_package_0_pi05_20260403_1814/checkpoint-100000}"
# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/S1_data/processed_data/cognition/ckpt/pi05/cover_pen_cap_mask/checkpoint-100000}"
# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/S1_data/processed_data/cognition/ckpt/pi05/wipe_whiteboard_with_pi05_20260501_1733/checkpoint-30000}"
# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/S1_data/processed_data/cognition/ckpt/pi05/fold_clothes_pi05_20260306_1124/checkpoint-100000}"
# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/S1_data/processed_data/cognition/ckpt/pi05/hang_cup_on_rotating_pi05_20260503_1834/checkpoint-50000}"
# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/S1_data/processed_data/cognition/ckpt/pi05/make_egg_pi05_20260511_1404/checkpoint-100000}"
# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/S1_data/processed_data/cognition/ckpt/pi05/boil_water_for_tea_pi05_20260509_1702/checkpoint-50000}"
# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/S1_data/processed_data/cognition/ckpt/pi05/Pick_up_garbage_bag_pi05_20260513_1053/checkpoint-50000
# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/S1_data/processed_data/cognition/ckpt/pi05/Tie_bow_knot_pi05_20260515_1048/checkpoint-50000}"
# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/S1_data/processed_data/cognition/ckpt/pi05/organize_items_in_su_pi05_20260511_1402/checkpoint-20000}"
# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/S1_data/processed_data/cognition/ckpt/pi05/Pick_up_garbage_pi05_20260523_1334/checkpoint-40000}"
# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/frank_data/ckpt/lumo3/toast_bread_20261115_070015_117378cf/checkpoint-50000}"

# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/frank_data/ckpt/lumo3/pour_orange_juice_difficult_20261112_032957_b0d09459/checkpoint-40000}"
# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/frank_data/ckpt/lumo3/pour_orange_juice_difficult_20261112_0_20261113_030647_f68f6c80/checkpoint-40000}"
# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/frank_data/ckpt/lumo3/juice_fruit_20261113_061643_4292c8d8/checkpoint-40000}"
# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/frank_data/ckpt/lumo3/toast_bread_20261115_070015_117378cf/checkpoint-50000}"
# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/frank_data/ckpt/lumo3/Put_pen_in_holder_20261117_032606_c579de7e/checkpoint-50000}"
# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/frank_data/ckpt/lumo3/bake_in_ven_20261117_033412_bcde8e93/checkpoint-40000}"
# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/frank_data/ckpt/lumo3/pnp_20261118_034052_ec39939f_clone_20261118_034129_9dd3d491/checkpoint-10000}"
# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/frank_data/ckpt/lumo3/put_eggs_in_bowl_20261117_031946_921570ad/checkpoint-30000}"
# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/frank_data/ckpt/lumo3/fridge_test2_20261119_074904_d0408dcd/checkpoint-30000}"
# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/frank_data/ckpt/lumo3/wipe_table_20261125_083946_20261125_084240_8b95e2d0/checkpoint-25000}"
# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/frank_data/ckpt/lumo3/bread_maker_move_20261125_025513_443ebe74/checkpoint-60000}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/frank_data/ckpt/lumo3/ice_latte_20261126_031102_5856e33f/checkpoint-40000}"



# BASE_DIR, JOB_NAME, MODEL_DIR 拼起来是模型的路径
echo $CHECKPOINT_DIR

cd "$REPO_ROOT"

PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}" python src/serving/serve_policy.py \
    --checkpoint=${CHECKPOINT_DIR} \
    --attn_implementation="${ATTN_IMPLEMENTATION}" \
    --port=${PORT} \
    --torch_dtype="${TORCH_DTYPE}" \
    --dataset_name="${DATASET_NAME}" \
    --cfg_beta=${CFG_BETA} \
    --denoise_num_steps=${DENOISE_NUM_STEPS} \
    --rtc_delay=${RTC_DELAY} \
    --server_type="${SERVER_TYPE}"
