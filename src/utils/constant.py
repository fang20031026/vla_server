"""
Global constants and configuration values for the robot learning framework.

This module contains constant values used across the framework, including:
- Dataset field names
- Model configuration keys
- File paths and naming conventions
- Default hyperparameters
"""

# ============================================================================
# Dataset Field Names
# ============================================================================

# Image keys
IMAGE_DICT_KEY = "images_dict"
HEAD_RGB_KEY = "images_dict.head.rgb"
LEFT_RGB_KEY = "images_dict.left.rgb"
RIGHT_RGB_KEY = "images_dict.right.rgb"
WRIST_RGB_KEY = "images_dict.wrist.rgb"

# State keys
STATE_KEY = "state"
CARTESIAN_POSE_STATE_KEY = "cartesian_so3_dict.cartesian_pose_state"
JOINT_STATE_KEY = "joint_state"

# Action keys
ACTION_KEY = "action"
CARTESIAN_ACTION_KEY = "cartesian_so3_dict.cartesian_action"
JOINT_ACTION_KEY = "joint_action"

# Metadata keys
FRAME_INDEX_KEY = "frame_index"
EPISODE_INDEX_KEY = "episode_index"
EPISODE_LENGTH_KEY = "episode_length"
EPISODE_SUCCESS_KEY = "is_episode_success"
TASK_KEY = "task"
DATASET_NAME_KEY = "dataset_name"

# Value and advantage keys
VALUE_KEY = "value"
ADVANTAGE_KEY = "advantage"

# ============================================================================
# Model Configuration Keys
# ============================================================================

# Model types
MODEL_TYPE_VA = "va"  # Vision-Action
MODEL_TYPE_VLA = "vla"  # Vision-Language-Action
MODEL_TYPE_RM = "rm"  # Reward Model
MODEL_TYPE_RL = "rl"  # Reinforcement Learning

# Attention implementations
ATTN_EAGER = "eager"
ATTN_FLASH_2 = "flash_attention_2"

# Action modes
ACTION_MODE_DELTA_SO3 = "delta_so3"
ACTION_MODE_ABSOLUTE = "absolute"

##############################################################################
# Pose representation dimensions
TRANSLATION_DIM = 3
ROTATION_SO3_DIM = 6
POSE_DIM = TRANSLATION_DIM + ROTATION_SO3_DIM
IDENTITY_INDICES = (3, 7)
##############################################################################

# Normalization modes
NORM_MODE_MEAN_STD = "mean_std"
NORM_MODE_QUANTILE = "quantile"
NORM_MODE_NONE = "none"

# ============================================================================
# LeRobot Dataset Versions
# ============================================================================

LEROBOT_VERSION_V16 = "v16"
LEROBOT_VERSION_V20 = "v20"

# ============================================================================
# File and Directory Names
# ============================================================================

# Dataset directories
META_DIR = "meta"
DATA_DIR = "data"
VIDEOS_DIR = "videos"

# Metadata files
INFO_JSON = "info.json"
EPISODES_JSONL = "episodes.jsonl"
TASKS_JSON = "tasks.json"
STATS_JSON = "stats.json"

# Normalization files
NORM_STATS_DIR = "normalization_stats"
ADVANTAGE_STATS_JSON = "advantage_statistics.json"
PER_REPO_ADVANTAGE_STATS_JSON = "per_repo_advantage_statistics.json"

# Checkpoint files
CONFIG_JSON = "config.json"
EXTRA_ARGS_DIR = "extra_args"
PROCESSOR_CONFIG_JSON = "processor_config.json"

# ============================================================================
# Default Hyperparameters
# ============================================================================

# Training defaults
DEFAULT_BATCH_SIZE = 32
DEFAULT_LEARNING_RATE = 1e-4
DEFAULT_NUM_EPOCHS = 100
DEFAULT_WARMUP_STEPS = 1000
DEFAULT_GRADIENT_ACCUMULATION_STEPS = 1

# Data loading defaults
DEFAULT_NUM_WORKERS = 4
DEFAULT_PREFETCH_FACTOR = 2
DEFAULT_PIN_MEMORY = True

# Model defaults
DEFAULT_CHUNK_SIZE = 16
DEFAULT_MAX_ACTION_DIM = 7
DEFAULT_DENOISE_NUM_STEPS = 50

# Video/Image defaults
DEFAULT_VIDEO_FPS = 30
DEFAULT_IMAGE_RESOLUTION = 224
DEFAULT_VIDEO_BACKEND = "pyav"

# ============================================================================
# Camera Names
# ============================================================================

CAMERA_HEAD = "head"
CAMERA_LEFT = "left"
CAMERA_RIGHT = "right"
CAMERA_WRIST = "wrist"
CAMERA_TOP = "top"
CAMERA_FRONT = "front"

ALL_CAMERAS = [
    CAMERA_HEAD,
    CAMERA_LEFT,
    CAMERA_RIGHT,
    CAMERA_WRIST,
    CAMERA_TOP,
    CAMERA_FRONT,
]

# ============================================================================
# Special Token IDs
# ============================================================================

# Special tokens for VLA models
PAD_TOKEN_ID = 0
BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2
UNK_TOKEN_ID = 3

# Custom tokens
ADVANTAGE_TOKEN = "<advantage>"
VALUE_TOKEN = "<value>"

# ============================================================================
# Training Phases
# ============================================================================

PHASE_TRAIN = "train"
PHASE_EVAL = "eval"
PHASE_TEST = "test"

# ============================================================================
# Logging and Visualization
# ============================================================================

# Log levels
LOG_LEVEL_DEBUG = "DEBUG"
LOG_LEVEL_INFO = "INFO"
LOG_LEVEL_WARNING = "WARNING"
LOG_LEVEL_ERROR = "ERROR"

# Tensorboard/Wandb keys
TB_KEY_LOSS = "loss"
TB_KEY_LEARNING_RATE = "learning_rate"
TB_KEY_GRAD_NORM = "grad_norm"
TB_KEY_VALUE_LOSS = "value_loss"
TB_KEY_ACTION_LOSS = "action_loss"

# ============================================================================
# Environment Variables
# ============================================================================

ENV_CUDA_VISIBLE_DEVICES = "CUDA_VISIBLE_DEVICES"
ENV_NCCL_DEBUG = "NCCL_DEBUG"
ENV_PYTORCH_CUDA_ALLOC_CONF = "PYTORCH_CUDA_ALLOC_CONF"
ENV_HF_HOME = "HF_HOME"
ENV_TOKENIZERS_PARALLELISM = "TOKENIZERS_PARALLELISM"

# ============================================================================
# Lumo1 Specific Constants
# ============================================================================

IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = 151655
ACTION_TOKEN_START_INDEX = 151665
ACTION_TOKEN_END_INDEX = 151666
ACTION_TOKEN_INDEX = 151667
VIDEO_TOKEN_INDEX = 151656

DEFAULT_IMAGE_TOKEN = "<|image_pad|>"
DEFAULT_STATE_TOKEN = "<|state_pad|>"
DEFAULT_ACTION_TOKEN = "<|action_pad|>"
DEFAULT_VIDEO_TOKEN = "<|video_pad|>"
DEFAULT_BBOX_START_TOKEN = "<|box_start|>"
DEFAULT_BBOX_END_TOKEN = "<|box_end|>"
DEFAULT_BBOX_TOKEN = "<|box_pad|>"
DEFAULT_OBJECT_START_TOKEN = "<|object_ref_start|>"
DEFAULT_OBJECT_END_TOKEN = "<|object_ref_end|>"
DEFAULT_WAYPOINT_TOKEN = "<|waypoint_pad|>"
DEFAULT_WAYPOINT_START_TOKEN = "<|waypoint_start|>"
DEFAULT_WAYPOINT_END_TOKEN = "<|waypoint_end|>"
DEFAULT_KEYPOINT_TOKEN = "<|keypoint_pad|>"
DEFAULT_KEYPOINT_START_TOKEN = "<|keypoint_start|>"
DEFAULT_KEYPOINT_END_TOKEN = "<|keypoint_end|>"
DEFAULT_CAPTION_START_TOKEN = "<|caption_start|>"
DEFAULT_CAPTION_END_TOKEN = "<|caption_end|>"
DEFAULT_THINK_START_TOKEN = "<|think_start|>"
DEFAULT_THINK_END_TOKEN = "<|think_end|>"

ACTION_PREDICT_SYSTEM_PROMPT = "You should control the robot by predicting special action tokens."
