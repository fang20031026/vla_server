# Stage-B v2 直接加载推理

仅用于 `model_type=pi05_share_vision_v2`。client 代码、旧推理脚本、旧模型加载入口保持原样。

## 启动

在 vla_server 根目录运行：

```bash
CHECKPOINT_DIR=/kpfs-intern/frank/robot-learning-framework-aug-siglip-qfae/examples/checkpoints/stageB_v2/marker_stageB_attention_frozen/checkpoint-25000 \
PYTHON_BIN=/opt/conda/envs/robot_learning/bin/python \
PORT=8000 \
bash scripts/infer/infer_stageb_v2.sh
```

`PYTHON_BIN` 可指定实际部署环境中的 Python。未指定时，使用现有 `scripts/common/conda.sh` 激活环境。`CUDA_VISIBLE_DEVICES` 默认为 0，`DEVICE`、`ENCODER_DEVICE` 均默认为可见设备中的 `cuda:0`。两者可分别指定；发送和动作计算沿用现有独立线程。

可选环境变量：`DATASET_NAME=astribot`、`DENOISE_NUM_STEPS=5`、`QFAE_MAX_USES=2`、`QFAE_STATS_EVERY=100`、`ATTN_IMPLEMENTATION=eager`。额外 CLI 参数可附在脚本后，例如 `--no-warm-up`、`--no-qfae-log-each-inference`。本入口使用标准动作推理，RTC 固定关闭。

## 权重及输入

- 从同一联合 checkpoint 直接读取所需 safetensors 参数，无需 `qfae_encoder/` 或另行导出。
- sender 只构建视觉塔、文本塔和一个语言条件 QueryEncoder；不构建预测头、对比学习头。
- receiver 读取 `receiver.*`，使用现有 Pi05QfaeModel。保留训练过的 qfae_proj，不重新播种。
- 使用 checkpoint 内的 `sender_assets`、`sender_text` 和 `receiver_assets`，不依赖训练时的旧绝对路径。
- 当前入口明确支持单 head、当前帧 `[0]`、list-valued 单组 query 的语言 sender。启动时拒绝其他结构，避免静默编码错误。
- sender 读取同一观测快照的 head 图像和本机 prompt。缓存当前 prompt 的文本特征，prompt 改变时更新；warm-up 后清空缓存。
- prompt 超过保存的文本模型长度且 checkpoint 不允许截断时，拒绝该次编码并记录错误。不要用任意长指令替代训练兼容的本机指令。

## Client 兼容

沿用现有 duplex latent 转发协议，跨机器人仍只转发 latent 和原有 generation 等元信息。本机 prompt 和图像仍发到本机 server，无需跨机器人增加字段。

两端运行时 latent 配置必须与 checkpoint 相同：本批权重为 `32 x 1152`。若 client 当前运行配置仍是 16，需要用其现有配置方式选择 32；本改动不会修改 client 文件。任务 prompt、server 地址、初始姿态也使用相应任务的现有配置。

当前单 head 路径只发布成功、有限值的完整 latent，所有 token 有效，receiver 沿用已有默认全有效 mask。缺失、过期、复用次数用尽仍沿用旧服务的无 latent 分支；没有改变调度或通信策略。

receiver 的归一化及动作维度来自 checkpoint。新 marker 的有效动作含 head，旧 quilt 含 chassis；复用现有按 action_valid_dim 恢复 34 维机器人布局的代码。

## 验证

针对选择性加载、严格参数检查、训练投影保留、prompt 分发及旧接口兼容，新增 `tests/test_stageb_v2.py`。现有测试有进程级 sys.modules stubs，回归测试文件应分进程执行，避免测试之间的 stub 污染。


2026-10-24 本机验证：

- 旧版相关测试按文件隔离执行：20 项通过；新增 v2 测试：11 项通过。
- `marker_stageB_attention_frozen/checkpoint-25000` 真实 GPU 加载、prompt 缓存/切换和过长指令拒绝验证通过。
- 与训练仓库原始 `encode_shared()`、`predict_actions()` 对照：固定输入、噪声和两步去噪下，latent 和原始动作的最大绝对差均为 0（eager 数值对照，关闭编译）。
- 临时本机 WebSocket 模拟 client：观测上传、latent 独立下发、动作下发、peer latent 回传消费通过；输出分别为 `(32,1152)`、`(32,34)`。未连接机器人。

- 默认开启 torch.compile 的新脚本同样通过上述端到端验证，含默认 warm-up、缺失 latent 和收到 peer latent 两种输入。首次启动及首次遇到不同输入形态会编译，可能持续数分钟；初次功能调试可设置 `TORCH_COMPILE_DISABLE=1`，不改变权重或通信协议。
