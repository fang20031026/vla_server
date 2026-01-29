# Lumo1
关于lumo1上机的描述暂且写在此处以供参考

## Environment
安装环境可以follow [README.md](../../../../README.md):
```bash
bash install.sh
conda activate robot_learning
pip install flax # install.sh没安，要手动安装一下
```
对于lumo来说，flash-attention-2必须安装，我移除了vlm侧的eager attention，所以不安会报错。

安装flash-attention-2:
```bash
pip install flash-attn --no-build-isolation
```
直接安装可能编译出问题，建议下载wheel安装：
```bash
wget https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1%2Bcu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl
pip install flash_attn-2.7.4.post1+cu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl
```

## Server deployment
```bash
bash scripts/infer/infer.sh
```
当你需要部署你的权重或新注册一个模型时，请注意以下几点：
- norm_stats.json现在自动加载，需要放在`BASE_DIR/JOB_NAME`路径下
- `preprocessor_config.json`，`chat_template.json`当前训练没有自动保存，所以在起模型之前需要手动复制到`BASE_DIR/JOB_NAME/MODEL_DIR`路径下
- 需要修改`config.json`中的architecture和model_type为`Lumo1`,`lumo1`(或你手动修改后的模型名)。
- 注意`preprocessor_config.json`中的processor_class需要修改为`Lumo1Processor`(或你手动修改后的processor类名)
- 若需要新注册模型，不要忘记在`src/models/__init__.py`中的`_MODEL_IMPORTS`添加模型导入模型路径。

## 文件结构

```
src/models/vla/lumo1/
├── __init__.py
├── configuration_lumo1.py
├── modeling_lumo1.py
├── processor_lumo1.py
└── README.md
```
