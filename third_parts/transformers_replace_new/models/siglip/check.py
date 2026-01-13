import transformers

def check_whether_transformers_replace_is_installed_correctly():
    # 支持4.53.2和4.57.0版本
    supported_versions = ["4.53.2", "4.57.0"]
    return transformers.__version__ in supported_versions
