"""latent 编码器注册表。

用法与 ``src/trainer/trainer.py`` 的 ``register_processor`` 一致：

    @register_latent_encoder("my_encoder")
    class MyEncoder(LatentEncoderBase):
        ...

然后在 yaml 里写 ``latent_encoder_type: my_encoder`` 即可，modeling 不用改。
"""

from typing import Any, Callable, Dict, Type

from .base import LatentEncoderBase

_LATENT_ENCODERS: Dict[str, Type[LatentEncoderBase]] = {}


def register_latent_encoder(name: str) -> Callable[[type], type]:
    """把一个编码器类登记到注册表。

    重名**硬报错**而不是覆盖 —— 静默覆盖会导致"我明明改了编码器却没生效"
    这类极难查的问题（同名的两个类，实际用的是后 import 的那个，而 import
    顺序又取决于文件名）。这一条照搬 register_processor 的做法。
    """

    def decorator(cls: type) -> type:
        if name in _LATENT_ENCODERS:
            raise ValueError(
                f"latent encoder '{name}' is already registered by "
                f"{_LATENT_ENCODERS[name].__module__}.{_LATENT_ENCODERS[name].__name__}; "
                "pick a different name."
            )
        if not issubclass(cls, LatentEncoderBase):
            raise TypeError(
                f"{cls.__name__} must subclass LatentEncoderBase to be registered "
                "as a latent encoder."
            )
        _LATENT_ENCODERS[name] = cls
        return cls

    return decorator


def build_latent_encoder(name: str, **kwargs: Any) -> LatentEncoderBase:
    """按注册名实例化一个编码器。

    kwargs 来自 config 的 ``latent_encoder_kwargs``，原样透传 —— 本工厂不解释
    其内容，各编码器自己定义接受什么参数。
    """
    if name not in _LATENT_ENCODERS:
        raise ValueError(
            f"unknown latent_encoder_type '{name}'. Registered: "
            f"{sorted(_LATENT_ENCODERS)}. New encoders must be imported for their "
            "@register_latent_encoder decorator to run -- add the import to "
            "src/models/vla/pi05_share_vision/encoders/__init__.py."
        )
    return _LATENT_ENCODERS[name](**kwargs)


def available_latent_encoders() -> list:
    """已注册的编码器名字，便于报错文案和调试。"""
    return sorted(_LATENT_ENCODERS)


# 具体实现必须在这里 import，否则装饰器不会执行、注册表是空的。
# 新增编码器时在下面加一行。
from .qfae import QfaeLatentEncoder  # noqa: E402,F401

__all__ = [
    "LatentEncoderBase",
    "register_latent_encoder",
    "build_latent_encoder",
    "available_latent_encoders",
    "QfaeLatentEncoder",
]
