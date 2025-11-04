registry: dict[str, type] = {}

def register_processor(name: str):
    def decorator(cls):
        if name in registry:
            raise ValueError(f"Processor {name} already registered")
        registry[name] = cls
        return cls
    return decorator

def get_processor(model_type: str, **kwargs):
    try:
        processor_cls = registry[model_type]
    except KeyError:
        raise ValueError(
            f"Processor {model_type} not registered, available options: {list(registry)}"
        ) from None
    return processor_cls(**kwargs)