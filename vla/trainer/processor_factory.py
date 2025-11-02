import vla.models as models

Processor = {
    # "rynnec_with_expert": models.rynnecvla.processor_rynnec_with_expert.RynnecVlaProcessor,
    "rdt2vq": models.rdt2vq.processor_rdt2_vq.RDT2VQProcessor,
    "rdt2fm": models.rdt2fm.processor_rdt2_fm.RDT2FMProcessor,
    "pi05": models.pi05.processor_pi05.Pi05Processor,
    "pi0": models.pi0.processor_pi0.Pi0Processor,
    "pi0_small": models.pi0_small.processor_pi0_small.Pi0SmallProcessor,
    # "dual_system": models.dual_system.processor_dual_system.DualSystemProcessor,
    "vla_adapter": models.vla_adapter.processor_vla_adapter.VlaAdapterProcessor,
    "wall_x": models.wall_x.processor_wall_x.WallXProcessor,
}

def get_processor(model_type: str, **kwargs):
    if model_type not in Processor:
        raise ValueError(f"Processor {model_type} not found")
    return Processor[model_type](**kwargs)