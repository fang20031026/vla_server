def get_processor(model_type: str, **kwargs):
    match model_type:
        case "rynnec_with_expert":
            from vla.models.rynnecvla.processor_rynnec_with_expert import RynnecVlaProcessorConfig, RynnecVlaProcessor
            return RynnecVlaProcessor(config=RynnecVlaProcessorConfig())
        case "rdt2vq":
            from vla.models.rdt2vq.processor_rdt2_vq import RDT2VQProcessor
            return RDT2VQProcessor(**kwargs)
        case "rdt2fm":
            from vla.models.rdt2fm.processor_rdt2_fm import RDT2FMProcessorConfig, RDT2FMProcessor
            config = RDT2FMProcessorConfig() 
            return RDT2FMProcessor(config=config)
        case "pi05":
            from vla.models.pi05.processor_pi05 import Pi05Processor
            return Pi05Processor(**kwargs)
        case "pi0":
            from vla.models.pi0.processor_pi0 import Pi0Processor
            return Pi0Processor(**kwargs)
        case "pi0_small":
            from vla.models.pi0_small.processor_pi0_small import Pi0SmallProcessor
            return Pi0SmallProcessor(**kwargs)
        case "dual_system":
            from vla.models.dual_system.processor_dual_system import DualSystemProcessor
            return DualSystemProcessor(**kwargs)
        case "vla_adapter":
            from vla.models.vla_adapter.processor_vla_adapter import VlaAdapterProcessor
            return VlaAdapterProcessor(**kwargs)
        case _:
            raise ValueError(f"Processor {model_type} not found")   