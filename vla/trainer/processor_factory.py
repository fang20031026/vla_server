# from vla.models.rynnecvla.processor_rynnec_with_expert import RynnecVlaProcessorConfig, RynnecVlaProcessor
from vla.models.rdt2vq.processor_rdt2_vq import RDT2VQProcessorConfig, RDT2VQProcessor
from vla.models.rdt2fm.processor_rdt2_fm import RDT2FMProcessorConfig, RDT2FMProcessor
from vla.models.pi05.processor_pi05 import Pi05Processor
from vla.models.pi0.processor_pi0 import Pi0Processor
from vla.models.dual_system.processor_dual_system import DualSystemProcessor
from transformers import AutoProcessor

def get_processor(model_type: str):
    # if model_type == "rynnec_with_expert":
    #     return RynnecVlaProcessor(config=RynnecVlaProcessorConfig())
    if model_type == "rdt2vq":
        config = RDT2VQProcessorConfig()
        vlprocessor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", use_fast=True)
        processor = RDT2VQProcessor(config=config, vlprocessor=vlprocessor)
    elif model_type == "rdt2fm":
        config = RDT2FMProcessorConfig()
        vlprocessor = AutoProcessor.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        padding_side="left",
        use_fast=True,
    )  
        processor = RDT2FMProcessor(config=config, vlprocessor=vlprocessor)
    elif model_type == "pi05":
        processor = Pi05Processor()
    elif model_type == "pi0":
        processor = Pi0Processor()
    elif model_type == "dual_system":
        processor = DualSystemProcessor()
    else:
        raise ValueError(f"Processor {model_type} not found")
    return processor