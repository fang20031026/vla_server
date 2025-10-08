from re import A
from transformers import AutoTokenizer, AutoProcessor
# from vla.models.rdt2.processor_rdt2 import RDT2Processor, RDT2ProcessorConfig
# from vla.models.rdt2.vqvae.multivqvae import MultiVQVAE
# from vla.models.rdt2.normalizer import LinearNormalizer
from vla import models

# vlprocessor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", use_fast=True)
# action_tokenizer = MultiVQVAE.from_pretrained("robotics-diffusion-transformer/RVQActionTokenizer")
# normalizer = LinearNormalizer.load("/kpfs-regular/xavier/code/checkpoints/RDT2-Norm/umi_normalizer_wo_downsample_indentity_rot.pt")
# config = RDT2ProcessorConfig()
# processor = RDT2Processor(vlprocessor=vlprocessor, action_tokenizer=action_tokenizer, normalizer=normalizer, config=config)
# processor.save_pretrained("/kpfs-regular/xavier/code/processors/rdt2processor")
# import ipdb; ipdb.set_trace()

processor = AutoProcessor.from_pretrained("/kpfs-regular/xavier/code/processors/rdt2processor")
import ipdb; ipdb.set_trace()