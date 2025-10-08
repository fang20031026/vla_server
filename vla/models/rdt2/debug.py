from re import A
from transformers import AutoTokenizer, AutoProcessor
from vla.models.rdt2.processor_rdt2 import RDT2Processor, RDT2ProcessorConfig
from vla.models.rdt2.vqvae.multivqvae import MultiVQVAE
from vla import models

image_processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", use_fast=True)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", use_fast=True)
action_tokenizer = MultiVQVAE.from_pretrained("robotics-diffusion-transformer/RVQActionTokenizer")
config = RDT2ProcessorConfig()
processor = RDT2Processor(image_processor=image_processor, tokenizer=tokenizer, action_tokenizer=action_tokenizer, config=config)
processor.save_pretrained("/kpfs-regular/xavier/code/processors/rdt2processor")
# import ipdb; ipdb.set_trace()

# processor = AutoProcessor.from_pretrained("/kpfs-regular/xavier/code/processors/rdt2processor")
import ipdb; ipdb.set_trace()