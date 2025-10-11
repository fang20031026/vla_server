import ipdb; ipdb.set_trace()
# from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
# from vla.models.rdt2vq.configuration_rdt2_vq import RDT2VQConfig
# from vla.models.rdt2vq.modeling_rdt2_vq import RDT2VQModel

device = "cuda:7"
# processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", use_fast=True)
# model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
#     "robotics-diffusion-transformer/RDT2-VQ",
#     torch_dtype=torch.bfloat16,
#     attn_implementation="eager",
#     device_map=device,
# ).eval()

# config = RDT2VQConfig(normalizer_path="/home/hlzeng/workspace/checkpoints/RDT2-Norm/umi_normalizer_wo_downsample_indentity_rot.pt")


# model = RDT2VQModel(config)
# model.save_pretrained("/home/hlzeng/workspace/checkpoints/RDT_VQ", safe_serialization=False)


