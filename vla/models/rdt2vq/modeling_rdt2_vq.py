import os
import torch
from torch import Tensor
from transformers import (
    Qwen2_5_VLForConditionalGeneration, PreTrainedModel, GenerationConfig
)
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLCausalLMOutputWithPast

from typing import Optional, Union, Tuple
from .configuration_rdt2_vq import RDT2VQConfig
from third_parts.rdt2 import LinearNormalizer, MultiVQVAE

class RDT2VQModel(PreTrainedModel):
    """
    A wrapper class for RDT2VQ to be used as a policy model.
    """
    config_class = RDT2VQConfig
    supports_gradient_checkpointing = True
    _supports_flash_attn_2 = True

    def __init__(
        self,
        config: RDT2VQConfig,
    ):
        super().__init__(config)
        self.config = config
        self.action_tokenizer = MultiVQVAE.from_pretrained("robotics-diffusion-transformer/RVQActionTokenizer")
        self.vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            "robotics-diffusion-transformer/RDT2-VQ",
            attn_implementation="flash_attention_2",
            torch_dtype=torch.bfloat16,
        )

        self.normalizer = LinearNormalizer.load(config.normalizer_path)
        # self.action_tokenizer = MultiVQVAE(
        #     action_horizon=24,
        #     cnn_config={"dropout": 0.0, "hidden_size": 256, "output_size": 256},
        #     codebook_cost=0.0,
        #     codebook_restart_interval=64,
        #     commitment_cost=0.25,
        #     embedding_dim=32,
        #     input_dim={"grip": 2, "pos": 6, "rot": 12},
        #     n_codebooks={"grip": 1, "pos": 6, "rot": 2},
        #     num_embeddings=1024
        # )
        # self.vlm = Qwen2_5_VLForConditionalGeneration(config.qwen2_5_vl_config)
        self.vlm.generation_config = GenerationConfig(
            attn_implementation="flash_attention_2",
            bos_token_id=151643,
            do_sample=True,
            eos_token_id=[151645, 151643],
            pad_token_id=151643,
            repetition_penalty=1.05,
            temperature=1e-6,
            use_cache=True,
        )
        self.action_tokenizer.eval()
        for param in self.action_tokenizer.parameters():
            param.requires_grad = False

        self.gradient_checkpointing = False
        self.post_init()

    def _set_gradient_checkpointing(self, enable: bool = True, gradient_checkpointing_func=None):
        """Enable or disable gradient checkpointing for the VLM."""
        self.gradient_checkpointing = enable
        if hasattr(self.vlm, "gradient_checkpointing_enable"):
            if enable:
                self.vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            elif hasattr(self.vlm, "gradient_checkpointing_disable"):
                self.vlm.gradient_checkpointing_disable()

    # def apply_lora(self, model, lora_config):
    #     if lora_config.target_modules is None:
    #         lora_config.target_modules = [
    #             "down_proj",
    #             "o_proj",
    #             "k_proj",
    #             "q_proj",
    #             "gate_proj",
    #             "up_proj",
    #             "v_proj",
    #         ]
        
    #     peft_config = LoraConfig(
    #         r=lora_config.r,
    #         lora_alpha=lora_config.alpha,
    #         target_modules=lora_config.target_modules,
    #         lora_dropout=lora_config.dropout,
    #         init_lora_weights="gaussian",
    #         inference_mode=False,
    #     )

    #     model.add_adapter(peft_config)
    #     model.enable_adapters()
    #     model = prepare_model_for_kbit_training(model)
    #     model = get_peft_model(model, peft_config)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        actions: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Union[Tuple, Qwen2_5_VLCausalLMOutputWithPast]:
        actions = self.normalizer["action"].normalize(actions)
        action_tokens = self.action_tokenizer.encode(actions)
        action_input_ids = self.config.tokenizer_vocab_size - (action_tokens + 1)
        batched_action_ids = (input_ids == self.config.action_token_id)
        input_ids[batched_action_ids] = action_input_ids.reshape(-1)
        labels[batched_action_ids] = action_input_ids.reshape(-1)
        output = self.vlm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            labels=labels
        )
        return output

    @torch.no_grad()
    def predict_actions(self, inputs: dict[str, Tensor]) -> Tensor:
        self.eval()
        with torch.no_grad():
            # NOTE: +5 is a necessary hack to make sure the model can generate the action sequence
            # toggle do_sample=True for accelaration and determinstic sampling
            valid_action_id_length = (self.action_tokenizer.pos_id_len + self.action_tokenizer.rot_id_len + self.action_tokenizer.grip_id_len)
            batch_generated_ids = self.vlm.generate(**inputs, max_new_tokens=(valid_action_id_length + 2))

            # fetch the generated_ids
            assert torch.all(inputs["input_ids"] == batch_generated_ids[:, :inputs["input_ids"].shape[1]]), \
                "The input_ids is not the same as the generated_ids"
            batch_generated_ids = batch_generated_ids[:, inputs["input_ids"].shape[1]:]

            batch_action_ids = []
        
            action_ids = torch.zeros(valid_action_id_length, dtype=torch.long, device=batch_generated_ids.device)
            for generated_ids in batch_generated_ids:
                # Look for quad start/end markers
                quad_end_idx = (generated_ids == self.config.quad_end_token_id).nonzero(as_tuple=True)[0]
                
                if len(quad_end_idx) > 0 :
                    # Use first set of markers found
                    start_idx = 0
                    end_idx = quad_end_idx[0]
                    
                    # Extract tokens between markers
                    if end_idx - start_idx == valid_action_id_length:
                        action_ids = generated_ids[start_idx: end_idx]    

                batch_action_ids.append(action_ids)

            batch_action_ids = torch.stack(batch_action_ids, dim=0)
            # from vocab_size - 1 -> (vocab_size - vae.num_embeddings) map to 0 -> vae.num_embeddings
            action_tokens = self.config.tokenizer_vocab_size - (batch_action_ids + 1)
            # ensure action_tokens is within [0, vae.num_embeddings)
            action_tokens = torch.clamp(action_tokens, min=0, max=self.action_tokenizer.num_embeddings - 1)

            # replace with vae (float32)
            nsample = self.action_tokenizer.decode(action_tokens)

            pred_actions = self.normalizer['action'].unnormalize(nsample)

        return pred_actions


