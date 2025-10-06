from transformers import PretrainedConfig, ProcessorMixin
from third_parts.rynnec.model.videollama3_encoder import Videollama3ImageProcessor

class RynnecVlaProcessorConfig(PretrainedConfig):
    model_type = "rynnec_vla_processor"

    def __init__(
        self,
        vision_model="DAMO-NLP-SG/VL3-SigLIP-NaViT",
        text_model="DAMO-NLP-SG/VideoLLaMA3-2B-Image",
        **kwargs):
        super().__init__(**kwargs)
        self.vision_model = vision_model
        self.text_model = text_model

class RynnecVlaProcessor(ProcessorMixin):
    attributes = ["image_processor", "tokenizer"]
    image_processor_class = Videollama3ImageProcessor
    tokenizer_class = ("Qwen2Tokenizer","Qwen2TokenizerFast")

    def __init__(self, image_processor=None, tokenizer=None,
                 config=None, chat_template=None, **kwargs):
        super().__init__(image_processor, tokenizer, chat_template, **kwargs)
        self.config = config or RynnecVlaProcessorConfig()

    def save_pretrained(self, save_directory, **kwargs):
        super().save_pretrained(save_directory, **kwargs)
        self.config.save_pretrained(save_directory)

    @classmethod
    def register_auto(cls):
        cls.register_for_auto_class("AutoProcessor")