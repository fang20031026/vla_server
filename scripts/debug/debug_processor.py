from transformers import AutoProcessor, PROCESSOR_MAPPING, CONFIG_MAPPING, AutoConfig
from scripts.debug.debug import RynnecVlaProcessor

CONFIG_MAPPING.register("rynnecvlaprocessor", AutoConfig)
PROCESSOR_MAPPING.register("rynnecvlaprocessor", RynnecVlaProcessor)
# import ipdb; ipdb.set_trace()
processor = AutoProcessor.from_pretrained(
    "/kpfs-regular/xavier/code/processors/rynnecvlaprocessor",
    trust_remote_code=True
)

import ipdb; ipdb.set_trace()