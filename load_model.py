from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch
from importlib.util import find_spec

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"

def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    )

    use_cuda = torch.cuda.is_available()
    has_bitsandbytes = find_spec("bitsandbytes") is not None

    model_kwargs: dict = {
        "device_map": "auto" if use_cuda else "cpu",
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }

    if use_cuda and has_bitsandbytes:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )
        model_kwargs["quantization_config"] = quant_config
    elif use_cuda:
        # If CUDA is available but bitsandbytes isn't, load in fp16 to reduce VRAM.
        model_kwargs["torch_dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        **model_kwargs,
    )

    return model, tokenizer