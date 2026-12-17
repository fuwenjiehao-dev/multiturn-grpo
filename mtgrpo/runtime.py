"""Build a small CPU-only Qwen3 + LoRA policy with no pretrained assets."""
import os
from contextlib import contextmanager
from importlib.metadata import version
from tempfile import TemporaryDirectory


def offline_cpu():
    # Run this before importing torch, Transformers or TRL.
    os.environ.update(CUDA_VISIBLE_DEVICES="", ACCELERATE_USE_CPU="true",
                      HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    if int(os.getenv("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("This example requires a single process")


@contextmanager
def tiny_trainer(*, qwen_config=None):
    """Use TRL's real loss, with externally supplied sampling log probabilities."""
    offline_cpu()
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    from trl import GRPOConfig
    from .core import bfcl_trainer_class

    if version("trl") != "0.29.1":
        raise RuntimeError("The GRPOTrainer hook requires trl==0.29.1")
    torch.set_num_threads(1)
    torch.manual_seed(123)
    vocab = {"[UNK]": 0, "[EOS]": 1, "p": 2, "a": 3, "b": 4}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="[UNK]")),
        unk_token="[UNK]", eos_token="[EOS]", pad_token="[EOS]")
    cfg = qwen_config or Qwen3Config(
        vocab_size=5, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        head_dim=8, max_position_embeddings=32, eos_token_id=1)
    model = Qwen3ForCausalLM(cfg)
    with TemporaryDirectory() as tmp:
        args = GRPOConfig(output_dir=tmp, use_cpu=True, bf16=False, fp16=False,
                          use_vllm=False, gradient_checkpointing=False, temperature=.7,
                          num_iterations=1, loss_type="grpo", per_device_train_batch_size=8,
                          num_generations=8, beta=.04, report_to=[])
        trainer = bfcl_trainer_class()(
            model=model, processing_class=tokenizer, reward_funcs=[], args=args,
            train_dataset=Dataset.from_dict({"prompt": ["p", "p"]}),
            peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0,
                                   target_modules="all-linear", task_type="CAUSAL_LM"))
        if trainer.accelerator.device.type != "cpu" or next(trainer.model.parameters()).device.type != "cpu":
            raise RuntimeError("Expected a CPU model")
        trainer.current_gradient_accumulation_steps = 1
        # Select the pilot's score-correction branch AFTER construction. No
        # inference server or vLLM engine is constructed by this example.
        trainer.use_vllm = trainer.vllm_importance_sampling_correction = True
        trainer.vllm_importance_sampling_mode = "token_truncate"
        trainer.vllm_importance_sampling_cap = 3
        yield trainer
