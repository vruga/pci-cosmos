"""LoRA SFT on Cosmos-Reason2-2B with PCI dataset — plain transformers+peft+trl."""
import argparse, json, os
import torch
from datasets import Dataset
from transformers import AutoModelForImageTextToText, AutoTokenizer, AutoProcessor, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig


SYSTEM_PROMPT = "You are a physical safety reasoning assistant. You analyze videos to predict physical consequences, assess risks, and identify intervention opportunities. Think step by step."

PCI_PROMPT = """Watch this video. Produce a Physical Consequence Imagination analysis:

1. CURRENT STATE: What is happening right now? Describe spatial relationships, velocities, surface conditions, and human attention/posture.
2. BRANCHING FUTURES (2-3 branches):
   - Branch A (most likely): What happens if nothing changes? Timeline, physics reasoning.
   - Branch B: What if a key variable changes?
   - Branch C (worst case): What cascade of failures is possible?
3. RISK ASSESSMENT: Probability estimate for each branch. Confidence level.
4. INTERVENTION WINDOW: Who can do what, by when, to alter the outcome?

Use <think> tags for your reasoning chain. Be specific about distances, speeds, forces, and timing."""


def load_dataset(jsonl_path, tokenizer, max_seq_length):
    texts = []
    with open(jsonl_path) as f:
        for line in f:
            rec = json.loads(line)
            msgs = rec["messages"]
            flat = []
            for m in msgs:
                content = m["content"]
                if isinstance(content, list):
                    text_parts = [c["text"] for c in content if c.get("type") == "text"]
                    flat.append({"role": m["role"], "content": " ".join(text_parts)})
                else:
                    flat.append({"role": m["role"], "content": content})
            text = tokenizer.apply_chat_template(flat, tokenize=False, add_generation_prompt=False)
            # Truncate if needed
            tokens = tokenizer(text, return_length=True)["length"]
            if tokens[0] <= max_seq_length:
                texts.append({"text": text})
    print(f"Loaded {len(texts)} examples within max_seq_length={max_seq_length}")
    return Dataset.from_list(texts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/home/sra/models/Cosmos-Reason2-2B")
    parser.add_argument("--dataset", default="data/train/pci_train.jsonl")
    parser.add_argument("--output", default="pci-adapter")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--max_seq_length", type=int, default=4096)
    parser.add_argument("--lora_r", type=int, default=16)
    args = parser.parse_args()

    print(f"Loading model {args.model} in 4-bit...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        dtype=torch.bfloat16,
    )
    # Only train language model layers, freeze vision encoder
    for name, param in model.named_parameters():
        if "visual" in name:
            param.requires_grad = False
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        modules_to_save=None,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset = load_dataset(args.dataset, tokenizer, args.max_seq_length)

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=SFTConfig(
            output_dir=args.output,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            bf16=True,
            fp16=False,
            logging_steps=1,
            save_strategy="epoch",
            warmup_ratio=0.1,
            lr_scheduler_type="cosine",
            dataset_text_field="text",
            packing=True,
            gradient_checkpointing=True,
            report_to="none",
        ),
    )

    print(f"Training on {len(dataset)} examples, {args.epochs} epochs...")
    trainer.train()
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"Adapter saved to {args.output}")


if __name__ == "__main__":
    main()
