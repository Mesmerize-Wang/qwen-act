"""
Stage 1: Fine-tune Qwen3-VL-4B-Instruct with QLoRA.

Purpose: Teach the VLM to understand drone camera images and produce
         coarse action plans given navigation instructions.

Input:  Qwen SFT JSONL data (from convert_dataset.py)
Output: LoRA adapter weights saved to output_dir (does NOT modify original model)

Usage:
    python scripts/train_stage1_qwen_lora.py \
        --model_path Qwen3-VL-4B-Instruct \
        --train_data dataset_tools/dataset_converted/qwen_sft_train.jsonl \
        --val_data dataset_tools/dataset_converted/qwen_sft_val.jsonl \
        --output_dir checkpoints/stage1_qwen_lora \
        --num_epochs 3 \
        --batch_size 2 \
        --gradient_accumulation_steps 8 \
        --lr 1e-4 \
        --lora_r 64 \
        --lora_alpha 16
"""

import argparse
import json
import os
import math
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="Qwen3-VL-4B-Instruct")
    parser.add_argument("--train_data", type=str, default="dataset_tools/dataset_converted/qwen_sft_train.jsonl")
    parser.add_argument("--val_data", type=str, default="dataset_tools/dataset_converted/qwen_sft_val.jsonl")
    parser.add_argument("--output_dir", type=str, default="checkpoints/stage1_qwen_lora")
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_image_tokens", type=int, default=256,
                        help="Max visual tokens per image (controls memory)")
    parser.add_argument("--wandb_project", type=str, default="qwen-act")
    parser.add_argument("--wandb_run_name", type=str, default="stage1-qwen-lora")
    parser.add_argument("--no_wandb", action="store_true", help="Disable wandb logging")
    return parser.parse_args()


class QwenSFTDataset(Dataset):
    """Dataset for Qwen3-VL SFT training from JSONL."""

    def __init__(self, jsonl_path, processor, max_length=512):
        self.samples = []
        with open(jsonl_path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))
        self.processor = processor
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        messages = sample["messages"]

        # Build text for the processor
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )

        # Collect images
        images = []
        for msg in messages:
            if isinstance(msg.get("content"), list):
                for item in msg["content"]:
                    if item.get("type") == "image":
                        img = Image.open(item["image"]).convert("RGB")
                        images.append(img)

        # Process
        if images:
            inputs = self.processor(
                text=[text],
                images=images,
                padding="max_length",
                max_length=self.max_length,
                truncation=True,
                return_tensors="pt",
            )
        else:
            inputs = self.processor(
                text=[text],
                padding="max_length",
                max_length=self.max_length,
                truncation=True,
                return_tensors="pt",
            )

        # Squeeze batch dim
        result = {k: v.squeeze(0) for k, v in inputs.items()}

        # Create labels (mask user/system tokens, only train on assistant response)
        input_ids = result["input_ids"]
        labels = input_ids.clone()

        # Find assistant response start: look for the last occurrence of assistant header
        # Simple approach: mask everything except assistant content
        # The assistant response is at the end, after the last assistant header token
        # For simplicity, we mask all tokens before the assistant response
        assistant_text = messages[-1]["content"]
        assistant_tokens = self.processor.tokenizer.encode(
            assistant_text, add_special_tokens=False
        )
        n_assistant = len(assistant_tokens)

        # Mask all except the last n_assistant tokens (+ eos)
        if n_assistant > 0:
            labels[:-n_assistant] = -100
        else:
            labels[:] = -100

        result["labels"] = labels
        return result


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    use_wandb = not args.no_wandb
    if use_wandb:
        import wandb
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            config=vars(args),
        )

    print("=== Stage 1: Qwen3-VL QLoRA Fine-tuning ===")
    print(f"Model: {args.model_path}")
    print(f"Output: {args.output_dir}")

    # Lazy imports (need transformers, peft, etc.)
    from transformers import (
        Qwen3VLForConditionalGeneration,
        AutoProcessor,
        BitsAndBytesConfig,
    )
    from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training

    # ---- Load model with 4-bit quantization ----
    print("Loading model with 4-bit quantization...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    processor = AutoProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        max_pixels=args.max_image_tokens * 28 * 28,  # Control image token count
        min_pixels=56 * 56,
    )

    # Prepare for k-bit training (enables input grads, casts norms, etc.)
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True
    )
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    # ---- Configure LoRA ----
    print(f"Applying LoRA: r={args.lora_r}, alpha={args.lora_alpha}")
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        task_type=TaskType.CAUSAL_LM,
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ---- Prepare datasets ----
    print("Loading datasets...")
    train_dataset = QwenSFTDataset(args.train_data, processor, args.max_length)
    val_dataset = QwenSFTDataset(args.val_data, processor, args.max_length)
    print(f"Train: {len(train_dataset)} samples, Val: {len(val_dataset)} samples")

    def collate_fn(batch):
        keys = batch[0].keys()
        collated = {}
        for k in keys:
            tensors = [b[k] for b in batch]
            collated[k] = torch.stack(tensors) if isinstance(tensors[0], torch.Tensor) else tensors
        return collated

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=2, pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=2, pin_memory=True,
    )

    # ---- Optimizer and scheduler ----
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )

    total_steps = len(train_loader) * args.num_epochs // args.gradient_accumulation_steps
    warmup_steps = int(total_steps * args.warmup_ratio)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ---- Training loop ----
    print(f"\nStarting training: {args.num_epochs} epochs, {total_steps} optimization steps")
    global_step = 0
    best_val_loss = float("inf")

    for epoch in range(args.num_epochs):
        # -- Train --
        model.train()
        epoch_loss = 0.0
        optimizer.zero_grad()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.num_epochs} [Train]")
        for step, batch in enumerate(pbar):
            # Move to device
            input_ids = batch["input_ids"].to(model.device)
            attention_mask = batch["attention_mask"].to(model.device)
            labels = batch["labels"].to(model.device)

            forward_kwargs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }

            # Add pixel values if present
            if "pixel_values" in batch:
                forward_kwargs["pixel_values"] = batch["pixel_values"].to(
                    model.device, dtype=torch.bfloat16
                )
            if "image_grid_thw" in batch:
                forward_kwargs["image_grid_thw"] = batch["image_grid_thw"].to(model.device)
            if "mm_token_type_ids" in batch:
                forward_kwargs["mm_token_type_ids"] = batch["mm_token_type_ids"].to(model.device)

            outputs = model(**forward_kwargs)
            loss = outputs.loss / args.gradient_accumulation_steps
            loss.backward()

            epoch_loss += loss.item() * args.gradient_accumulation_steps

            if (step + 1) % args.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % args.logging_steps == 0:
                    avg_loss = epoch_loss / (step + 1)
                    cur_lr = scheduler.get_last_lr()[0]
                    pbar.set_postfix(loss=f"{avg_loss:.4f}", lr=f"{cur_lr:.2e}")
                    if use_wandb:
                        wandb.log({
                            "train/loss": avg_loss,
                            "train/lr": cur_lr,
                            "train/epoch": epoch + 1,
                        }, step=global_step)

                if global_step % args.save_steps == 0:
                    save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                    model.save_pretrained(save_path)
                    print(f"\nSaved checkpoint to {save_path}")

        avg_train_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch+1} train loss: {avg_train_loss:.4f}")

        # -- Validate --
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{args.num_epochs} [Val]"):
                input_ids = batch["input_ids"].to(model.device)
                attention_mask = batch["attention_mask"].to(model.device)
                labels = batch["labels"].to(model.device)

                forward_kwargs = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels,
                }
                if "pixel_values" in batch:
                    forward_kwargs["pixel_values"] = batch["pixel_values"].to(
                        model.device, dtype=torch.bfloat16
                    )
                if "image_grid_thw" in batch:
                    forward_kwargs["image_grid_thw"] = batch["image_grid_thw"].to(model.device)
                if "mm_token_type_ids" in batch:
                    forward_kwargs["mm_token_type_ids"] = batch["mm_token_type_ids"].to(model.device)

                outputs = model(**forward_kwargs)
                val_loss += outputs.loss.item()

        avg_val_loss = val_loss / max(len(val_loader), 1)
        print(f"Epoch {epoch+1} val loss: {avg_val_loss:.4f}")

        if use_wandb:
            wandb.log({
                "epoch/train_loss": avg_train_loss,
                "epoch/val_loss": avg_val_loss,
                "epoch/index": epoch + 1,
            }, step=global_step)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_path = os.path.join(args.output_dir, "best")
            model.save_pretrained(best_path)
            processor.save_pretrained(best_path)
            print(f"New best model saved to {best_path} (val_loss={best_val_loss:.4f})")

    # Save final model
    final_path = os.path.join(args.output_dir, "final")
    model.save_pretrained(final_path)
    processor.save_pretrained(final_path)
    print(f"\nStage 1 training complete. Final model saved to {final_path}")

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
