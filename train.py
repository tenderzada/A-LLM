from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn, Tensor
from torch.optim import AdamW
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from torch.nn.parallel import DataParallel
from tqdm import tqdm

from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from .model import ALlamaForCausalLM
from .data_loader import get_gsm8k_loader


def extract_first_number(text: str) -> Optional[str]:
    m = re.search(r"-?\d+(?:\.\d+)?", text or "")
    return m.group(0) if m else None


def is_output_close_to_answer(generated: str, answer: str) -> bool:
    g = extract_first_number(generated)
    a = extract_first_number(answer)
    if g is None or a is None:
        return False
    try:
        return math.isclose(float(g), float(a), rel_tol=1e-3, abs_tol=1e-3)
    except Exception:
        return g == a


def force_plan(batch_size: int, k: int, max_layers: int, device: torch.device) -> Tensor:
    # Activate first k layers for all samples
    plan = torch.zeros((batch_size, max_layers), device=device)
    if k > 0:
        plan[:, : min(k, max_layers)] = 1.0
    return plan


@torch.no_grad()
def find_cheapest_correct_config(
    model: ALlamaForCausalLM,
    batch: Dict[str, Tensor],
    max_layers: int,
    tokenizer,
    device: torch.device,
) -> Tensor:
    model.eval()
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    batch_size = input_ids.size(0)

    # Default to max_layers if none works
    targets = torch.full((batch_size,), max_layers, dtype=torch.long, device=device)

    for k in range(1, max_layers + 1):
        # Get the actual device from the model
        try:
            model_device = next(model.backbone.get_input_embeddings().parameters()).device
        except:
            model_device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        plan = force_plan(batch_size, k, max_layers, model_device)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, execution_plan_override=plan)
        logits = outputs["logits"]
        pred_ids = logits[:, -1:, :].argmax(dim=-1)
        decoded = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        for i, (pred, ans) in enumerate(zip(decoded, batch["raw_answer"])):
            if targets[i].item() <= max_layers:
                # Already found a cheaper or equal plan, skip
                continue
            if is_output_close_to_answer(pred, ans):
                targets[i] = k
    # Replace any still-unset values with max_layers
    targets[targets > max_layers] = max_layers
    return targets


def setup_lora(model: ALlamaForCausalLM) -> ALlamaForCausalLM:
    # Prepare for k-bit training if quantized
    model.backbone = prepare_model_for_kbit_training(model.backbone)

    # Only LoRA-adapt the backbone attention/MLP projections; keep predictor fully trainable
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        task_type="CAUSAL_LM",
    )
    model.backbone = get_peft_model(model.backbone, lora_config)

    # Freeze all backbone base weights except LoRA adapters
    for name, param in model.backbone.named_parameters():
        if "lora_" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    # Ensure predictor is trainable
    for p in model.predictor.parameters():
        p.requires_grad = True

    return model


def evaluate(model: ALlamaForCausalLM, dataloader: DataLoader, tokenizer, device: torch.device) -> Dict[str, float]:
    model.eval()
    results: Dict[str, float] = {}

    max_layers = model.num_adaptive_layers

    # Fixed budgets: k = 1..max_layers
    for k in [max(1, int(max_layers * r)) for r in [0.25, 0.5, 0.75, 1.0]]:
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch.get("attention_mask")
                if attention_mask is not None:
                    attention_mask = attention_mask.to(device)
                plan = force_plan(input_ids.size(0), k, max_layers, device)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, execution_plan_override=plan)
                logits = outputs["logits"]
                pred_ids = logits[:, -1:, :].argmax(dim=-1)
                decoded = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
                for d, ans in zip(decoded, batch["raw_answer"]):
                    if is_output_close_to_answer(d, ans):
                        correct += 1
                    total += 1
        results[f"fixed_k={k}"] = correct / max(1, total)

    # Adaptive mode
    correct = 0
    total = 0
    avg_effort = 0.0
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs["logits"]
            plan = outputs["execution_plan"]
            pred_ids = logits[:, -1:, :].argmax(dim=-1)
            decoded = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
            for d, ans, p in zip(decoded, batch["raw_answer"], plan.sum(dim=1).tolist()):
                if is_output_close_to_answer(d, ans):
                    correct += 1
                total += 1
                avg_effort += float(p) / len(dataloader)
    results["adaptive_acc"] = correct / max(1, total)
    results["adaptive_avg_layers"] = avg_effort

    return results


def setup_logging(experiment_name: str) -> str:
    """设置实验日志记录"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = f"experiments/{experiment_name}_{timestamp}"
    os.makedirs(log_dir, exist_ok=True)
    
    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(f"{log_dir}/training.log"),
            logging.StreamHandler()
        ]
    )
    
    return log_dir


def save_config(config: dict, log_dir: str):
    """保存实验配置"""
    with open(f"{log_dir}/config.json", "w") as f:
        json.dump(config, f, indent=2)


def main():
    # 实验配置
    experiment_name = "a_llm_gsm8k"
    model_name = "/mnt/data/TinyLlama-1.1B-Chat-v1.0"  # 你的本地路径
    batch_size = 4  # 增加批次大小
    num_epochs = 3  # 增加训练轮数
    lr = 1e-4
    weight_decay = 0.01
    warmup_ratio = 0.03
    grad_clip = 1.0
    lambda_effort = 0.5
    eval_every = 100  # 每100步评估一次
    save_every = 500  # 每500步保存一次模型
    
    # 多GPU设置
    use_multi_gpu = torch.cuda.device_count() > 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 设置日志
    log_dir = setup_logging(experiment_name)
    config = {
        "model_name": model_name,
        "batch_size": batch_size,
        "num_epochs": num_epochs,
        "lr": lr,
        "weight_decay": weight_decay,
        "warmup_ratio": warmup_ratio,
        "grad_clip": grad_clip,
        "lambda_effort": lambda_effort,
        "use_multi_gpu": use_multi_gpu,
        "num_gpus": torch.cuda.device_count(),
    }
    save_config(config, log_dir)
    
    logging.info(f"Starting experiment: {experiment_name}")
    logging.info(f"Using device: {device}")
    logging.info(f"Multi-GPU enabled: {use_multi_gpu}")
    if use_multi_gpu:
        logging.info(f"Available GPUs: {torch.cuda.device_count()}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_loader = get_gsm8k_loader(split="train", batch_size=batch_size, shuffle=True, tokenizer_name_or_path=model_name)
    val_loader = get_gsm8k_loader(split="test", batch_size=batch_size, shuffle=False, tokenizer_name_or_path=model_name)

    model = ALlamaForCausalLM(model_name=model_name, num_fixed_layers=8, num_adaptive_layers=8, use_4bit=True)
    model = setup_lora(model)
    
    # 多GPU设置（对于量化模型，建议使用更大的批次大小而不是DataParallel）
    if use_multi_gpu:
        logging.info(f"Multi-GPU detected: {torch.cuda.device_count()} GPUs")
        # 对于量化模型，增加批次大小比使用DataParallel更稳定
        batch_size = batch_size * 2  # 适度增加批次大小
        logging.info(f"Increased batch size for multi-GPU: {batch_size}")
        
        # 重新创建数据加载器
        train_loader = get_gsm8k_loader(split="train", batch_size=batch_size, shuffle=True, tokenizer_name_or_path=model_name)
        val_loader = get_gsm8k_loader(split="test", batch_size=batch_size, shuffle=False, tokenizer_name_or_path=model_name)

    # Optimizer over trainable params only (LoRA adapters + predictor)
    optim_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(optim_params, lr=lr, weight_decay=weight_decay)

    total_steps = num_epochs * math.ceil(len(train_loader))
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * warmup_ratio),
        num_training_steps=total_steps,
    )

    ce_loss = nn.CrossEntropyLoss(ignore_index=-100)

    step = 0
    best_val_acc = 0.0
    training_stats = []
    
    for epoch in range(num_epochs):
        model.train()
        epoch_start_time = time.time()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        
        for batch_idx, batch in enumerate(pbar):
            # Get the actual device from the model
            try:
                model_device = next(model.backbone.get_input_embeddings().parameters()).device
            except:
                model_device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
            input_ids = batch["input_ids"].to(model_device)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(model_device)
            labels = batch.get("labels")
            if labels is not None:
                labels = labels.to(model_device)

            # 1) 最省力目标：为每个样本找到 k_min
            k_min = find_cheapest_correct_config(
                model=model,
                batch=batch,
                max_layers=model.num_adaptive_layers,
                tokenizer=tokenizer,
                device=model_device,
            )

            # 2) 正常前向（自适应）
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs["logits"]
            plan = outputs["execution_plan"]  # [B, L]

            # 3) 损失
            if labels is not None:
                # Ensure logits and labels have the same sequence length
                min_seq_len = min(logits.size(1), labels.size(1))
                logits = logits[:, :min_seq_len, :]
                labels = labels[:, :min_seq_len]
                
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                
                L_task = ce_loss(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            else:
                L_task = torch.tensor(0.0, device=device)

            predicted_effort = plan.sum(dim=1)
            L_effort = F.l1_loss(predicted_effort, k_min.float())

            total_loss = L_task + lambda_effort * L_effort

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            if grad_clip is not None:
                clip_grad_norm_(optim_params, grad_clip)
            optimizer.step()
            scheduler.step()

            step += 1
            
            # 记录训练统计
            stats = {
                "step": step,
                "epoch": epoch,
                "loss": total_loss.item(),
                "L_task": L_task.item(),
                "L_effort": L_effort.item(),
                "k_min_avg": k_min.float().mean().item(),
                "lr": scheduler.get_last_lr()[0],
            }
            training_stats.append(stats)
            
            pbar.set_postfix({
                "loss": f"{total_loss.item():.4f}",
                "L_task": f"{L_task.item():.4f}",
                "L_effort": f"{L_effort.item():.4f}",
                "k_min": f"{k_min.float().mean().item():.2f}",
            })
            
            # 定期评估
            if step % eval_every == 0:
                logging.info(f"Step {step}: Evaluating...")
                eval_results = evaluate(model, val_loader, tokenizer, device)
                logging.info(f"Step {step} eval results: {eval_results}")
                
                # 保存最佳模型
                if eval_results["adaptive_acc"] > best_val_acc:
                    best_val_acc = eval_results["adaptive_acc"]
                    torch.save(model.state_dict(), f"{log_dir}/best_model.pt")
                    logging.info(f"New best model saved with accuracy: {best_val_acc:.4f}")
            
            # 定期保存检查点
            if step % save_every == 0:
                torch.save({
                    'step': step,
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'training_stats': training_stats,
                }, f"{log_dir}/checkpoint_step_{step}.pt")
                logging.info(f"Checkpoint saved at step {step}")

        # Epoch 评估
        epoch_time = time.time() - epoch_start_time
        results = evaluate(model, val_loader, tokenizer, device)
        
        logging.info(f"Epoch {epoch} completed in {epoch_time:.2f}s")
        logging.info(f"Epoch {epoch} eval results: {results}")
        
        # 保存epoch统计
        epoch_stats = {
            "epoch": epoch,
            "epoch_time": epoch_time,
            "eval_results": results,
        }
        training_stats.append(epoch_stats)
        
        # 保存最终模型
        torch.save(model.state_dict(), f"{log_dir}/final_model_epoch_{epoch}.pt")
    
    # 训练完成
    logging.info("Training completed!")
    logging.info(f"Best validation accuracy: {best_val_acc:.4f}")
    
    # 保存最终统计
    with open(f"{log_dir}/training_stats.json", "w") as f:
        json.dump(training_stats, f, indent=2)
    
    logging.info(f"All logs and models saved to: {log_dir}")


if __name__ == "__main__":
    main()
