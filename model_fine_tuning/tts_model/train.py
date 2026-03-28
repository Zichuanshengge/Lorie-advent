# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import argparse
import json
import os
import shutil
import gc
import io
import numpy as np
import matplotlib.pyplot as plt

import torch
from accelerate import Accelerator
from dataset import TTSDataset
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
from safetensors.torch import save_file
from torch.optim import AdamW
from torch.utils.data import DataLoader, random_split
from transformers import AutoConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel

target_speaker_embedding = None
speaker_embeddings = {}  # Dict[speaker_id_str, Tensor] for multi-speaker

# Setup args manually for dataset processing
class DummyArgs:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

def format_train_progress(epoch, step, loss):
    return {"type": "train_progress", "epoch": epoch, "step": step, "loss": float(loss)}

class EarlyStopping:
    """早停机制，用于防止过拟合"""
    def __init__(self, patience=3, min_delta=0.001, mode='min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0

    def __call__(self, score, epoch):
        """
        返回：(early_stop, is_best)
        - early_stop: 是否触发早停
        - is_best: 当前是否是最佳模型
        """
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            return False, True  # 不是早停，是最佳模型

        if self.mode == 'min':
            # 验证损失越小越好
            improved = score < self.best_score - self.min_delta
        else:
            # 验证指标越大越好
            improved = score > self.best_score + self.min_delta

        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
            return False, True  # 不是早停，是最佳模型
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True, False  # 触发早停
            return False, False  # 继续训练，不是最佳模型

def compute_validation_loss(model, val_dataloader, accelerator, args):
    """计算验证集损失"""
    model.eval()
    total_val_loss = 0.0
    num_batches = 0
    
    unwrap_model = accelerator.unwrap_model(model)
    
    with torch.no_grad():
        for batch in val_dataloader:
            input_ids = batch['input_ids'].to(model.device)
            codec_ids = batch['codec_ids'].to(model.device)
            ref_mels_list = batch['ref_mels']
            text_embedding_mask = batch['text_embedding_mask'].to(model.device)
            codec_embedding_mask = batch['codec_embedding_mask'].to(model.device)
            attention_mask = batch['attention_mask'].to(model.device)
            codec_0_labels = batch['codec_0_labels'].to(model.device)
            codec_mask = batch['codec_mask'].to(model.device)

            with accelerator.autocast():
                # Compute speaker embeddings
                per_sample_embeddings = []
                batch_speaker_ids = batch['speaker_ids']
                for b_idx, ref_mel in enumerate(ref_mels_list):
                    emb = unwrap_model.speaker_encoder(ref_mel.to(model.device).to(unwrap_model.dtype)).detach()
                    per_sample_embeddings.append(emb)

                speaker_embedding = torch.cat(per_sample_embeddings, dim=0)

                input_text_ids = input_ids[:, :, 0]
                input_codec_ids = input_ids[:, :, 1]

                input_text_embedding = unwrap_model.talker.text_projection(
                    unwrap_model.talker.get_text_embeddings()(input_text_ids)
                ) * text_embedding_mask
                input_codec_embedding = unwrap_model.talker.model.codec_embedding(input_codec_ids) * codec_embedding_mask
                input_codec_embedding[:, 6, :] = speaker_embedding

                input_embeddings = input_text_embedding + input_codec_embedding

                for i in range(1, 16):
                    codec_i_embedding = unwrap_model.talker.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i])
                    codec_i_embedding = codec_i_embedding * codec_mask.unsqueeze(-1)
                    input_embeddings = input_embeddings + codec_i_embedding

                outputs = unwrap_model.talker(
                    inputs_embeds=input_embeddings[:, :-1, :],
                    attention_mask=attention_mask[:, :-1],
                    labels=codec_0_labels[:, 1:],
                    output_hidden_states=True
                )

                # 直接使用主损失进行训练
                val_loss = outputs.loss

            total_val_loss += val_loss.item()
            num_batches += 1
    
    model.train()
    return total_val_loss / num_batches if num_batches > 0 else float('inf')

def plot_spectrogram_to_numpy(spectrogram):
    """
    spectrogram: (time, freq) or (freq, time)
    Returns: numpy array HWC
    """
    if spectrogram.shape[0] > spectrogram.shape[1] and spectrogram.shape[1] == 128:
        # Likely (time, freq), transpose to (freq, time)
        spectrogram = spectrogram.T
        
    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(spectrogram, aspect="auto", origin="lower", interpolation="none")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    
    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    
    from PIL import Image
    image = Image.open(buf).convert("RGB")
    return np.array(image)

def run_train(
    experiment_name,
    init_model_path,
    output_model_path,
    train_jsonl,
    speaker_name="speaker_test",
    batch_size=2,
    lr=1e-7,
    num_epochs=2,
    gradient_accumulation_steps=4,
    resume_from_checkpoint="latest",
    stop_event=None,
    use_experimental_speedup=False,
    # LoRA 相关参数
    use_lora=True,
    lora_r=8,
    lora_alpha=32,
    lora_dropout=0.1,
    lora_target_modules=None,
    # 早停相关参数
    use_early_stopping=True,
    early_stopping_patience=3,
    early_stopping_min_delta=0.001,
    val_split_ratio=0.1
):
    global target_speaker_embedding, speaker_embeddings
    speaker_embeddings = {}  # Reset for each training run
    try:
        args = DummyArgs(
            init_model_path=init_model_path,
            output_model_path=output_model_path,
            train_jsonl=train_jsonl,
            speaker_name=speaker_name,
            batch_size=batch_size,
            lr=lr,
            num_epochs=num_epochs,
            gradient_accumulation_steps=gradient_accumulation_steps,
            resume_from_checkpoint=resume_from_checkpoint,
            use_experimental_speedup=use_experimental_speedup,
            use_lora=use_lora,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            lora_target_modules=lora_target_modules,
            use_early_stopping=use_early_stopping,
            early_stopping_patience=early_stopping_patience,
            early_stopping_min_delta=early_stopping_min_delta,
            val_split_ratio=val_split_ratio,
        )
        
        # Use project root logs directory
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        logs_base = os.path.join(root_dir, "logs")
        os.makedirs(logs_base, exist_ok=True)

        accelerator = Accelerator(
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            mixed_precision="bf16",
            log_with="tensorboard",
            project_dir=logs_base,
        )
        accelerator.init_trackers(project_name=experiment_name)

        MODEL_PATH = args.init_model_path

        # 加载模型，不使用 Flash Attention（需要单独安装）
        qwen3tts = Qwen3TTSModel.from_pretrained(
            MODEL_PATH,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",  # 使用 PyTorch 内置的 scaled dot-product attention
        )
        config = AutoConfig.from_pretrained(MODEL_PATH)

        # LoRA 配置
        if args.use_lora:
            accelerator.print("=== Using LoRA for fine-tuning ===")
            if args.lora_target_modules is None:
                # 默认针对 talker 模型的关键模块应用 LoRA
                args.lora_target_modules = [
                    "q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"
                ]

            lora_config = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                target_modules=args.lora_target_modules,
                bias="none",
                task_type=None,  # 不指定 task_type，让 PEFT 自动推断
            )

            # 准备模型用于 LoRA 训练
            qwen3tts.model = prepare_model_for_kbit_training(qwen3tts.model)
            qwen3tts.model = get_peft_model(qwen3tts.model, lora_config)
            qwen3tts.model.print_trainable_parameters()
            
            # 检查是否有可训练参数
            trainable_params = sum(p.numel() for p in qwen3tts.model.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in qwen3tts.model.parameters())
            accelerator.print(f"Trainable params: {trainable_params} / {total_params} ({100 * trainable_params / total_params:.2f}%)")
            
            # 检查 talker 模型的梯度状态
            accelerator.print("=== Checking model gradient status ===")
            for name, param in qwen3tts.model.named_parameters():
                if "talker" in name and "weight" in name:
                    accelerator.print(f"{name}: requires_grad={param.requires_grad}")
                    break  # 只打印第一个
        else:
            accelerator.print("=== Using full fine-tuning ===")

        # Parse speaker_names: support comma-separated string or list
        if isinstance(args.speaker_name, str):
            speaker_names = [s.strip() for s in args.speaker_name.split(',') if s.strip()]
        elif isinstance(args.speaker_name, list):
            speaker_names = args.speaker_name
        else:
            speaker_names = [str(args.speaker_name)]
        
        if not speaker_names:
            speaker_names = ["speaker_test"]
        
        # Build spk_id_map: assign unique indices starting at 3000
        spk_id_map = {}
        for idx, name in enumerate(speaker_names):
            spk_id_map[name] = 3000 + idx
        
        accelerator.print(f"Multi-speaker mode: {len(speaker_names)} speakers")
        for name, sid in spk_id_map.items():
            accelerator.print(f"  Speaker '{name}' -> spk_id {sid}")

        # Use first speaker as default for backward compatibility
        default_speaker = speaker_names[0]

        train_data = open(args.train_jsonl).readlines()
        train_data = [json.loads(line) for line in train_data]

        # 划分训练集和验证集
        val_dataset = None
        if args.use_early_stopping and len(train_data) > 10:
            val_size = max(1, int(len(train_data) * args.val_split_ratio))
            train_size = len(train_data) - val_size
            train_data_list, val_data_list = random_split(
                train_data,
                [train_size, val_size],
                generator=torch.Generator().manual_seed(42)
            )
            train_data = train_data_list
            val_data = val_data_list
            accelerator.print(f"=== Split dataset: {len(train_data)} train, {len(val_data)} validation ===")

            # 创建验证集 dataset
            val_dataset = TTSDataset(val_data, qwen3tts.processor, config, default_speaker=default_speaker)

        dataset = TTSDataset(train_data, qwen3tts.processor, config, default_speaker=default_speaker)
        
        if getattr(args, 'use_experimental_speedup', False):
            train_dataloader = DataLoader(
                dataset,
                batch_size=args.batch_size,
                shuffle=True,
                collate_fn=dataset.collate_fn,
                num_workers=4,
                pin_memory=True,
                prefetch_factor=2
            )
            # 验证集 dataloader
            if val_dataset is not None:
                val_dataloader = DataLoader(
                    val_dataset,
                    batch_size=args.batch_size,
                    shuffle=False,
                    collate_fn=dataset.collate_fn,
                    num_workers=4,
                    pin_memory=True
                )
        else:
            train_dataloader = DataLoader(
                dataset,
                batch_size=args.batch_size,
                shuffle=True,
                collate_fn=dataset.collate_fn
            )
            # 验证集 dataloader
            if val_dataset is not None:
                val_dataloader = DataLoader(
                    val_dataset,
                    batch_size=args.batch_size,
                    shuffle=False,
                    collate_fn=dataset.collate_fn
                )

        optimizer = AdamW(qwen3tts.model.parameters(), lr=args.lr, weight_decay=0.01)

        # Dummy lr_scheduler for compatibility with the provided snippet
        class DummyLRScheduler:
            def step(self):
                pass
        lr_scheduler = DummyLRScheduler()

        # 准备早停机制
        early_stopper = None
        if args.use_early_stopping and val_dataset is not None:
            early_stopper = EarlyStopping(
                patience=args.early_stopping_patience,
                min_delta=args.early_stopping_min_delta,
                mode='min'
            )
            accelerator.print(f"=== Early Stopping enabled: patience={args.early_stopping_patience}, min_delta={args.early_stopping_min_delta} ===")
        
        # 准备验证集 dataloader
        if val_dataset is not None:
            val_dataloader = accelerator.prepare(val_dataloader)

        model, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
            qwen3tts.model, optimizer, train_dataloader, lr_scheduler
        )

        starting_epoch = 0
        resume_step = None 
        
        if args.resume_from_checkpoint:
            if args.resume_from_checkpoint.lower() == "latest":
                if os.path.exists(args.output_model_path):
                    # Look for directories like checkpoint-epoch-X or accelerate-epoch-X
                    dirs = [d for d in os.listdir(args.output_model_path) if (d.startswith("checkpoint-epoch-") or d.startswith("accelerate-epoch-"))]
                    if len(dirs) > 0:
                        # Prioritize checkpoint-epoch as it's the new standard
                        dirs.sort(key=lambda x: int(x.split("-")[-1]))
                        args.resume_from_checkpoint = os.path.join(args.output_model_path, dirs[-1])
                    else:
                        args.resume_from_checkpoint = None
                else:
                    args.resume_from_checkpoint = None

            if args.resume_from_checkpoint is not None and os.path.exists(args.resume_from_checkpoint):
                # Determine where the actual accelerate state is
                accel_path = args.resume_from_checkpoint
                if os.path.exists(os.path.join(args.resume_from_checkpoint, "accelerate_state")):
                    accel_path = os.path.join(args.resume_from_checkpoint, "accelerate_state")
                
                accelerator.print(f"Resumed from state: {accel_path}")
                accelerator.load_state(accel_path)
                
                try:
                    # Folder names are expected to end in -{epoch}
                    # Use os.path.basename to correctly handle paths with different separators
                    starting_epoch = int(os.path.basename(args.resume_from_checkpoint.rstrip("/\\")).split("-")[-1]) + 1
                    accelerator.print(f"Starting from epoch: {starting_epoch}")
                except Exception as e:
                    accelerator.print(f"Could not parse epoch from {args.resume_from_checkpoint}: {e}")

        global_step = starting_epoch * len(train_dataloader)
        accelerator.print(f"Dataset size: {len(dataset)}")
        accelerator.print(f"Dataloader length: {len(train_dataloader)}")
        accelerator.print(f"Global step starts at: {global_step}")
        
        yield format_train_progress(starting_epoch, "Starting Training...", 0.0)

        for epoch in range(starting_epoch, args.num_epochs):
            model.train()
            for step, batch in enumerate(train_dataloader):
                # Check for thread halt interrupt safely
                if stop_event and stop_event.is_set():
                    yield {"type": "progress", "progress": 1.0, "desc": "Training user-aborted."}
                    accelerator.end_training()
                    return

                # Skip steps if resuming
                if resume_step is not None and step < resume_step:
                    if step % 100 == 0:
                        yield format_train_progress(epoch, f"Skipping {step}/{resume_step}...", 0.0)
                    continue

                with accelerator.accumulate(model):
                    input_ids = batch['input_ids'].to(model.device)
                    codec_ids = batch['codec_ids'].to(model.device)
                    ref_mels_list = batch['ref_mels']  # list of (1, time, 128) tensors
                    text_embedding_mask = batch['text_embedding_mask'].to(model.device)
                    codec_embedding_mask = batch['codec_embedding_mask'].to(model.device)
                    attention_mask = batch['attention_mask'].to(model.device)
                    codec_0_labels = batch['codec_0_labels'].to(model.device)
                    codec_mask = batch['codec_mask'].to(model.device)

                    with accelerator.autocast():
                        unwrap_model = accelerator.unwrap_model(model)

                        # Compute speaker embeddings per-sample to avoid padding artifacts
                        per_sample_embeddings = []
                        batch_speaker_ids = batch['speaker_ids']
                        for b_idx, ref_mel in enumerate(ref_mels_list):
                            emb = unwrap_model.speaker_encoder(ref_mel.to(model.device).to(unwrap_model.dtype)).detach()
                            per_sample_embeddings.append(emb)  # (1, dim)

                            sid = batch_speaker_ids[b_idx]
                            if sid not in speaker_embeddings:
                                speaker_embeddings[sid] = emb[0].cpu()
                                accelerator.print(f"Captured embedding for speaker '{sid}'")

                        speaker_embedding = torch.cat(per_sample_embeddings, dim=0)  # (batch, dim)

                        # Backward compatibility: also set target_speaker_embedding
                        if target_speaker_embedding is None:
                            target_speaker_embedding = speaker_embedding.cpu()

                        input_text_ids = input_ids[:, :, 0]
                        input_codec_ids = input_ids[:, :, 1]

                        input_text_embedding = unwrap_model.talker.text_projection(
                            unwrap_model.talker.get_text_embeddings()(input_text_ids)
                        ) * text_embedding_mask
                        input_codec_embedding = unwrap_model.talker.model.codec_embedding(input_codec_ids) * codec_embedding_mask
                        input_codec_embedding[:, 6, :] = speaker_embedding

                        input_embeddings = input_text_embedding + input_codec_embedding

                        for i in range(1, 16):
                            codec_i_embedding = unwrap_model.talker.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i])
                            codec_i_embedding = codec_i_embedding * codec_mask.unsqueeze(-1)
                            input_embeddings = input_embeddings + codec_i_embedding

                        outputs = unwrap_model.talker(
                            inputs_embeds=input_embeddings[:, :-1, :],
                            attention_mask=attention_mask[:, :-1],
                            labels=codec_0_labels[:, 1:],
                            output_hidden_states=True
                        )

                        # 直接使用主损失进行训练
                        # 注意：LoRA 模式下 sub_talker 可能不兼容，因此只使用主损失
                        loss = outputs.loss

                    accelerator.backward(loss)

                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(model.parameters(), 1.0)

                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()

                global_step += 1

                if step % 10 == 0:
                    yield format_train_progress(epoch, step, loss.item())
                    # Log more detailed metrics
                    accelerator.log({
                        "loss": loss.item(),
                        "talker_loss": outputs.loss.item(),
                        "lr": optimizer.param_groups[0]['lr']
                    }, step=global_step)

                # Log Mel-spectrogram periodically (e.g., every 500 steps)
                if step % 500 == 0:
                    if accelerator.is_main_process:
                        try:
                            # ref_mels_list is a list of (1, time, 128) tensors
                            mel_vis = plot_spectrogram_to_numpy(ref_mels_list[0][0].detach().cpu().float().numpy())
                            tb_tracker = accelerator.get_tracker("tensorboard")
                            tb_tracker.tracker.add_image("ref_mel", mel_vis, global_step, dataformats='HWC')
                        except Exception as e:
                            accelerator.print(f"Error logging Mel to Tensorboard: {e}")

            # 每个 epoch 结束后进行验证和早停检查
            is_best_epoch = False
            if early_stopper is not None and val_dataloader is not None:
                accelerator.print(f"=== Running validation at epoch {epoch} ===")
                val_loss = compute_validation_loss(model, val_dataloader, accelerator, args)
                accelerator.print(f"=== Validation loss: {val_loss:.4f} ===")
                accelerator.log({"val_loss": val_loss}, step=global_step)

                # 检查是否需要早停，以及是否是最佳模型
                early_stop, is_best_epoch = early_stopper(val_loss, epoch)
                
                if is_best_epoch:
                    accelerator.print(f"=== New best model at epoch {epoch} with val_loss: {val_loss:.4f} ===")
                
                if early_stop:
                    accelerator.print(f"=== Early stopping triggered at epoch {epoch} (best epoch was {early_stopper.best_epoch}) ===")
                    yield {"type": "progress", "progress": 1.0, "desc": f"Early stopping at epoch {epoch}, best epoch: {early_stopper.best_epoch}"}
                    # 早停后跳出训练循环，最佳模型已经保存
                    break

                yield format_train_progress(epoch, f"Val Loss: {val_loss:.4f}", val_loss)
            else:
                # 没有验证集时，每个 epoch 都视为最佳
                is_best_epoch = True

            # 只在最佳 epoch 保存 checkpoint
            if is_best_epoch:
                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    yield format_train_progress(epoch, "Saving Best Checkpoint", 0.0)

                    # 删除之前的最佳模型目录
                    best_output_dir = os.path.join(args.output_model_path, "best_checkpoint")
                    if os.path.exists(best_output_dir):
                        shutil.rmtree(best_output_dir)
                    
                    output_dir = best_output_dir
                    os.makedirs(output_dir, exist_ok=True)

                    # 1. Save accelerator state (optimizer, etc.) into a subfolder
                    accel_state_dir = os.path.join(output_dir, "accelerate_state")
                    os.makedirs(accel_state_dir, exist_ok=True)
                    accelerator.save_state(accel_state_dir)

                    # 2. Copy base model files (configs, processor)
                    shutil.copytree(MODEL_PATH, output_dir, dirs_exist_ok=True)

                    input_config_file = os.path.join(MODEL_PATH, "config.json")
                    output_config_file = os.path.join(output_dir, "config.json")
                    with open(input_config_file, 'r', encoding='utf-8') as f:
                        config_dict = json.load(f)
                    config_dict["tts_model_type"] = "custom_voice"
                    config_dict["best_epoch"] = epoch
                    talker_config = config_dict.get("talker_config", {})

                    # Write all speaker IDs to config
                    talker_config["spk_id"] = spk_id_map
                    talker_config["spk_is_dialect"] = {name: False for name in spk_id_map}

                    config_dict["talker_config"] = talker_config

                    with open(output_config_file, 'w', encoding='utf-8') as f:
                        json.dump(config_dict, f, indent=2, ensure_ascii=False)

                    unwrapped_model = accelerator.unwrap_model(model)

                    # LoRA 模型保存
                    if args.use_lora:
                        # 保存 LoRA 适配器
                        lora_output_dir = os.path.join(output_dir, "lora_adapter")
                        os.makedirs(lora_output_dir, exist_ok=True)
                        unwrapped_model.save_pretrained(lora_output_dir)
                        accelerator.print(f"Saved LoRA adapter to {lora_output_dir}")

                        # 保存 LoRA 模型的完整 state_dict（用于恢复训练）
                        state_dict = {k: v.detach().to("cpu") for k, v in unwrapped_model.state_dict().items()}
                        
                        # 处理 speaker embeddings
                        drop_prefix = "speaker_encoder"
                        keys_to_drop = [k for k in state_dict.keys() if k.startswith(drop_prefix)]
                        for k in keys_to_drop:
                            del state_dict[k]

                        # Ensure speaker embeddings are available
                        if not speaker_embeddings and target_speaker_embedding is None:
                            accelerator.print("Warning: no speaker embeddings were captured during training steps.")

                        weight = state_dict.get('base_model.model.talker.model.codec_embedding.weight', None)
                        if weight is None:
                            weight = state_dict.get('talker.model.codec_embedding.weight', None)

                        # Write all speaker embeddings to their respective indices
                        if speaker_embeddings:
                            for spk_name, spk_idx in spk_id_map.items():
                                if spk_name in speaker_embeddings:
                                    emb = speaker_embeddings[spk_name]
                                    if 'base_model.model.talker.model.codec_embedding.weight' in state_dict:
                                        state_dict['base_model.model.talker.model.codec_embedding.weight'][spk_idx] = emb.detach().to(weight.device).to(weight.dtype)
                                    else:
                                        state_dict['talker.model.codec_embedding.weight'][spk_idx] = emb.detach().to(weight.device).to(weight.dtype)
                                    accelerator.print(f"Saved embedding for speaker '{spk_name}' at index {spk_idx}")
                                else:
                                    accelerator.print(f"Warning: no embedding captured for speaker '{spk_name}'")
                        elif target_speaker_embedding is not None:
                            # Fallback: single speaker mode
                            if 'base_model.model.talker.model.codec_embedding.weight' in state_dict:
                                state_dict['base_model.model.talker.model.codec_embedding.weight'][3000] = target_speaker_embedding[0].detach().to(weight.device).to(weight.dtype)
                            else:
                                state_dict['talker.model.codec_embedding.weight'][3000] = target_speaker_embedding[0].detach().to(weight.device).to(weight.dtype)

                        save_path = os.path.join(output_dir, "model.safetensors")
                        save_file(state_dict, save_path)
                        accelerator.print(f"Saved LoRA model state to {save_path}")

                        # 保存训练信息
                        train_info = {
                            "best_epoch": epoch,
                            "best_val_loss": float(early_stopper.best_score) if early_stopper else None,
                            "use_lora": True,
                            "lora_r": args.lora_r,
                            "lora_alpha": args.lora_alpha,
                            "merged_model": False  # 训练中的 checkpoint 不是合并后的模型
                        }
                    else:
                        # 全量微调模式：保存完整模型
                        state_dict = {k: v.detach().to("cpu") for k, v in unwrapped_model.state_dict().items()}

                        drop_prefix = "speaker_encoder"
                        keys_to_drop = [k for k in state_dict.keys() if k.startswith(drop_prefix)]
                        for k in keys_to_drop:
                            del state_dict[k]

                        # Ensure speaker embeddings are available
                        if not speaker_embeddings and target_speaker_embedding is None:
                            accelerator.print("Warning: no speaker embeddings were captured during training steps.")

                        weight = state_dict['talker.model.codec_embedding.weight']

                        # Write all speaker embeddings to their respective indices
                        if speaker_embeddings:
                            for spk_name, spk_idx in spk_id_map.items():
                                if spk_name in speaker_embeddings:
                                    emb = speaker_embeddings[spk_name]
                                    state_dict['talker.model.codec_embedding.weight'][spk_idx] = emb.detach().to(weight.device).to(weight.dtype)
                                    accelerator.print(f"Saved embedding for speaker '{spk_name}' at index {spk_idx}")
                                else:
                                    accelerator.print(f"Warning: no embedding captured for speaker '{spk_name}'")
                        elif target_speaker_embedding is not None:
                            # Fallback: single speaker mode
                            state_dict['talker.model.codec_embedding.weight'][3000] = target_speaker_embedding[0].detach().to(weight.device).to(weight.dtype)

                        save_path = os.path.join(output_dir, "model.safetensors")
                        save_file(state_dict, save_path)
                        
                        # 保存训练信息
                        train_info = {
                            "best_epoch": epoch,
                            "best_val_loss": float(early_stopper.best_score) if early_stopper else None,
                            "use_lora": False
                        }
                    
                    # 保存训练信息到 JSON
                    with open(os.path.join(output_dir, "train_info.json"), 'w', encoding='utf-8') as f:
                        json.dump(train_info, f, indent=2, ensure_ascii=False)
                    accelerator.print(f"Saved best checkpoint to {output_dir}")

        # 训练结束后，如果是 LoRA 模式，合并权重并保存
        if args.use_lora:
            accelerator.print("=== Training completed. Merging LoRA weights... ===")
            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                best_output_dir = os.path.join(args.output_model_path, "best_checkpoint")
                lora_adapter_path = os.path.join(best_output_dir, "lora_adapter")
                
                if os.path.exists(lora_adapter_path):
                    # 重新加载 LoRA 模型用于合并
                    from peft import PeftModel
                    
                    # 加载基础模型
                    base_model = Qwen3TTSModel.from_pretrained(
                        MODEL_PATH,
                        torch_dtype=torch.bfloat16,
                        attn_implementation="sdpa",
                        local_files_only=True,
                    )
                    
                    # 应用 LoRA 适配器
                    base_model.model = PeftModel.from_pretrained(base_model.model, lora_adapter_path)
                    
                    # 合并权重
                    merged_model = base_model.model.merge_and_unload()
                    
                    # 保存合并后的完整模型权重
                    merged_state_dict = {}
                    for k, v in merged_model.state_dict().items():
                        new_key = k.replace('base_model.model.', '')
                        merged_state_dict[new_key] = v.detach().to("cpu")
                    
                    # 处理 speaker embeddings
                    drop_prefix = "speaker_encoder"
                    keys_to_drop = [k for k in merged_state_dict.keys() if k.startswith(drop_prefix)]
                    for k in keys_to_drop:
                        del merged_state_dict[k]
                    
                    # 更新 speaker embeddings
                    weight = merged_state_dict.get('talker.model.codec_embedding.weight', None)
                    if weight is not None and speaker_embeddings:
                        for spk_name, spk_idx in spk_id_map.items():
                            if spk_name in speaker_embeddings:
                                emb = speaker_embeddings[spk_name]
                                merged_state_dict['talker.model.codec_embedding.weight'][spk_idx] = emb.detach().to(weight.device).to(weight.dtype)
                    
                    # 保存合并后的模型
                    save_path = os.path.join(best_output_dir, "model.safetensors")
                    save_file(merged_state_dict, save_path)
                    accelerator.print(f"Saved merged model to {save_path}")
                    
                    # 更新 train_info.json
                    train_info_path = os.path.join(best_output_dir, "train_info.json")
                    if os.path.exists(train_info_path):
                        with open(train_info_path, 'r', encoding='utf-8') as f:
                            train_info = json.load(f)
                        train_info["merged_model"] = True
                        with open(train_info_path, 'w', encoding='utf-8') as f:
                            json.dump(train_info, f, indent=2, ensure_ascii=False)
                    
                    accelerator.print("=== LoRA weights merged successfully ===")
                    
                    # 清理内存
                    del base_model, merged_model
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

        accelerator.end_training()
        yield {"type": "progress", "progress": 1.0, "desc": "Training completed."}
        yield {"type": "done", "msg": "Training saved successfully."}
        
    except Exception as e:
        yield {"type": "error", "msg": f"Unhandled exception in training: {str(e)}"}
    finally:
        if 'qwen3tts' in locals():
            del qwen3tts
        if 'model' in locals():
            del model
        if 'accelerator' in locals():
            accelerator.free_memory()
            del accelerator
        if 'optimizer' in locals():
            del optimizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment_name", type=str, required=True, help="实验名称")
    parser.add_argument("--init_model_path", type=str, required=True, help="基础模型路径")
    parser.add_argument("--output_model_path", type=str, required=True, help="输出模型路径")
    parser.add_argument("--train_jsonl", type=str, required=True, help="训练数据 jsonl 文件")
    parser.add_argument("--speaker_name", type=str, default="laojiu", help="说话人名称")
    parser.add_argument("--batch_size", type=int, default=2, help="批次大小")
    parser.add_argument("--lr", type=float, default=1e-7, help="学习率")
    parser.add_argument("--num_epochs", type=int, default=2, help="训练轮数")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4, help="梯度累积步数")
    parser.add_argument("--resume_from_checkpoint", type=str, default="latest", help="恢复检查点")
    parser.add_argument("--use_experimental_speedup", action="store_true", help="使用实验性加速")
    # LoRA 参数
    parser.add_argument("--use_lora", action="store_true", default=True, help="使用 LoRA 进行微调")
    parser.add_argument("--lora_r", type=int, default=8, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA dropout")
    parser.add_argument("--lora_target_modules", type=str, nargs='+', default=None, help="LoRA 目标模块")
    # 早停参数
    parser.add_argument("--use_early_stopping", action="store_true", default=True, help="使用早停机制")
    parser.add_argument("--early_stopping_patience", type=int, default=3, help="早停耐心值")
    parser.add_argument("--early_stopping_min_delta", type=float, default=0.001, help="早停最小改善值")
    parser.add_argument("--val_split_ratio", type=float, default=0.1, help="验证集划分比例")
    args = parser.parse_args()

    # 运行训练
    for item in run_train(
        experiment_name=args.experiment_name,
        init_model_path=args.init_model_path,
        output_model_path=args.output_model_path,
        train_jsonl=args.train_jsonl,
        speaker_name=args.speaker_name,
        batch_size=args.batch_size,
        lr=args.lr,
        num_epochs=args.num_epochs,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        resume_from_checkpoint=args.resume_from_checkpoint,
        use_experimental_speedup=args.use_experimental_speedup,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target_modules=args.lora_target_modules,
        use_early_stopping=args.use_early_stopping,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
        val_split_ratio=args.val_split_ratio
    ):
        if isinstance(item, dict):
            msg_type = item.get("type", "")
            if msg_type == "train_progress":
                epoch = item.get("epoch", 0)
                step = item.get("step", 0)
                loss = item.get("loss", 0.0)
                print(f"Epoch {epoch} | Step {step} | Loss: {loss:.4f}")
            elif msg_type == "done":
                print(f"✅ {item.get('msg', '完成')}")
            elif msg_type == "error":
                print(f"❌ {item.get('msg', '错误')}")
        elif isinstance(item, str):
            print(item)
