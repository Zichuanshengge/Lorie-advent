# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0

import argparse
import os
import time
import json
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel
from peft import PeftModel

@torch.no_grad()
def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="output/best_checkpoint", help="微调模型路径（基础模型或包含 lora_adapter 的目录）")
    parser.add_argument("--base_model_path", type=str, default=None, help="基础模型路径（如果使用 LoRA 微调，需要指定基础模型路径）")
    parser.add_argument("--text", type=str, default="你好，这是使用微调后的 Qwen3-TTS 模型合成的语音", help="要合成的文本")
    parser.add_argument("--speaker", type=str, default="laojiu", help="训练时使用的说话人名称")
    parser.add_argument("--ref_audio", type=str, default=None, help="参考音频文件路径（用于提取说话人音色）")
    parser.add_argument("--output", type=str, default="output.wav", help="输出音频文件路径")
    parser.add_argument("--device", type=str, default="cuda:0", help="GPU 设备")
    args = parser.parse_args()

    # 将相对路径转换为绝对路径
    if not os.path.isabs(args.model_path):
        args.model_path = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), args.model_path))

    # 如果 ref_audio 是相对路径，也转换为绝对路径
    if args.ref_audio and not os.path.isabs(args.ref_audio):
        args.ref_audio = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), args.ref_audio))

    # 检测是否是 LoRA 模型
    lora_adapter_path = os.path.join(args.model_path, "lora_adapter")
    is_lora_model = os.path.exists(lora_adapter_path)
    
    # 检查是否有合并后的模型
    model_safetensors_path = os.path.join(args.model_path, "model.safetensors")
    has_merged_model = os.path.exists(model_safetensors_path)
    
    # 检查 train_info.json
    train_info = {}
    train_info_path = os.path.join(args.model_path, "train_info.json")
    if os.path.exists(train_info_path):
        with open(train_info_path, 'r', encoding='utf-8') as f:
            train_info = json.load(f)
    is_merged_model = train_info.get("merged_model", False) or has_merged_model

    # 从微调模型的 config.json 读取配置
    finetune_config = None
    config_path = os.path.join(args.model_path, "config.json")
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            finetune_config = json.load(f)

    # 处理 base_model_path 路径
    if args.base_model_path:
        # 将相对路径转换为绝对路径
        if not os.path.isabs(args.base_model_path):
            args.base_model_path = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), args.base_model_path))
        # 验证路径是否存在
        if not os.path.exists(args.base_model_path):
            raise FileNotFoundError(f"基础模型路径不存在：{args.base_model_path}")

    # 如果是 LoRA 模型但没有指定 base_model_path，尝试自动检测
    if is_lora_model and args.base_model_path is None:
        # 尝试从上一级目录找 base model
        parent_dir = os.path.dirname(args.model_path)
        possible_base_paths = [
            os.path.join(parent_dir, "base_model"),
            os.path.join(parent_dir, "../model/Qwen3-TTS-12Hz-0.6B-Base"),
        ]
        for base_path in possible_base_paths:
            if os.path.exists(base_path) and os.path.exists(os.path.join(base_path, "config.json")):
                args.base_model_path = base_path
                break

    print(f"正在从 {args.model_path} 加载模型到 {args.device}...")
    if is_lora_model:
        print(f"检测到 LoRA 适配器：{lora_adapter_path}")
        if args.base_model_path:
            print(f"基础模型路径：{args.base_model_path}")
    
    start_time = time.time()
    
    if is_merged_model:
        # 优先使用合并后的模型（不需要 base_model_path）
        print("检测到合并后的模型，直接加载...")
        tts = Qwen3TTSModel.from_pretrained(
            args.model_path,
            device_map=args.device,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        print("合并模型加载完成")
    elif is_lora_model and args.base_model_path:
        # LoRA 模式：先加载基础模型，再应用 LoRA 适配器
        print("正在加载基础模型...")
        base_tts = Qwen3TTSModel.from_pretrained(
            args.base_model_path,
            device_map=args.device,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        print("正在应用 LoRA 适配器...")
        base_tts.model = PeftModel.from_pretrained(base_tts.model, lora_adapter_path)
        base_tts.model = base_tts.model.merge_and_unload()  # 合并 LoRA 权重到基础模型
        print("LoRA 适配器已合并")
        
        # 手动更新配置为微调配置
        if finetune_config:
            print("正在更新模型配置...")
            base_tts.config.tts_model_type = "custom_voice"
            if "talker_config" in finetune_config:
                base_tts.config.talker_config = finetune_config["talker_config"]
            if "tokenizer_type" in finetune_config:
                base_tts.config.tokenizer_type = finetune_config["tokenizer_type"]
            if "tts_model_size" in finetune_config:
                base_tts.config.tts_model_size = finetune_config["tts_model_size"]
            print("模型配置已更新为 custom_voice 类型")
        
        tts = base_tts
    else:
        # 全量微调模式：直接加载
        tts = Qwen3TTSModel.from_pretrained(
            args.model_path,
            device_map=args.device,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        )

    print(f"模型加载完成，耗时 {time.time() - start_time:.2f} 秒")

    # 从 config.json 读取说话人信息
    if finetune_config:
        talker_config = finetune_config.get("talker_config", {})
        spk_id_map = talker_config.get("spk_id", {})

        # 如果指定的 speaker 不在 spk_id_map 中，尝试使用第一个说话人
        if args.speaker not in spk_id_map and spk_id_map:
            print(f"⚠️  说话人 '{args.speaker}' 未在模型中找到，使用默认说话人")
            available_speakers = list(spk_id_map.keys())
            if available_speakers:
                args.speaker = available_speakers[0]
                print(f"   可用说话人：{available_speakers}")
                print(f"   已切换到：'{args.speaker}'")

    # 如果没有提供参考音频，尝试使用默认的参考音频
    if not args.ref_audio:
        # 尝试在训练数据目录中找第一个音频文件
        default_ref_audio_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audio_process", "sliced_segments")
        if os.path.exists(default_ref_audio_dir):
            audio_files = [f for f in os.listdir(default_ref_audio_dir) if f.endswith('.wav')]
            if audio_files:
                args.ref_audio = os.path.join(default_ref_audio_dir, sorted(audio_files)[0])
                print(f"⚠️  未提供参考音频，使用默认参考音频：{args.ref_audio}")
            else:
                print("❌ 未提供参考音频，且找不到默认参考音频文件")
                print("   请使用 --ref_audio 参数指定一个参考音频文件")
                return
        else:
            print("❌ 未提供参考音频，且找不到默认参考音频目录")
            print("   请使用 --ref_audio 参数指定一个参考音频文件")
            return

    print(f"正在合成文本：'{args.text}'...")
    start_time = time.time()

    # 构建参数字典
    generate_kwargs = {
        "text": args.text,
        "speaker": args.speaker,
    }
    if args.ref_audio:
        generate_kwargs["ref_audio"] = args.ref_audio

    wavs, sr = tts.generate_custom_voice(**generate_kwargs)
    print(f"合成完成，耗时 {time.time() - start_time:.2f} 秒")

    sf.write(args.output, wavs[0], sr)
    print(f"音频已保存至：{args.output}")


if __name__ == "__main__":
    run()
