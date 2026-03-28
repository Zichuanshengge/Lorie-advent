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
import sys
import gc
import torch

from qwen_tts import Qwen3TTSTokenizer
from utils import resolve_path

BATCH_INFER_NUM = 32

def run_prepare(device, tokenizer_model_path, input_jsonl, output_jsonl):
    """
    数据预处理脚本 - 提取 audio_codes
    
    Args:
        device: 运行设备 (cuda:0 / cpu)
        tokenizer_model_path: tokenizer 模型路径
        input_jsonl: 输入 jsonl 文件路径（包含 audio, text, speaker_id 字段）
        output_jsonl: 输出 jsonl 文件路径（包含 audio_codes）
    """
    print(f"⏳ 正在加载 Tokenizer: {tokenizer_model_path}...")
    tokenizer_12hz = Qwen3TTSTokenizer.from_pretrained(
        tokenizer_model_path,
        device_map=device,
    )

    print(f"📖 正在读取输入文件：{input_jsonl}")
    total_lines = open(input_jsonl, encoding='utf-8').readlines()
    total_lines = [json.loads(line.strip()) for line in total_lines]
    total_count = len(total_lines)
    print(f"✅ 共读取 {total_count} 条数据")

    # 获取 input_jsonl 所在目录，音频路径相对于 jsonl 所在目录的父目录（audio_process）
    input_jsonl_dir = os.path.dirname(os.path.abspath(input_jsonl))
    audio_base_dir = os.path.dirname(input_jsonl_dir)  # audio_process 目录
    tts_model_dir = os.path.dirname(os.path.abspath(__file__))  # tts_model 目录
    print(f"📂 jsonl 目录：{input_jsonl_dir}")
    print(f"📂 音频基础目录：{audio_base_dir}")
    print(f"📂 tts_model 目录：{tts_model_dir}")

    final_lines = []
    batch_lines = []
    batch_audios = []

    print(f"🔄 开始提取 codec codes...")

    for idx, line in enumerate(total_lines):
        # 将相对路径转换为绝对路径
        audio_path = line['audio']
        if not os.path.isabs(audio_path):
            # 移除开头的 ./
            if audio_path.startswith('./'):
                audio_path = audio_path[2:]
            # 相对于 audio_base_dir 目录（因为 jsonl 在 audio_process/jsonl/ 下）
            audio_path = os.path.normpath(os.path.join(audio_base_dir, audio_path))
        line['audio'] = audio_path
        
        if line.get('ref_audio'):
            ref_path = line['ref_audio']
            if not os.path.isabs(ref_path):
                if ref_path.startswith('./'):
                    ref_path = ref_path[2:]
                ref_path = os.path.normpath(os.path.join(audio_base_dir, ref_path))
            line['ref_audio'] = ref_path

        batch_lines.append(line)
        batch_audios.append(line['audio'])

        if len(batch_lines) >= BATCH_INFER_NUM:
            print(f"  处理批次：{idx - BATCH_INFER_NUM + 1}-{idx}/{total_count}")
            enc_res = tokenizer_12hz.encode(batch_audios)
            for code, item in zip(enc_res.audio_codes, batch_lines):
                item['audio_codes'] = code.cpu().tolist()
                final_lines.append(item)
            batch_lines.clear()
            batch_audios.clear()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # 处理剩余数据
    if len(batch_audios) > 0:
        print(f"  处理剩余批次：{total_count - len(batch_audios)}-{total_count}/{total_count}")
        enc_res = tokenizer_12hz.encode(batch_audios)
        for code, item in zip(enc_res.audio_codes, batch_lines):
            item['audio_codes'] = code.cpu().tolist()
            final_lines.append(item)
        batch_lines.clear()
        batch_audios.clear()

    print(f"💾 正在保存结果到：{output_jsonl}")
    with open(output_jsonl, 'w', encoding='utf-8') as f:
        for line in final_lines:
            f.write(json.dumps(line, ensure_ascii=False) + '\n')

    print(f"✅ 完成！共处理 {len(final_lines)} 条数据")
    
    # 清理内存
    del tokenizer_12hz
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0", help="运行设备")
    parser.add_argument("--tokenizer_model_path", type=str, default=None, help="Tokenizer 模型路径")
    parser.add_argument("--input_jsonl", type=str, required=True, help="输入 jsonl 文件")
    parser.add_argument("--output_jsonl", type=str, required=True, help="输出 jsonl 文件")
    args = parser.parse_args()

    # 使用 resolve_path 解析 tokenizer 路径（相对于 tts_model 目录）
    if args.tokenizer_model_path is None:
        args.tokenizer_model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model/Qwen3-TTS-Tokenizer-12Hz")
    elif not os.path.isabs(args.tokenizer_model_path):
        args.tokenizer_model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.tokenizer_model_path)

    run_prepare(args.device, args.tokenizer_model_path, args.input_jsonl, args.output_jsonl)
