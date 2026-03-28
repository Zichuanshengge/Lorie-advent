# Qwen3-TTS 微调项目（基于 EasyFinetuning）

## 项目结构

```
tts_model/
├── model/                          # 预训练模型目录
│   ├── Qwen3-TTS-12Hz-0.6B-Base   # 基础模型
│   └── Qwen3-TTS-Tokenizer-12Hz   # Tokenizer
├── audio_process/
│   └── jsonl/                      # 数据文件目录
│       ├── train_clean.jsonl      # ASR 纠错后的干净数据
│       └── train_codec.jsonl      # 提取 codec 后的数据
├── output/                         # 训练输出目录
│   ├── checkpoint-epoch-1/        # 检查点
│   └── final_adapter/             # 最终适配器
├── prepare_data.py                 # 数据预处理（codec 提取）
├── dataset.py                      # 数据集定义
├── train.py                        # 训练脚本
├── inference.py                    # 推理脚本
└── utils.py                        # 工具函数
```

## 使用流程

### 1. 数据准备（ASR 部分）

首先需要使用你的 ASR 流程生成 `train_clean.jsonl`，格式如下：

```jsonl
{"audio": "path/to/audio.wav", "text": "对应的文本", "speaker_id": "说话人名称"}
```

**注意**：`audio` 路径可以是相对路径（相对于项目根目录）。

### 2. 提取 Codec Codes

```bash
cd D:\desktop\ai_259\model_fine_tuning\tts_model

# 使用 GPU 提取
python prepare_data.py \
    --device cuda:0 \
    --tokenizer_model_path ./model/Qwen3-TTS-Tokenizer-12Hz \
    --input_jsonl ./audio_process/jsonl/train_simplified.jsonl \
    --output_jsonl ./audio_process/jsonl/train_codec.jsonl
```

### 3. 开始训练

```bash
python train.py \
    --experiment_name my_experiment \
    --init_model_path ./model/Qwen3-TTS-12Hz-0.6B-Base \
    --output_model_path ./output \
    --train_jsonl ./audio_process/jsonl/train_codec.jsonl \
    --speaker_name laojiu \
    --batch_size 2 \
    --lr 1e-7 \
    --num_epochs 5 \
    --gradient_accumulation_steps 4
```

**多说话人训练**：
```bash
python train.py \
    --speaker_name "speaker1,speaker2,speaker3" \
    ...
```

### 4. 推理测试

```bash
python inference.py \
    --model_path output/best_checkpoint \
    --base_model_path ./model/Qwen3-TTS-12Hz-0.6B-Base \
    --text "你好，这是使用 LoRA 微调后的语音测试" \
    --speaker laojiu \
    --ref_audio ./audio_process/sliced_segments/laojiu_0002.wav \
    --output test_output.wav
```

## 训练参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--experiment_name` | - | 实验名称（输出目录名） |
| `--init_model_path` | Qwen3-TTS-12Hz-0.6B-Base | 基础模型路径 |
| `--output_model_path` | ./output | 输出目录 |
| `--train_jsonl` | - | 训练数据路径 |
| `--speaker_name` | speaker_test | 说话人名称（支持多说话人） |
| `--batch_size` | 2 | 批次大小 |
| `--lr` | 1e-7 | 学习率 |
| `--num_epochs` | 2 | 训练轮数 |
| `--gradient_accumulation_steps` | 4 | 梯度累积步数 |

## 注意事项

1. **显存要求**：
   - 0.6B 模型：建议至少 16GB 显存
   - 可使用 `--batch_size 1` 和增加 `--gradient_accumulation_steps` 来降低显存需求

2. **数据格式**：
   - 音频采样率必须是 24000Hz
   - 文本需要是已经过 ASR 纠错的干净文本

3. **多说话人支持**：
   - 训练时会自动为每个说话人分配唯一的 speaker_id
   - 推理时指定对应的说话人名称即可

## 基于 EasyFinetuning

本项目代码基于阿里巴巴 Qwen 团队的 [Qwen3-TTS-EasyFinetuning](https://github.com/QwenLM/Qwen3-TTS-EasyFinetuning) 项目。
