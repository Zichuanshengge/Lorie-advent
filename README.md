# 老九 AI 助手

基于 Qwen2.5-1.5B 和 Qwen3-TTS 的 CSGO 战术助手，支持战术问答（RAG 增强）和可爱风格的语音合成。

## ✨ 功能特性

- 🎯 **CSGO 战术问答** - 基于 RAG 的战术知识库，支持 Dust2、Mirage、Inferno 等地图战术查询
- 🎤 **语音合成** - 使用 Qwen3-TTS 模型，将回答合成为可爱的女声语音
- 💬 **日常聊天** - 支持日常对话，傲娇可爱的说话风格
- 🎮 **战术分析** - 专业的 CSGO2 战术分析师，提供详细的战术建议和道具配合

## 📁 项目结构

```
ai_259/
├── conversation_demo.py      # 主程序 - 老九 AI 助手
├── model_fine_tuning/
│   ├── tts_model/            # TTS 微调模块
│   │   ├── train.py          # TTS 模型训练脚本
│   │   ├── inference.py      # TTS 模型推理脚本
│   │   ├── dataset.py        # TTS 数据集
│   │   ├── prepare_data.py   # 数据预处理
│   │   └── utils.py          # 工具函数
│   └── txt_model/            # 文本模型微调模块
│       ├── train.py          # 文本模型训练脚本
│       └── inference.py      # 文本模型推理脚本
├── RAG/
│   ├── src/
│   │   ├── rag_pipeline.py   # RAG 主流程
│   │   ├── embedding_client.py  # Embedding API 客户端
│   │   ├── vector_store.py   # 向量数据库
│   │   └── llm_client.py     # LLM API 客户端
│   └── data/                 # RAG 数据目录
└── tmp/                      # 临时文件目录
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 模型准备

本项目使用的模型均从 [ModelScope](https://modelscope.cn/) 下载：

**文本生成模型：**
- 基础模型：`Qwen2.5-1.5B-Instruct`
- 微调模型：基于基础模型进行 LoRA 微调

**语音合成模型：**
- 基础模型：`Qwen3-TTS-12Hz-0.6B-Base`
- 微调模型：基于基础模型进行 LoRA 微调

将下载的模型放置在以下目录：
```
model_fine_tuning/txt_model/model/Qwen2.5-1.5B-Instruct/
model_fine_tuning/tts_model/model/Qwen3-TTS-12Hz-0.6B-Base/
```

### 3. 配置 API Key

RAG 模块使用智谱 AI 的 Embedding 和 LLM 服务，需要配置 API Key：

在项目根目录创建 `.env` 文件：
```bash
ZHIPU_API_KEY=your_api_key_here
ZHIPU_EMBEDDING_MODEL=embedding-2
ZHIPU_LLM_MODEL=glm-4
```

### 4. 运行程序

```bash
python conversation_demo.py
```

启动后可以与老九 AI 进行对话：
- 输入战术问题（如"Dust2 的 B 点怎么打？"）获取战术建议
- 输入日常问题（如"你在干什么"）进行聊天
- 输入 `quit` 退出程序
- 输入 `clear` 清空对话历史

## 📝 使用说明

### 战术问答

支持以下类型的战术查询：

| 问题类型 | 示例 |
|---------|------|
| 地图战术 | "Dust2 的 B 点怎么打？" |
| 道具配合 | "Mirage A 点进攻需要什么烟？" |
| 转点战术 | "Dust2 怎么快速转 B？" |
| 防守策略 | "Mirage 怎么守 B 点？" |

### 日常聊天

老九 AI 使用傲娇可爱的语气与你互动，支持多轮对话上下文。

## 🔧 高级配置

### 训练自己的模型

**文本模型微调：**
```bash
cd model_fine_tuning/txt_model
python train.py
```

**TTS 模型微调：**
```bash
cd model_fine_tuning/tts_model
python train.py --train_jsonl path/to/data.jsonl
```

### 模型合并

如果使用 LoRA 微调，推理时会自动合并 LoRA 权重到基础模型。

## ⚙️ 配置说明

### conversation_demo.py 配置

主要配置项在 `Config` 类中：

| 配置项 | 说明 | 默认值 |
|-------|------|--------|
| `BASE_LLM_PATH` | 基础 LLM 模型路径 | `./model_fine_tuning/txt_model/model/Qwen2.5-1.5B-Instruct` |
| `LORA_PATH` | LoRA 微调模型路径 | `./model_fine_tuning/txt_model/outputs/qwen2.5-1.5b-finetuned` |
| `BEST_CHECKPOINT_PATH` | TTS 微调模型路径 | `./model_fine_tuning/tts_model/output/best_checkpoint` |
| `BASE_TTS_PATH` | 基础 TTS 模型路径 | `./model_fine_tuning/tts_model/model/Qwen3-TTS-12Hz-0.6B-Base` |
| `REF_AUDIO_PATHS` | 参考音频路径列表 | - |
| `SYSTEM_PROMPT` | 系统提示词 | - |

## 📋 依赖说明

主要依赖库：

| 库 | 用途 |
|---|------|
| torch | 深度学习框架 |
| transformers | HuggingFace 模型库 |
| peft | LoRA 微调 |
| librosa, soundfile | 音频处理 |
| chromadb | 向量数据库 |
| zhipuai | 智谱 AI SDK |
| pygame | 音频播放 |

## 📄 许可证

本项目代码遵循 Apache 2.0 许可证。

## 🙏 致谢

- [Qwen](https://github.com/QwenLM/Qwen) - 通义千问大语言模型
- [ModelScope](https://modelscope.cn/) - 模型开放平台
- [智谱 AI](https://open.bigmodel.cn/) - Embedding 和 LLM 服务
