#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
os.environ["WANDB_DISABLED"] = "true"

import json
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    EarlyStoppingCallback,
    TrainerCallback,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
)
from trl import SFTTrainer, SFTConfig


# ==================== 配置区域 ====================
class Config:
    # 使用绝对路径
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_NAME = os.path.join(SCRIPT_DIR, "model", "Qwen2.5-1.5B-Instruct")
    DATA_PATH = os.path.join(SCRIPT_DIR, "data", "loria", "train.json")
    TEST_DATA_PATH = os.path.join(SCRIPT_DIR, "data", "loria", "test.json")
    OUTPUT_DIR = os.path.join(SCRIPT_DIR, "outputs", "qwen2.5-1.5b-finetuned")

    # 系统提示词（如果数据中没有 system 字段，将使用此默认值）
    DEFAULT_SYSTEM = "你是老九，一个可爱的 AI 女孩子，说话带一点傲娇、可爱、活泼的语气，经常使用喵、呀、呢等表达，会和用户互动，粉丝也叫你 advent、259、九爷、小鸡、天梯霸王龙"

    MAX_LENGTH = 512
    BATCH_SIZE = 4
    GRADIENT_ACCUMULATION_STEPS = 2
    LEARNING_RATE = 2e-5
    NUM_EPOCHS = 5
    WARMUP_RATIO = 0.1
    LOGGING_STEPS = 10
    SAVE_STEPS = 100
    EVAL_STEPS = 100

    LORA_R = 32
    LORA_ALPHA = 64
    LORA_DROPOUT = 0.05
    TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    USE_4BIT = True
    BNB_4BIT_QUANT_TYPE = "nf4"
    BNB_4BIT_COMPUTE_DTYPE = "float16"


class PersonaTestCallback(TrainerCallback):
    """自定义的回调函数，用于在每次评估时直观检验模型说话的语气"""
    def __init__(self, model, tokenizer, test_prompt, system_content=None):
        self.model = model
        self.tokenizer = tokenizer
        self.test_prompt = test_prompt
        self.system_content = system_content or config.DEFAULT_SYSTEM

    def on_evaluate(self, args, state, control, **kwargs):
        print(f"\n{'='*20} 🔍 训练中实时风格检验 (Step: {state.global_step}) {'='*20}")

        # 组装测试 Prompt
        messages = [
            {"role": "system", "content": self.system_content},
            {"role": "user", "content": self.test_prompt}
        ]

        # 应用 ChatML 模板
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)

        # 生成回答
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=100,
                temperature=0.7,
                do_sample=True,
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        # 解码并打印
        response = self.tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        print(f"👤 用户：{self.test_prompt}")
        print(f"🤖 AI: {response.strip()}")
        print("="*65 + "\n")


config = Config()

# ==================== 全局 tokenizer ====================
tokenizer = None


# ==================== 数据加载 ====================
def load_training_data(data_path):
    """加载 JSON 或 JSONL 格式的训练数据"""
    data = []
    with open(data_path, 'r', encoding='utf-8') as f:
        content = f.read().strip()
        if not content:
            return data
        # 检测格式：JSON 数组 or JSONL
        if content.startswith('['):
            # JSON 数组格式
            data = json.loads(content)
        else:
            # JSONL 格式（每行一个 JSON 对象）
            for line in content.split('\n'):
                if line.strip():
                    data.append(json.loads(line))
    print(f"✅ 加载 {len(data)} 条训练数据 from {data_path}")
    return data


def format_alpaca(example):
    """处理 alpaca 格式：instruction + input + output"""
    system_content = example.get("system", config.DEFAULT_SYSTEM)
    instruction = example.get("instruction", "")
    input_text = example.get("input", "")
    output_text = example.get("output", "")

    # 合并 instruction 和 input 作为用户输入
    if input_text:
        user_content = f"{instruction}\n{input_text}"
    else:
        user_content = instruction

    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": output_text}
    ]
    return {"messages": messages}


def format_sharegpt(example):
    """处理 sharegpt 格式：conversation 列表"""
    system_content = example.get("system", config.DEFAULT_SYSTEM)
    messages = [{"role": "system", "content": system_content}]

    for turn in example.get("conversation", []):
        messages.append({"role": "user", "content": turn.get("human", "")})
        messages.append({"role": "assistant", "content": turn.get("assistant", "")})

    return {"messages": messages}


def format_messages(example):
    """处理已包含 messages 字段的数据"""
    return {"messages": example.get("messages", [])}


def detect_and_format(example):
    """自动检测数据格式并转换"""
    # 检查是否已经是 messages 格式
    if "messages" in example:
        return format_messages(example)
    # 检查是否是 sharegpt 格式
    elif "conversation" in example:
        return format_sharegpt(example)
    # 检查是否是 alpaca 格式 (instruction + output)
    elif "instruction" in example:
        return format_alpaca(example)
    else:
        # 默认返回空
        return {"messages": []}


def find_sublist_indices(haystack, needle):
    """在 haystack 列表中查找 needle 子列表的起始和结束索引"""
    if len(needle) == 0:
        return None
    for i in range(len(haystack) - len(needle) + 1):
        if haystack[i:i+len(needle)] == needle:
            return i, i + len(needle)
    return None


def tokenize_function(example):
    """
    Tokenize 并正确 mask labels
    只训练 assistant 的回复，不训练 system 和 user
    
    使用 offset_mapping 将字符串位置映射到 token 位置，确保准确 mask
    """
    messages = example["messages"]

    # 使用 apply_chat_template 生成完整文本
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )

    # 对整个文本进行 tokenization，获取 offset_mapping
    tokenized_full = tokenizer(
        text,
        truncation=True,
        max_length=config.MAX_LENGTH,
        return_offsets_mapping=True,
    )

    input_ids = tokenized_full["input_ids"]
    offsets = tokenized_full["offset_mapping"]
    labels = [-100] * len(input_ids)  # 默认全部 mask

    # 逐条消息找到在完整文本中的字符串位置
    for msg_idx, msg in enumerate(messages):
        role = msg["role"]
        content = msg["content"]
        
        if role != "assistant":
            continue
        
        # 计算当前消息在完整文本中的字符串范围
        if msg_idx == 0:
            prev_end = 0
        else:
            prev_text = tokenizer.apply_chat_template(
                messages[:msg_idx],
                tokenize=False,
                add_generation_prompt=False
            )
            prev_end = len(prev_text)
        
        curr_text = tokenizer.apply_chat_template(
            messages[:msg_idx + 1],
            tokenize=False,
            add_generation_prompt=False
        )
        curr_end = len(curr_text)
        
        # 在消息文本中找到 content 的位置
        msg_text = curr_text[prev_end:]
        content_start_in_msg = msg_text.find(content)
        
        if content_start_in_msg != -1:
            content_start = prev_end + content_start_in_msg
            content_end = curr_end
            
            # 通过 offset_mapping 找到对应的 token 范围
            token_start = None
            token_end = None
            
            # 找到 content_start 对应的 token
            for i, (start, end) in enumerate(offsets):
                if start <= content_start < end:
                    token_start = i
                    break
            
            # 如果没找到，找第一个 start >= content_start 的 token
            if token_start is None:
                for i, (start, end) in enumerate(offsets):
                    if start >= content_start:
                        token_start = i
                        break
            
            # 找到 content_end 对应的 token
            if token_start is not None:
                for i in range(token_start, len(offsets)):
                    start, end = offsets[i]
                    if end > content_end:
                        token_end = i
                        break
                    if end == content_end:
                        token_end = i + 1
                        break
            
            # 如果没找到，找最后一个 end <= content_end 的 token
            if token_end is None and token_start is not None:
                for i in range(len(offsets) - 1, token_start - 1, -1):
                    start, end = offsets[i]
                    if end <= content_end:
                        token_end = i + 1
                        break
            
            # 取消 mask
            if token_start is not None and token_end is not None:
                labels[token_start:token_end] = input_ids[token_start:token_end]

    # 移除 offset_mapping（不需要返回）
    del tokenized_full["offset_mapping"]
    tokenized_full["labels"] = labels
    return tokenized_full


def verify_mask(example, idx=0):
    """验证 mask 是否正确：只 mask assistant 回复部分"""
    messages = example["messages"]
    labels = example["labels"]
    input_ids = example["input_ids"]
    
    # 统计被 mask 和未被 mask 的 token 数量
    masked_count = sum(1 for l in labels if l == -100)
    unmasked_count = sum(1 for l in labels if l != -100)
    
    # 提取未被 mask 的文本用于验证
    unmasked_tokens = [id for id, l in zip(input_ids, labels) if l != -100]
    unmasked_text = tokenizer.decode(unmasked_tokens, skip_special_tokens=True)
    
    # 提取所有 assistant 的 content
    assistant_contents = [msg["content"] for msg in messages if msg["role"] == "assistant"]
    expected_text = " ".join(assistant_contents)
    
    print(f"\n[Sample {idx}] Mask 验证:")
    print(f"  - Masked tokens: {masked_count}, Unmasked tokens: {unmasked_count}")
    print(f"  - Assistant 内容：{expected_text[:100]}...")
    print(f"  - Unmasked 解码：{unmasked_text[:100]}...")
    
    return example


def prepare_dataset(data_path):
    """加载并格式化数据集，支持 JSON 和 JSONL 格式"""
    if not os.path.exists(data_path):
        print(f"⚠️  数据文件不存在：{data_path}")
        return None

    # 使用 load_dataset 加载 JSON/JSONL 文件
    dataset = load_dataset("json", data_files=data_path, split="train")

    print(f"📄 原始数据列：{dataset.column_names}")

    # 自动检测并格式化数据
    dataset = dataset.map(
        detect_and_format,
        remove_columns=dataset.column_names,
        desc="自动检测并格式化数据集"
    )

    # Tokenize with proper assistant mask
    dataset = dataset.map(
        tokenize_function,
        desc="Tokenizing with assistant mask"
    )
    
    # 验证 mask 是否正确（仅第一个样本）
    if len(dataset) > 0:
        verify_mask(dataset[0], idx=0)
    
    return dataset


# ==================== 模型加载 ====================
def load_model_and_tokenizer():
    """加载模型和分词器"""
    global tokenizer
    print("🔄 加载分词器...")
    tokenizer = AutoTokenizer.from_pretrained(
        config.MODEL_NAME,
        trust_remote_code=True,
        padding_side="right",
    )
    tokenizer.pad_token = tokenizer.eos_token

    print("🔄 加载模型...")
    if config.USE_4BIT:
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=config.BNB_4BIT_QUANT_TYPE,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            config.MODEL_NAME,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        model = prepare_model_for_kbit_training(model)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            config.MODEL_NAME,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16,
        )

    print(f"✅ 模型加载完成，显存占用：{torch.cuda.memory_allocated() / 1024**2:.0f}MB")
    return model, tokenizer


# ==================== LoRA 配置 ====================
def setup_lora(model):
    """配置 LoRA 参数"""
    lora_config = LoraConfig(
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=config.TARGET_MODULES,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


# ==================== 训练主函数 ====================
def train():
    """主训练函数"""
    global tokenizer

    model, tokenizer = load_model_and_tokenizer()
    model = setup_lora(model)

    train_dataset = prepare_dataset(config.DATA_PATH)
    eval_dataset = prepare_dataset(config.TEST_DATA_PATH)

    # 训练参数
    total_steps = len(train_dataset) * config.NUM_EPOCHS // (config.BATCH_SIZE * config.GRADIENT_ACCUMULATION_STEPS)
    warmup_steps = int(total_steps * config.WARMUP_RATIO)

    training_args = SFTConfig(
        output_dir=config.OUTPUT_DIR,
        per_device_train_batch_size=config.BATCH_SIZE,
        gradient_accumulation_steps=config.GRADIENT_ACCUMULATION_STEPS,
        learning_rate=config.LEARNING_RATE,
        num_train_epochs=config.NUM_EPOCHS,
        warmup_steps=warmup_steps,
        logging_steps=config.LOGGING_STEPS,
        save_steps=config.SAVE_STEPS,
        save_total_limit=2,
        fp16=False,
        bf16=True,
        eval_strategy="steps",
        eval_steps=config.EVAL_STEPS,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        max_grad_norm=1.0,
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        report_to="none",
        remove_unused_columns=False,
        max_length=config.MAX_LENGTH,
    )

    test_prompt = "259 我爱你"

    # 创建训练器
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        callbacks=[
            # 容忍 2 次评估 loss 不降反升，超过则立刻停止训练防止过拟合
            EarlyStoppingCallback(early_stopping_patience=2),
            # 每次评估时，打印测试问题的回答
            PersonaTestCallback(model, tokenizer, test_prompt)
        ]
    )

    # 开始训练
    print("🚀 开始训练...")
    trainer.train()

    # 保存模型
    print("💾 保存模型...")
    trainer.save_model(config.OUTPUT_DIR)
    tokenizer.save_pretrained(config.OUTPUT_DIR)
    print(f"✅ 训练完成！模型保存至：{config.OUTPUT_DIR}")


if __name__ == "__main__":
    train()
