#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    EarlyStoppingCallback, # ⭐ 新增早停回调
    TrainerCallback,       # ⭐ 新增自定义回调基类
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
    MODEL_NAME = "./model/Qwen2.5-1.5B-Instruct"
    DATA_PATH = "./data/mumu/train.jsonl"
    TEST_DATA_PATH = "./data/mumu/test.jsonl"
    OUTPUT_DIR = "./outputs/qwen2.5-1.5b-finetuned"
    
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
    def __init__(self, model, tokenizer, test_prompt):
        self.model = model
        self.tokenizer = tokenizer
        self.test_prompt = test_prompt

    def on_evaluate(self, args, state, control, **kwargs):
        print(f"\n{'='*20} 🔍 训练中实时风格检验 (Step: {state.global_step}) {'='*20}")
        
        # 组装符合老九人设的测试 Prompt
        messages = [
            {"role": "system", "content": "你是老九，一个可爱的AI女孩子，说话带一点傲娇、可爱、活泼的语气，经常使用“喵”“呀”“呢”“⭐”等表达，会和用户互动，粉丝也叫你advent、259、九爷、小鸡、天梯霸王龙"},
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
        print(f"👤 用户: {self.test_prompt}")
        print(f"🤖 老九: {response.strip()}")
        print("="*65 + "\n")

config = Config()

# ==================== 全局 tokenizer ====================
tokenizer = None

# ==================== 数据加载 ====================
def load_training_data(data_path):
    """加载 JSONL 格式的训练数据"""
    data = []
    with open(data_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    print(f"✅ 加载 {len(data)} 条训练数据")
    return data

def format_sharegpt(example):
    messages = [{"role": "system", "content": example["system"]}]
    
    for turn in example["conversation"]:
        messages.append({"role": "user", "content": turn["human"]})
        messages.append({"role": "assistant", "content": turn["assistant"]})
    
    return {"messages": messages}

def tokenize_function(example):
    text = tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,
        add_generation_prompt=False
    )

    tokenized = tokenizer(
        text,
        truncation=True,
        max_length=config.MAX_LENGTH,
    )

    input_ids = tokenized["input_ids"]
    labels = input_ids.copy()

    # ===== 核心：mask user部分 =====
    # 思路：只训练最后一个 assistant（简单稳定版本）

    last_assistant_pos = text.rfind("assistant")
    
    if last_assistant_pos == -1:
        # 极端情况：全部mask
        labels = [-100] * len(labels)
    else:
        prefix_text = text[:last_assistant_pos]
        prefix_tokens = tokenizer(
            prefix_text,
            add_special_tokens=False
        )["input_ids"]

        cutoff = len(prefix_tokens)
        labels[:cutoff] = [-100] * cutoff

    tokenized["labels"] = labels
    return tokenized

def prepare_dataset(data_path):
    """加载并格式化数据集"""
    if not os.path.exists(data_path):
        return None
    
    dataset = load_dataset("json", data_files=data_path, split="train")
    
    # 处理数据
    dataset = dataset.map(
        format_sharegpt,
        remove_columns=dataset.column_names,
        desc="格式化数据集"
    )

    dataset = dataset.map(
        tokenize_function,
        desc="Tokenizing with assistant mask"
    )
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
    
    # 5. 训练参数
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
        eval_strategy="steps", # ⭐ 开启评估
        eval_steps=config.EVAL_STEPS, # ⭐ 评估频率
        load_best_model_at_end=True,  # ⭐ 保存最佳模型
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        max_grad_norm=1.0,
        optim="adamw_torch",       # ⭐ 关键修改：换用标准优化器
        lr_scheduler_type="cosine",
        report_to="none",
        remove_unused_columns=False,
        max_length=config.MAX_LENGTH,
    )

    test_prompt = "老九我要涩涩"

    # 7. 创建训练器
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,

        callbacks=[
            # 容忍 2 次评估 loss 不降反升，超过则立刻停止训练防止过拟合
            EarlyStoppingCallback(early_stopping_patience=2), 
            # 每次评估时，打印上述测试问题的回答
            PersonaTestCallback(model, tokenizer, test_prompt)
        ]
    )
    
    # 8. 开始训练
    print("🚀 开始训练...")
    trainer.train()
    
    # 9. 保存模型
    print("💾 保存模型...")
    trainer.save_model(config.OUTPUT_DIR)
    tokenizer.save_pretrained(config.OUTPUT_DIR)
    print(f"✅ 训练完成！模型保存至：{config.OUTPUT_DIR}")

if __name__ == "__main__":
    train()