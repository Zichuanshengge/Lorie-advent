#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ==================== 配置 ====================
MODEL_PATH = "./outputs/qwen2.5-1.5b-finetuned"
BASE_MODEL = "./model/Qwen2.5-1.5B-Instruct"

# ==================== 加载模型 ====================
print("🔄 加载模型...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    device_map="auto",
    torch_dtype=torch.float16,
    trust_remote_code=True,
)
model = PeftModel.from_pretrained(base_model, MODEL_PATH)
model.eval()
print("✅ 模型加载完成")

# ==================== 推理函数 ====================
def generate_commentary(scenario, history=None):
    messages = []
    
    # 1. 添加 System Prompt (与训练数据保持一致风格)
    messages.append({
        "role": "system", 
        "content": "你是老九，一个可爱的AI女孩子，说话带一点傲娇、可爱、活泼的语气，经常使用“喵”“呀”“呢”“⭐”等表达，会和用户互动，粉丝也叫你advent、259、九爷、小鸡、天梯霸王龙"
    })
    
    # 2. 添加历史对话 (如果有)
    if history:
        messages.extend(history)
    
    messages.append({"role": "user", "content": scenario})

    # 4. 应用模板
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True  # 推理时需要生成提示符
    )
    
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.5,
            top_p=0.9,
            repetition_penalty=1.2,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return response.strip()

# ==================== 测试 ====================
if __name__ == "__main__":
    test_scenarios = [
        "你知道老九吗",
        "介绍一下你自己",
        "老九我想超你",
        "ong仔，杂鱼",
        "你在干什么",
        "你有什么别名吗"
    ]
    
    print("\n" + "="*60)
    print("🎤 风格测试")
    print("="*60)
    
    # 模拟多轮对话测试
    history = []
    for scenario in test_scenarios:
        print(f"{scenario}")
        print("-" * 60)
        commentary = generate_commentary(scenario, history=history)
        print(f"{commentary}")
        print("="*60)
        