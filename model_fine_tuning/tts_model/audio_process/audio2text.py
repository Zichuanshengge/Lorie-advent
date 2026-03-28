import whisper
import os
import json

# 1. 配置
AUDIO_DIR = "./sliced_segments" # 指向你切好片的文件夹
OUTPUT_JSONL = "./jsonl/train.jsonl"
MODEL_SIZE = "medium" # 4060 跑 medium 绰绰有余，速度与精度平衡

# 2. 加载 Whisper
print("正在加载 Whisper 模型...")
model = whisper.load_model(MODEL_SIZE)

# 3. 开始转写
files = [f for f in os.listdir(AUDIO_DIR) if f.endswith(".wav")]
print(f"找到 {len(files)} 条音频，开始自动标注...")

with open(OUTPUT_JSONL, "w", encoding="utf-8") as f:
    for filename in sorted(files):
        path = os.path.join(AUDIO_DIR, filename)
        
        # 识别文字
        result = model.transcribe(path, language="zh")
        text = result["text"].strip()
        
        # 构建训练条目
        # 这里的 "audio" 路径建议写成相对路径或之后训练脚本要求的格式
        entry = {
            "audio": path,
            "text": text,
            'speaker_id': "laojiu"
        }
        
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print(f"[{filename}]: {text}")

print(f"\n✅ 标注完成！生成的标注文件在: {OUTPUT_JSONL}")
print("💡 记得打开文件手动检查一下‘喵’、‘⭐’等词是否识别正确哦！")