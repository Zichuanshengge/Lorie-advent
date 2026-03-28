import json
import os
from opencc import OpenCC

def convert_jsonl_to_simplified(input_file, output_file):
    # 初始化转换器：t2s 代表 Traditional to Simplified（繁体转简体）
    cc = OpenCC('t2s')
    
    if not os.path.exists(input_file):
        print(f"❌ 找不到文件: {input_file}")
        return

    processed_count = 0
    print(f"📖 正在处理 {input_file} ...")

    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', encoding='utf-8') as f_out:
        
        for line in f_in:
            try:
                data = json.loads(line)
                
                # 核心步骤：转换 text 字段
                original_text = data.get("text", "")
                simplified_text = cc.convert(original_text)
                
                # 更新数据
                data["text"] = simplified_text
                
                # 写入新文件
                f_out.write(json.dumps(data, ensure_ascii=False) + "\n")
                processed_count += 1
                
            except json.JSONDecodeError:
                continue

    print(f"✅ 处理完成！")
    print(f"✨ 共转换条目: {processed_count}")
    print(f"📁 已保存至: {output_file}")

if __name__ == "__main__":
    # 执行转换
    convert_jsonl_to_simplified("./jsonl/train.jsonl", "./jsonl/train_simplified.jsonl")