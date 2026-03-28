import os
from pydub import AudioSegment
from pydub.silence import split_on_silence

# --- 配置区 ---
INPUT_DIR = "./data"            # 读取当前目录
OUTPUT_DIR = "./sliced_segments"  # 切片存放目录
MIN_SILENCE_LEN = 500       # 静音超过 0.5 秒就切断
SILENCE_THRESH = -45        # 静音阈值（越小越灵敏，-45 适合干净人声）
KEEP_SILENCE = 200          # 切片前后保留 0.2 秒静音，听起来更自然
MIN_DURATION = 2000         # 丢弃小于 2 秒的碎片
MAX_DURATION = 12000        # 丢弃大于 12 秒的长条（防止显存溢出）

# 确保输出目录存在
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def process_all_wavs():
    # 获取当前目录下所有的 wav 文件
    wav_files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith('.wav')]
    
    if not wav_files:
        print("❌ 当前目录下没找到 .wav 文件，请检查路径！")
        return

    print(f"📂 找到 {len(wav_files)} 个源文件，准备开始切片...")
    
    global_count = 0
    for file_name in wav_files:
        print(f"正在处理: {file_name}...")
        
        # 加载音频
        path = os.path.join(INPUT_DIR, file_name)
        audio = AudioSegment.from_wav(path)
        
        # 执行切片
        chunks = split_on_silence(
            audio, 
            min_silence_len=MIN_SILENCE_LEN,
            silence_thresh=SILENCE_THRESH,
            keep_silence=KEEP_SILENCE
        )
        
        # 保存符合要求的切片
        for i, chunk in enumerate(chunks):
            duration = len(chunk)
            if MIN_DURATION <= duration <= MAX_DURATION:
                # 命名格式：laojiu_原文件名_序号.wav
                out_name = f"laojiu_{global_count:04d}.wav"
                chunk.export(os.path.join(OUTPUT_DIR, out_name), format="wav")
                global_count += 1
                
    print(f"\n✅ 全部处理完成！")
    print(f"✨ 共生成有效切片: {global_count} 个")
    print(f"📁 存放位置: {os.path.abspath(OUTPUT_DIR)}")

if __name__ == "__main__":
    # 需要先安装 pydub: pip install pydub
    # 还需要系统安装 ffmpeg (如果报错提示找不到 ffmpeg 的话)
    process_all_wavs()