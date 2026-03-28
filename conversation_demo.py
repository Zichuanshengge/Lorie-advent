"""
老九 AI 助手 - 基于 Qwen2.5-1.5B + RAG 的 CSGO 战术助手
支持战术问答（RAG 增强）和日常聊天，带语音合成
"""
import os
import sys
import json
import torch
import soundfile as sf
import pygame
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from qwen_tts import Qwen3TTSModel

# ==================== 配置管理 ====================
class Config:
    """配置管理"""
    # 环境配置
    CUDA_LAUNCH_BLOCKING = "1"
    TF_ENABLE_ONEDNN_OPTS = "0"
    
    # 模型路径
    BASE_LLM_PATH = "./model_fine_tuning/txt_model/model/Qwen2.5-1.5B-Instruct"
    LORA_PATH = "./model_fine_tuning/txt_model/outputs/qwen2.5-1.5b-finetuned"
    BEST_CHECKPOINT_PATH = "./model_fine_tuning/tts_model/output/best_checkpoint"
    BASE_TTS_PATH = "./model_fine_tuning/tts_model/model/Qwen3-TTS-12Hz-0.6B-Base"
    
    # RAG 路径
    RAG_SRC_PATH = "./RAG/src"
    
    # 音频配置
    REF_AUDIO_PATHS = [
        "./model_fine_tuning/tts_model/audio_process/sliced_segments/laojiu_0002.wav",
        "./test.wav",
    ]
    AUDIO_DIR = "./model_fine_tuning/tts_model/audio_process/sliced_segments"
    OUTPUT_AUDIO = "./tmp/temp_voice.wav"
    
    # System Prompt
    SYSTEM_PROMPT = "你是老九，一个可爱的 AI 女孩子，说话带一点傲娇、可爱、活泼的语气，经常使用喵呀呢等表达，会和用户互动，粉丝也叫你 advent、259、九爷、小鸡、天梯霸王龙"
    
    # 战术问题关键词
    TACTIC_KEYWORDS = [
        '怎么打', '战术', '道具', '烟', '闪', '火', '点位', '进攻', '防守',
        'A 点', 'B 点', '中路', 'Dust2', 'Mirage', 'Inferno', 'Nuke',
        '沙漠二', '荒漠迷城', '炼狱小镇', '核子危机', '沙二', '小镇', '米垃圾'
    ]
    
    # 生成配置
    LLM_MAX_TOKENS = 256
    LLM_TEMPERATURE = 0.7
    STYLE_MAX_TOKENS = 512
    STYLE_TEMPERATURE = 0.8
    
    # 对话历史配置
    MAX_HISTORY_ROUNDS = 5  # 最多保留 5 轮对话


# ==================== 模型管理器 ====================
class ModelManager:
    """模型管理：加载文本模型和 TTS 模型"""
    
    def __init__(self, config: Config):
        self.config = config
        self.tokenizer = None
        self.llm_model = None
        self.tts_model = None
        
    def load_llm(self):
        """加载文本生成模型"""
        print("加载文本模型...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.BASE_LLM_PATH, 
            trust_remote_code=True
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            self.config.BASE_LLM_PATH,
            device_map="cuda:0",
            dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        self.llm_model = PeftModel.from_pretrained(base_model, self.config.LORA_PATH)
        self.llm_model.eval()
        print("✅ 文本模型加载完成")
        
    def load_tts(self):
        """加载语音合成模型"""
        print("加载语音模型...")
        
        # 检查是否有合并后的微调模型
        is_merged_model = False
        train_info_path = os.path.join(self.config.BEST_CHECKPOINT_PATH, "train_info.json")
        if os.path.exists(train_info_path):
            with open(train_info_path, 'r', encoding='utf-8') as f:
                train_info = json.load(f)
            is_merged_model = train_info.get("merged_model", False)
        
        lora_adapter_path = os.path.join(self.config.BEST_CHECKPOINT_PATH, "lora_adapter")
        has_lora_adapter = os.path.exists(lora_adapter_path)
        
        if os.path.exists(self.config.BEST_CHECKPOINT_PATH):
            if is_merged_model:
                self.tts_model = Qwen3TTSModel.from_pretrained(
                    self.config.BEST_CHECKPOINT_PATH,
                    device_map="cuda:0",
                    dtype=torch.bfloat16,
                    attn_implementation="sdpa",
                )
            elif has_lora_adapter and os.path.exists(self.config.BASE_TTS_PATH):
                base_tts = Qwen3TTSModel.from_pretrained(
                    self.config.BASE_TTS_PATH,
                    device_map="cuda:0",
                    dtype=torch.bfloat16,
                    attn_implementation="sdpa",
                )
                base_tts.model = PeftModel.from_pretrained(base_tts.model, lora_adapter_path)
                base_tts.model = base_tts.model.merge_and_unload()
                self.tts_model = base_tts
                self.tts_model.config.tts_model_type = "custom_voice"
                
                # 加载 talker_config
                config_path = os.path.join(self.config.BEST_CHECKPOINT_PATH, "config.json")
                if os.path.exists(config_path):
                    with open(config_path, 'r', encoding='utf-8') as f:
                        finetune_config = json.load(f)
                    if "talker_config" in finetune_config:
                        self.tts_model.config.talker_config = finetune_config["talker_config"]
            else:
                self.tts_model = Qwen3TTSModel.from_pretrained(
                    self.config.BASE_TTS_PATH,
                    device_map="cuda:0",
                    dtype=torch.bfloat16,
                    attn_implementation="sdpa",
                )
        else:
            self.tts_model = Qwen3TTSModel.from_pretrained(
                self.config.BASE_TTS_PATH,
                device_map="cuda:0",
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
        
        print("✅ 语音模型加载完成")


# ==================== RAG 服务 ====================
class RAGService:
    """RAG 服务：战术问答"""
    
    def __init__(self, config: Config):
        self.config = config
        self.available = False
        self.emb_client = None
        self.vector_store = None
        self.llm = None
        self._init_rag()
    
    def _init_rag(self):
        """初始化 RAG 系统"""
        try:
            sys.path.insert(0, self.config.RAG_SRC_PATH)
            from RAG.src.embedding_client import EmbeddingClient
            from RAG.src.vector_store import VectorStore
            from RAG.src.llm_client import LLMClient
            
            self.emb_client = EmbeddingClient()
            self.vector_store = VectorStore()
            self.llm = LLMClient()
            self.available = True
        except Exception as e:
            print(f"⚠️ RAG 初始化失败：{e}")
            self.available = False
    
    def query(self, question: str, top_k: int = 3) -> str:
        """
        RAG 查询：生成准确的战术回答
        关键改进：
        1. 优先保留 tactics 类型文档
        2. 只返回最相关的 1 个战术，避免信息混杂
        3. 根据问题关键词自动选择最相关的战术
        """
        if not self.available:
            return ""
        
        try:
            # 向量化
            query_vector = self.emb_client.get_embedding(question)
            if not query_vector:
                return ""
            
            # 检索 - 减少数量，避免信息过载
            results = self.vector_store.search(query_vector, top_k=top_k)
            
            # 过滤：只保留 tactics 类型的文档（不要 callout 和 map_overview）
            tactic_docs = []
            sources = []
            
            if results['documents'][0]:
                for i, doc in enumerate(results['documents'][0]):
                    meta = results['metadatas'][0][i]
                    file_type = meta.get('file_type', '')
                    
                    # 优先保留 tactics 类型
                    if file_type == 'tactics':
                        map_name_cn = meta.get('map_name_cn', '')
                        section = meta.get('section', '')
                        source = f"{map_name_cn} - {section}"
                        tactic_docs.append((section, f"[{source}]\n{doc[:500]}"))
                        sources.append(source)
            
            # 如果没有 tactics，再用其他类型
            if not tactic_docs and results['documents'][0]:
                for i, doc in enumerate(results['documents'][0]):
                    meta = results['metadatas'][0][i]
                    map_name_cn = meta.get('map_name_cn', '')
                    section = meta.get('section', '')
                    source = f"{map_name_cn} - {section}"
                    tactic_docs.append((section, f"[{source}]\n{doc[:500]}"))
                    sources.append(source)
            
            if not tactic_docs:
                return ""
            
            # 关键改进：根据问题自动选择最相关的一个战术
            # 分析问题关键词
            question_lower = question.lower()
            
            # 转点相关关键词
            turn_keywords = ['转点', '转 b', '转 a', '快速转', '支援']
            # 直接进攻关键词
            rush_keywords = ['直接', '强攻', 'rush', '快攻', '突破']
            # 防守关键词
            defend_keywords = ['防守', '守', '回防', 'ct']
            
            selected_doc = None
            
            # 根据关键词选择最相关的战术
            if any(kw in question_lower for kw in turn_keywords):
                # 优先选择转点战术
                for section, doc in tactic_docs:
                    if '转点' in section or '转' in section:
                        selected_doc = doc
                        break
            elif any(kw in question_lower for kw in rush_keywords):
                # 优先选择强攻战术
                for section, doc in tactic_docs:
                    if '强攻' in section or '闪电' in section or '快速' in section:
                        selected_doc = doc
                        break
            elif any(kw in question_lower for kw in defend_keywords):
                # 优先选择防守战术
                for section, doc in tactic_docs:
                    if '防守' in section or 'ct' in section.lower():
                        selected_doc = doc
                        break
            
            # 如果没有匹配到特定战术，选择第一个（最相关的）
            if selected_doc is None:
                selected_doc = tactic_docs[0][1]
            
            # 生成回答 - 强调只基于这一个战术
            context = selected_doc
            
            prompt = f"""你是一位专业的 CSGO2 战术分析师。请根据以下参考资料回答用户的问题。

【参考资料】
{context}

【重要回答要求】
1. **只基于这一个战术**来回答，不要混合其他战术
2. 回答要简洁清晰，使用 CSGO 玩家熟悉的术语
3. 直接给出战术要点，不需要客套话

【用户问题】
{question}

【你的回答】
"""
            answer = self.llm.get_response(prompt)
            return answer
            
        except Exception as e:
            return ""
    
    def is_available(self) -> bool:
        """检查 RAG 是否可用"""
        return self.available


# ==================== 老九机器人 ====================
class LaojiuBot:
    """老九 AI 机器人"""
    
    def __init__(self, config: Config):
        self.config = config
        self.model_manager = ModelManager(config)
        self.rag_service = RAGService(config)
        self.history = []
        
        # 加载模型
        self.model_manager.load_llm()
        self.model_manager.load_tts()
        
        # 初始化 pygame 音频
        pygame.mixer.init()
        
        # 预加载参考音频路径
        self.ref_audio_file = self._get_ref_audio_file()
    
    def _get_ref_audio_file(self) -> str:
        """获取参考音频文件路径"""
        for ref_path in self.config.REF_AUDIO_PATHS:
            if os.path.exists(ref_path):
                return ref_path
        
        # 尝试在音频目录中找第一个文件
        if os.path.exists(self.config.AUDIO_DIR):
            audio_files = [f for f in os.listdir(self.config.AUDIO_DIR) if f.endswith('.wav')]
            if audio_files:
                return os.path.join(self.config.AUDIO_DIR, sorted(audio_files)[0])
        
        return None
    
    def _is_tactic_question(self, question: str) -> bool:
        """判断是否是战术问题"""
        return any(kw in question for kw in self.config.TACTIC_KEYWORDS)
    
    def _generate_text(self, messages: list, max_tokens: int = None, temperature: float = None) -> str:
        """生成文本回复"""
        if max_tokens is None:
            max_tokens = self.config.LLM_MAX_TOKENS
        if temperature is None:
            temperature = self.config.LLM_TEMPERATURE
        
        text_template = self.model_manager.tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        inputs = self.model_manager.tokenizer(
            text_template, 
            return_tensors="pt"
        ).to(self.model_manager.llm_model.device)
        
        with torch.no_grad():
            outputs = self.model_manager.llm_model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=temperature,
                pad_token_id=self.model_manager.tokenizer.eos_token_id,
            )
        
        response = self.model_manager.tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:], 
            skip_special_tokens=True
        ).strip()
        
        return response
    
    def _convert_to_laojiu_style(self, tactic_answer: str) -> str:
        """将战术回答转换为老九风格"""
        prompt = f'''你現在是老九，一个可爱的 AI 女孩子。请用老九的语气复述以下 CSGO 战术内容：

老九风格特点：
- 开头要有称呼，比如"喵~"、"哼哼~"
- 经常使用"喵""呀""呢""哦"等语气词
- 傲娇可爱的说话方式

**重要：下面的战术内容已经整理好了，你只需要用可爱的语气复述，不要添加或混合其他战术！**

战术内容：
{tactic_answer}

请用老九的风格复述（保持战术信息准确，不要混合其他战术）：
'''
        
        messages = [
            {"role": "system", "content": self.config.SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ]
        
        return self._generate_text(
            messages, 
            max_tokens=self.config.STYLE_MAX_TOKENS,
            temperature=self.config.STYLE_TEMPERATURE
        )
    
    def _play_audio(self, file_path: str):
        """播放音频文件"""
        try:
            pygame.mixer.music.load(file_path)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                pygame.time.Clock().tick(10)
        except Exception as e:
            print(f"⚠️ 音频播放失败：{e}")
    
    def _tts(self, text: str) -> str:
        """语音合成并播放"""
        if self.ref_audio_file is None:
            print("⚠️ 未找到参考音频文件，跳过语音合成")
            return ""
        
        try:
            os.makedirs(os.path.dirname(self.config.OUTPUT_AUDIO), exist_ok=True)
            
            wavs, sr = self.model_manager.tts_model.generate_custom_voice(
                text=text,
                speaker="laojiu",
                ref_audio=self.ref_audio_file,
            )
            
            sf.write(self.config.OUTPUT_AUDIO, wavs[0], sr)
            self._play_audio(self.config.OUTPUT_AUDIO)
            
            return self.config.OUTPUT_AUDIO
            
        except Exception as e:
            print(f"⚠️ 语音合成失败：{e}")
            return ""
    
    def chat(self, user_input: str) -> str:
        """
        聊天接口
        返回：AI 回复的文本
        """
        # 判断是否是战术问题
        is_tactic = self._is_tactic_question(user_input)
        
        if is_tactic and self.rag_service.is_available():
            # 1. RAG 查询生成准确战术回答
            tactic_answer = self.rag_service.query(user_input)
            
            if tactic_answer:
                # 2. 转换为老九风格
                response = self._convert_to_laojiu_style(tactic_answer)
            else:
                # RAG 没找到，直接生成
                messages = [
                    {"role": "system", "content": self.config.SYSTEM_PROMPT},
                    {"role": "user", "content": user_input}
                ]
                response = self._generate_text(messages)
        else:
            # 日常聊天
            messages = [{"role": "system", "content": self.config.SYSTEM_PROMPT}]
            messages.extend(self.history)
            messages.append({"role": "user", "content": user_input})
            response = self._generate_text(messages)
        
        # 更新对话历史
        self._update_history(user_input, response)
        
        return response
    
    def chat_and_tts(self, user_input: str) -> str:
        """
        聊天 + 语音合成
        返回：AI 回复的文本
        """
        response = self.chat(user_input)
        print(f"\n[老九]: {response}")
        
        # 语音合成
        self._tts(response)
        
        return response
    
    def _update_history(self, user_input: str, response: str):
        """更新对话历史"""
        self.history.append({"role": "user", "content": user_input})
        self.history.append({"role": "assistant", "content": response})
        
        # 限制历史长度
        max_history = self.config.MAX_HISTORY_ROUNDS * 2
        if len(self.history) > max_history:
            self.history = self.history[-max_history:]
    
    def clear_history(self):
        """清空对话历史"""
        self.history = []
    
    def run(self):
        """运行交互模式"""
        print("\n✨ 系统已就绪，快和老九聊天吧！（输入 'quit' 退出，'clear' 清空历史）")
        
        while True:
            user_msg = input("\n[你]: ")
            
            if user_msg.lower() in ['quit', 'exit', '退出']:
                print("再见！")
                break
            
            if user_msg.lower() == 'clear':
                self.clear_history()
                print("对话历史已清空")
                continue
            
            self.chat_and_tts(user_msg)


# ==================== 主程序 ====================
if __name__ == "__main__":
    # 设置环境
    os.environ["CUDA_LAUNCH_BLOCKING"] = Config.CUDA_LAUNCH_BLOCKING
    os.environ["TF_ENABLE_ONEDNN_OPTS"] = Config.TF_ENABLE_ONEDNN_OPTS
    
    # 创建并运行机器人
    config = Config()
    bot = LaojiuBot(config)
    bot.run()
