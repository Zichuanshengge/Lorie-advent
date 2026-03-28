# src/llm_client.py
import os
from zai import ZhipuAiClient
from dotenv import load_dotenv

load_dotenv()

class LLMClient:
    def __init__(self):
        self.client = ZhipuAiClient(api_key=os.getenv("ZHIPU_API_KEY"))
        self.model_name = os.getenv("ZHIPU_LLM_MODEL", "glm-4")

    def get_response(self, prompt: str, temperature: float = 0.7) -> str:
        """
        调用 LLM 生成回答
        返回：文本回复
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"LLM 调用失败：{e}")
            return "抱歉，生成回答时出现错误。"

    def chat(self, messages: list, temperature: float = 0.7) -> str:
        """
        多轮对话接口
        messages 格式：[{"role": "user", "content": "..."}, ...]
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=temperature
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"LLM 调用失败：{e}")
            return "抱歉，生成回答时出现错误。"

if __name__ == "__main__":
    # 测试
    client = LLMClient()
    response = client.get_response("你好，请介绍一下你自己")
    print(response)
