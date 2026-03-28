# src/rag_pipeline.py
from embedding_client import EmbeddingClient
from vector_store import VectorStore
from llm_client import LLMClient

class RAGPipeline:
    def __init__(self):
        self.emb_client = EmbeddingClient()
        self.vector_store = VectorStore()
        self.llm_client = LLMClient()

    def build_prompt(self, context: str, question: str) -> str:
        """
        构建 RAG Prompt
        """
        prompt = f"""你是一位专业的 CSGO2 战术分析师。请根据以下参考资料回答用户的问题。

【参考资料】
{context}

【回答要求】
1. 只根据参考资料回答，不要编造信息
2. 如果资料中没有相关信息，直接说"资料中没有相关信息"
3. 回答要简洁清晰，使用 CSGO 玩家熟悉的术语
4. 可以适当补充战术建议，但要标明哪些是资料内容、哪些是你的建议

【用户问题】
{question}

【你的回答】
"""
        return prompt

    def format_context(self, results: dict) -> tuple:
        """
        格式化检索结果为上下文
        返回：(context_string, sources_list)
        """
        context_parts = []
        sources = []
        
        if results['documents'][0]:
            for i, doc in enumerate(results['documents'][0]):
                meta = results['metadatas'][0][i]
                
                # 构建来源信息
                map_name = meta.get('map_name', '')
                map_name_cn = meta.get('map_name_cn', '')
                file_type = meta.get('file_type', '')
                section = meta.get('section', '')
                
                # 格式化来源
                source = f"{map_name_cn} - {file_type} - {section}"
                sources.append(source)
                
                # 格式化内容
                context_parts.append(f"[{source}]\n{doc[:500]}")
        
        return "\n\n".join(context_parts), sources

    def query(self, question: str, top_k=5, map_filter: str = None):
        """
        完整 RAG 查询流程
        
        Args:
            question: 用户问题
            top_k: 检索结果数量
            map_filter: 可选，指定地图名称（如 "Dust2"），只在该地图内搜索
        """
        print(f"🔍 用户问题：{question}\n")

        # 1. 问题向量化
        query_vector = self.emb_client.get_embedding(question)
        if not query_vector:
            return "❌ Embedding 生成失败"

        # 2. 检索（支持按地图过滤）
        if map_filter:
            results = self.vector_store.search_with_filter(
                query_vector, 
                filter_dict={'map_name': map_filter},
                top_k=top_k
            )
        else:
            results = self.vector_store.search(query_vector, top_k=top_k)

        # 3. 构建上下文
        context, sources = self.format_context(results)

        if not context:
            return "❌ 未检索到相关资料"

        # 4. 生成答案
        prompt = self.build_prompt(context, question)
        answer = self.llm_client.get_response(prompt)

        # 5. 输出结果
        print(f"📚 参考来源：{', '.join(sources)}\n")
        print(f"🤖 AI 回答：\n{answer}\n")

        return answer

    def query_map_tactics(self, map_name: str, site: str = None, side: str = "T"):
        """
        查询特定地图的战术
        
        Args:
            map_name: 地图名（如 "Dust2"）
            site: 可选，指定区域（如 "A", "B"）
            side: 可选，指定阵营（如 "T", "CT"）
        """
        question = f"{map_name} 地图"
        if site:
            question += f" {site} 点"
        if side:
            question += f" {side} 方战术"
        
        return self.query(question, map_filter=map_name, top_k=10)

if __name__ == "__main__":
    pipeline = RAGPipeline()

    # 测试问题 1：查询 Dust2 的 B 点战术
    print("=" * 60)
    print("测试 1：查询 Dust2 的 B 点战术")
    print("=" * 60)
    pipeline.query("Dust2 的 B 点怎么打？", map_filter="Dust2", top_k=5)

    # 测试问题 2：查询 Mirage 的 A 点战术
    # print("=" * 60)
    # print("测试 2：查询 Mirage 的 A 点战术")
    # print("=" * 60)
    # pipeline.query("Mirage 的 A 点怎么进攻？", map_filter="Mirage", top_k=5)

    # 测试问题 3：通用问题（不限地图）
    # print("=" * 60)
    # print("测试 3：通用战术问题")
    # print("=" * 60)
    # pipeline.query("B 点进攻需要什么道具？", top_k=5)
