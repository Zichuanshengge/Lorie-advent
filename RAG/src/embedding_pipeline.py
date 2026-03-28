# src/embedding_pipeline.py
from embedding_client import EmbeddingClient
from chunking import process_all_maps
from vector_store import VectorStore
import json
import time

def embed_all_documents():
    """
    处理所有地图数据，生成向量并存入向量库
    """
    # 1. 初始化
    client = EmbeddingClient()
    vector_store = VectorStore()
    all_chunks = []

    # 2. 加载并分片数据
    print("开始处理地图数据...")
    all_chunks = process_all_maps("../data/maps")

    print(f"\n✅ 分片完成！共生成 {len(all_chunks)} 个 chunks")

    # 3. 生成向量
    print(f"\n开始生成向量...")
    for i, chunk in enumerate(all_chunks):
        # 显示进度
        map_info = f"{chunk['metadata']['map_name_cn']} - {chunk['metadata']['file_type']} - {chunk['metadata']['section']}"
        print(f"[{i+1}/{len(all_chunks)}] 正在向量化：{map_info}...")

        # 调用 API 生成向量
        vector = client.get_embedding(chunk['content'])

        if vector:
            # 验证向量维度
            if len(vector) != 1024:
                print(f"  ⚠️ 警告：向量维度异常，实际为 {len(vector)} 维")
            chunk['vector'] = vector
        else:
            print("  ⚠️ 跳过失败片段")

        # 避免触发频率限制
        time.sleep(0.2)

    # 4. 保存结果为 JSON（可选，用于备份或调试）
    with open("../data/embedded_chunks.json", "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)
    print(f"\n✅ 向量数据已保存到 ../data/embedded_chunks.json")

    # 5. 存入向量库
    print("\n正在存入向量库...")
    vector_store.add_chunks(all_chunks)

    print(f"\n✅ 完成！共处理 {len(all_chunks)} 个向量片段")

def load_from_json_and_store():
    """
    从已有的 JSON 文件加载向量数据并存入向量库
    适用于已经生成过向量的情况
    """
    vector_store = VectorStore()
    
    with open("../data/embedded_chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)
    
    print(f"从 JSON 加载了 {len(chunks)} 个向量片段")
    vector_store.add_chunks(chunks)

if __name__ == "__main__":
    # 首次运行：生成向量
    embed_all_documents()
    
    # 如果已经有向量文件，只想更新向量库，用这个：
    # load_from_json_and_store()
