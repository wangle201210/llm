#!/usr/bin/env python3
"""
AI Models API 客户端示例

展示如何使用各种API接口
"""

import requests
import json
import time
import os
from typing import List, Dict, Any, Optional

class AIModelsClient:
    """AI Models API 客户端"""
    
    def __init__(self, base_url: str = "http://localhost:8000", api_key: Optional[str] = None):
        self.base_url = base_url.rstrip('/')
        self.session = requests.Session()
        
        # 设置API密钥（如果需要）
        if api_key:
            self.session.headers.update({"Authorization": f"Bearer {api_key}"})
    
    def get_models(self) -> Dict[str, Any]:
        """获取可用模型列表"""
        response = self.session.get(f"{self.base_url}/v1/models")
        response.raise_for_status()
        return response.json()
    
    def create_embeddings(self, 
                         texts: List[str], 
                         model: str = "BAAI/bge-m3") -> Dict[str, Any]:
        """创建文本嵌入"""
        payload = {
            "input": texts,
            "model": model
        }
        
        response = self.session.post(
            f"{self.base_url}/v1/embeddings",
            json=payload
        )
        response.raise_for_status()
        return response.json()
    
    def rerank_documents(self, 
                        query: str, 
                        documents: List[str],
                        model: str = "BAAI/bge-reranker-v2-m3",
                        top_k: Optional[int] = None) -> Dict[str, Any]:
        """重排序文档"""
        payload = {
            "model": model,
            "query": query,
            "documents": documents,
            "return_documents": True
        }
        
        if top_k:
            payload["top_k"] = top_k
        
        response = self.session.post(
            f"{self.base_url}/v1/rerank",
            json=payload
        )
        response.raise_for_status()
        return response.json()
    
    def transcribe_audio(self, 
                        audio_file_path: str,
                        model: str = "openai/whisper-base",
                        language: Optional[str] = None) -> Dict[str, Any]:
        """语音转文字"""
        with open(audio_file_path, 'rb') as f:
            files = {'file': f}
            data = {'model': model}
            
            if language:
                data['language'] = language
            
            response = self.session.post(
                f"{self.base_url}/v1/audio/transcriptions",
                files=files,
                data=data
            )
        
        response.raise_for_status()
        return response.json()
    
    def text_to_speech(self, 
                      text: str,
                      output_file: str,
                      model: str = "tts-1",
                      voice: str = "alloy",
                      speed: float = 1.0,
                      format: str = "mp3") -> bool:
        """文字转语音"""
        payload = {
            "model": model,
            "input": text,
            "voice": voice,
            "response_format": format,
            "speed": speed
        }
        
        response = self.session.post(
            f"{self.base_url}/v1/audio/speech",
            json=payload
        )
        response.raise_for_status()
        
        # 保存音频文件
        with open(output_file, 'wb') as f:
            f.write(response.content)
        
        return True
    
    def health_check(self) -> Dict[str, Any]:
        """健康检查"""
        response = self.session.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()

def demo_embeddings(client: AIModelsClient):
    """演示嵌入功能"""
    print("\n=== 文本嵌入演示 ===")
    
    texts = [
        "人工智能是计算机科学的一个分支",
        "机器学习是AI的重要组成部分",
        "深度学习使用神经网络",
        "今天天气很好"
    ]
    
    print(f"输入文本: {texts}")
    
    start_time = time.time()
    result = client.create_embeddings(texts)
    elapsed = time.time() - start_time
    
    print(f"嵌入维度: {len(result['data'][0]['embedding'])}")
    print(f"处理时间: {elapsed:.2f}秒")
    print(f"Token使用: {result['usage']}")
    
    # 计算相似度示例
    import numpy as np
    
    embeddings = [item['embedding'] for item in result['data']]
    
    # 计算第一个文本与其他文本的余弦相似度
    base_emb = np.array(embeddings[0])
    
    print("\n相似度分析:")
    for i, emb in enumerate(embeddings[1:], 1):
        similarity = np.dot(base_emb, emb) / (np.linalg.norm(base_emb) * np.linalg.norm(emb))
        print(f"  与文本{i+1}的相似度: {similarity:.4f}")

def demo_rerank(client: AIModelsClient):
    """演示重排序功能"""
    print("\n=== 文档重排序演示 ===")
    
    query = "什么是深度学习？"
    documents = [
        "深度学习是机器学习的一个分支，它使用多层神经网络来学习数据的表示。",
        "今天的天气预报显示明天会下雨。",
        "神经网络是深度学习的基础，由多个层次的神经元组成。",
        "人工智能包括机器学习、深度学习、自然语言处理等多个领域。",
        "我喜欢吃苹果和香蕉。"
    ]
    
    print(f"查询: {query}")
    print(f"文档数量: {len(documents)}")
    
    start_time = time.time()
    result = client.rerank_documents(query, documents, top_k=3)
    elapsed = time.time() - start_time
    
    print(f"\n重排序结果 (Top 3):")
    for i, item in enumerate(result['data'], 1):
        score = item['relevance_score']
        doc = item['document'][:100] + "..." if len(item['document']) > 100 else item['document']
        print(f"  {i}. 分数: {score:.4f}")
        print(f"     文档: {doc}")
    
    print(f"\n处理时间: {elapsed:.2f}秒")

def demo_tts(client: AIModelsClient):
    """演示文字转语音功能"""
    print("\n=== 文字转语音演示 ===")
    
    text = "你好，欢迎使用AI模型API服务。这是一个文字转语音的演示。"
    output_file = "demo_speech.mp3"
    
    print(f"输入文本: {text}")
    print(f"输出文件: {output_file}")
    
    start_time = time.time()
    success = client.text_to_speech(text, output_file, voice="alloy")
    elapsed = time.time() - start_time
    
    if success:
        file_size = os.path.getsize(output_file)
        print(f"✅ 语音合成成功")
        print(f"文件大小: {file_size} 字节")
        print(f"处理时间: {elapsed:.2f}秒")
    else:
        print("❌ 语音合成失败")

def demo_stt(client: AIModelsClient):
    """演示语音转文字功能"""
    print("\n=== 语音转文字演示 ===")
    
    # 检查是否有音频文件
    audio_files = ["demo_speech.mp3", "test_audio.wav", "test_audio.mp3"]
    audio_file = None
    
    for file in audio_files:
        if os.path.exists(file):
            audio_file = file
            break
    
    if not audio_file:
        print("⚠️  没有找到音频文件，跳过语音转文字演示")
        print("   提示: 可以先运行TTS演示生成音频文件")
        return
    
    print(f"输入音频: {audio_file}")
    
    start_time = time.time()
    try:
        result = client.transcribe_audio(audio_file)
        elapsed = time.time() - start_time
        
        text = result.get('text', '')
        print(f"✅ 转录成功")
        print(f"识别文本: {text}")
        print(f"处理时间: {elapsed:.2f}秒")
    except Exception as e:
        print(f"❌ 转录失败: {e}")

def demo_semantic_search(client: AIModelsClient):
    """演示语义搜索功能"""
    print("\n=== 语义搜索演示 ===")
    
    # 文档库
    documents = [
        "Python是一种高级编程语言，广泛用于数据科学和机器学习。",
        "JavaScript是一种用于网页开发的编程语言。",
        "机器学习算法可以从数据中学习模式。",
        "深度学习使用神经网络来解决复杂问题。",
        "自然语言处理帮助计算机理解人类语言。",
        "计算机视觉让机器能够理解和分析图像。",
        "今天的天气很好，适合户外活动。",
        "数据库用于存储和管理大量数据。"
    ]
    
    query = "机器学习相关技术"
    
    print(f"查询: {query}")
    print(f"文档库大小: {len(documents)}")
    
    # 步骤1: 获取查询和文档的嵌入
    print("\n步骤1: 计算嵌入向量...")
    all_texts = [query] + documents
    embeddings_result = client.create_embeddings(all_texts)
    
    # 步骤2: 计算相似度并排序
    print("步骤2: 计算相似度...")
    import numpy as np
    
    embeddings = [item['embedding'] for item in embeddings_result['data']]
    query_emb = np.array(embeddings[0])
    doc_embs = [np.array(emb) for emb in embeddings[1:]]
    
    # 计算余弦相似度
    similarities = []
    for i, doc_emb in enumerate(doc_embs):
        similarity = np.dot(query_emb, doc_emb) / (np.linalg.norm(query_emb) * np.linalg.norm(doc_emb))
        similarities.append((i, similarity, documents[i]))
    
    # 按相似度排序
    similarities.sort(key=lambda x: x[1], reverse=True)
    
    print("\n语义搜索结果 (Top 5):")
    for i, (doc_idx, similarity, doc) in enumerate(similarities[:5], 1):
        print(f"  {i}. 相似度: {similarity:.4f}")
        print(f"     文档: {doc}")
    
    # 步骤3: 使用重排序模型进一步优化
    print("\n步骤3: 重排序优化...")
    top_docs = [doc for _, _, doc in similarities[:5]]
    rerank_result = client.rerank_documents(query, top_docs, top_k=3)
    
    print("\n重排序后结果 (Top 3):")
    for i, item in enumerate(rerank_result['data'], 1):
        score = item['relevance_score']
        doc = item['document']
        print(f"  {i}. 重排序分数: {score:.4f}")
        print(f"     文档: {doc}")

def main():
    """主函数"""
    print("🚀 AI Models API 客户端演示")
    print("=" * 50)
    
    # 创建客户端
    client = AIModelsClient()
    
    try:
        # 健康检查
        print("\n=== 健康检查 ===")
        health = client.health_check()
        print(f"服务状态: {health['status']}")
        print(f"模型状态: {health['models']}")
        
        # 获取模型列表
        print("\n=== 可用模型 ===")
        models = client.get_models()
        for model in models['data']:
            print(f"  - {model['id']} (by {model['owned_by']})")
        
        # 运行各种演示
        demo_embeddings(client)
        demo_rerank(client)
        demo_semantic_search(client)
        demo_tts(client)
        demo_stt(client)
        
        print("\n🎉 所有演示完成！")
        
    except requests.exceptions.ConnectionError:
        print("❌ 无法连接到API服务器")
        print("   请确保服务器正在运行: python start.py")
    except Exception as e:
        print(f"❌ 演示过程中出现错误: {e}")

if __name__ == "__main__":
    main()