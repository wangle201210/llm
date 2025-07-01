#!/usr/bin/env python3
"""
API测试脚本
"""

import requests
import json
import time
import os
from typing import Dict, Any

class APITester:
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.session = requests.Session()
    
    def test_health(self) -> bool:
        """测试健康检查"""
        try:
            response = self.session.get(f"{self.base_url}/health")
            if response.status_code == 200:
                result = response.json()
                print(f"✅ 健康检查通过: {result}")
                return True
            else:
                print(f"❌ 健康检查失败: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ 健康检查异常: {e}")
            return False
    
    def test_models(self) -> bool:
        """测试模型列表"""
        try:
            response = self.session.get(f"{self.base_url}/v1/models")
            if response.status_code == 200:
                result = response.json()
                print(f"✅ 模型列表获取成功: {len(result['data'])} 个模型")
                for model in result['data']:
                    print(f"  - {model['id']}")
                return True
            else:
                print(f"❌ 模型列表获取失败: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ 模型列表获取异常: {e}")
            return False
    
    def test_embeddings(self) -> bool:
        """测试嵌入接口"""
        try:
            # 单个文本测试
            payload = {
                "input": "你好世界",
                "model": "BAAI/bge-m3"
            }
            response = self.session.post(
                f"{self.base_url}/v1/embeddings",
                json=payload
            )
            
            if response.status_code == 200:
                result = response.json()
                embedding_dim = len(result['data'][0]['embedding'])
                print(f"✅ 单文本嵌入成功: 维度 {embedding_dim}")
                
                # 批量文本测试
                payload = {
                    "input": ["你好", "世界", "人工智能"],
                    "model": "BAAI/bge-m3"
                }
                response = self.session.post(
                    f"{self.base_url}/v1/embeddings",
                    json=payload
                )
                
                if response.status_code == 200:
                    result = response.json()
                    print(f"✅ 批量嵌入成功: {len(result['data'])} 个向量")
                    return True
                else:
                    print(f"❌ 批量嵌入失败: {response.status_code}")
                    return False
            else:
                print(f"❌ 嵌入接口失败: {response.status_code}")
                print(f"响应: {response.text}")
                return False
        except Exception as e:
            print(f"❌ 嵌入接口异常: {e}")
            return False
    
    def test_rerank(self) -> bool:
        """测试重排序接口"""
        try:
            payload = {
                "model": "BAAI/bge-reranker-v2-m3",
                "query": "什么是人工智能？",
                "documents": [
                    "人工智能是计算机科学的一个分支，致力于创建能够执行通常需要人类智能的任务的系统。",
                    "机器学习是人工智能的一个子领域，专注于算法和统计模型的开发。",
                    "今天天气很好，阳光明媚。",
                    "深度学习是机器学习的一个分支，使用神经网络来模拟人脑的工作方式。"
                ],
                "top_k": 3,
                "return_documents": True
            }
            
            response = self.session.post(
                f"{self.base_url}/v1/rerank",
                json=payload
            )
            
            if response.status_code == 200:
                result = response.json()
                print(f"✅ 重排序成功: {len(result['data'])} 个结果")
                for i, item in enumerate(result['data']):
                    score = item['relevance_score']
                    doc = item['document'][:50] + "..." if len(item['document']) > 50 else item['document']
                    print(f"  {i+1}. 分数: {score:.4f} - {doc}")
                return True
            else:
                print(f"❌ 重排序失败: {response.status_code}")
                print(f"响应: {response.text}")
                return False
        except Exception as e:
            print(f"❌ 重排序异常: {e}")
            return False
    
    def test_tts(self) -> bool:
        """测试文字转语音接口"""
        try:
            payload = {
                "model": "tts-1",
                "input": "你好，这是一个测试语音合成的例子。",
                "voice": "alloy",
                "response_format": "mp3",
                "speed": 1.0
            }
            
            response = self.session.post(
                f"{self.base_url}/v1/audio/speech",
                json=payload
            )
            
            if response.status_code == 200:
                # 保存音频文件
                output_file = "test_output.mp3"
                with open(output_file, 'wb') as f:
                    f.write(response.content)
                
                file_size = os.path.getsize(output_file)
                print(f"✅ TTS成功: 生成音频文件 {output_file} ({file_size} 字节)")
                return True
            else:
                print(f"❌ TTS失败: {response.status_code}")
                print(f"响应: {response.text}")
                return False
        except Exception as e:
            print(f"❌ TTS异常: {e}")
            return False
    
    def test_stt(self) -> bool:
        """测试语音转文字接口（需要音频文件）"""
        # 检查是否有测试音频文件
        test_audio_files = ["test_audio.wav", "test_audio.mp3", "test_output.mp3"]
        audio_file = None
        
        for file in test_audio_files:
            if os.path.exists(file):
                audio_file = file
                break
        
        if not audio_file:
            print("⚠️  STT测试跳过: 没有找到测试音频文件")
            print("   可以放置 test_audio.wav 或 test_audio.mp3 文件进行测试")
            return True
        
        try:
            with open(audio_file, 'rb') as f:
                files = {'file': f}
                data = {'model': 'openai/whisper-base'}
                
                response = self.session.post(
                    f"{self.base_url}/v1/audio/transcriptions",
                    files=files,
                    data=data
                )
            
            if response.status_code == 200:
                result = response.json()
                text = result.get('text', '')
                print(f"✅ STT成功: '{text}'")
                return True
            else:
                print(f"❌ STT失败: {response.status_code}")
                print(f"响应: {response.text}")
                return False
        except Exception as e:
            print(f"❌ STT异常: {e}")
            return False
    
    def run_all_tests(self) -> Dict[str, bool]:
        """运行所有测试"""
        print("🚀 开始API测试...\n")
        
        tests = {
            "健康检查": self.test_health,
            "模型列表": self.test_models,
            "文本嵌入": self.test_embeddings,
            "文档重排序": self.test_rerank,
            "文字转语音": self.test_tts,
            "语音转文字": self.test_stt
        }
        
        results = {}
        
        for test_name, test_func in tests.items():
            print(f"\n📋 测试: {test_name}")
            print("-" * 40)
            
            start_time = time.time()
            try:
                result = test_func()
                results[test_name] = result
            except Exception as e:
                print(f"❌ 测试异常: {e}")
                results[test_name] = False
            
            elapsed = time.time() - start_time
            print(f"⏱️  耗时: {elapsed:.2f}秒")
        
        # 输出总结
        print("\n" + "=" * 50)
        print("📊 测试总结")
        print("=" * 50)
        
        passed = sum(1 for result in results.values() if result)
        total = len(results)
        
        for test_name, result in results.items():
            status = "✅ 通过" if result else "❌ 失败"
            print(f"{test_name}: {status}")
        
        print(f"\n总计: {passed}/{total} 个测试通过")
        
        if passed == total:
            print("🎉 所有测试都通过了！")
        else:
            print("⚠️  部分测试失败，请检查服务器状态和配置")
        
        return results

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="API测试脚本")
    parser.add_argument(
        "--url",
        default="http://localhost:8000",
        help="API服务器地址 (默认: http://localhost:8000)"
    )
    parser.add_argument(
        "--test",
        choices=["health", "models", "embeddings", "rerank", "tts", "stt", "all"],
        default="all",
        help="指定要运行的测试 (默认: all)"
    )
    
    args = parser.parse_args()
    
    tester = APITester(args.url)
    
    if args.test == "all":
        tester.run_all_tests()
    else:
        test_methods = {
            "health": tester.test_health,
            "models": tester.test_models,
            "embeddings": tester.test_embeddings,
            "rerank": tester.test_rerank,
            "tts": tester.test_tts,
            "stt": tester.test_stt
        }
        
        if args.test in test_methods:
            print(f"🚀 运行测试: {args.test}")
            result = test_methods[args.test]()
            print(f"结果: {'✅ 通过' if result else '❌ 失败'}")

if __name__ == "__main__":
    main()