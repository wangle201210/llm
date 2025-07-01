#!/usr/bin/env python3
"""
模型预下载脚本
用于预先下载所需的AI模型到本地缓存
"""

import os
from loguru import logger

def download_stt_model():
    """预下载语音转文字模型"""
    model_name = "openai/whisper-base"
    cache_dir = "./model_cache"
    
    try:
        from transformers import Qwen2AudioForConditionalGeneration, AutoProcessor
        
        logger.info(f"开始下载语音转文字模型: {model_name}")
        
        # 确保缓存目录存在
        os.makedirs(cache_dir, exist_ok=True)
        
        # 下载处理器
        logger.info("下载处理器...")
        processor = AutoProcessor.from_pretrained(
            model_name, 
            cache_dir=cache_dir,
            resume_download=True
        )
        
        # 下载模型
        logger.info("下载模型...")
        model = Qwen2AudioForConditionalGeneration.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            resume_download=True
        )
        
        logger.info("语音转文字模型下载成功")
        return True
        
    except ImportError as e:
        logger.error(f"缺少依赖: {e}")
        logger.info("请运行: pip install transformers torch")
        return False
    except Exception as e:
        logger.error(f"下载模型失败: {e}")
        logger.info("建议设置镜像源: export HF_ENDPOINT=https://hf-mirror.com")
        return False

def download_embedding_model():
    """预下载嵌入模型"""
    try:
        from sentence_transformers import SentenceTransformer
        
        model_name = "BAAI/bge-large-zh-v1.5"
        cache_dir = "./model_cache"
        
        logger.info(f"开始下载嵌入模型: {model_name}")
        
        model = SentenceTransformer(
            model_name,
            cache_folder=cache_dir
        )
        
        logger.info("嵌入模型下载成功")
        return True
        
    except Exception as e:
        logger.error(f"下载嵌入模型失败: {e}")
        return False

def main():
    """主函数"""
    logger.info("开始预下载模型...")
    
    # 设置镜像源（如果需要）
    if "HF_ENDPOINT" not in os.environ:
        logger.info("建议设置环境变量: export HF_ENDPOINT=https://hf-mirror.com")
    
    success_count = 0
    total_count = 2
    
    # 下载语音转文字模型
    if download_stt_model():
        success_count += 1
    
    # 下载嵌入模型
    if download_embedding_model():
        success_count += 1
    
    logger.info(f"模型下载完成: {success_count}/{total_count} 成功")
    
    if success_count == total_count:
        logger.info("所有模型下载成功！")
        return True
    else:
        logger.warning("部分模型下载失败，请检查网络连接或设置镜像源")
        return False

if __name__ == "__main__":
    main()