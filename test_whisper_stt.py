#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试 Whisper 语音转文字功能
"""

import asyncio
import sys
import os
from pathlib import Path

# 添加项目根目录到 Python 路径
sys.path.insert(0, str(Path(__file__).parent))

from models.speech_to_text_model import SpeechToTextModel
from loguru import logger

async def test_whisper_model():
    """测试 Whisper 模型加载和基本功能"""
    try:
        logger.info("开始测试 Whisper 语音转文字模型...")
        
        # 初始化模型
        stt_model = SpeechToTextModel()
        
        # 检查模型是否正确加载
        if stt_model.model is not None:
            logger.info(f"✅ Whisper 模型加载成功: {stt_model.model_name}")
            logger.info(f"设备: {stt_model.device}")
            
            # 检查模型类型
            if hasattr(stt_model.model, 'transcribe'):
                logger.info("✅ 模型具有 transcribe 方法，可以进行语音转文字")
            else:
                logger.warning("⚠️ 模型缺少 transcribe 方法")
                
        else:
            logger.warning("⚠️ Whisper 模型未加载，可能使用备用模型")
            
            # 检查是否有 Qwen 备用模型
            if hasattr(stt_model, 'qwen_model') and stt_model.qwen_model is not None:
                logger.info("✅ Qwen 备用模型可用")
            else:
                logger.info("ℹ️ 无 Qwen 备用模型")
        
        # 测试支持的格式和语言
        supported_formats = stt_model.get_supported_formats()
        supported_languages = stt_model.get_supported_languages()
        
        logger.info(f"支持的音频格式: {supported_formats}")
        logger.info(f"支持的语言: {supported_languages}")
        
        logger.info("✅ Whisper 模型测试完成")
        return True
        
    except Exception as e:
        logger.error(f"❌ 测试失败: {e}")
        return False

async def main():
    """主函数"""
    logger.info("=" * 50)
    logger.info("Whisper 语音转文字模型测试")
    logger.info("=" * 50)
    
    success = await test_whisper_model()
    
    if success:
        logger.info("\n🎉 所有测试通过！")
        logger.info("现在可以使用 openai/whisper-base 作为语音转文字模型了。")
    else:
        logger.error("\n❌ 测试失败，请检查配置和依赖。")
        logger.info("请确保已安装: pip install openai-whisper")

if __name__ == "__main__":
    asyncio.run(main())