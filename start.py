#!/usr/bin/env python3
"""
启动脚本
"""

import sys
import os
import uvicorn
from loguru import logger
from config import config

def setup_logging():
    """设置日志"""
    logger.remove()  # 移除默认处理器
    
    # 控制台日志
    logger.add(
        sys.stdout,
        level=config.LOG_LEVEL,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
    )
    
    # 文件日志
    logger.add(
        config.LOG_FILE,
        level=config.LOG_LEVEL,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        rotation="10 MB",
        retention="7 days"
    )

def check_dependencies():
    """检查依赖"""
    required_packages = [
        "fastapi",
        "uvicorn",
        "transformers",
        "torch",
        "sentence_transformers",
        "numpy"
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        logger.error(f"Missing required packages: {', '.join(missing_packages)}")
        logger.info("Please install them using: pip install -r requirements.txt")
        return False
    
    return True

def main():
    """主函数"""
    logger.info("Starting AI Models API Server...")
    
    # 设置日志
    setup_logging()
    
    # 验证配置
    if not config.validate_config():
        logger.error("Configuration validation failed")
        sys.exit(1)
    
    # 检查依赖
    if not check_dependencies():
        logger.error("Dependency check failed")
        sys.exit(1)
    
    logger.info(f"Server configuration:")
    logger.info(f"  Host: {config.HOST}")
    logger.info(f"  Port: {config.PORT}")
    logger.info(f"  Embedding Model: {config.EMBEDDING_MODEL}")
    logger.info(f"  Rerank Model: {config.RERANK_MODEL}")
    logger.info(f"  STT Model: {config.STT_MODEL}")
    
    try:
        # 启动服务器
        uvicorn.run(
            "main:app",
            host=config.HOST,
            port=config.PORT,
            reload=False,
            access_log=True,
            log_level=config.LOG_LEVEL.lower()
        )
    except KeyboardInterrupt:
        logger.info("Server stopped by user")
    except Exception as e:
        logger.error(f"Server error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()