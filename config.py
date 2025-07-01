import os
from typing import Dict, Any

class Config:
    """应用配置类"""
    
    # 服务器配置
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))
    
    # 模型配置
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    RERANK_MODEL: str = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
    STT_MODEL: str = os.getenv("STT_MODEL", "openai/whisper-base")
    
    # 设备配置
    DEVICE: str = os.getenv("DEVICE", "auto")  # auto, cpu, cuda
    
    # 批处理配置
    EMBEDDING_BATCH_SIZE: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
    RERANK_BATCH_SIZE: int = int(os.getenv("RERANK_BATCH_SIZE", "8"))
    
    # 音频配置
    MAX_AUDIO_SIZE: int = int(os.getenv("MAX_AUDIO_SIZE", "25"))  # MB
    SUPPORTED_AUDIO_FORMATS: list = ["wav", "mp3", "flac", "m4a", "ogg"]
    
    # 文本配置
    MAX_TEXT_LENGTH: int = int(os.getenv("MAX_TEXT_LENGTH", "8192"))
    MAX_DOCUMENTS: int = int(os.getenv("MAX_DOCUMENTS", "100"))
    
    # 日志配置
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE: str = os.getenv("LOG_FILE", "app.log")
    
    # 缓存配置
    ENABLE_CACHE: bool = os.getenv("ENABLE_CACHE", "false").lower() == "true"
    CACHE_TTL: int = int(os.getenv("CACHE_TTL", "3600"))  # 秒
    
    @classmethod
    def get_model_config(cls) -> Dict[str, Any]:
        """获取模型配置"""
        return {
            "embedding": {
                "model_name": cls.EMBEDDING_MODEL,
                "batch_size": cls.EMBEDDING_BATCH_SIZE
            },
            "rerank": {
                "model_name": cls.RERANK_MODEL,
                "batch_size": cls.RERANK_BATCH_SIZE
            },
            "stt": {
                "model_name": cls.STT_MODEL,
                "max_audio_size": cls.MAX_AUDIO_SIZE
            },
            "tts": {
                "supported_formats": ["mp3", "wav", "opus", "aac", "flac"]
            }
        }
    
    @classmethod
    def validate_config(cls) -> bool:
        """验证配置"""
        try:
            # 验证端口范围
            if not (1 <= cls.PORT <= 65535):
                raise ValueError(f"Invalid port: {cls.PORT}")
            
            # 验证批处理大小
            if cls.EMBEDDING_BATCH_SIZE <= 0 or cls.RERANK_BATCH_SIZE <= 0:
                raise ValueError("Batch sizes must be positive")
            
            # 验证文本长度限制
            if cls.MAX_TEXT_LENGTH <= 0 or cls.MAX_DOCUMENTS <= 0:
                raise ValueError("Text limits must be positive")
            
            return True
        except Exception as e:
            print(f"Configuration validation failed: {e}")
            return False

# 全局配置实例
config = Config()