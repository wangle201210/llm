import torch
from sentence_transformers import SentenceTransformer
from typing import List, Union
import numpy as np
from loguru import logger

class EmbeddingModel:
    def __init__(self, model_name: str = "BAAI/bge-m3"):
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading embedding model {model_name} on {self.device}")
        
        try:
            self.model = SentenceTransformer(model_name, device=self.device)
            logger.info(f"Embedding model {model_name} loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise
    
    async def encode(self, texts: Union[str, List[str]]) -> np.ndarray:
        """编码文本为向量"""
        try:
            if isinstance(texts, str):
                texts = [texts]
            
            # 使用sentence-transformers进行编码
            embeddings = self.model.encode(
                texts,
                convert_to_tensor=False,
                normalize_embeddings=True,
                batch_size=32
            )
            
            return embeddings
        except Exception as e:
            logger.error(f"Error encoding texts: {e}")
            raise
    
    def get_dimension(self) -> int:
        """获取向量维度"""
        return self.model.get_sentence_embedding_dimension()
    
    def get_max_seq_length(self) -> int:
        """获取最大序列长度"""
        return self.model.max_seq_length