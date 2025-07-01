import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import List, Tuple
import numpy as np
from loguru import logger

class RerankModel:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading rerank model {model_name} on {self.device}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self.model.to(self.device)
            self.model.eval()
            logger.info(f"Rerank model {model_name} loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load rerank model: {e}")
            raise
    
    async def rerank(self, query: str, documents: List[str], batch_size: int = 8) -> List[float]:
        """重排序文档，返回相关性分数"""
        try:
            scores = []
            
            # 分批处理文档
            for i in range(0, len(documents), batch_size):
                batch_docs = documents[i:i + batch_size]
                batch_scores = await self._compute_scores(query, batch_docs)
                scores.extend(batch_scores)
            
            return scores
        except Exception as e:
            logger.error(f"Error in reranking: {e}")
            raise
    
    async def _compute_scores(self, query: str, documents: List[str]) -> List[float]:
        """计算查询和文档的相关性分数"""
        try:
            # 构建输入对
            pairs = [[query, doc] for doc in documents]
            
            # 分词
            inputs = self.tokenizer(
                pairs,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=512
            )
            
            # 移动到设备
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # 推理
            with torch.no_grad():
                outputs = self.model(**inputs)
                scores = outputs.logits.squeeze(-1)
                
                # 应用sigmoid激活函数
                scores = torch.sigmoid(scores)
            
            return scores.cpu().numpy().tolist()
        except Exception as e:
            logger.error(f"Error computing scores: {e}")
            raise
    
    def get_max_length(self) -> int:
        """获取最大输入长度"""
        return self.tokenizer.model_max_length