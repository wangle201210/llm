from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Optional, Union
import uvicorn
import asyncio
import io
import base64
from loguru import logger

from models.embedding_model import EmbeddingModel
from models.rerank_model import RerankModel
from models.speech_to_text_model import SpeechToTextModel
from models.text_to_speech_model import TextToSpeechModel

app = FastAPI(title="AI Models API", description="OpenAI Compatible API for Multiple AI Models")

# 全局模型实例
embedding_model = None
rerank_model = None
stt_model = None
tts_model = None

# OpenAI兼容的数据模型
class EmbeddingRequest(BaseModel):
    input: Union[str, List[str]]
    model: str = "BAAI/bge-m3"
    encoding_format: str = "float"
    dimensions: Optional[int] = None

class EmbeddingData(BaseModel):
    object: str = "embedding"
    embedding: List[float]
    index: int

class EmbeddingResponse(BaseModel):
    object: str = "list"
    data: List[EmbeddingData]
    model: str
    usage: dict

class RerankRequest(BaseModel):
    model: str = "BAAI/bge-reranker-v2-m3"
    query: str
    documents: List[str]
    top_k: Optional[int] = None
    return_documents: bool = True

class RerankResult(BaseModel):
    index: int
    relevance_score: float
    document: Optional[str] = None

class RerankResponse(BaseModel):
    object: str = "list"
    data: List[RerankResult]
    model: str
    usage: dict

class TranscriptionRequest(BaseModel):
    model: str = "openai/whisper-base"
    language: Optional[str] = None
    prompt: Optional[str] = None
    response_format: str = "json"
    temperature: float = 0.0

class TranscriptionResponse(BaseModel):
    text: str

class TTSRequest(BaseModel):
    model: str = "tts-1"
    input: str
    voice: str = "alloy"
    response_format: str = "mp3"
    speed: float = 1.0

@app.on_event("startup")
async def startup_event():
    global embedding_model, rerank_model, stt_model, tts_model
    logger.info("Loading models...")
    
    try:
        embedding_model = EmbeddingModel()
        logger.info("Embedding model loaded")
        
        rerank_model = RerankModel()
        logger.info("Rerank model loaded")
        
        stt_model = SpeechToTextModel()
        logger.info("Speech-to-text model loaded")
        
        tts_model = TextToSpeechModel()
        logger.info("Text-to-speech model loaded")
        
    except Exception as e:
        logger.error(f"Error loading models: {e}")

@app.get("/v1/models")
async def list_models():
    """列出可用的模型"""
    return {
        "object": "list",
        "data": [
            {
                "id": "BAAI/bge-m3",
                "object": "model",
                "created": 1677610602,
                "owned_by": "BAAI",
                "permission": [],
                "root": "BAAI/bge-m3",
                "parent": None
            },
            {
                "id": "BAAI/bge-reranker-v2-m3",
                "object": "model",
                "created": 1677610602,
                "owned_by": "BAAI",
                "permission": [],
                "root": "BAAI/bge-reranker-v2-m3",
                "parent": None
            },
            {
                "id": "openai/whisper-base",
                "object": "model",
                "created": 1677610602,
                "owned_by": "openai",
                "permission": [],
                "root": "openai/whisper-base",
                "parent": None
            },
            {
                "id": "tts-1",
                "object": "model",
                "created": 1677610602,
                "owned_by": "openai",
                "permission": [],
                "root": "tts-1",
                "parent": None
            }
        ]
    }

@app.post("/v1/embeddings", response_model=EmbeddingResponse)
async def create_embeddings(request: EmbeddingRequest):
    """创建文本嵌入"""
    if embedding_model is None:
        raise HTTPException(status_code=503, detail="Embedding model not loaded")
    
    try:
        texts = request.input if isinstance(request.input, list) else [request.input]
        embeddings = await embedding_model.encode(texts)
        
        data = [
            EmbeddingData(
                embedding=emb.tolist(),
                index=i
            )
            for i, emb in enumerate(embeddings)
        ]
        
        return EmbeddingResponse(
            data=data,
            model=request.model,
            usage={
                "prompt_tokens": sum(len(text.split()) for text in texts),
                "total_tokens": sum(len(text.split()) for text in texts)
            }
        )
    except Exception as e:
        logger.error(f"Error in embeddings: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/v1/rerank", response_model=RerankResponse)
async def rerank_documents(request: RerankRequest):
    """重排序文档"""
    if rerank_model is None:
        raise HTTPException(status_code=503, detail="Rerank model not loaded")
    
    try:
        scores = await rerank_model.rerank(request.query, request.documents)
        
        # 按分数排序
        ranked_results = sorted(
            [(i, score, doc) for i, (score, doc) in enumerate(zip(scores, request.documents))],
            key=lambda x: x[1],
            reverse=True
        )
        
        # 应用top_k限制
        if request.top_k:
            ranked_results = ranked_results[:request.top_k]
        
        data = [
            RerankResult(
                index=original_idx,
                relevance_score=score,
                document=doc if request.return_documents else None
            )
            for original_idx, score, doc in ranked_results
        ]
        
        return RerankResponse(
            data=data,
            model=request.model,
            usage={
                "prompt_tokens": len(request.query.split()) + sum(len(doc.split()) for doc in request.documents),
                "total_tokens": len(request.query.split()) + sum(len(doc.split()) for doc in request.documents)
            }
        )
    except Exception as e:
        logger.error(f"Error in rerank: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/v1/audio/transcriptions", response_model=TranscriptionResponse)
async def create_transcription(file: UploadFile = File(...), model: str = "openai/whisper-base", language: Optional[str] = None):
    """语音转文字"""
    if stt_model is None:
        raise HTTPException(status_code=503, detail="Speech-to-text model not loaded")
    
    try:
        audio_data = await file.read()
        # 添加超时保护，防止接口挂起
        text = await asyncio.wait_for(
            stt_model.transcribe(audio_data, language=language),
            timeout=60.0  # 60秒超时
        )
        
        return TranscriptionResponse(text=text)
    except asyncio.TimeoutError:
        logger.error("Transcription timeout after 60 seconds")
        raise HTTPException(status_code=504, detail="Transcription request timed out")
    except Exception as e:
        logger.error(f"Error in transcription: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/v1/audio/speech")
async def create_speech(request: TTSRequest):
    """文字转语音"""
    if tts_model is None:
        raise HTTPException(status_code=503, detail="Text-to-speech model not loaded")
    
    try:
        audio_data = await tts_model.synthesize(
            text=request.input,
            voice=request.voice,
            speed=request.speed,
            format=request.response_format
        )
        
        return StreamingResponse(
            io.BytesIO(audio_data),
            media_type=f"audio/{request.response_format}",
            headers={"Content-Disposition": f"attachment; filename=speech.{request.response_format}"}
        )
    except Exception as e:
        logger.error(f"Error in speech synthesis: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """健康检查"""
    return {
        "status": "healthy",
        "models": {
            "embedding": embedding_model is not None,
            "rerank": rerank_model is not None,
            "stt": stt_model is not None,
            "tts": tts_model is not None
        }
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)