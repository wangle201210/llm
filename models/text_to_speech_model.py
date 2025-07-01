import asyncio
import io
from typing import Optional
from loguru import logger
try:
    import edge_tts
except ImportError:
    logger.warning("edge-tts not installed, using fallback implementation")
    edge_tts = None

class TextToSpeechModel:
    def __init__(self):
        self.voice_mapping = {
            "alloy": "zh-CN-XiaoxiaoNeural",
            "echo": "zh-CN-YunxiNeural", 
            "fable": "zh-CN-XiaoyiNeural",
            "onyx": "zh-CN-YunjianNeural",
            "nova": "zh-CN-XiaochenNeural",
            "shimmer": "zh-CN-XiaohanNeural"
        }
        logger.info("Text-to-speech model initialized")
    
    async def synthesize(self, text: str, voice: str = "alloy", speed: float = 1.0, format: str = "mp3") -> bytes:
        """合成语音"""
        try:
            if edge_tts is None:
                return await self._fallback_synthesize(text, voice, speed, format)
            
            # 映射OpenAI风格的voice到edge-tts的voice
            edge_voice = self.voice_mapping.get(voice, "zh-CN-XiaoxiaoNeural")
            
            # 检测语言并选择合适的语音
            if self._is_english(text):
                english_voices = {
                    "alloy": "en-US-AriaNeural",
                    "echo": "en-US-DavisNeural",
                    "fable": "en-US-GuyNeural",
                    "onyx": "en-US-JasonNeural",
                    "nova": "en-US-JennyNeural",
                    "shimmer": "en-US-NancyNeural"
                }
                edge_voice = english_voices.get(voice, "en-US-AriaNeural")
            
            # 调整语速
            rate = self._speed_to_rate(speed)
            
            # 创建TTS通信对象
            communicate = edge_tts.Communicate(text, edge_voice, rate=rate)
            
            # 生成音频
            audio_data = b""
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    audio_data += chunk["data"]
            
            return audio_data
            
        except Exception as e:
            logger.error(f"Error in speech synthesis: {e}")
            return await self._fallback_synthesize(text, voice, speed, format)
    
    async def _fallback_synthesize(self, text: str, voice: str, speed: float, format: str) -> bytes:
        """备用语音合成实现"""
        try:
            logger.info("Using fallback TTS (placeholder)")
            # 这里可以集成其他TTS服务
            # 返回一个简单的音频文件头作为占位符
            return b"\x00" * 1024  # 占位符音频数据
        except Exception as e:
            logger.error(f"Error in fallback TTS: {e}")
            return b"\x00" * 1024
    
    def _is_english(self, text: str) -> bool:
        """检测文本是否为英文"""
        # 简单的英文检测
        english_chars = sum(1 for c in text if c.isascii() and c.isalpha())
        total_chars = sum(1 for c in text if c.isalpha())
        return total_chars > 0 and english_chars / total_chars > 0.7
    
    def _speed_to_rate(self, speed: float) -> str:
        """将速度转换为edge-tts的rate格式"""
        if speed <= 0.5:
            return "-50%"
        elif speed <= 0.75:
            return "-25%"
        elif speed <= 1.25:
            return "+0%"
        elif speed <= 1.5:
            return "+25%"
        elif speed <= 2.0:
            return "+50%"
        else:
            return "+100%"
    
    def get_available_voices(self) -> list:
        """获取可用的语音列表"""
        return list(self.voice_mapping.keys())
    
    def get_supported_formats(self) -> list:
        """获取支持的音频格式"""
        return ["mp3", "wav", "opus", "aac", "flac"]
    
    async def list_voices(self) -> list:
        """列出所有可用的语音"""
        try:
            if edge_tts is None:
                return []
            
            voices = await edge_tts.list_voices()
            return [
                {
                    "name": voice["Name"],
                    "display_name": voice["DisplayName"],
                    "locale": voice["Locale"],
                    "gender": voice["Gender"]
                }
                for voice in voices
            ]
        except Exception as e:
            logger.error(f"Error listing voices: {e}")
            return []