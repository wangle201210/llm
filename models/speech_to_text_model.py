import os
import torch
import numpy as np
import soundfile as sf
import io
from typing import Optional
from loguru import logger
import tempfile
import os
try:
    import whisper
except ImportError:
    logger.warning("OpenAI Whisper not installed, please run: pip install openai-whisper")
    whisper = None

try:
    from transformers import Qwen2AudioForConditionalGeneration, AutoProcessor
except ImportError:
    logger.warning("Transformers not installed, using fallback implementation")
    Qwen2AudioForConditionalGeneration = None
    AutoProcessor = None

class SpeechToTextModel:
    def _detect_audio_format(self, audio_data: bytes) -> str:
        """检测音频数据的格式"""
        # 检查文件头来识别音频格式
        if audio_data.startswith(b'RIFF') and b'WAVE' in audio_data[:12]:
            return '.wav'
        elif audio_data.startswith(b'ID3') or audio_data.startswith(b'\xff\xfb'):
            return '.mp3'
        elif audio_data.startswith(b'fLaC'):
            return '.flac'
        elif audio_data.startswith(b'OggS'):
            return '.ogg'
        elif audio_data.startswith(b'\x00\x00\x00') and b'ftyp' in audio_data[:20]:
            return '.m4a'
        else:
            # 默认尝试 wav 格式
            return '.wav'
    
    def __init__(self, model_name: str = "openai/whisper-base"):
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading speech-to-text model {model_name} on {self.device}")
        
        try:
            if whisper is not None:
                # 使用 OpenAI Whisper 作为主要模型
                logger.info("加载 Whisper 模型...")
                # 从完整模型名称中提取模型大小
                if "/" in model_name:
                    model_size = model_name.split("/")[-1].replace("whisper-", "")
                else:
                    model_size = model_name.replace("whisper-", "")
                
                self.model = whisper.load_model(model_size, device=self.device)
                self.processor = None  # Whisper 不需要单独的 processor
                logger.info(f"成功加载 Whisper 模型: {model_size}")
            else:
                logger.warning("OpenAI Whisper 未安装，尝试使用 Qwen 作为备用")
                self.model = None
                self.processor = None
                # 尝试加载 Qwen 作为备用
                self._try_load_qwen_fallback()
        except Exception as e:
            logger.error(f"Whisper 模型加载失败: {e}")
            logger.info("尝试使用 Qwen 作为备用模型")
            self.model = None
            self.processor = None
            self._try_load_qwen_fallback()
    
    def _try_load_qwen_fallback(self):
        """尝试加载 Qwen 作为备用模型"""
        try:
            if Qwen2AudioForConditionalGeneration is not None and AutoProcessor is not None:
                qwen_model_name = "Qwen/Qwen2-Audio-7B-Instruct"
                cache_dir = "./model_cache"
                os.makedirs(cache_dir, exist_ok=True)
                
                logger.info("尝试加载 Qwen 备用模型...")
                self.processor = AutoProcessor.from_pretrained(
                    qwen_model_name,
                    cache_dir=cache_dir,
                    local_files_only=True
                )
                self.qwen_model = Qwen2AudioForConditionalGeneration.from_pretrained(
                    qwen_model_name,
                    cache_dir=cache_dir,
                    local_files_only=True,
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                    device_map="auto" if self.device == "cuda" else None
                )
                if self.device == "cpu":
                    self.qwen_model = self.qwen_model.to(self.device)
                logger.info("成功加载 Qwen 备用模型")
            else:
                logger.warning("无可用的语音转文字模型")
        except Exception as e:
            logger.warning(f"Qwen 备用模型加载失败: {e}")
            self.qwen_model = None
    
    async def transcribe(self, audio_data: bytes, language: Optional[str] = None) -> str:
        """转录音频为文字"""
        try:
            # 优先使用 Whisper 模型
            if self.model is not None and hasattr(self.model, 'transcribe'):
                return await self._whisper_transcribe(audio_data, language)
            
            # 如果 Whisper 不可用，尝试使用 Qwen 备用模型
            if hasattr(self, 'qwen_model') and self.qwen_model is not None and self.processor is not None:
                return await self._qwen_transcribe(audio_data)
            
            # 最后使用传统的 fallback 方法
            return await self._fallback_transcribe(audio_data)
                
        except Exception as e:
            logger.error(f"Error in transcription: {e}")
            return await self._fallback_transcribe(audio_data)
    
    async def _whisper_transcribe(self, audio_data: bytes, language: Optional[str] = None) -> str:
        """使用 Whisper 模型进行转录"""
        try:
            logger.info("使用 Whisper 模型进行转录")
            
            # 检测音频格式并优先尝试
            detected_format = self._detect_audio_format(audio_data)
            audio_extensions = [detected_format] + [".wav", ".mp3", ".m4a", ".ogg", ".flac"]
            # 去重，保持顺序
            audio_extensions = list(dict.fromkeys(audio_extensions))
            
            for ext in audio_extensions:
                try:
                    # 保存临时音频文件
                    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp_file:
                        tmp_file.write(audio_data)
                        tmp_file.flush()
                    
                    # 使用 Whisper 进行转录
                    transcribe_options = {}
                    if language and language != "auto":
                        transcribe_options["language"] = language
                    
                    result = self.model.transcribe(tmp_file.name, **transcribe_options)
                    
                    # 清理临时文件
                    os.unlink(tmp_file.name)
                    
                    # 如果成功，返回结果
                    return result["text"].strip()
                    
                except Exception as format_error:
                    logger.warning(f"使用格式 {ext} 转录失败: {format_error}")
                    # 清理临时文件（如果存在）
                    try:
                        os.unlink(tmp_file.name)
                    except:
                        pass
                    continue
            
            # 如果所有格式都失败了
            logger.error("所有音频格式都无法处理")
            return "转录失败：不支持的音频格式"
            
        except Exception as e:
            logger.error(f"Whisper 转录失败: {e}")
            raise e
    
    async def _qwen_transcribe(self, audio_data: bytes) -> str:
        """使用 Qwen 模型进行转录"""
        try:
            logger.info("使用 Qwen 备用模型进行转录")
            
            # 将字节数据转换为音频数组
            try:
                # 首先尝试直接读取
                audio_array, sample_rate = sf.read(io.BytesIO(audio_data))
            except Exception as e:
                logger.warning(f"直接读取音频失败: {e}，尝试其他方法")
                # 检测音频格式并尝试保存为临时文件再读取
                detected_format = self._detect_audio_format(audio_data)
                with tempfile.NamedTemporaryFile(suffix=detected_format, delete=False) as tmp_file:
                    tmp_file.write(audio_data)
                    tmp_file.flush()
                    try:
                        audio_array, sample_rate = sf.read(tmp_file.name)
                    except Exception as tmp_error:
                        logger.warning(f"使用检测格式 {detected_format} 失败: {tmp_error}，尝试 WAV 格式")
                        # 如果检测的格式失败，尝试 WAV
                        os.unlink(tmp_file.name)
                        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wav_file:
                            wav_file.write(audio_data)
                            wav_file.flush()
                            try:
                                audio_array, sample_rate = sf.read(wav_file.name)
                            finally:
                                os.unlink(wav_file.name)
                    finally:
                        try:
                            os.unlink(tmp_file.name)
                        except:
                            pass
                        
                if audio_array is None:
                    logger.error("无法读取音频数据")
                    raise Exception("无法读取音频数据")
            
            # 确保音频是单声道
            if len(audio_array.shape) > 1:
                audio_array = np.mean(audio_array, axis=1)
            
            # Qwen2-Audio通常使用16kHz采样率
            if sample_rate != 16000:
                import librosa
                audio_array = librosa.resample(audio_array, orig_sr=sample_rate, target_sr=16000)
                sample_rate = 16000
            
            # 构建对话格式的输入
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio", "audio_url": "placeholder"},
                        {"type": "text", "text": "请转录这段音频的内容。"}
                    ]
                }
            ]
            
            # 处理音频和文本输入
            text_input = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
            inputs = self.processor(
                text=[text_input],
                audios=[audio_array],
                sampling_rate=sample_rate,
                return_tensors="pt"
            )
            
            # 移动到设备
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # 生成转录结果
            with torch.no_grad():
                generate_ids = self.qwen_model.generate(
                    **inputs,
                    max_length=2048,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None
                )
            
            # 解码结果
            generate_ids = generate_ids[:, inputs['input_ids'].size(1):]
            response = self.processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            
            return response.strip()
            
        except Exception as e:
            logger.error(f"Qwen 转录失败: {e}")
            raise e
    
    async def _fallback_transcribe(self, audio_data: bytes) -> str:
        """最后的备用转录实现"""
        try:
            # 如果所有主要方法都失败，尝试使用临时加载的 Whisper base 模型
            if whisper is not None:
                try:
                    logger.info("使用临时 Whisper base 模型进行最后尝试")
                    
                    # 检测音频格式并优先尝试
                    detected_format = self._detect_audio_format(audio_data)
                    audio_extensions = [detected_format] + [".wav", ".mp3", ".m4a", ".ogg", ".flac"]
                    # 去重，保持顺序
                    audio_extensions = list(dict.fromkeys(audio_extensions))
                    
                    for ext in audio_extensions:
                         try:
                             # 保存临时音频文件
                             with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp_file:
                                 tmp_file.write(audio_data)
                                 tmp_file.flush()
                             
                             # 临时加载 Whisper base 模型进行转录
                             temp_model = whisper.load_model("base")
                             result = temp_model.transcribe(tmp_file.name)
                             
                             # 清理临时文件
                             os.unlink(tmp_file.name)
                             
                             # 如果成功，返回结果
                             return result["text"].strip()
                             
                         except Exception as format_error:
                             logger.warning(f"使用格式 {ext} 转录失败: {format_error}")
                             # 清理临时文件（如果存在）
                             try:
                                 os.unlink(tmp_file.name)
                             except:
                                 pass
                             continue
                    
                    # 如果所有格式都失败了
                    logger.error("所有音频格式都无法处理")
                    return "转录失败：不支持的音频格式"
                        
                except Exception as whisper_error:
                    logger.error(f"临时 Whisper 转录失败: {whisper_error}")
                    return "[转录服务暂时不可用]"
            else:
                logger.warning("Whisper 未安装，请运行: pip install openai-whisper")
                return "[转录服务不可用 - 请安装 openai-whisper]"
                
        except Exception as e:
            logger.error(f"备用转录服务错误: {e}")
            return "[转录失败]"
    
    def get_supported_formats(self) -> list:
        """获取支持的音频格式"""
        return ["wav", "mp3", "flac", "m4a", "ogg"]
    
    def get_supported_languages(self) -> list:
        """获取支持的语言"""
        return ["auto", "zh", "en", "ja", "ko", "yue", "de", "fr", "es", "it", "ru", "pt"]