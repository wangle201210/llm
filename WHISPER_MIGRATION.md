# 语音转文字模型迁移说明

## 概述

本次更新将语音转文字模型从 `Qwen/Qwen2-Audio-7B-Instruct` 迁移到 `openai/whisper-base`，主要原因是 Qwen 模型过大，本地环境无法正常运行。

## 主要变更

### 1. 模型配置变更

- **默认模型**: `Qwen/Qwen2-Audio-7B-Instruct` → `openai/whisper-base`
- **配置文件**: `config.py` 中的 `STT_MODEL` 默认值已更新
- **依赖更新**: `requirements.txt` 中将 `openai-whisper` 从可选依赖改为必需依赖

### 2. 代码架构优化

#### 模型加载优先级
1. **主要模型**: OpenAI Whisper (whisper-base)
2. **备用模型**: Qwen2-Audio (如果本地缓存可用)
3. **最后备用**: 临时加载的 Whisper base 模型

#### 新增方法
- `_whisper_transcribe()`: 专门处理 Whisper 模型转录
- `_qwen_transcribe()`: 处理 Qwen 备用模型转录
- `_try_load_qwen_fallback()`: 尝试加载 Qwen 作为备用

### 3. 性能优势

- **模型大小**: Whisper-base (~140MB) vs Qwen2-Audio-7B (~14GB)
- **内存占用**: 显著降低，适合本地环境
- **加载速度**: 更快的模型初始化时间
- **兼容性**: 更好的跨平台支持

## 安装和使用

### 安装依赖

```bash
pip install openai-whisper>=20231117
```

或者安装完整依赖：

```bash
pip install -r requirements.txt
```

### 测试安装

运行测试脚本验证安装：

```bash
python test_whisper_stt.py
```

### 环境变量配置

可以通过环境变量自定义模型：

```bash
# 使用不同的 Whisper 模型大小
export STT_MODEL="openai/whisper-small"  # 或 tiny, base, small, medium, large

# 回退到 Qwen 模型（如果需要）
export STT_MODEL="Qwen/Qwen2-Audio-7B-Instruct"
```

## 支持的 Whisper 模型

| 模型 | 大小 | 英语专用 | 多语言 | 相对速度 | 相对准确度 |
|------|------|----------|--------|----------|------------|
| tiny | 39 MB | ✓ | ✓ | ~32x | 最低 |
| base | 74 MB | ✓ | ✓ | ~16x | 低 |
| small | 244 MB | ✓ | ✓ | ~6x | 中等 |
| medium | 769 MB | ✓ | ✓ | ~2x | 高 |
| large | 1550 MB | ✗ | ✓ | 1x | 最高 |

## 支持的音频格式

- WAV
- MP3
- FLAC
- M4A
- OGG

## 支持的语言

- 自动检测 (auto)
- 中文 (zh)
- 英语 (en)
- 日语 (ja)
- 韩语 (ko)
- 粤语 (yue)
- 德语 (de)
- 法语 (fr)
- 西班牙语 (es)
- 意大利语 (it)
- 俄语 (ru)
- 葡萄牙语 (pt)

## 故障排除

### 常见问题

1. **模型下载失败**
   ```bash
   # 手动下载模型
   python -c "import whisper; whisper.load_model('base')"
   ```

2. **内存不足**
   - 使用更小的模型：`tiny` 或 `base`
   - 确保有足够的可用内存

3. **音频格式不支持**
   - 转换音频格式为 WAV
   - 检查音频文件是否损坏

### 日志信息

查看详细的加载和转录日志：

```python
from loguru import logger
logger.add("stt_debug.log", level="DEBUG")
```

## 向后兼容性

- 现有的 API 接口保持不变
- 支持通过环境变量切换回 Qwen 模型
- 保留了原有的错误处理和备用机制

## 性能建议

1. **生产环境**: 推荐使用 `small` 或 `medium` 模型
2. **开发测试**: 使用 `base` 模型即可
3. **资源受限**: 使用 `tiny` 模型
4. **高精度需求**: 使用 `large` 模型（需要更多内存）

---

**注意**: 如果遇到任何问题，请查看日志文件或运行测试脚本进行诊断。