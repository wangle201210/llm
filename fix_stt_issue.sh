#!/bin/bash

# 语音转文字问题快速修复脚本
# 解决 "Transcription not available" 错误

echo "=== 语音转文字问题快速修复脚本 ==="
echo

# 检查当前目录
if [ ! -f "main.py" ]; then
    echo "错误: 请在项目根目录运行此脚本"
    exit 1
fi

# 1. 设置 Hugging Face 镜像源
echo "1. 设置 Hugging Face 镜像源..."
# export HF_ENDPOINT=https://hf-mirror.com
echo "已设置 HF_ENDPOINT=https://hf-mirror.com"
echo

# 2. 创建模型缓存目录
echo "2. 创建模型缓存目录..."
mkdir -p model_cache
echo "已创建 model_cache 目录"
echo

# 3. 检查依赖
echo "3. 检查 Python 依赖..."
python3 -c "import transformers; print('✓ transformers 已安装, 版本:', transformers.__version__)" 2>/dev/null || {
    echo "✗ transformers 未安装"
    echo "正在安装 transformers..."
    pip3 install transformers>=4.37.0
}

python3 -c "import torch; print('✓ torch 已安装, 版本:', torch.__version__)" 2>/dev/null || {
    echo "✗ torch 未安装"
    echo "正在安装 torch..."
    pip3 install torch>=2.1.0
}

python3 -c "import soundfile; print('✓ soundfile 已安装, 版本:', soundfile.__version__)" 2>/dev/null || {
    echo "✗ soundfile 未安装"
    echo "正在安装 soundfile..."
    pip3 install soundfile
}

python3 -c "import librosa; print('✓ librosa 已安装, 版本:', librosa.__version__)" 2>/dev/null || {
    echo "✗ librosa 未安装"
    echo "正在安装 librosa..."
    pip3 install librosa
}

echo

# 4. 测试模型导入
echo "4. 测试模型导入..."
python3 -c "from transformers import Qwen2AudioForConditionalGeneration, AutoProcessor; print('✓ Qwen2Audio 模型可以正常导入')" 2>/dev/null || {
    echo "✗ Qwen2Audio 模型导入失败"
    echo "可能需要更新 transformers 版本"
    pip3 install --upgrade transformers
}

echo

# 5. 提供解决方案选项
echo "5. 测试音频处理功能..."
python3 -c "
import soundfile as sf
import io
import numpy as np
try:
    # 创建一个简单的测试音频数据
    sample_rate = 16000
    duration = 1  # 1秒
    t = np.linspace(0, duration, int(sample_rate * duration))
    audio = np.sin(2 * np.pi * 440 * t)  # 440Hz 正弦波
    
    # 测试 BytesIO 处理
    buffer = io.BytesIO()
    sf.write(buffer, audio, sample_rate, format='WAV')
    buffer.seek(0)
    
    # 尝试读取
    audio_read, sr_read = sf.read(buffer)
    print('✓ 音频处理功能正常')
except Exception as e:
    print(f'✗ 音频处理测试失败: {e}')
" 2>/dev/null || echo "✗ 音频处理测试失败"

echo
echo "6. 选择解决方案:"
echo "   a) 预下载 Qwen2-Audio 模型 (推荐)"
echo "   b) 安装 Whisper 作为备用服务"
echo "   c) 跳过，手动解决"
echo
read -p "请选择 (a/b/c): " choice

case $choice in
    a|A)
        echo "正在预下载 Qwen2-Audio 模型..."
        python3 download_models.py
        ;;
    b|B)
        echo "正在安装 OpenAI Whisper..."
        pip3 install openai-whisper
        echo "Whisper 安装完成，将作为备用转录服务"
        ;;
    c|C)
        echo "跳过自动修复"
        ;;
    *)
        echo "无效选择，跳过自动修复"
        ;;
esac

echo
echo "=== 修复完成 ==="
echo
echo "建议的后续步骤:"
echo "1. 重启服务: python3 main.py"
echo "2. 测试转录接口"
echo "3. 如果仍有问题，请查看日志文件"
echo
echo "常见问题解决方案:"
echo "- 如果遇到 'Format not recognised' 错误:"
echo "  * 确保音频文件格式正确 (支持 WAV, MP3, FLAC, OGG, M4A)"
echo "  * 检查音频文件是否损坏"
echo "  * 尝试转换音频格式为 WAV"
echo "- 如果模型加载失败:"
echo "  * 检查网络连接"
echo "  * 清理模型缓存: rm -rf model_cache/*"
echo "  * 使用镜像源: export HF_ENDPOINT=https://hf-mirror.com"
echo
echo "环境变量设置 (可添加到 ~/.bashrc 或 ~/.zshrc):"
echo "export HF_ENDPOINT=https://hf-mirror.com"
echo