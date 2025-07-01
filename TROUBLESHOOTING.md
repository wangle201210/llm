# 故障排除指南

## 常见安装问题

### 1. Python版本兼容性问题

**问题**: `pkgutil` 模块没有 `ImpImporter` 属性

**原因**: Python 3.12版本与某些旧版本的包不兼容

**解决方案**:
```bash
# 方案1: 使用Python 3.11
conda create -n llm python=3.11
conda activate llm

# 方案2: 使用pyenv安装Python 3.11
pyenv install 3.11.7
pyenv local 3.11.7

# 方案3: 升级pip和setuptools
pip3 install --upgrade pip setuptools wheel
```

### 2. numpy安装失败

**问题**: numpy版本过低导致安装失败

**解决方案**:
```bash
# 先安装最新版本的numpy
pip3 install "numpy>=1.26.0"

# 然后安装其他依赖
pip3 install -r requirements-minimal.txt
```

### 3. PyAudio安装失败 (macOS)

**问题**: PyAudio需要系统级音频库

**解决方案**:
```bash
# 安装portaudio
brew install portaudio

# 然后安装PyAudio
pip3 install pyaudio
```

### 4. FunASR安装失败

**问题**: FunASR依赖复杂，可能安装失败

**解决方案**:
```bash
# 跳过FunASR，使用其他STT方案
# 在requirements.txt中注释掉funasr相关行

# 或者使用conda安装
conda install -c conda-forge funasr
```

## 运行时问题

### 1. 模型下载失败

**问题**: HuggingFace模型下载超时或失败

**解决方案**:
```bash
# 设置HuggingFace镜像
export HF_ENDPOINT=https://hf-mirror.com

# 或者手动下载模型到本地
git lfs install
git clone https://hf-mirror.com/BAAI/bge-m3
```

### 2. CUDA/GPU问题

**问题**: GPU不可用或CUDA版本不匹配

**解决方案**:
```bash
# 检查CUDA版本
nvidia-smi

# 安装对应版本的PyTorch
# 访问 https://pytorch.org/get-started/locally/ 获取安装命令

# 强制使用CPU
export DEVICE=cpu
```

### 3. 内存不足

**问题**: 模型加载时内存不足

**解决方案**:
```bash
# 减少批处理大小
export BATCH_SIZE=1

# 使用量化模型
export USE_QUANTIZATION=true

# 只加载必要的模型
export ENABLE_EMBEDDING=true
export ENABLE_RERANK=false
export ENABLE_STT=false
export ENABLE_TTS=true
```

### 4. 端口占用

**问题**: 8000端口被占用

**解决方案**:
```bash
# 查找占用端口的进程
lsof -i :8000

# 杀死进程
kill -9 <PID>

# 或者使用其他端口
export PORT=8001
```

## 性能优化

### 1. 模型加载优化

```python
# 在config.py中设置
USE_CACHE = True
MODEL_CACHE_DIR = "./model_cache"
MAX_WORKERS = 4
```

### 2. 内存优化

```python
# 启用梯度检查点
USE_GRADIENT_CHECKPOINTING = True

# 使用混合精度
USE_MIXED_PRECISION = True
```

### 3. 网络优化

```bash
# 使用nginx反向代理
docker-compose up nginx

# 启用gzip压缩
# 已在nginx.conf中配置
```

## 测试和调试

### 1. 运行测试

```bash
# 运行所有测试
python test_api.py

# 运行特定测试
python test_api.py health
python test_api.py embedding
```

### 2. 查看日志

```bash
# 查看应用日志
tail -f logs/app.log

# 查看Docker日志
docker-compose logs -f ai-models-api
```

### 3. 健康检查

```bash
# 检查服务状态
curl http://localhost:8000/health

# 检查模型列表
curl http://localhost:8000/v1/models
```

## 联系支持

如果以上解决方案都无法解决您的问题，请:

1. 检查GitHub Issues
2. 提供详细的错误日志
3. 说明您的系统环境（OS、Python版本、硬件配置）
4. 描述复现步骤

## 快速修复脚本

```bash
#!/bin/bash
# quick_fix.sh - 快速修复常见问题

echo "正在诊断和修复常见问题..."

# 升级pip
pip3 install --upgrade pip setuptools wheel

# 安装最小依赖
pip3 install fastapi uvicorn transformers torch sentence-transformers

# 检查Python版本
python3 --version

# 检查端口
lsof -i :8000 || echo "端口8000可用"

echo "修复完成，请重新运行 ./deploy.sh install"
```