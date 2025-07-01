#!/bin/bash

# 快速修复脚本 - 解决常见的Python兼容性问题

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 打印函数
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

print_info "=== AI模型API服务 - 快速修复工具 ==="

# 检查Python版本
print_info "检查Python版本..."
PYTHON_VERSION=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
print_info "当前Python版本: $PYTHON_VERSION"

if [[ "$PYTHON_VERSION" == "3.12" ]]; then
    print_warning "检测到Python 3.12，可能存在兼容性问题"
    print_info "建议使用Python 3.11或3.10"
fi

# 升级核心工具
print_info "升级pip和核心工具..."
pip3 install --upgrade pip setuptools wheel

# 检查并安装核心依赖
print_info "安装核心依赖..."
core_packages=(
    "fastapi>=0.104.1"
    "uvicorn>=0.24.0"
    "pydantic>=2.5.0"
    "python-multipart>=0.0.6"
    "aiofiles>=23.2.1"
    "requests>=2.31.0"
    "loguru>=0.7.2"
)

for package in "${core_packages[@]}"; do
    print_info "安装 $package"
    pip3 install "$package" || print_warning "$package 安装失败，跳过"
done

# 安装AI相关依赖
print_info "安装AI模型依赖..."
ai_packages=(
    "numpy>=1.26.0"
    "torch>=2.1.0"
    "transformers>=4.36.0"
    "sentence-transformers>=2.2.2"
    "scipy>=1.11.4"
)

for package in "${ai_packages[@]}"; do
    print_info "安装 $package"
    pip3 install "$package" || print_warning "$package 安装失败，跳过"
done

# 安装音频相关依赖（可选）
print_info "安装音频处理依赖（可选）..."
audio_packages=(
    "soundfile>=1.0.4"
    "librosa>=0.10.1"
    "edge-tts>=6.1.9"
)

for package in "${audio_packages[@]}"; do
    print_info "安装 $package"
    pip3 install "$package" || print_warning "$package 安装失败，跳过"
done

# 检查端口占用
print_info "检查端口8000占用情况..."
if lsof -i :8000 >/dev/null 2>&1; then
    print_warning "端口8000被占用"
    print_info "占用进程:"
    lsof -i :8000
    print_info "如需释放端口，请运行: lsof -ti:8000 | xargs kill -9"
else
    print_success "端口8000可用"
fi

# 创建必要目录
print_info "创建必要目录..."
mkdir -p logs
mkdir -p model_cache
mkdir -p temp

# 检查配置文件
if [ -f "config.py" ]; then
    print_success "配置文件存在"
else
    print_error "配置文件不存在"
fi

# 运行简单测试
print_info "运行基础测试..."
python3 -c "
import fastapi
import uvicorn
import pydantic
print('核心依赖导入成功')
" && print_success "基础依赖测试通过" || print_error "基础依赖测试失败"

print_info "=== 修复完成 ==="
print_info "建议下一步操作:"
print_info "1. 运行: ./deploy.sh install"
print_info "2. 如果仍有问题，查看: cat TROUBLESHOOTING.md"
print_info "3. 启动服务: ./deploy.sh start"
print_info "4. 测试服务: python3 test_api.py"

print_success "快速修复脚本执行完成！"