#!/bin/bash

# AI Models API 部署脚本

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 打印带颜色的消息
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

# 检查命令是否存在
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# 检查Python版本
check_python() {
    if command_exists python3; then
        PYTHON_VERSION=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
        print_info "Python版本: $PYTHON_VERSION"
        
        # 检查版本是否 >= 3.8
        if python3 -c 'import sys; exit(0 if sys.version_info >= (3, 8) else 1)'; then
            print_success "Python版本检查通过"
        else
            print_error "需要Python 3.8或更高版本"
            exit 1
        fi
    else
        print_error "未找到Python3，请先安装Python 3.8+"
        exit 1
    fi
}

# 检查依赖
check_dependencies() {
    print_info "检查系统依赖..."
    
    # 检查pip
    if ! command_exists pip3; then
        print_error "未找到pip3，请先安装pip"
        exit 1
    fi
    
    # 检查git（可选）
    if ! command_exists git; then
        print_warning "未找到git，某些功能可能受限"
    fi
    
    print_success "依赖检查完成"
}

# 安装Python依赖
install_python_deps() {
    print_info "安装Python依赖..."
    
    # 首先尝试安装最小化依赖
    if [ -f "requirements-minimal.txt" ]; then
        print_info "尝试安装最小化依赖..."
        if pip3 install -r requirements-minimal.txt; then
            print_success "最小化依赖安装成功"
        else
            print_warning "最小化依赖安装失败，尝试完整依赖..."
            if [ -f "requirements.txt" ]; then
                pip3 install -r requirements.txt || {
                    print_error "依赖安装失败"
                    print_info "建议解决方案:"
                    print_info "1. 升级pip: pip3 install --upgrade pip"
                    print_info "2. 使用conda环境: conda create -n llm python=3.11"
                    print_info "3. 手动安装核心依赖: pip3 install fastapi uvicorn transformers torch"
                    exit 1
                }
            fi
        fi
    elif [ -f "requirements.txt" ]; then
        pip3 install -r requirements.txt || {
            print_error "依赖安装失败"
            print_info "建议解决方案:"
            print_info "1. 升级pip: pip3 install --upgrade pip"
            print_info "2. 使用conda环境: conda create -n llm python=3.11"
            print_info "3. 手动安装核心依赖: pip3 install fastapi uvicorn transformers torch"
            exit 1
        }
    else
        print_error "未找到requirements.txt文件"
        exit 1
    fi
    
    print_success "Python依赖安装完成"
}

# 创建必要的目录
setup_directories() {
    print_info "创建必要的目录..."
    
    mkdir -p logs
    mkdir -p models_cache
    
    print_success "目录创建完成"
}

# 检查配置
check_config() {
    print_info "检查配置..."
    
    # 检查必要的文件
    required_files=("main.py" "start.py" "config.py" "models/__init__.py")
    
    for file in "${required_files[@]}"; do
        if [ ! -f "$file" ]; then
            print_error "缺少必要文件: $file"
            exit 1
        fi
    done
    
    print_success "配置检查完成"
}

# 启动服务
start_service() {
    print_info "启动AI Models API服务..."
    
    # 检查端口是否被占用
    PORT=${PORT:-8000}
    if lsof -Pi :$PORT -sTCP:LISTEN -t >/dev/null 2>&1; then
        print_warning "端口 $PORT 已被占用，请检查是否有其他服务在运行"
        print_info "您可以设置环境变量 PORT 来使用其他端口"
        print_info "例如: PORT=8001 ./deploy.sh start"
        exit 1
    fi
    
    print_info "在端口 $PORT 启动服务..."
    python3 start.py
}

# 运行测试
run_tests() {
    print_info "运行API测试..."
    
    if [ -f "test_api.py" ]; then
        python3 test_api.py
    else
        print_warning "未找到测试文件 test_api.py"
    fi
}

# Docker部署
deploy_docker() {
    print_info "使用Docker部署..."
    
    if ! command_exists docker; then
        print_error "未找到Docker，请先安装Docker"
        exit 1
    fi
    
    if ! command_exists docker-compose; then
        print_error "未找到docker-compose，请先安装docker-compose"
        exit 1
    fi
    
    print_info "构建并启动Docker容器..."
    docker-compose up --build -d
    
    print_success "Docker部署完成"
    print_info "服务运行在: http://localhost:8000"
    print_info "查看日志: docker-compose logs -f"
    print_info "停止服务: docker-compose down"
}

# 停止Docker服务
stop_docker() {
    print_info "停止Docker服务..."
    
    if command_exists docker-compose; then
        docker-compose down
        print_success "Docker服务已停止"
    else
        print_error "未找到docker-compose"
        exit 1
    fi
}

# 显示帮助信息
show_help() {
    echo "AI Models API 部署脚本"
    echo ""
    echo "用法: $0 [命令]"
    echo ""
    echo "命令:"
    echo "  install     安装依赖并设置环境"
    echo "  start       启动服务（本地模式）"
    echo "  test        运行API测试"
    echo "  docker      使用Docker部署"
    echo "  stop        停止Docker服务"
    echo "  help        显示此帮助信息"
    echo ""
    echo "环境变量:"
    echo "  PORT        服务端口（默认: 8000）"
    echo "  HOST        服务地址（默认: 0.0.0.0）"
    echo "  LOG_LEVEL   日志级别（默认: INFO）"
    echo ""
    echo "示例:"
    echo "  $0 install          # 安装依赖"
    echo "  $0 start            # 启动服务"
    echo "  PORT=8001 $0 start  # 在端口8001启动服务"
    echo "  $0 docker           # Docker部署"
    echo "  $0 test             # 运行测试"
}

# 主函数
main() {
    case "${1:-help}" in
        "install")
            print_info "开始安装..."
            check_python
            check_dependencies
            install_python_deps
            setup_directories
            check_config
            print_success "安装完成！"
            print_info "运行 '$0 start' 启动服务"
            ;;
        "start")
            print_info "启动服务..."
            check_python
            check_config
            start_service
            ;;
        "test")
            run_tests
            ;;
        "docker")
            deploy_docker
            ;;
        "stop")
            stop_docker
            ;;
        "help")
            show_help
            ;;
        *)
            print_error "未知命令: $1"
            show_help
            exit 1
            ;;
    esac
}

# 运行主函数
main "$@"