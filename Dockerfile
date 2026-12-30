# 个人 AI 助理 — 应用容器（FastAPI + LangGraph)
#
# 设计取舍：
#   - 基础镜像 python:3.12-slim，运行时只装 API 模式需要的依赖；
#   - 跳过本地模型与离线评估重依赖（torch/CUDA/sentence-transformers/transformers/
#     datasets/ragas）——默认 EMBEDDING_MODE=api、USE_RERANK=false 不需要它们，
#     否则镜像会膨胀到数 GB（本地 BGE 模型 / RAGAS 评估请在宿主机用 uv sync 跑）；
#     注意 pandas 不能跳过：pymilvus 的 orm/schema.py 在 import 时就会 `import pandas`；
#   - 用 uv sync --frozen 严格按 uv.lock 安装，保证容器与宿主机依赖版本一致；
#   - 基础设施（PG/MinIO/Milvus/etcd）由 docker-compose.yml 提供，app 用
#     network_mode: host 通过 127.0.0.1 访问它们（见 compose 的 app 服务）。

FROM python:3.12-slim

# PYTHONDONTWRITEBYTECODE：不写 .pyc 文件；PYTHONUNBUFFERED：日志即时输出；
# UV_PROJECT_ENVIRONMENT + PATH：把 venv 装在 /opt/venv 并让 python/uvicorn 直接用 venv 里的
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# 不装 curl/系统包：healthcheck 改用 python 标准库 urllib（见 compose），
# 避免 apt-get 访问 deb.debian.org 在本机网络下卡住，同时减小镜像体积

# 安装 uv（与宿主机版本一致）：从阿里云 PyPI 镜像装，避免从 ghcr.io 拉 uv 镜像（本机网络实测极慢）
RUN pip install --no-cache-dir \
    --index-url http://mirrors.cloud.aliyuncs.com/pypi/simple/ \
    --trusted-host mirrors.cloud.aliyuncs.com \
    uv==0.9.24

# 先只复制依赖清单，利用 Docker 层缓存：业务代码改动不会重装依赖
COPY pyproject.toml uv.lock ./

# --frozen：严格按 uv.lock 不更新锁文件；--no-dev：不装 langgraph-cli 等开发依赖；
# --no-install-project：项目不是打包库，跳过安装项目自身；
# --no-install-package：跳过上面列出的本地模型/评估重依赖及其 CUDA 依赖
RUN uv sync --frozen --no-dev --no-install-project \
    --no-install-package torch \
    --no-install-package sentence-transformers \
    --no-install-package transformers \
    --no-install-package datasets \
    --no-install-package ragas \
    --no-install-package cuda-bindings \
    --no-install-package cuda-pathfinder \
    --no-install-package nvidia-cublas-cu12 \
    --no-install-package nvidia-cuda-cupti-cu12 \
    --no-install-package nvidia-cuda-nvrtc-cu12 \
    --no-install-package nvidia-cuda-runtime-cu12 \
    --no-install-package nvidia-cudnn-cu12 \
    --no-install-package nvidia-cufft-cu12 \
    --no-install-package nvidia-cufile-cu12 \
    --no-install-package nvidia-curand-cu12 \
    --no-install-package nvidia-cusolver-cu12 \
    --no-install-package nvidia-cusparse-cu12 \
    --no-install-package nvidia-cusparselt-cu12 \
    --no-install-package nvidia-nccl-cu12 \
    --no-install-package nvidia-nvjitlink-cu12 \
    --no-install-package nvidia-nvshmem-cu12 \
    --no-install-package nvidia-nvtx-cu12 \
    --no-install-package triton \
    --no-install-package sympy \
    --no-install-package scipy

# 复制业务代码（.dockerignore 已排除 .env / data / logs / docs / test 等）
COPY . .

# 运行时目录：日志（logs_setup 写 logs/app.log）与记忆（memory/MEMORY.md，compose 会挂卷）
RUN mkdir -p logs memory

EXPOSE 1000

# 实际监听地址/端口由 APP_HOST / APP_PORT 环境变量控制（默认 0.0.0.0:1000）
CMD ["python", "app.py"]
