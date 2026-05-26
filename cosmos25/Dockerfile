# Extends the official cosmos-predict2.5 image with our FastAPI server.
# Build with: docker build -t cosmos25-server -f cosmos25/Dockerfile cosmos25/
# (or via install_cosmos25.sh which clones the repo first)
ARG BASE_IMAGE=cosmos-predict2.5:latest
FROM ${BASE_IMAGE}

# fastapi + a few extras for our HTTP wrapper. uvicorn[standard] may already
# be in the base image; reinstall is harmless.
RUN python -m pip install --no-cache-dir \
        fastapi \
        "uvicorn[standard]" \
        requests \
        pillow

WORKDIR /workspace
COPY server.py /workspace/server.py
COPY entrypoint.sh /workspace/entrypoint.sh
RUN chmod +x /workspace/entrypoint.sh

ENV PYTHONUNBUFFERED=1
ENV NCCL_P2P_DISABLE=0
ENV NCCL_IB_DISABLE=1

EXPOSE 8770
ENTRYPOINT ["/workspace/entrypoint.sh"]
