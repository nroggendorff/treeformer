FROM pytorch/pytorch:2.14.0-cuda13.0-cudnn9-runtime

RUN pip install --no-cache-dir --break-system-packages \
    datasets \
    transformers \
    tokenizers \
    tqdm \
    safetensors

ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    PYTHONPATH=/app/src \
    TQDM_MININTERVAL=5

COPY src /app/src/

WORKDIR /app/run

ENTRYPOINT ["bash", "/app/src/entrypoint.sh"]
CMD ["train"]
