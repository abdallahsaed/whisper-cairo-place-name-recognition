# Cairo place-name ASR (Whisper Small + phoneme retrieval prompting + LoRA) - batch evaluation image.
# Runs fully offline: Whisper Small weights and the LoRA adapter are baked in at build time.
FROM python:3.12-slim
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PYTHONUNBUFFERED=1 HF_HOME=/opt/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
RUN pip install --no-cache-dir torch --index-url ${TORCH_INDEX} \
 && pip install --no-cache-dir "transformers>=4.45" peft accelerate librosa soundfile pandas numpy jellyfish rapidfuzz wordfreq imageio-ffmpeg
# bake the model (pinned revision) so the container needs no network
RUN HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 python -c "from transformers import WhisperForConditionalGeneration as W, WhisperProcessor as P; r='973afd24965f72e36ca33b3055d56a652f456b4d'; P.from_pretrained('openai/whisper-small', revision=r); W.from_pretrained('openai/whisper-small', revision=r)"
WORKDIR /app
COPY cairo_biasing/src/cairo_asr.py cairo_biasing/src/methods.py /app/src/
COPY cairo_biasing/lora/lora_adapter /app/lora_adapter
COPY recording_kit/cairo_sheets_gazetteer.csv /app/gazetteer.csv
COPY cairo_biasing/test/devset.csv /app/data/cairo_test.csv
COPY cairo_biasing/test/audio /app/data/audio
COPY docker/run_batch.py /app/run_batch.py
RUN python -c "import wave,glob; f=sorted(glob.glob('/app/data/audio/*.wav'))[0]; wave.open(f).close()" || (echo 'test audio is a Git LFS pointer: checkout with lfs: true' && exit 1)
ENTRYPOINT ["python", "/app/run_batch.py"]
