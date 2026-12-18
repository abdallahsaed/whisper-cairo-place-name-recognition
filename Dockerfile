# Cairo place-name ASR: Whisper Small + phoneme-retrieval prompting (v4) + LoRA. CPU only, fully offline at run time.
# Default command: loads the saved models and evaluates them on held-out test data (< 5 min). No training.
FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 HF_HOME=/opt/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    OMP_NUM_THREADS=4 TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir transformers==5.27.0 peft==0.22.0 accelerate==1.16.0 librosa==1.1.0 soundfile==0.14.0 \
    numpy==2.5.5 pandas==3.1.2 jellyfish==1.3.0 rapidfuzz==4.0.0 wordfreq==3.1.1 imageio-ffmpeg==0.8.2
# bake Whisper Small (pinned revision) into the image
RUN HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 python -c "from transformers import WhisperForConditionalGeneration as W, WhisperProcessor as P; r='973afd24965f72e36ca33b3055d56a652f456b4d'; P.from_pretrained('openai/whisper-small', revision=r); W.from_pretrained('openai/whisper-small', revision=r)"
WORKDIR /app
COPY README.md /app/README.md
COPY docker/README.md /app/README_DOCKER.md
COPY cairo_biasing /app/project/cairo_biasing
COPY recording_kit /app/project/recording_kit
COPY cairo_biasing/src/cairo_asr.py cairo_biasing/src/methods.py /app/src/
COPY cairo_biasing/lora/lora_adapter /app/lora_adapter
COPY cairo_biasing/lora/logs /app/logs
COPY recording_kit/cairo_sheets_gazetteer.csv /app/gazetteer.csv
COPY cairo_biasing/test/devset.csv /app/data/cairo_test.csv
COPY cairo_biasing/results_cairotest_summary.csv /app/data/results_cairotest_summary.csv
COPY cairo_biasing/test/audio /app/data/audio
COPY docker/run_batch.py /app/run_batch.py
RUN python -c "import wave,glob; wave.open(sorted(glob.glob('/app/data/audio/*.wav'))[0]).close()" || (echo 'test audio is a Git LFS pointer: checkout with lfs: true' && exit 1)
CMD ["python", "/app/run_batch.py"]
