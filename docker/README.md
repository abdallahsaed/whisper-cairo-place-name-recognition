# Submission image: Cairo place-name ASR

    docker pull <dockerhub-user>/dsai456-2627-<team>:final
    docker run --rm <dockerhub-user>/dsai456-2627-<team>:final

The default command loads the saved models (Whisper Small, revision 973afd2, and our LoRA adapter) and, on CPU only, without
network or training:
1. evaluates Whisper Small, v4 retrieval prompting and v4 + LoRA on the first 20 clips of the held-out synthetic Cairo test set
   (place-name recall and WER),
2. prints an error analysis (names fixed, broken, still wrong),
3. prints the LoRA training curve from the saved training log (`/app/logs/train_loss.csv`),
4. prints the saved full-test results (150 clips) and the real-speech Common Voice results.
Run time is about 2–3 minutes on a 4-core laptop. Decoding is greedy and seeds are fixed, so the numbers repeat.

Options: `-e N_CLIPS=150` for the full test set (about 15 minutes), `-v "$PWD/out:/out"` to save results.csv, summary.md and
training_loss.csv, `-v "$PWD/my_audio:/in"` to transcribe your own recordings instead.
Project code is in `/app/project`, the main README in `/app/README.md`.
