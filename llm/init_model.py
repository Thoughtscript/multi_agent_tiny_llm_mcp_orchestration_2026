"""Download the model into the Hugging Face cache (HF_HOME) before serving."""

import os
import sys
import time

from huggingface_hub import snapshot_download


def main() -> int:
    model_id = os.getenv("HF_MODEL_ID", "Qwen/Qwen3.5-0.8B")
    attempts = int(os.getenv("HF_INIT_ATTEMPTS", "5"))
    for attempt in range(1, attempts + 1):
        try:
            path = snapshot_download(model_id)
            print(f"Model {model_id} cached at {path}", flush=True)
            return 0
        except Exception as error:  # Network errors vary by transport.
            print(f"Download attempt {attempt}/{attempts} failed: {error}", file=sys.stderr, flush=True)
            if attempt < attempts:
                time.sleep(min(60, 5 * attempt))
    return 1


if __name__ == "__main__":
    sys.exit(main())
