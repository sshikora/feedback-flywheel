"""Serve a trained model on Modal as an OpenAI-compatible endpoint that scales to zero.

Two ways to start, so the cold-start test can compare them:

- `Plain` loads the weights from the volume on every start.
- `Snapshot` loads them once, puts vLLM to sleep, and lets Modal save the container's
  memory. Later starts restore that snapshot and wake vLLM, which skips loading
  weights and starting the engine.

Both run the same vLLM version and settings as offline evaluation, with the
weights already in the `flywheel-weights` volume. Requests need the key in the
`flywheel-serve` Modal secret. Each class runs at most one container, so the
test can never start a second GPU.
"""

import os
import subprocess
import time
import urllib.request

import modal

from flywheel.evals.modal_host import GPU, L4_USD_PER_HOUR, MAX_NUM_SEQS, WEIGHTS, volume

WEIGHTS_KEY = os.environ.get("FLYWHEEL_SERVE_WEIGHTS", "qwen3.5-9b-sft-teacher-1")
# The cold-start test deploys its own app, so it can never replace the live one.
LIVE = os.environ.get("FLYWHEEL_SERVE_MODE", "live") == "live"
APP_NAME = "flywheel-serve" if LIVE else "flywheel-serve-test"
SERVED_NAME = "flywheel"
PORT = 8000
MAX_MODEL_LEN = 4096  # one sentence or short paragraph and its translation
MAX_SERVING_SEQS = 8  # at most a few comparisons at once, and a smaller cache to save
START_TIMEOUT_SECONDS = 600  # a start that takes longer than this fails, capping its cost
# How long an idle container stays up. Live, a visitor's later comparisons find it
# awake; the test wants every start cold.
IDLE_SECONDS = 180 if LIVE else 2
CPU_CORES = 4.0
MEMORY_MIB = 32768  # sleep mode moves the 17 GB of weights into this memory

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.32.0")
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "1",  # the sleep and wake routes a snapshot needs
            "TORCHINDUCTOR_COMPILE_THREADS": "1",
            # FlashInfer's sampler compiles itself on first use, and this image has no nvcc.
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            # Load every GPU kernel at start, so the snapshot holds them, not first use.
            "CUDA_MODULE_LOADING": "EAGER",
        }
    )
    .add_local_python_source("flywheel")
)
app = modal.App(APP_NAME)
secret = modal.Secret.from_name("flywheel-serve", required_keys=["VLLM_API_KEY"])
assert MAX_SERVING_SEQS <= MAX_NUM_SEQS


def _command(sleep_mode: bool) -> list[str]:
    return [
        "vllm",
        "serve",
        f"{WEIGHTS}/{WEIGHTS_KEY}",
        "--served-model-name",
        SERVED_NAME,
        "--host",
        "0.0.0.0",
        "--port",
        str(PORT),
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--max-num-seqs",
        str(MAX_SERVING_SEQS),
        "--enforce-eager",  # CUDA graphs ran out of memory on the L4, see modal_host
        "--language-model-only",
        *(["--enable-sleep-mode"] if sleep_mode else []),
    ]


def _wait_ready(process: subprocess.Popen[bytes]) -> None:
    while True:
        if process.poll() is not None:
            raise RuntimeError(f"vllm exited with {process.returncode}")
        try:
            with urllib.request.urlopen(f"http://localhost:{PORT}/health", timeout=1):
                return
        except OSError:
            time.sleep(0.5)


def _post(path: str) -> None:
    request = urllib.request.Request(f"http://localhost:{PORT}{path}", method="POST")
    with urllib.request.urlopen(request, timeout=120):
        pass


WARM_UP_TEXTS = (
    "Good morning.",
    "The market opens early on Saturdays, so we should leave before six.",
    "Scientists say the storm could bring heavy rain to the central islands by Thursday "
    "evening, and schools in several towns have already closed.",
)


def _warm_up() -> float:
    """Answer requests shaped like the app's, so first-use setup happens here.

    Same prompt, sampling settings and lengths as real traffic: a request that takes a
    different path, such as default sampling, leaves setup for the first user.
    Returns the seconds taken, which the container's log shows.
    """
    import json

    from flywheel.evals.modal_host import SAMPLING
    from flywheel.prompts import translation_prompt

    started = time.monotonic()
    for text in WARM_UP_TEXTS:
        body = json.dumps(
            {
                "model": SERVED_NAME,
                "messages": [{"role": "user", "content": translation_prompt(text, "ceb", "en")}],
                "max_tokens": 128,
                "chat_template_kwargs": {"enable_thinking": False},
                **SAMPLING,
            }
        ).encode()
        request = urllib.request.Request(
            f"http://localhost:{PORT}/v1/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {os.environ['VLLM_API_KEY']}",
            },
        )
        with urllib.request.urlopen(request, timeout=300):
            pass
    return time.monotonic() - started


@app.cls(
    image=image,
    gpu=GPU,
    cpu=CPU_CORES,
    memory=MEMORY_MIB,
    volumes={WEIGHTS: volume},
    secrets=[secret],
    timeout=START_TIMEOUT_SECONDS,
    scaledown_window=IDLE_SECONDS,
    max_containers=1,
)
@modal.concurrent(max_inputs=MAX_SERVING_SEQS)
class Plain:
    @modal.enter()
    def start(self) -> None:
        self.process = subprocess.Popen(_command(sleep_mode=False))
        _wait_ready(self.process)

    # Live, Modal's proxy auth guards every route, including vLLM's unkeyed
    # sleep and wake routes, so only the app can reach the endpoint.
    @modal.web_server(port=PORT, startup_timeout=START_TIMEOUT_SECONDS, requires_proxy_auth=LIVE)
    def serve(self) -> None:
        pass

    @modal.exit()
    def stop(self) -> None:
        self.process.terminate()


@app.cls(
    image=image,
    gpu=GPU,
    cpu=CPU_CORES,
    memory=MEMORY_MIB,
    volumes={WEIGHTS: volume},
    secrets=[secret],
    timeout=START_TIMEOUT_SECONDS,
    scaledown_window=IDLE_SECONDS,
    max_containers=1,
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
)
@modal.concurrent(max_inputs=MAX_SERVING_SEQS)
class Snapshot:
    @modal.enter(snap=True)
    def start(self) -> None:
        self.process = subprocess.Popen(_command(sleep_mode=True))
        _wait_ready(self.process)
        print(f"flywheel: warm-up before the snapshot took {_warm_up():.1f}s", flush=True)
        _post("/sleep?level=1")

    @modal.enter(snap=False)
    def wake(self) -> None:
        """Move the weights back to the GPU. The snapshot already holds the warmed-up state."""
        started = time.monotonic()
        _post("/wake_up")
        _wait_ready(self.process)
        print(f"flywheel: woke in {time.monotonic() - started:.1f}s", flush=True)

    # Live, Modal's proxy auth guards every route, including vLLM's unkeyed
    # sleep and wake routes, so only the app can reach the endpoint.
    @modal.web_server(port=PORT, startup_timeout=START_TIMEOUT_SECONDS, requires_proxy_auth=LIVE)
    def serve(self) -> None:
        pass

    @modal.exit()
    def stop(self) -> None:
        self.process.terminate()


def usd_per_second() -> float:
    """GPU, CPU and memory together, from `modal billing rates` on 2026-12-10.

    The test times each container from its wake-up request, so its start is included.
    """
    per_hour = L4_USD_PER_HOUR + CPU_CORES * 0.0473 + MEMORY_MIB / 1024 * 0.008
    return per_hour / 3600


def app_stop() -> None:
    """Stop the deployed app, so its endpoint cannot be woken until the next deploy."""
    import subprocess

    subprocess.run(["modal", "app", "stop", APP_NAME, "--yes"], check=True, capture_output=True)
