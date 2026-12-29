"""Serve the live models on Modal as an OpenAI-compatible endpoint that scales to zero.

The endpoint serves each language's live version under the language's code, merged
while one language is live and as adapters on the shared base from the second
(`flywheel.serve.live`). A small CPU route on the same app publishes which languages
are live, for the app to read without waking the GPU.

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
from typing import Any

import modal

from flywheel import languages
from flywheel.evals.modal_host import GPU, L4_USD_PER_HOUR, MAX_NUM_SEQS, WEIGHTS, volume
from flywheel.serve import live

DEFAULT_WEIGHTS = "qwen3.5-9b-sft-teacher-1"
BASE_KEY = "hf--Qwen--Qwen3.5-9B"
MAX_LORA_RANK = 64
LANGUAGES_DIR = "/root/configs/languages"  # for the prompt's language names


def _default_served() -> list[live.Served]:
    """The first language's merged model, for the cold-start test, which sets only weights."""
    first = languages.load().first()
    source = first.source or "en"
    return [
        live.Served(
            target=first.code,
            source=source,
            target_name=first.name,
            source_name=languages.name(source),
            run=os.environ.get("FLYWHEEL_SERVE_WEIGHTS") or DEFAULT_WEIGHTS,
        )
    ]


# What the deploy serves: set by `flywheel serve deploy` from the registry. The
# containers import this module again, so they get the same through their environment.
SERVED = (
    live.decode(os.environ["FLYWHEEL_SERVE_LIVE"])
    if os.environ.get("FLYWHEEL_SERVE_LIVE")
    else _default_served()
)
SHAPE = live.shape_for(len(SERVED), live.parse_shape(os.environ.get("FLYWHEEL_SERVE_SHAPE")))
WEIGHTS_KEY = SERVED[0].run if SHAPE == "merged" else BASE_KEY
# The cold-start test deploys its own app, so it can never replace the live one.
LIVE = os.environ.get("FLYWHEEL_SERVE_MODE", "live") == "live"
APP_NAME = "flywheel-serve" if LIVE else "flywheel-serve-test"
SERVED_NAME = live.LEGACY_NAME  # the cold-start and adapter tests ask for this name
PORT = 8000
MAX_MODEL_LEN = 4096  # one sentence or short paragraph and its translation
MAX_SERVING_SEQS = 8  # at most a few comparisons at once, and a smaller cache to save
START_TIMEOUT_SECONDS = 600  # a start that takes longer than this fails, capping its cost
# How long an idle container stays up. Live, a visitor's later comparisons find it
# awake; the test wants every start cold.
IDLE_SECONDS = 180 if LIVE else 2
CPU_CORES = 4.0
MEMORY_MIB = 32768  # sleep mode moves the 17 GB of weights into this memory

# The containers import this module again, so they need the same choices the deploy
# made: which app, and what it serves.
DEPLOY_ENV = {
    "FLYWHEEL_SERVE_MODE": "live" if LIVE else "test",
    "FLYWHEEL_SERVE_LIVE": live.encode(SERVED),
    "FLYWHEEL_SERVE_SHAPE": SHAPE,
    languages.ENV: LANGUAGES_DIR,
}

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
            **DEPLOY_ENV,
        }
    )
    .add_local_dir(languages.directory(), LANGUAGES_DIR)
    .add_local_python_source("flywheel")
)
# The list of live languages runs on a small CPU container, so reading it never wakes the GPU.
list_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("fastapi[standard]>=0.115,<1", "pydantic>=2,<3")
    .env(DEPLOY_ENV)
    .add_local_dir(languages.directory(), LANGUAGES_DIR)
    .add_local_python_source("flywheel")
)
app = modal.App(APP_NAME)
secret = modal.Secret.from_name("flywheel-serve", required_keys=["VLLM_API_KEY"])
assert MAX_SERVING_SEQS <= MAX_NUM_SEQS


# The adapter test: one base model with each trained model's LoRA adapter on top,
# so one GPU could serve every language. Test only, for now.
ADAPTERS = {"cebuano": "qwen3.5-9b-sft-teacher-1", "human-pairs": "qwen3.5-9b-sft-opus-1"}
ADAPTER_DIR = f"{WEIGHTS}/adapters"
DRIVER_TIMEOUT_SECONDS = 2400  # the adapter test stops here, about $0.80 of GPU time at most


def _test_adapter_args() -> list[str]:
    return [
        f"{WEIGHTS}/{BASE_KEY}",
        "--served-model-name",
        SERVED_NAME,
        "--enable-lora",
        "--max-lora-rank",
        str(MAX_LORA_RANK),
        "--max-loras",
        str(len(ADAPTERS)),
        "--lora-modules",
        *(f"{name}={ADAPTER_DIR}/{key}" for name, key in ADAPTERS.items()),
    ]


def _command(sleep_mode: bool, model: list[str] | None = None) -> list[str]:
    """vLLM's command line. `model` names what to serve; by default, the live set."""
    served = model or live.model_args(SERVED, SHAPE, WEIGHTS, BASE_KEY, MAX_LORA_RANK)
    return [
        "vllm",
        "serve",
        *served,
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


def _warm_up(model: str, language: str) -> float:
    """Answer requests shaped like the app's, so first-use setup happens here.

    Same prompt, sampling settings and lengths as real traffic: a request that takes a
    different path, such as default sampling, leaves setup for the first user.
    Returns the seconds taken, which the container's log shows.
    """
    import json

    from flywheel.evals.modal_host import SAMPLING
    from flywheel.prompts import translation_prompt

    source = languages.load().target(language).source
    started = time.monotonic()
    for text in WARM_UP_TEXTS:
        body = json.dumps(
            {
                "model": model,
                "messages": [
                    {"role": "user", "content": translation_prompt(text, language, source)}
                ],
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
        took = sum(_warm_up(s.target, s.target) for s in SERVED)
        print(f"flywheel: warm-up before the snapshot took {took:.1f}s", flush=True)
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


@app.function(image=list_image, cpu=0.25, memory=256, scaledown_window=60)
@modal.fastapi_endpoint(method="GET", requires_proxy_auth=LIVE)
def live_languages() -> dict[str, Any]:
    """Which languages the endpoint serves, and the model name to ask for each.

    Behind the same proxy auth as the endpoint. Never wakes the GPU.
    """
    return {"languages": live.published(SERVED)}


if not LIVE:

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
    class Adapters:
        """The base model with every adapter, loading from the volume on each start."""

        @modal.enter()
        def start(self) -> None:
            self.process = subprocess.Popen(_command(False, _test_adapter_args()))
            _wait_ready(self.process)

        @modal.web_server(port=PORT, startup_timeout=START_TIMEOUT_SECONDS)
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
    class AdapterSnapshot:
        """The same, restored from a snapshot taken after every adapter has answered."""

        @modal.enter(snap=True)
        def start(self) -> None:
            self.process = subprocess.Popen(_command(True, _test_adapter_args()))
            _wait_ready(self.process)
            first = languages.load().first().code
            took = sum(_warm_up(name, first) for name in ADAPTERS)
            print(f"flywheel: warm-up before the snapshot took {took:.1f}s", flush=True)
            _post("/sleep?level=1")

        @modal.enter(snap=False)
        def wake(self) -> None:
            started = time.monotonic()
            _post("/wake_up")
            _wait_ready(self.process)
            print(f"flywheel: woke in {time.monotonic() - started:.1f}s", flush=True)

        @modal.web_server(port=PORT, startup_timeout=START_TIMEOUT_SECONDS)
        def serve(self) -> None:
            pass

        @modal.exit()
        def stop(self) -> None:
            self.process.terminate()

    # Drives the adapter test from Modal, so it doesn't depend on this machine
    # staying awake. Its timeout bounds how long the GPU endpoints can be kept busy.
    driver_image = (
        modal.Image.debian_slim(python_version="3.12")
        .uv_pip_install("httpx==0.28.1")
        .env(
            {
                **DEPLOY_ENV,
            }
        )
        .add_local_dir(languages.directory(), LANGUAGES_DIR)
        .add_local_python_source("flywheel")
    )

    @app.function(image=driver_image, timeout=DRIVER_TIMEOUT_SECONDS)
    def drive_adapter_test(spec: dict[str, Any]) -> dict[str, Any]:
        from flywheel.serve import coldstart

        return coldstart.drive_adapters(**spec)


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
