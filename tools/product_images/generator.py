"""Hold one mflux FLUX.2 Klein model and generate images with it.

The model is loaded once and reused for every image. Switching model or
quantization unloads the old one first, so two models are never in memory
together. A lock file makes a second process (UI and CLI at the same time)
refuse to load instead of doubling RAM.

mflux is imported lazily, so the rest of the tool (and the tests) work
without it.
"""

from __future__ import annotations

import fcntl
import gc
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tools.product_images import IMAGES_DIR
from tools.product_images.config import ModelSettings
from tools.product_images.storage import GenerationParams

LOCK_PATH = IMAGES_DIR / ".model.lock"
StepCallback = Callable[[int, int], None]
StopCheck = Callable[[], bool]
ModelLoader = Callable[[ModelSettings], Any]


class GeneratorBusy(RuntimeError):
    """Another process holds the model lock."""


class GenerationStopped(RuntimeError):
    """The stop check asked to end the current image."""


@dataclass(frozen=True)
class GenerationResult:
    image: Any
    seconds: float


def settings_for(params: GenerationParams) -> ModelSettings:
    return ModelSettings(name=params.model, path=params.model_path, quantize=params.quantize)


def mflux_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("mflux")
    except PackageNotFoundError:
        return "unknown"


def load_flux2_klein(settings: ModelSettings) -> Any:
    """Build Flux2Klein for the mflux 0.24 API (not the FLUX.1 Flux1 class)."""
    from mflux.models.common.config.model_config import AVAILABLE_MODELS
    from mflux.models.flux2.variants import Flux2Klein

    config = next(
        (
            entry
            for key, entry in AVAILABLE_MODELS.items()
            if key.startswith("flux2-") and (settings.name == key or settings.name in entry.aliases)
        ),
        None,
    )
    if config is None:
        raise SystemExit(f"{settings.name!r} is not a FLUX.2 model name known to mflux.")
    model = Flux2Klein(model_config=config, quantize=settings.quantize, model_path=settings.path)
    # Weights load lazily. Evaluate them now, on the loading thread, so no lazy
    # array is left that only this thread's MLX streams could evaluate.
    import mlx.core as mx

    mx.eval(model.parameters())
    return model


def clear_mlx_cache() -> None:
    try:
        import mlx.core as mx
    except ImportError:
        return
    mx.clear_cache()


class _StepHook:
    """mflux in-loop callback: reports progress and stops between denoising steps."""

    def __init__(self) -> None:
        self.on_step: StepCallback | None = None
        self.should_stop: StopCheck | None = None

    def call_in_loop(self, t, seed, prompt, latents, config, time_steps) -> None:
        if self.on_step is not None:
            self.on_step(t + 1, config.num_inference_steps)
        if self.should_stop is not None and self.should_stop():
            # mflux turns KeyboardInterrupt inside the loop into StopImageGenerationException.
            raise KeyboardInterrupt


class Generator:
    def __init__(
        self,
        loader: ModelLoader = load_flux2_klein,
        lock_path: Path = LOCK_PATH,
        clear_cache: Callable[[], None] = clear_mlx_cache,
    ) -> None:
        self._loader = loader
        self._lock_path = lock_path
        self._clear_cache = clear_cache
        self._model: Any = None
        self._settings: ModelSettings | None = None
        self._lock_file: Any = None
        self._hook = _StepHook()
        self._mutex = threading.Lock()
        self.load_seconds: float | None = None

    @property
    def loaded(self) -> ModelSettings | None:
        return self._settings if self._model is not None else None

    def ensure_loaded(self, settings: ModelSettings) -> None:
        with self._mutex:
            self._ensure_loaded(settings)

    def unload(self) -> None:
        with self._mutex:
            self._unload()

    def generate(
        self,
        params: GenerationParams,
        on_step: StepCallback | None = None,
        should_stop: StopCheck | None = None,
    ) -> GenerationResult:
        with self._mutex:
            self._ensure_loaded(settings_for(params))
            self._hook.on_step = on_step
            self._hook.should_stop = should_stop
            started = time.perf_counter()
            try:
                generated = self._model.generate_image(
                    seed=params.seed,
                    prompt=params.prompt,
                    num_inference_steps=params.steps,
                    width=params.width,
                    height=params.height,
                    guidance=1.0,
                )
            except Exception as exc:
                if type(exc).__name__ == "StopImageGenerationException":
                    raise GenerationStopped(str(exc)) from exc
                raise
            finally:
                self._hook.on_step = None
                self._hook.should_stop = None
            seconds = time.perf_counter() - started
            # Drop MLX's buffer cache between images; the weights stay loaded.
            self._clear_cache()
            return GenerationResult(image=getattr(generated, "image", generated), seconds=seconds)

    def _ensure_loaded(self, settings: ModelSettings) -> None:
        if self._model is not None and self._settings == settings:
            return
        self._unload()
        self._acquire_lock()
        started = time.perf_counter()
        try:
            model = self._loader(settings)
        except BaseException:
            self._release_lock()
            raise
        callbacks = getattr(model, "callbacks", None)
        if callbacks is not None:
            callbacks.register(self._hook)
        self._model = model
        self._settings = settings
        self.load_seconds = time.perf_counter() - started

    def _unload(self) -> None:
        if self._model is None:
            self._release_lock()
            return
        self._model = None
        self._settings = None
        gc.collect()
        self._clear_cache()
        self._release_lock()

    def _acquire_lock(self) -> None:
        if self._lock_file is not None:
            return
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        handle = self._lock_path.open("a+")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.seek(0)
            owner = handle.read().strip() or "unknown"
            handle.close()
            raise GeneratorBusy(
                f"Another process (pid {owner}) has a model loaded. Stop it first, so two "
                "models are never in memory together."
            ) from None
        handle.seek(0)
        handle.truncate()
        handle.write(str(os.getpid()))
        handle.flush()
        self._lock_file = handle

    def _release_lock(self) -> None:
        if self._lock_file is None:
            return
        fcntl.flock(self._lock_file, fcntl.LOCK_UN)
        self._lock_file.close()
        self._lock_file = None
