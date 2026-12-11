"""Background generation for the Streamlit UI.

One worker per UI process owns the Generator, so the model is loaded once
and only one image is rendered at a time. The UI polls status().

All MLX work (load, generate, unload) runs on one long-lived thread. MLX
streams are per thread: a lazy array created on one thread cannot be
evaluated on another ("There is no Stream(cpu, 0) in current thread").
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

from tools.product_images import IMAGES_DIR, MANIFEST_PATH
from tools.product_images.generate import Job, generate_and_save
from tools.product_images.generator import GenerationStopped, Generator, GeneratorBusy
from tools.product_images.manifest import load_manifest, save_manifest
from tools.product_images.storage import Generation


@dataclass(frozen=True)
class WorkerStatus:
    running: bool = False
    total: int = 0
    done: int = 0
    current: str | None = None
    step: int = 0
    steps: int = 0
    stopping: bool = False
    message: str = ""
    finished: tuple[Generation, ...] = field(default_factory=tuple)
    errors: tuple[str, ...] = field(default_factory=tuple)


class Worker:
    def __init__(
        self,
        generator: Generator | None = None,
        images_dir: Path = IMAGES_DIR,
        manifest_path: Path = MANIFEST_PATH,
        run: Callable[..., Generation] = generate_and_save,
    ) -> None:
        self.generator = generator or Generator()
        self._images_dir = images_dir
        self._manifest_path = manifest_path
        self._run = run
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._status = WorkerStatus()
        self._mlx = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-worker")
        self._run_future: Future | None = None

    def status(self) -> WorkerStatus:
        with self._lock:
            return self._status

    def start(self, jobs: list[Job], *, approve: bool = False) -> bool:
        """Start jobs in the background. False if a run is already going."""
        with self._lock:
            if self._status.running or not jobs:
                return False
            self._stop.clear()
            self._status = WorkerStatus(running=True, total=len(jobs), message="Starting")
        self._run_future = self._mlx.submit(self._loop, jobs, approve)
        return True

    def run_now(self, jobs: list[Job], *, approve: bool = False) -> None:
        """Run synchronously (tests and scripts)."""
        if not self.start(jobs, approve=approve):
            raise RuntimeError("Worker is busy.")
        assert self._run_future is not None
        self._run_future.result()

    def stop(self) -> None:
        self._stop.set()
        self._update(stopping=True, message="Stopping after the current step")

    def unload(self) -> bool:
        if self.status().running:
            return False
        self._mlx.submit(self.generator.unload).result()
        return True

    def _update(self, **changes) -> None:
        with self._lock:
            self._status = replace(self._status, **changes)

    def _on_step(self, step: int, steps: int) -> None:
        self._update(step=step, steps=steps)

    def _loop(self, jobs: list[Job], approve: bool) -> None:
        try:
            for job in jobs:
                if self._stop.is_set():
                    break
                loading = self.generator.loaded is None
                self._update(
                    current=job.product_number,
                    step=0,
                    steps=job.params.steps,
                    message="Loading model" if loading else f"Generating {job.product_number}",
                )
                try:
                    generation = self._run(
                        self.generator,
                        job.product_number,
                        job.params,
                        self._images_dir,
                        on_step=self._on_step,
                        should_stop=self._stop.is_set,
                    )
                except GenerationStopped:
                    break
                except GeneratorBusy as exc:
                    self._update(errors=self.status().errors + (str(exc),))
                    break
                except Exception as exc:  # shown in the UI, the batch goes on
                    status = self.status()
                    self._update(
                        done=status.done + 1,
                        errors=status.errors + (f"{job.product_number}: {exc}",),
                    )
                    continue
                if approve:
                    manifest = load_manifest(self._manifest_path)
                    if manifest.get(job.product_number) is None:
                        manifest.approve(generation)
                        save_manifest(manifest, self._manifest_path)
                status = self.status()
                self._update(done=status.done + 1, finished=status.finished + (generation,))
        finally:
            stopped = self._stop.is_set()
            self._update(
                running=False,
                current=None,
                stopping=False,
                message="Stopped" if stopped else "Done",
            )
