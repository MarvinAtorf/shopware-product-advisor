"""Generator and worker logic with a fake model. mflux is never imported."""

from __future__ import annotations

import threading

import pytest
from PIL import Image

from tools.product_images.config import ModelSettings
from tools.product_images.generate import Job, check_size, select_products
from tools.product_images.generator import (
    GenerationStopped,
    Generator,
    GeneratorBusy,
)
from tools.product_images.manifest import Manifest, load_manifest
from tools.product_images.prompts import load_products
from tools.product_images.storage import GenerationParams, list_generations
from tools.product_images.worker import Worker


class StopImageGenerationException(Exception):
    """Same name as mflux's exception, which the generator maps to GenerationStopped."""


class FakeConfig:
    def __init__(self, steps: int) -> None:
        self.num_inference_steps = steps


class FakeCallbacks:
    def __init__(self) -> None:
        self.hooks = []

    def register(self, hook) -> None:
        self.hooks.append(hook)


class FakeGenerated:
    def __init__(self, image) -> None:
        self.image = image


class FakeModel:
    def __init__(self, settings: ModelSettings) -> None:
        self.settings = settings
        self.callbacks = FakeCallbacks()
        self.calls = []

    def generate_image(self, seed, prompt, num_inference_steps, width, height, guidance):
        self.calls.append((seed, prompt, num_inference_steps, width, height, guidance))
        for t in range(num_inference_steps):
            for hook in self.callbacks.hooks:
                try:
                    hook.call_in_loop(
                        t=t, seed=seed, prompt=prompt, latents=None,
                        config=FakeConfig(num_inference_steps), time_steps=None,
                    )  # fmt: skip
                except KeyboardInterrupt:
                    raise StopImageGenerationException(f"step {t + 1}") from None
        return FakeGenerated(Image.new("RGB", (width // 64, height // 64), (seed % 256, 0, 0)))


class Loader:
    def __init__(self) -> None:
        self.loaded: list[FakeModel] = []
        self.alive = 0

    def __call__(self, settings: ModelSettings) -> FakeModel:
        assert self.alive == 0, "a second model was loaded while one is in memory"
        model = FakeModel(settings)
        self.loaded.append(model)
        self.alive += 1
        return model

    def cleared(self) -> None:
        self.alive = 0


def params(seed=1, model="flux2-klein-4b", quantize=4, steps=4) -> GenerationParams:
    return GenerationParams("prompt", seed, steps, 768, 768, model, "repo/q4", quantize)


@pytest.fixture
def loader():
    return Loader()


@pytest.fixture
def generator(tmp_path, loader):
    gen = Generator(loader=loader, lock_path=tmp_path / ".lock", clear_cache=lambda: None)
    yield gen
    gen.unload()


def test_model_is_loaded_once_and_reused(generator, loader):
    generator.generate(params(seed=1))
    generator.generate(params(seed=2))
    assert len(loader.loaded) == 1
    assert [call[0] for call in loader.loaded[0].calls] == [1, 2]
    assert loader.loaded[0].calls[0][5] == 1.0  # distilled Klein needs guidance 1.0


def test_switching_model_unloads_the_old_one_first(tmp_path, loader):
    def clear() -> None:
        loader.cleared()

    gen = Generator(loader=loader, lock_path=tmp_path / ".lock", clear_cache=clear)
    gen.generate(params(quantize=4))
    gen.generate(params(quantize=8))  # Loader asserts only one model is alive
    assert [m.settings.quantize for m in loader.loaded] == [4, 8]
    gen.unload()
    assert gen.loaded is None


def test_second_process_cannot_load_while_the_lock_is_held(tmp_path, loader):
    first = Generator(loader=loader, lock_path=tmp_path / ".lock", clear_cache=lambda: None)
    first.generate(params())
    second = Generator(loader=Loader(), lock_path=tmp_path / ".lock", clear_cache=lambda: None)
    with pytest.raises(GeneratorBusy):
        second.generate(params())
    first.unload()
    second.generate(params())  # free again after unload
    second.unload()


def test_progress_and_stop_go_through_the_step_callback(generator):
    steps = []
    result = generator.generate(params(steps=3), on_step=lambda s, n: steps.append((s, n)))
    assert steps == [(1, 3), (2, 3), (3, 3)]
    assert result.image.size == (12, 12)
    with pytest.raises(GenerationStopped):
        generator.generate(params(), should_stop=lambda: True)


def test_worker_runs_jobs_saves_images_and_can_auto_approve(tmp_path, generator):
    manifest_path = tmp_path / "manifest.json"
    worker = Worker(generator, images_dir=tmp_path, manifest_path=manifest_path)
    jobs = [Job("KB-1", params(seed=1)), Job("KB-2", params(seed=2))]

    worker.run_now(jobs, approve=True)

    status = worker.status()
    assert (status.running, status.done, status.total, status.message) == (False, 2, 2, "Done")
    assert [g.params.seed for g in list_generations("KB-1", root=tmp_path)] == [1]
    manifest = load_manifest(manifest_path)
    assert set(manifest.entries) == {"KB-1", "KB-2"}


def test_worker_stop_ends_the_batch(tmp_path, generator):
    worker = Worker(generator, images_dir=tmp_path, manifest_path=tmp_path / "m.json")
    seen = []

    def run(gen, number, job_params, images_dir, on_step, should_stop):
        seen.append(number)
        worker.stop()
        raise GenerationStopped("stopped")

    worker._run = run
    worker.run_now([Job("KB-1", params()), Job("KB-2", params())])
    assert seen == ["KB-1"]
    assert worker.status().message == "Stopped"


def test_select_products_missing_only_and_filters():
    products = load_products()
    manifest = Manifest()
    assert len(select_products(products, manifest)) == 104
    grinders = select_products(products, manifest, category="Grinders")
    assert {p.category for p in grinders} == {"Grinders"}
    with pytest.raises(SystemExit, match="Unknown"):
        select_products(products, manifest, numbers={"KB-0000"})


def test_check_size_enforces_max_and_step():
    check_size(768, 768, 1024)
    check_size(1024, 512, 1024)
    for width, height in ((1088, 768), (770, 768), (128, 128)):
        with pytest.raises(SystemExit):
            check_size(width, height, 1024)


class ThreadBoundModel(FakeModel):
    """Like MLX: lazy state made on one thread cannot be evaluated on another."""

    def __init__(self, settings: ModelSettings) -> None:
        super().__init__(settings)
        # Thread objects, not get_ident(): Python reuses idents of finished threads.
        self.thread = threading.current_thread()

    def generate_image(self, **kwargs):
        if threading.current_thread() is not self.thread:
            raise RuntimeError("There is no Stream(cpu, 0) in current thread.")
        return super().generate_image(**kwargs)


def test_worker_keeps_every_run_and_unload_on_one_thread(tmp_path):
    unload_threads = []
    generator = Generator(
        loader=ThreadBoundModel,
        lock_path=tmp_path / ".lock",
        clear_cache=lambda: unload_threads.append(threading.current_thread()),
    )
    worker = Worker(generator, images_dir=tmp_path, manifest_path=tmp_path / "m.json")

    worker.run_now([Job("KB-1", params(seed=1))])  # loads the model
    worker.run_now([Job("KB-2", params(seed=2)), Job("KB-3", params(seed=3))])  # a new run
    assert worker.unload()

    assert worker.status().errors == ()
    assert worker.status().done == 2
    assert generator.loaded is None
    model_thread = generator_thread(worker)
    assert unload_threads and all(thread is model_thread for thread in unload_threads)


def generator_thread(worker: Worker) -> threading.Thread:
    return worker._mlx.submit(threading.current_thread).result()
