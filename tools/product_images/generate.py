"""Batch generation from the command line (no shop needed).

    uv run --group images python -m tools.product_images.generate --missing
    uv run --group images python -m tools.product_images.generate --products KB-1001 --approve
    uv run --group images python -m tools.product_images.generate --from-manifest

--missing        products without an approved image in the manifest (default)
--products       comma-separated product numbers
--category       only this category
--from-manifest  render the approved images again from the manifest and compare sha256
--approve        write each new image to the manifest as approved

Run tools/product_images/free_memory.sh --quit first on a 16 GB Mac.
"""

from __future__ import annotations

import argparse
import secrets
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from advisor.product import Product
from tools.product_images import IMAGES_DIR, MANIFEST_PATH
from tools.product_images.config import ImageConfig, load_config
from tools.product_images.generator import GenerationStopped, Generator, mflux_version
from tools.product_images.manifest import Manifest, load_manifest, save_manifest
from tools.product_images.prompts import build_prompt, load_products
from tools.product_images.storage import Generation, GenerationParams, save_generation

FREE_MEMORY_SCRIPT = Path(__file__).with_name("free_memory.sh")
MAX_SEED = 2**31 - 1


def random_seed() -> int:
    return secrets.randbelow(MAX_SEED)


def check_size(width: int, height: int, max_size: int) -> None:
    for side in (width, height):
        if side % 16 or side < 256 or side > max_size:
            raise SystemExit(f"Size {width}x{height}: each side must be 256..{max_size}, step 16.")


def default_params(
    product: Product,
    config: ImageConfig,
    *,
    seed: int | None = None,
    steps: int | None = None,
    width: int | None = None,
    height: int | None = None,
    prompt: str | None = None,
) -> GenerationParams:
    params = GenerationParams(
        prompt=prompt or build_prompt(product, config),
        seed=random_seed() if seed is None else seed,
        steps=steps or config.defaults.steps,
        width=width or config.defaults.width,
        height=height or config.defaults.height,
        model=config.model.name,
        model_path=config.model.path,
        quantize=config.model.quantize,
    )
    check_size(params.width, params.height, config.defaults.max_size)
    return params


def generate_and_save(
    generator: Generator,
    product_number: str,
    params: GenerationParams,
    images_dir: Path = IMAGES_DIR,
    on_step: Callable[[int, int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> Generation:
    result = generator.generate(params, on_step=on_step, should_stop=should_stop)
    return save_generation(
        result.image, product_number, params, result.seconds, mflux_version(), root=images_dir
    )


def select_products(
    products: Iterable[Product],
    manifest: Manifest,
    numbers: set[str] | None = None,
    category: str | None = None,
    missing_only: bool = True,
) -> list[Product]:
    chosen = []
    for product in products:
        if numbers is not None and product.product_number not in numbers:
            continue
        if category is not None and product.category != category:
            continue
        if missing_only and manifest.get(product.product_number) is not None:
            continue
        chosen.append(product)
    if numbers is not None:
        unknown = numbers - {product.product_number for product in products}
        if unknown:
            raise SystemExit(f"Unknown product numbers: {', '.join(sorted(unknown))}")
    return chosen


@dataclass(frozen=True)
class Job:
    product_number: str
    params: GenerationParams
    expected_sha256: str | None = None


def memory_report() -> str:
    result = subprocess.run(
        [str(FREE_MEMORY_SCRIPT), "--stats"], capture_output=True, text=True, check=False
    )
    return result.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate product images with mflux.")
    parser.add_argument("--products", help="Comma-separated product numbers.")
    parser.add_argument("--category", help="Only products of this category.")
    parser.add_argument("--missing", action="store_true", help="Only products without approval.")
    parser.add_argument("--all", action="store_true", help="Include products already approved.")
    parser.add_argument("--from-manifest", action="store_true", help="Reproduce approved images.")
    parser.add_argument("--approve", action="store_true", help="Approve each new image.")
    parser.add_argument("--seed", type=int, help="Fixed seed. Default: random per product.")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--size", type=int, help="Square size, e.g. 768.")
    parser.add_argument("--limit", type=int, help="At most this many products.")
    args = parser.parse_args(argv)

    config = load_config()
    manifest = load_manifest()
    numbers = {n.strip() for n in args.products.split(",")} if args.products else None

    jobs: list[Job] = []
    if args.from_manifest:
        for number in sorted(manifest.entries):
            if numbers is None or number in numbers:
                entry = manifest.entries[number]
                jobs.append(Job(number, entry.params(), entry.sha256))
    else:
        missing_only = not args.all and (args.missing or numbers is None)
        products = select_products(
            load_products(), manifest, numbers, args.category, missing_only=missing_only
        )
        for product in products:
            params = default_params(
                product,
                config,
                seed=args.seed,
                steps=args.steps,
                width=args.size,
                height=args.size,
            )
            jobs.append(Job(product.product_number, params))
    if args.limit is not None:
        jobs = jobs[: args.limit]
    if not jobs:
        print("Nothing to generate.")
        return 0

    print(f"{len(jobs)} image(s). Memory before:\n{memory_report()}\n")
    generator = Generator()
    times: list[float] = []
    mismatches = 0
    try:
        for index, job in enumerate(jobs, start=1):
            if index == 1:
                print(f"Loading {config.model.label()} ...", flush=True)
            generation = generate_and_save(generator, job.product_number, job.params)
            if index == 1 and generator.load_seconds is not None:
                print(f"Model loaded in {generator.load_seconds:.1f}s")
            times.append(generation.seconds)
            line = (
                f"[{index}/{len(jobs)}] {job.product_number} seed {job.params.seed} "
                f"{generation.seconds:.1f}s -> {generation.path}"
            )
            if job.expected_sha256 is not None:
                same = generation.sha256 == job.expected_sha256
                mismatches += 0 if same else 1
                line += " (identical to manifest)" if same else " (DIFFERS from manifest)"
            print(line, flush=True)
            if args.approve and job.expected_sha256 is None:
                manifest.approve(generation)
                save_manifest(manifest, MANIFEST_PATH)
    except (KeyboardInterrupt, GenerationStopped):
        print("\nStopped.")
    finally:
        if generator.loaded is not None:
            print(f"\nMemory with the model loaded:\n{memory_report()}")
        generator.unload()
    if times:
        print(f"\n{len(times)} image(s), {sum(times) / len(times):.1f}s per image on average.")
    print(f"Memory after unloading:\n{memory_report()}")
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
