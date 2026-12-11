"""Streamlit UI for product images.

    uv run --group images streamlit run tools/product_images/app.py

The model loads on the first Generate and stays loaded until "Unload model"
or until the Streamlit server stops. Upload is a separate step (sidebar or
python -m tools.product_images.upload) and needs the shop running.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:  # streamlit puts only this folder on sys.path
    sys.path.insert(0, str(REPO_ROOT))

import streamlit as st  # noqa: E402

from advisor.product import Product  # noqa: E402
from tools.product_images import IMAGES_DIR  # noqa: E402
from tools.product_images.config import ImageConfig, load_config  # noqa: E402
from tools.product_images.generate import (  # noqa: E402
    MAX_SEED,
    Job,
    default_params,
    memory_report,
    random_seed,
)
from tools.product_images.manifest import Manifest, load_manifest, save_manifest  # noqa: E402
from tools.product_images.prompts import build_prompt, load_products  # noqa: E402
from tools.product_images.storage import Generation, list_generations  # noqa: E402
from tools.product_images.worker import Worker  # noqa: E402

HISTORY = 4
IMAGE_FILTERS = ("All", "Approved image", "No approved image", "Generated, not approved")


@st.cache_resource
def get_worker() -> Worker:
    return Worker()


@st.cache_data
def get_products() -> list[Product]:
    return load_products()


def sizes(config: ImageConfig) -> list[int]:
    step = config.defaults.size_step
    return list(range(512, config.defaults.max_size + 1, step))


def has_generations(number: str) -> bool:
    folder = IMAGES_DIR / number
    return folder.is_dir() and any(folder.glob("*.png"))


def matches(product: Product, manifest: Manifest, image_filter: str) -> bool:
    approved = manifest.get(product.product_number) is not None
    if image_filter == "Approved image":
        return approved
    if image_filter == "No approved image":
        return not approved
    if image_filter == "Generated, not approved":
        return not approved and has_generations(product.product_number)
    return True


def sidebar(config: ImageConfig, worker: Worker, products: list[Product]) -> tuple[list[str], str]:
    st.sidebar.header("Filter")
    categories = sorted({product.category for product in products})
    chosen = st.sidebar.multiselect("Category", categories, placeholder="All categories")
    image_filter = st.sidebar.radio("Image", IMAGE_FILTERS)

    st.sidebar.header("Model")
    loaded = worker.generator.loaded
    st.sidebar.write(f"`{config.model.label()}`")
    st.sidebar.caption("Loaded" if loaded else "Not loaded. Loads on the first Generate.")
    if loaded and st.sidebar.button("Unload model", disabled=worker.status().running):
        worker.unload()
        st.rerun()

    st.sidebar.header("Memory")
    if st.sidebar.button("Refresh memory"):
        st.session_state["memory"] = memory_report()
    st.sidebar.code(st.session_state.get("memory") or memory_report(), language=None)
    st.sidebar.caption("Free memory first: tools/product_images/free_memory.sh --quit")
    return chosen, image_filter


def product_label(product: Product, manifest: Manifest) -> str:
    mark = "✅" if manifest.get(product.product_number) else "·"
    return f"{mark} {product.product_number} {product.name}"


def init_inputs(product: Product, config: ImageConfig, manifest: Manifest) -> str:
    number = product.product_number
    prefix = f"{number}:"
    entry = manifest.get(number)
    defaults = {
        "prompt": entry.prompt if entry else build_prompt(product, config),
        "seed": entry.seed if entry else random_seed(),
        "steps": entry.steps if entry else config.defaults.steps,
        "width": entry.width if entry else config.defaults.width,
        "height": entry.height if entry else config.defaults.height,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(prefix + key, value)
    return prefix


# Widget values may only be changed before the widgets are drawn, so the
# buttons that change them use on_click callbacks (they run before the rerun).
def set_value(key: str, value: object) -> None:
    st.session_state[key] = value


def new_seed(key: str) -> None:
    st.session_state[key] = random_seed()


def use_settings(prefix: str, generation: Generation) -> None:
    params = generation.params
    st.session_state[prefix + "prompt"] = params.prompt
    st.session_state[prefix + "seed"] = params.seed
    st.session_state[prefix + "steps"] = params.steps
    st.session_state[prefix + "width"] = params.width
    st.session_state[prefix + "height"] = params.height


@st.fragment(run_every=1.0)
def progress(worker: Worker) -> None:
    status = worker.status()
    if status.running:
        fraction = (status.done + (status.step / status.steps if status.steps else 0)) / max(
            status.total, 1
        )
        label = f"{status.message} · image {status.done + 1}/{status.total}"
        if status.steps and status.step:
            label += f" · step {status.step}/{status.steps}"
        st.progress(min(fraction, 1.0), text=label)
        st.session_state["was_running"] = True
    elif st.session_state.pop("was_running", False):
        st.rerun()  # refresh the gallery once a run ends
    for error in status.errors[-3:]:
        st.error(error)


def product_tab(product: Product, config: ImageConfig, worker: Worker) -> None:
    manifest = load_manifest()
    number = product.product_number
    prefix = init_inputs(product, config, manifest)
    entry = manifest.get(number)

    st.subheader(f"{number} · {product.name}")
    properties = ", ".join(f"{k}: {v}" for k, v in product.properties.items())
    st.caption(f"{product.category} · {properties}")

    st.text_area("Prompt", key=prefix + "prompt", height=150)
    c1, c2, c3, c4, c5 = st.columns([3, 1, 2, 2, 2])
    c1.number_input("Seed", min_value=0, max_value=MAX_SEED, step=1, key=prefix + "seed")
    c2.write("")
    c2.write("")
    c2.button(
        "🎲", help="Random seed", key=prefix + "dice", on_click=new_seed, args=(prefix + "seed",)
    )
    c3.number_input("Steps", min_value=1, max_value=50, step=1, key=prefix + "steps")
    c4.selectbox("Width", sizes(config), key=prefix + "width")
    c5.selectbox("Height", sizes(config), key=prefix + "height")

    b1, b2, _ = st.columns([1, 1, 4])
    busy = worker.status().running
    if b1.button("Generate", type="primary", disabled=busy, key=prefix + "generate"):
        params = default_params(
            product,
            config,
            prompt=st.session_state[prefix + "prompt"],
            seed=int(st.session_state[prefix + "seed"]),
            steps=int(st.session_state[prefix + "steps"]),
            width=int(st.session_state[prefix + "width"]),
            height=int(st.session_state[prefix + "height"]),
        )
        worker.start([Job(number, params)])
        st.rerun()
    b2.button(
        "Reset prompt",
        key=prefix + "reset",
        on_click=set_value,
        args=(prefix + "prompt", build_prompt(product, config)),
    )

    progress(worker)

    history = list_generations(number)[:HISTORY]
    if not history:
        st.info("No images yet.")
        return
    st.markdown(f"**Last {len(history)} generations**")
    columns = st.columns(HISTORY)
    for column, generation in zip(columns, history, strict=False):
        params = generation.params
        column.image(str(generation.path), width="stretch")
        column.caption(
            f"seed {params.seed} · {params.steps} steps · {params.width}x{params.height} · "
            f"{generation.seconds:.1f}s"
        )
        if entry and entry.file == generation.file:
            column.success("Approved")
        elif column.button("Approve", key=f"approve:{number}:{generation.file}"):
            manifest = load_manifest()
            manifest.approve(generation)
            save_manifest(manifest)
            st.rerun()
        column.button(
            "Use settings",
            key=f"use:{number}:{generation.file}",
            on_click=use_settings,
            args=(prefix, generation),
        )
        if params.prompt != st.session_state[prefix + "prompt"]:
            column.caption("Prompt differs from the current one.")


def batch_tab(products: list[Product], config: ImageConfig, worker: Worker) -> None:
    manifest = load_manifest()
    st.write(
        "Generates one image for every product in the current category filter that has no "
        "approved image, one after another. The seed is random per product."
    )
    skip_generated = st.checkbox("Skip products that already have generations", value=True)
    approve = st.checkbox("Approve each new image right away", value=False)
    c1, c2, c3 = st.columns(3)
    steps = c1.number_input("Steps", min_value=1, max_value=50, value=config.defaults.steps)
    options = sizes(config)
    width = c2.selectbox("Width", options, index=options.index(config.defaults.width))
    height = c3.selectbox("Height", options, index=options.index(config.defaults.height))

    todo = [
        product
        for product in products
        if manifest.get(product.product_number) is None
        and not (skip_generated and has_generations(product.product_number))
    ]
    st.write(f"**{len(todo)}** product(s) to generate.")
    status = worker.status()
    b1, b2, _ = st.columns([1, 1, 4])
    if b1.button("Start batch", type="primary", disabled=status.running or not todo):
        jobs = [
            Job(
                product.product_number,
                default_params(product, config, steps=steps, width=width, height=height),
            )
            for product in todo
        ]
        worker.start(jobs, approve=approve)
        st.rerun()
    if b2.button("Stop", disabled=not status.running):
        worker.stop()
    progress(worker)
    if status.finished:
        st.markdown(f"**Finished in this run: {len(status.finished)}**")
        recent = list(status.finished)[-8:][::-1]
        columns = st.columns(4)
        for index, generation in enumerate(recent):
            column = columns[index % 4]
            column.image(str(generation.path), width="stretch")
            column.caption(f"{generation.product_number} · {generation.seconds:.1f}s")
    if status.message and not status.running:
        st.caption(f"Last run: {status.message}, {status.done}/{status.total}")


def upload_section() -> None:
    st.sidebar.header("Upload")
    st.sidebar.caption("Needs the shop running.")
    dry_run = st.sidebar.checkbox("Dry run", value=True)
    if st.sidebar.button("Upload approved"):
        from advisor.shopware_admin import ShopwareClient
        from tools.product_images.upload import upload_approved

        try:
            outcomes = upload_approved(ShopwareClient.from_env(), load_manifest(), dry_run=dry_run)
        except SystemExit as exc:  # the client reports errors as SystemExit
            st.sidebar.error(str(exc))
            return
        lines = [f"{o.product_number}: {o.status} {o.detail}".rstrip() for o in outcomes]
        st.sidebar.code("\n".join(lines) or "Nothing approved.", language=None)


def main() -> None:
    st.set_page_config(page_title="Product images", layout="wide")
    config = load_config()
    worker = get_worker()
    products = get_products()
    manifest = load_manifest()

    chosen, image_filter = sidebar(config, worker, products)
    upload_section()
    in_category = [p for p in products if not chosen or p.category in chosen]
    visible = [p for p in in_category if matches(p, manifest, image_filter)]

    approved = sum(1 for p in products if manifest.get(p.product_number))
    st.title("Product images")
    st.caption(f"{approved}/{len(products)} products have an approved image.")

    single, batch = st.tabs(["Product", "Batch"])
    with single:
        if not visible:
            st.info("No product matches the filter.")
        else:
            by_number = {p.product_number: p for p in visible}
            number = st.selectbox(
                "Product",
                list(by_number),
                format_func=lambda n: product_label(by_number[n], manifest),
                key="selected_product",
            )
            product_tab(by_number[number], config, worker)
    with batch:
        batch_tab(in_category, config, worker)


main()
