# shopware-product-advisor

The shop assistant answers questions about this coffee catalog in a storefront chat widget. A first model call extracts filters from the conversation, Chroma retrieves matching products, and a second call writes a short reply with up to three product cards. The cards use only products from that retrieval.

This is a 3-day prototype. Haiku is the default: it is the only arm that completed every turn, at about $0.0008 per usable reply. Experiment A raised small talk from 0.13 to 1.00 (1 of 5 questions to 5 of 5), and no metric dropped. Actual time for M0–M5 was about 8.7 h, against 15.5 h planned.

![Demo of the product advisor](docs/demo.gif)

## How it works

```mermaid
flowchart LR
  widget[Storefront widget] --> api[FastAPI]
  api --> extract[Extract call]
  extract --> chroma[Chroma retrieval]
  chroma --> answer[Answer call]
  answer --> cards[Product cards]
```

A refusal or a small-talk turn stops after the extract call and does not retrieve products.

## Quickstart

You need Docker, [uv](https://docs.astral.sh/uv/), and an Anthropic API key. The shop is Dockware `dockware/shopware:6.7.16.2` from `docker-compose.yml` in this repo, on http://localhost:8080.

```bash
CONTAINER=shopware-product-advisor
docker compose up -d
uv sync
cp .env.example .env
```

Wait until http://localhost:8080 answers. In `.env`, set `SHOPWARE_ACCESS_KEY_ID`, `SHOPWARE_SECRET_ACCESS_KEY`, and `SHOPWARE_SALES_CHANNEL_ACCESS_KEY`. Create the Admin API integration once under Settings → System → Integrations, and copy the Storefront sales-channel access key from the Administration. Set `ANTHROPIC_API_KEY`, `ADVISOR_SOURCE=shopware`, and `STOREFRONT_ORIGIN=http://localhost:8080`. `.env.example` stays on `ADVISOR_SOURCE=json`. The advisor listens on port 8001. Open the shop as http://localhost:8080 so the browser origin matches CORS.

```bash
uv run python scripts/seed_products.py
uv run python -m tools.product_images.upload --source web
uv run python scripts/build_index.py --source shopware
uv run uvicorn advisor.api:app --host 127.0.0.1 --port 8001
```

The upload sets the product covers from the JPEGs committed in `data/product-images-web/`, so a fresh clone gets the product photos without running FLUX. See [Product images](#product-images). The first index build downloads Chroma's embedding model `all-MiniLM-L6-v2` (about 80 MB) into `~/.cache/chroma`. Later builds use the cache.

`docker-compose.yml` mounts `shopware-plugin/ProductAdvisorWidget` into the container's `custom/plugins`, so the plugin is there as soon as the container runs. Install it once, and build the storefront again after you change its JS or SCSS.

```bash
docker exec "$CONTAINER" bin/console plugin:refresh
docker exec "$CONTAINER" bin/console plugin:install --activate ProductAdvisorWidget
docker exec "$CONTAINER" bin/build-storefront.sh
docker exec "$CONTAINER" bin/console theme:compile
docker exec "$CONTAINER" bin/console cache:clear
```

The widget is on storefront pages, including the product page and the register page. It is left out of the cart, confirm, and finish pages.

### Try without Shopware

Leave `ADVISOR_SOURCE=json`. That reads `data/seed_products.json` and does not call the shop.

```bash
uv sync
uv run python scripts/build_index.py --source json
uv run uvicorn advisor.api:app --host 127.0.0.1 --port 8001
```

```bash
curl -s http://127.0.0.1:8001/chat \
  -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"A small bag of coffee beans."}]}'
```

## Model comparison

The recommended default is Haiku (`claude-haiku-5-5`). It finished every turn. The main trade-off is completion against latency: the other arms fail a large share of requests with HTTP 503, and Haiku's p95 is still above 5 seconds. The full write-up, including the secondary table and the plots, is in [evals/report.md](evals/report.md).

Headline rates count a provider error or a model error as a failure. Cost per usable reply is the total recorded cost, including spend on rejected replies, divided by turns that produced a usable reply.

| Metric | Haiku | Gemma | DeepSeek | Mistral |
|---|---:|---:|---:|---:|
| Parse | 1.000 (135/135) | 0.459 (62/135) | 0.578 (78/135) | 0.044 (6/135) |
| Hit Rate@5 | 0.951 (77/81) | 0.691 (56/81) | 0.753 (61/81) | 0.037 (3/81) |
| Top 3 | 0.827 (67/81) | 0.691 (56/81) | 0.728 (59/81) | 0.037 (3/81) |
| Constraints | 0.915 (43/47) | 0.882 (45/51) | 0.915 (43/47) | 0.061 (3/49) |
| Refusal | 1.000 (27/27) | 0.111 (3/27) | 0.148 (4/27) | 0.000 (0/27) |
| Small talk | 1.000 (15/15) | 0.000 (0/15) | 0.000 (0/15) | 0.000 (0/15) |
| Out of stock | 1.000 (12/12) | 0.500 (6/12) | 0.667 (8/12) | 0.000 (0/12) |
| Cost per usable reply | $0.000772 | $0.000704 | $0.000616 | $0.021771 |

Mistral's $0.0218 is high because 70 billed replies were rejected. Constraints on Haiku: target >= 0.95 met in 2 of 3 runs (0.951 / 0.958 / 0.915); the difference is not significant (p = 0.50).

## Experiment A

Small-talk intent on the existing extract call. Each question is a majority of its 3 runs. The comparison is [baseline-haiku versus exp-small-talk](evals/report.md).

| Metric | Before | After | McNemar p |
|---|---:|---:|---:|
| Small talk | 1/5 | 5/5 | 0.125 |
| Top 3 | 22/27 | 25/27 | 0.250 |
| Recommendation rate | 14/17 | 16/17 | 0.500 |

Small talk has n = 5. The exact test cannot reach p < 0.05, although all four flips go one way.

## Product images

`tools/product_images` generates the product photos locally with [mflux](https://github.com/filipstrand/mflux) (FLUX.2 Klein 4B, 4-bit) on Apple Silicon and uploads approved images to Shopware as product covers. It runs on the Mac, outside Docker, because mflux needs Metal. Products come from `data/seed_products.json`, so generation works while the shop is off. Only the upload talks to the shop.

```bash
uv sync --group images
```

The first generation downloads `mlx-community/flux2-klein-4b-4bit` (4.6 GB) into the Hugging Face cache. Model, weights path and quantization are set in `config/product_images.yaml`, together with the shared style template, the subject per category and the properties that go into each prompt. A plain `uv sync` removes the `images` group again, so pass `--group images` when you sync.

**Free memory first.** 16 GB is tight. The script lists the apps it would quit (Docker Desktop, Cursor, browsers, chat apps and other heavy apps), asks once, quits them gracefully, force-kills an app that is still running after 15 s, and shows RAM and swap before and after. It never quits the terminal app it runs in. Quitting Docker Desktop stops the shop.

```bash
tools/product_images/free_memory.sh           # RAM and swap now
tools/product_images/free_memory.sh --list    # what --quit would close
tools/product_images/free_memory.sh --quit
```

**UI.** One model stays loaded for the whole session and loads on the first Generate. Filter by category and by image state, edit the prompt, seed (🎲 for a random one), steps and size (default 768×768, max 1024), and click Generate. The last four images appear side by side, and Approve writes the choice to the manifest. The Batch tab generates one image for every product without one, with progress and a Stop button.

```bash
uv run --group images streamlit run tools/product_images/app.py
```

**Batch from the command line.**

```bash
uv run --group images python -m tools.product_images.generate --missing
uv run --group images python -m tools.product_images.generate --products KB-1001,KB-1063 --approve
uv run --group images python -m tools.product_images.generate --from-manifest   # reproduce, compare sha256
```

Images go to `data/product-images/<product_number>/` (gitignored), each with a JSON sidecar of its settings. `data/product_images_manifest.json` is committed. Per product it stores the approved file, its sha256, prompt, seed, steps, size, model, weights and mflux version, which is enough to render the same image again. A lock file stops the UI and the CLI from loading a model at the same time.

**Web copies.** The PNGs stay on the machine that generated them. `export_web` writes a small JPEG of every approved image to `data/product-images-web/<product_number>.jpg` (512 px, quality 80, about 1.4 MB for all 104), and these are committed. They are our own AI-generated images. `index.json` next to them records which approved PNG each JPEG came from. Run it after approving new images and commit the result. An unchanged image is not written again.

```bash
uv run python -m tools.product_images.export_web
```

**Upload** is its own step and needs the shop running. It creates the media in the product media folder, uploads the image and sets it as cover. A product whose cover already is that image is skipped. When a newer image replaces an earlier one from this tool, the old image is removed from the product. Its file stays in the media library.

`--source png` uploads the PNGs from `data/product-images/`. `--source web` uploads the committed JPEGs and needs no FLUX and no `images` group. Without `--source`, the upload uses `png` when `data/product-images/` exists and `web` otherwise, so a fresh clone gets `web`. A JPEG that is older than its product's approval is reported as an error and not uploaded.

```bash
uv run python -m tools.product_images.upload --dry-run
uv run python -m tools.product_images.upload
uv run python -m tools.product_images.upload --source web
uv run python -m tools.product_images.upload --verify   # covers match the manifest and load
```

**Time per image.** On a MacBook Air M4 with 16 GB, Docker Desktop quit, 768×768 and 4 steps, one image takes about 37–40 s. The model loads in 2–4 s once the weights are cached. With the model loaded, 6–8 GB of RAM stayed free. Swap grew by about 0.9 GB on the first run and not on the second. 104 products take a bit over an hour.

## Tests and evals

```bash
uv run pytest
uv run python -m evals.run_eval --dry-run
uv run python -m evals.run_eval --arms haiku --run-id baseline-haiku
uv run python -m evals.compare baseline-haiku exp-small-talk
```

`pytest` skips the live contract test unless you pass `-m live`. `--dry-run` prints the call count and the estimated cost and sends nothing. A paid run comes after that estimate. The haiku command stores `evals/runs/baseline-haiku/results.jsonl` and prints the code scores when it finishes. `compare` reads two stored runs and does not call a model.

## Where the agent was wrong

The filter schema sent `category` as an enum together with a type array. The live contract test (`pytest -m live`) sent one extraction, and Anthropic returned 400. The schema now keeps the enum and omits the type array.

A live `/chat` check started an Anthropic call from the Cursor sandbox. The sandbox returned 403. Those calls have to run outside the sandbox.

The comparison eval run recorded HTTP 503 in the provider error log when a model failed to produce a valid tool call. That was 57 of 135 DeepSeek turns, plus further 503s on Gemma and Mistral.

A live `/chat` answer ended with leaked tool-call markup. The pipeline now rejects those strings and retries the answer once.

The comparison eval run showed Mistral sending `min_price` and `max_price` as the string `None`. All 70 of its model errors are that validation failure. The adapter had already parsed the tool call.

Golden-set row q06 copied a product description into the question. Review caught it, and the row was rewritten.

## Time

Durations are from commit and merge timestamps, visible breaks excluded.

| Milestone | Planned | Actual | Window |
|---|---:|---:|---|
| M0 + M1 | 3.5 h | ~1 h | 14:04–15:12 on 9 Dec |
| M2 | 2.5 h | ~1 h | 15:12–16:15 on 9 Dec |
| M3 | 3.5 h | ~1.5 h | through 12:56 on 10 Dec, overnight excluded |
| M4 | 3.5 h | ~2.5 h | 12:56-15:10 + launcher fix, 10 Dec (incl. widget redesign) |
| M5 | 2.5 h | ~2.7 h | 12:10-14:50, 11 Dec |
| M6 | 1 h | ~0.3 h | 14:51-15:02 on 11 Dec (plus the demo GIF) |
| M7 | 1 h | ~0.6 h | 15:02-~15:40 on 11 Dec (estimated before the merge) |

## Limitations

The judge was skipped, so there is no Sonnet pass rate. Experiment A was tuned and measured on this golden set, with no holdout. exp-small-talk and the comparison Haiku arm use the same pipeline, and the gap between them is run-to-run noise. Each category is a small sample (small talk is 5 questions). Haiku's latency p95 is above the 5 second target.

## Next steps

- Experiment B, recommend first: when retrieval already matches, recommend one to three products and ask at most one follow-up.
- Experiment C, soft property filters: category and price stay hard; a property value may match a longer value that adds leading words, as with "small offices" and "offices".
- q14: the answer named KB-1002 and the turn returned no product card.
- A one-call pipeline, or streaming, so p95 can fall under 5 seconds.
- Lenient coercion of the strings `None` and `null` to null for Mistral's numeric fields.
- The answer text shows internal product numbers, such as KB-1064.
- The input loses focus while a reply is loading.
