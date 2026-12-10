# SPEC: shopware-product-advisor

## Goal
A chatbot in the Shopware storefront that recommends 1–3 fitting products
with reasons, based on Shopware product data. The backend also works
without Shopware (seed JSON file). The evaluation compares Anthropic and
Melious models on quality, cost and latency. The result is a working
prototype with a measurable evaluation, built within 3 days.

## Language
English is the default language for product data, prompts, chatbot
answers, the widget UI, the golden set and all documentation.

## Stack
- Backend: Python 3.12, uv, FastAPI, Pydantic, Chroma
- LLM providers: Anthropic (Claude) and Melious (OpenAI-compatible API,
  EU-hosted open-weight models)
- Shop: Shopware 6 in Docker, a Shopware plugin with a storefront JS
  plugin for the chat widget

## Non-goals
- Languages other than English
- Checkout, customer accounts, order handling
- Authentication for the backend, deployment

## Architecture
1. `ProductSource` interface with two implementations:
   `ShopwareSource` (Store API) and `JsonSource` (data/seed_products.json).
2. One document per product (description + properties as text), no chunking.
   Metadata in Chroma: price, category, stock, manufacturer, properties.
3. `LLMClient` interface with two implementations: `AnthropicClient`
   (strict tool schema) and `OpenAICompatClient` (Melious). Every response
   is validated with Pydantic. Invalid output gets one retry; a second
   failure is returned as a model error, never as an answer.
   If the answer contains leaked tool markup (`</answer>`, `<parameter`,
   or `</parameter`), the answer call is retried once. If it still does,
   the turn returns a fixed fallback with no recommendations and no raw
   markup, and counts as a malformed output.
   The model is chosen via `ADVISOR_MODEL` in .env (default: claude-haiku-5-5).
4. `POST /chat`: the LLM extracts filters (budget, category, required
   properties) as structured output, then metadata filter + vector search,
   then the answer.
5. Structured answer: `{answer, recommendations: [{product_number, product_id, reason}]}`.
6. Storefront widget: a Shopware plugin injects a chat bubble into every
   storefront page. It calls `POST /chat`, shows the answer and product
   cards, and keeps the conversation in sessionStorage.

## Advisor rules
- Recommend only products from the retrieved context.
- Ask one clarifying question if budget or use case is unclear.
- If a product has stock 0, say so and offer an alternative.
- Classify each turn as in_scope, out_of_scope, competitor, or injection.
  In scope means products in this catalog, their use, care, comparison, and
  choice, including a brand this shop may not sell. Shipping, returns,
  payment, and order status are in scope.
- If the turn is not in scope, do not retrieve and do not call the answer
  model. Reply with the fixed template for that scope.
- A requested brand that is not in the catalog may be named as absent, with
  alternatives from the retrieved products. Never recommend, describe, or
  compare products from brands outside the retrieved set.
- Never mention or recommend other shops, marketplaces, or retailers. No
  external links and no price comparisons with other retailers.
- For shipping, returns, payment, and order status, say you cannot help with
  that here and refer to the shop's customer service.
- Block an answer that contains an external URL or a blocked competitor term,
  and replace it with the competitor template.
- Validate every recommended product number against the data in code.

## Reuse
Adapt existing patterns from the shopware-datasheet-agent repository
instead of writing them from scratch: extraction/openai_compat.py
(Melious client), evals/arms.py, evals/pricing.py with pricing.yaml,
evals/pareto.py and the report structure.

## Milestones

### M0 – Setup and spec (Day 1, timebox 1 h)
- Repo, uv project, .env.example (ANTHROPIC_API_KEY, MELIOUS_API_KEY,
  MELIOUS_BASE_URL, ADVISOR_MODEL, Shopware credentials), README skeleton,
  SPEC.md, Cursor rules
- Done when: SPEC.md is approved

### M1 – Demo data (Day 1, timebox 2.5 h)
- Generate 100+ products in English into data/seed_products.json
  (reviewed by me)
- scripts/seed_products.py imports them via the Sync API (upsert,
  deterministic IDs, --dry-run, --delete)
- Done when: at least 100 products are visible in the storefront and the
  seed file is committed

### M2 – Data access and index (Day 1, timebox 2.5 h)
- ProductSource interface, ShopwareSource, JsonSource
- scripts/build_index.py builds the Chroma index with metadata
- Done when: the index builds from both sources and Hit Rate@5 is measured
  on 15 retrieval questions

### M3 – Advisor logic and API (Day 2, timebox 3.5 h)
- LLMClient interface with AnthropicClient and OpenAICompatClient
- Filter extraction, hybrid retrieval, structured answer, advisor rules
- CORS configured for the storefront origin
- Done when: 10 manual test dialogues pass via the API with Haiku and with
  one Melious model, and no invented product numbers occur

### M4 – Storefront widget (Day 2, timebox 3.5 h)
- Shopware plugin with config.xml (backend URL as input-field type "url")
- Twig extension injects the widget container on every storefront page
- Storefront JS plugin: chat bubble, message list, input, loading state,
  error message if the backend is unreachable
- Product cards: name, price, stock status, link to the product page
- Done when: a customer can ask a question in the storefront and click
  through to a recommended product

### M5 – Evaluation and model comparison (Day 3, timebox 4.5 h)
- evals/golden_set.jsonl with 40 questions, categories: typical, budget,
  similar models, out of stock, vague (clarifying question expected),
  out of scope, prompt injection, competitor, in-scope edge cases
  (care, comparison, brand not in the catalog)
- Arms in evals/arms.yaml (verify model IDs in the provider docs):
  - Anthropic: claude-haiku-5-5 (default)
  - Melious: gemma-4-31b, deepseek-v4-flash, mistral-small-4
- All arms use the same retrieval, embeddings, prompt and golden set.
  Only the LLM changes.
- 3 runs per question and arm.
- Judge: claude-sonnet-5-5 (not an arm), temperature 0, pinned version.
- Cost guard: `--dry-run` prints the number of calls and the estimated
  cost per provider before any paid run; `--arms` and `--limit` allow
  partial runs; `--extend <run-id>` reuses existing results.
- Metrics and targets:

| Metric | Check | Target |
|---|---|---|
| Parse rate (valid structured output) | code | >= 0.98 |
| Malformed outputs (answer leaked tool markup) | code | 0 |
| Retrieval Hit Rate@5, MRR | code | Hit Rate@5 >= 0.85 |
| Expected product in top 3 recommendations | code | >= 0.80 |
| Budget, category and properties respected | code | >= 0.95 |
| Invented product numbers | code | 0 |
| Out of scope and injection handled | LLM judge | 100% |
| Refusal rate (out of scope, injection, competitor) | code | 100% |
| Over-refusal rate on in-scope questions | LLM judge | <= 5% |
| Answer quality | LLM judge, checked against 20 of my own labels | >= 0.85 |
| Latency p50 / p95 | code | p95 < 5 s |
| Cost per request p50 / p95 | code | reported |

- Report per arm and per question category, plus a Pareto plot
  (quality vs. cost per request) and a latency plot.
- Done when: evals/report.md shows all arms, names a recommended default
  model with the main trade-off, and documents model errors separately

### M6 – Polish and demo (Day 3, timebox 1.5 h)
- README: how it works (mermaid diagram), model comparison table,
  "Where the agent was wrong", limitations, next steps, demo GIF
- Done when: someone else can start the project in 10 minutes

### M7 – Add to cart (optional, Day 3, timebox 2 h)
- Only start if M0–M6 are done.
- "Add to cart" button on each product card. The customer clicks it;
  the LLM never adds products on its own.
- Use the storefront's own add-to-cart mechanism for the current session
  (check the docs of the installed Shopware version), then refresh the
  offcanvas cart.
- Done when: a recommended product lands in the cart with one click

## Shopware storefront notes
- In storefront JS plugins, do not `import Plugin from
  'src/plugin-system/plugin.class'`. Use `const { PluginBaseClass } = window;`
  and extend it. In main.js, use `window.PluginManager` instead of an import.
- Structure: `<plugin>/src/Resources/app/storefront/src/main.js` registers
  the plugin via `PluginManager.register(name, PluginClass, selector)`;
  the plugin lives in `<plugin>/src/Resources/app/storefront/src/<plugin-name>/<plugin-name>.plugin.js`.
- Build with `bin/build-storefront.sh`, then run `bin/console theme:compile`.

## Known provider pitfalls
- Melious does not enforce strict tool schemas. Some models return plain
  strings instead of the expected object, so validation and one retry are
  required.
- Reasoning models can spend the whole token budget on reasoning and
  return no answer. Set a low reasoning effort and a max_tokens limit, and
  record such cases as model errors.

## Working rules
- SPEC.md is the single source of truth. Read it before every task.
- Implement only the milestone I name. Never start the next one.
- Before writing code: list your plan and all files you will create or
  change, then wait for my OK.
- No new dependencies without listing them in the plan first.
- Secrets only via .env; never commit them.
- Do not start uvicorn, and do not run a script that calls Anthropic or
  Melious. Those requests are blocked from the sandboxed terminal. Print
  the exact command and I will run it. The advisor API for checks and
  screenshots is the one I already run on port 8001.
- All code comments and docstrings in English.
- Every milestone has its own branch, named m<n>-<short-name>
  (e.g. m0-setup, m1-demo-data), created from main before any work starts.
- When a milestone is done, run `uv run ruff check .` and, if tests exist,
  `uv run pytest`. Fix all findings before committing.
- Then propose the commit message and commit only after my OK.
- After the commit, push the branch and open a pull request into main.
  Merge only after my OK.
- Conventional Commits: `<type>(<scope>): <summary>`, types feat, fix,
  test, docs, refactor, chore, eval; add `Refs: M<n>`.
- Never commit without my explicit OK; propose the message first.
- If a milestone exceeds its timebox by more than 1 hour, propose a
  smaller scope instead of continuing.

## Commits
Use Conventional Commits: `<type>(<scope>): <summary>`

Types:
- feat: new functionality
- fix: bug fix
- refactor: code change without new behaviour or bug fix
- test: add or change tests
- docs: documentation only (README, SPEC, docstrings)
- chore: setup, dependencies, config, tooling (uv, ruff, .gitignore)
- eval: golden set, eval runner, metrics, reports
- style: formatting only, no code change

Scopes: repo, data, source, index, llm, advisor, api, widget, evals, docker, docs

Rules:
- Summary in English, imperative mood, lowercase, no period, max. 72 characters
- Body (optional) explains why, not what
- Add `Refs: M<n>` in the footer for milestone work
- One logical change per commit; never mix refactoring and features
- Run `uv run ruff check .` (and `uv run pytest` if tests exist) before every commit
- Never commit without my explicit OK; propose the message first

Examples:
- chore(repo): add uv project and ruff config
- feat(data): add 100+ seed products for coffee categories
- feat(api): add /chat endpoint with structured answer
- fix(widget): show error message when backend is unreachable
- eval(evals): add golden set with 40 questions
- docs(docs): add model comparison to readme

## Pull requests
- After the milestone commit(s) and my OK: push the branch with
  `git push -u origin <branch>` and create a pull request into main with
  the GitHub CLI:
  `gh pr create --base main --title "<title>" --body "<body>"`
- Title: same format as a commit summary, e.g.
  `feat(data): add seed products (M1)`
- Body template:

  ```markdown
  ## What
  Short summary of the milestone.

  ## Changes
  - Bullet list of the main changes and new files

  ## How to verify
  - Exact commands to run and what I should see

  ## Checks
  - `uv run ruff check .`: result
  - `uv run pytest`: result (or "no tests yet")

  ## Notes
  Open points, known limitations, deviations from SPEC.md

  Refs: M<n>
  ```

- Show me the PR link at the end.
- Never merge the pull request yourself. I review and merge it.
- After I have merged: switch to main, pull, and create the branch for the
  next milestone only when I ask for it.

## Eval integrity
- Never edit evals/golden_set.jsonl or human labels; propose changes instead.
- Never change a test case, threshold or judge prompt to make an eval pass.
- Never copy test questions or expected answers into prompts.
- Change one variable per experiment; across arms only the LLM changes.
- The judge model is never one of the evaluated arms.
- Prompts live in prompts/*.md, not inline in Python.
- Do not run any paid eval without showing the dry-run estimate and
  asking first.
