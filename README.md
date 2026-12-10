# shopware-product-advisor

## Index

Product search uses Chroma's default local embedding function: the ONNX model
`all-MiniLM-L6-v2`. It runs on this machine and does not call an API. This
embedding model stays fixed for later experiments.

## Storefront widget

The chat widget is the Shopware plugin in `shopware-plugin/ProductAdvisorWidget`.
`custom/plugins` in the Dockware container is not a volume, so copy the plugin
in after the container starts, and again if the container is recreated.

The advisor API listens on port 8001. Port 8000 is already used by the
datasheet app. In the local `.env` (not committed), set `ADVISOR_SOURCE=shopware`
and `STOREFRONT_ORIGIN=http://localhost:8080`. `.env.example` stays on
`ADVISOR_SOURCE=json`. Open the shop as `http://localhost:8080`, so the browser
origin matches CORS.

```bash
docker exec shopware-datasheet-agent-shopware-1 rm -rf /var/www/html/custom/plugins/ProductAdvisorWidget
docker cp shopware-plugin/ProductAdvisorWidget shopware-datasheet-agent-shopware-1:/var/www/html/custom/plugins/
docker exec -u root shopware-datasheet-agent-shopware-1 chown -R www-data:www-data /var/www/html/custom/plugins/ProductAdvisorWidget
docker exec shopware-datasheet-agent-shopware-1 bin/console plugin:refresh
docker exec shopware-datasheet-agent-shopware-1 bin/console plugin:install --activate ProductAdvisorWidget
docker exec shopware-datasheet-agent-shopware-1 bin/build-storefront.sh
docker exec shopware-datasheet-agent-shopware-1 bin/console theme:compile
docker exec shopware-datasheet-agent-shopware-1 bin/console cache:clear
uv run uvicorn advisor.api:app --host 127.0.0.1 --port 8001
```

The widget is on storefront pages, including the product page and the register
page. It is left out of the cart, confirm, and finish pages. A guest who opens
confirm or finish is redirected to the cart, which also has no widget.

Buttons use the theme primary colour. User message text uses
`color-contrast($sw-color-brand-primary)`, so the text stays readable when that
colour changes. On the default primary `#0042a0` the text is white (contrast
about 9.2:1). On a light primary `#f5c518` the text is black (contrast about
12.9:1). The primary colour was set back to `#0042a0` after the screenshots.

![Empty advisor, with suggestion chips and the launcher still visible](docs/screenshots/widget-empty.png)

![Answer with three product cards, launcher still visible underneath](docs/screenshots/widget-products.png)

![Full-screen sheet below 576px](docs/screenshots/widget-narrow.png)

![Error inside the message list, with Try again](docs/screenshots/widget-error.png)

![Same panel after the theme primary colour is changed to a light yellow](docs/screenshots/widget-primary-light.png)
