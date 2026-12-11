"""Generate product images locally with mflux (FLUX.2 Klein) and upload them to Shopware.

Generation runs on the Mac without the shop. Upload is a separate step that
needs the shop running. See the README section "Product images".
"""

from advisor import REPO_ROOT

CONFIG_PATH = REPO_ROOT / "config" / "product_images.yaml"
IMAGES_DIR = REPO_ROOT / "data" / "product-images"
MANIFEST_PATH = REPO_ROOT / "data" / "product_images_manifest.json"
# Small JPEGs of the approved images, committed so a clone can set covers without FLUX.
WEB_DIR = REPO_ROOT / "data" / "product-images-web"
