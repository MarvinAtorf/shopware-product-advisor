// Field names match buy-widget-form.html.twig on Shopware 6.7.
// AddToCart rewrites redirectTo to the offcanvas cart in its own init.

export function cartLineFields(productId) {
    const line = `lineItems[${productId}]`;
    return [
        [`${line}[id]`, productId],
        [`${line}[type]`, 'product'],
        [`${line}[referencedId]`, productId],
        [`${line}[stackable]`, '1'],
        [`${line}[removable]`, '1'],
        [`${line}[quantity]`, '1'],
        ['redirectTo', 'frontend.detail.page'],
    ];
}

export function canAddToCart(recommendation) {
    if (!recommendation || typeof recommendation.product_id !== 'string') {
        return false;
    }
    if (recommendation.product_id.trim() === '') {
        return false;
    }
    return Number(recommendation.stock) > 0;
}
