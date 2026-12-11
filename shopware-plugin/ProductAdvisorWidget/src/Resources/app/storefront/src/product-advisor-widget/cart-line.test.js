import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { canAddToCart, cartLineFields } from './cart-line.js';

describe('cartLineFields', () => {
    it('builds the storefront hidden fields for one product', () => {
        assert.deepEqual(cartLineFields('abc'), [
            ['lineItems[abc][id]', 'abc'],
            ['lineItems[abc][type]', 'product'],
            ['lineItems[abc][referencedId]', 'abc'],
            ['lineItems[abc][stackable]', '1'],
            ['lineItems[abc][removable]', '1'],
            ['lineItems[abc][quantity]', '1'],
            ['redirectTo', 'frontend.detail.page'],
        ]);
    });
});

describe('canAddToCart', () => {
    it('allows an in-stock product with an id', () => {
        assert.equal(canAddToCart({ product_id: 'abc', stock: 1 }), true);
        assert.equal(canAddToCart({ product_id: 'abc', stock: '2' }), true);
    });

    it('hides the button without a Shopware id', () => {
        assert.equal(canAddToCart({ stock: 4 }), false);
        assert.equal(canAddToCart({ product_id: '', stock: 4 }), false);
        assert.equal(canAddToCart({ product_id: '   ', stock: 4 }), false);
        assert.equal(canAddToCart({ product_id: 12, stock: 4 }), false);
        assert.equal(canAddToCart(null), false);
    });

    it('hides the button when the product is out of stock', () => {
        assert.equal(canAddToCart({ product_id: 'abc', stock: 0 }), false);
        assert.equal(canAddToCart({ product_id: 'abc', stock: '0' }), false);
        assert.equal(canAddToCart({ product_id: 'abc' }), false);
    });
});
