import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { OFFCANVAS_OPEN_SELECTOR, isOffcanvasOpen } from './offcanvas.js';

function fakeRoot(match) {
    return {
        querySelector(selector) {
            assert.equal(selector, OFFCANVAS_OPEN_SELECTOR);
            return match;
        },
    };
}

describe('isOffcanvasOpen', () => {
    it('is true while an offcanvas is shown or sliding in', () => {
        assert.equal(isOffcanvasOpen(fakeRoot({})), true);
    });

    it('is false when no offcanvas is open', () => {
        assert.equal(isOffcanvasOpen(fakeRoot(null)), false);
    });

    it('is false without a document', () => {
        assert.equal(isOffcanvasOpen(null), false);
    });
});
