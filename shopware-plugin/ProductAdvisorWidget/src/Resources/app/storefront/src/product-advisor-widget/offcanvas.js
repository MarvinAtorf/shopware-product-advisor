// Shopware 6.7 opens the cart, menu and filters as Bootstrap offcanvases.
// Bootstrap sets .showing while it slides in and .show while it is open.
// While it slides out it keeps .show and adds .hiding: that one counts as closed.

export const OFFCANVAS_OPEN_SELECTOR = '.offcanvas.show:not(.hiding), .offcanvas.showing';

export function isOffcanvasOpen(root) {
    return Boolean(root && root.querySelector(OFFCANVAS_OPEN_SELECTOR));
}
