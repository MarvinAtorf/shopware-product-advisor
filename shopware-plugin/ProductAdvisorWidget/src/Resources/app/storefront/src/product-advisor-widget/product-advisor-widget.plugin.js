import { canAddToCart, cartLineFields } from './cart-line';
import { isOffcanvasOpen } from './offcanvas';

const { PluginBaseClass } = window;

const SVG_NS = 'http://www.w3.org/2000/svg';
const STORAGE_KEY = 'product-advisor-widget.history';
const HISTORY_LIMIT = 10;
const CART_ENABLE_DELAY_MS = 8000;
const cartEnableTimers = new WeakMap();
const GREETING = "Hi! Tell me what you're looking for, and I'll suggest products from this shop.";
const SUBTITLE = 'Ask about machines, beans and care';
const ERROR_TEXT = "Couldn't reach the advisor. Check that it is running and try again.";
const SUGGESTIONS = [
    'A machine for a small office',
    'Espresso machine under €500',
    'How do I descale my machine?',
];
const CATEGORY_ICONS = {
    'Fully automatic machines': 'M6 7h8a1 1 0 0 1 1 1v11H5V8a1 1 0 0 1 1-1z M9 4h4v3 M14 11h4a1 1 0 0 1 1 1v6h-5 M15.5 14h2',
    'Espresso machines': 'M4 7h16 M7 7V5 M17 7V5 M6 7h12v3H6z M8 10v2 M16 10v2 M7 14h10a4 4 0 0 1-4 4h-2a4 4 0 0 1-4-4z',
    'Capsule machines': 'M9 3h6l2 3v12l-2 3H9l-2-3V6z M9 8h8 M9 16h8',
    'Filter coffee machines': 'M8 3h8l-1.5 4h-5z M8.5 7h7l2 13H6.5z M8 14h8',
    Grinders: 'M8 3h8v4l3 4v10H5V11l3-4z M8 3v4 M16 3v4 M9 15h6',
    'Milk frothers': 'M9 7h5l3 3v10H8V10z M10 3h2v4 M8 13h8',
    'Accessories & care': 'M10 2h4v3l1.5 2.5V21H8.5V7.5L10 5z M9 11h6',
    'Coffee beans': 'M8 8c1.5-3.5 6.5-4 8.5-1s1.5 7-.5 9.5S9 18 7.5 15 6.5 11.5 8 8z M12 5.5c-.8 3.2-.8 9.5 0 13',
};
const GENERIC_ICON = 'M3 8l9-5 9 5-9 5z M3 8v8l9 5 9-5V8 M12 13v8';

export default class ProductAdvisorWidgetPlugin extends PluginBaseClass {
    init() {
        this.backendUrl = (this.el.dataset.backendUrl || '').replace(/\/$/, '');
        this.widgetTitle = this.el.dataset.widgetTitle || 'Product advisor';
        this.cartAddUrl = this.el.dataset.cartAddUrl || '';
        this.loading = false;
        this.failed = false;
        this.history = this._loadHistory();
        this._build();
        this._render();
        this._watchOffcanvas();
    }

    _watchOffcanvas() {
        // The launcher sits in the same corner as the offcanvas cart totals.
        // Hide the widget while any offcanvas is open; Bootstrap events bubble to document.
        // Shopware removes a closing offcanvas before Bootstrap fires hidden.bs.offcanvas,
        // so that event never reaches document. Recheck right after hide, once .hiding is set.
        const recheck = () => {
            window.setTimeout(() => {
                this._setOffcanvasOpen(isOffcanvasOpen(document));
            }, 0);
        };
        document.addEventListener('show.bs.offcanvas', () => {
            this._setOffcanvasOpen(true);
        });
        document.addEventListener('hide.bs.offcanvas', recheck);
        document.addEventListener('hidden.bs.offcanvas', recheck);
        this._setOffcanvasOpen(isOffcanvasOpen(document));
    }

    _setOffcanvasOpen(open) {
        this.el.classList.toggle('is-offcanvas-open', open);
        if (open && this.el.classList.contains('is-open')) {
            // The offcanvas takes focus. Keep the history, close the panel quietly.
            this._setOpen(false, { restoreFocus: false });
        }
    }

    _build() {
        this.toggle = document.createElement('button');
        this.toggle.type = 'button';
        this.toggle.className = 'btn btn-primary product-advisor-widget__toggle';
        const chatIcon = this._svg('chat');
        chatIcon.classList.add('product-advisor-widget__icon', 'product-advisor-widget__icon--chat');
        const closeIcon = this._svg('close');
        closeIcon.classList.add('product-advisor-widget__icon', 'product-advisor-widget__icon--close');
        this.toggle.append(chatIcon, closeIcon);
        this.toggle.setAttribute('aria-label', 'Open product advisor');
        this.toggle.setAttribute('aria-expanded', 'false');
        this.toggle.setAttribute('aria-controls', 'product-advisor-panel');

        this.panel = document.createElement('section');
        this.panel.id = 'product-advisor-panel';
        this.panel.className = 'product-advisor-widget__panel';
        this.panel.hidden = true;
        this.panel.setAttribute('role', 'dialog');
        this.panel.setAttribute('aria-labelledby', 'product-advisor-title');

        const header = document.createElement('div');
        header.className = 'product-advisor-widget__header';

        const heading = document.createElement('div');
        heading.className = 'product-advisor-widget__heading';

        this.title = document.createElement('p');
        this.title.id = 'product-advisor-title';
        this.title.className = 'product-advisor-widget__title';
        this.title.textContent = this.widgetTitle;

        const subtitle = document.createElement('p');
        subtitle.className = 'product-advisor-widget__subtitle';
        subtitle.textContent = SUBTITLE;
        heading.append(this.title, subtitle);

        const actions = document.createElement('div');
        actions.className = 'product-advisor-widget__actions';

        this.newChatButton = document.createElement('button');
        this.newChatButton.type = 'button';
        this.newChatButton.className = 'product-advisor-widget__icon-button';
        this.newChatButton.textContent = '↺';
        this.newChatButton.setAttribute('aria-label', 'Start a new chat');

        this.closeButton = document.createElement('button');
        this.closeButton.type = 'button';
        this.closeButton.className = 'product-advisor-widget__icon-button';
        this.closeButton.textContent = '×';
        this.closeButton.setAttribute('aria-label', 'Close');
        actions.append(this.newChatButton, this.closeButton);
        header.append(heading, actions);

        this.messages = document.createElement('div');
        this.messages.className = 'product-advisor-widget__messages';
        this.messages.tabIndex = 0;
        this.messages.setAttribute('aria-label', 'Conversation');
        this.messages.setAttribute('aria-live', 'polite');

        this.form = document.createElement('form');
        this.form.className = 'product-advisor-widget__composer';

        this.input = document.createElement('input');
        this.input.type = 'text';
        this.input.className = 'form-control';
        this.input.placeholder = 'Ask a question…';
        this.input.setAttribute('aria-label', 'Message');

        this.sendButton = document.createElement('button');
        this.sendButton.type = 'submit';
        this.sendButton.className = 'btn btn-primary product-advisor-widget__send';
        this.sendButton.append(this._svg('send'));
        this.sendButton.setAttribute('aria-label', 'Send');

        this.form.append(this.input, this.sendButton);
        this.panel.append(header, this.messages, this.form);

        this.cartStatus = document.createElement('div');
        this.cartStatus.className = 'visually-hidden';
        this.cartStatus.setAttribute('aria-live', 'polite');
        this.cartStatus.setAttribute('aria-atomic', 'true');
        this.el.append(this.toggle, this.panel, this.cartStatus);

        this.toggle.addEventListener('click', () => {
            this._setOpen(!this.el.classList.contains('is-open'));
        });
        this.closeButton.addEventListener('click', () => {
            this._setOpen(false);
        });
        this.newChatButton.addEventListener('click', () => {
            this._startNewChat();
        });
        this.el.addEventListener('keydown', (event) => {
            if (event.key !== 'Escape' || !this.el.classList.contains('is-open')) {
                return;
            }
            event.preventDefault();
            this._setOpen(false);
        });
        this.form.addEventListener('submit', (event) => {
            event.preventDefault();
            this._send(this.input.value);
        });
        this.input.addEventListener('keydown', (event) => {
            if (event.key !== 'Enter' || event.shiftKey) {
                return;
            }
            event.preventDefault();
            this._send(this.input.value);
        });
    }

    _setOpen(open, { restoreFocus = true } = {}) {
        this.el.classList.toggle('is-open', open);
        this.panel.hidden = !open;
        this.toggle.setAttribute('aria-expanded', open ? 'true' : 'false');
        this.toggle.setAttribute(
            'aria-label',
            open ? 'Close product advisor' : 'Open product advisor',
        );
        if (open) {
            this.input.focus();
            window.requestAnimationFrame(() => this._revealLatestAnswer());
            return;
        }
        if (restoreFocus) {
            this.toggle.focus();
        }
    }

    _setLoading(loading) {
        this.loading = loading;
        this.input.disabled = loading;
        this.sendButton.disabled = loading;
        this.newChatButton.disabled = loading;
        this._render();
    }

    _startNewChat() {
        if (this.loading) {
            return;
        }
        this.history = [];
        this.failed = false;
        try {
            sessionStorage.removeItem(STORAGE_KEY);
        } catch {
            // The empty view still replaces this page's messages.
        }
        this._render();
        this.input.focus();
    }

    async _send(rawText) {
        const content = rawText.trim();
        if (!content || this.loading) {
            return;
        }

        this.history.push({ role: 'user', content });
        this._saveHistory();
        this.input.value = '';
        this.failed = false;
        await this._completeRequest();
    }

    async _retry() {
        if (this.loading || this._lastUserIndex() < 0) {
            return;
        }
        this.failed = false;
        await this._completeRequest();
    }

    async _completeRequest() {
        this._setLoading(true);
        try {
            const answer = await this._requestAnswer();
            if (!answer) {
                this.failed = true;
                return;
            }
            this.failed = false;
            this.history.push(answer);
            this._saveHistory();
        } finally {
            this._setLoading(false);
            if (this.el.classList.contains('is-open')) {
                this.input.focus();
            }
        }
    }

    async _requestAnswer() {
        if (!this.backendUrl) {
            return null;
        }

        const messages = this._payloadMessages();
        if (messages.length === 0) {
            return null;
        }

        let response;
        try {
            response = await fetch(`${this.backendUrl}/chat`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    Accept: 'application/json',
                },
                body: JSON.stringify({ messages }),
            });
        } catch {
            return null;
        }

        if (!response.ok) {
            return null;
        }

        let body;
        try {
            body = await response.json();
        } catch {
            return null;
        }

        if (typeof body.answer !== 'string' || body.answer.trim() === '') {
            return null;
        }

        const recommendations = Array.isArray(body.recommendations) ? body.recommendations : [];
        return {
            role: 'assistant',
            content: body.answer,
            recommendations: recommendations.map((item) => ({
                name: typeof item.name === 'string' ? item.name : '',
                price: item.price,
                stock: item.stock,
                url: typeof item.url === 'string' ? item.url : '',
                reason: typeof item.reason === 'string' ? item.reason : '',
                category: typeof item.category === 'string' ? item.category : '',
                image_url: typeof item.image_url === 'string' ? item.image_url : '',
                product_id: typeof item.product_id === 'string' ? item.product_id : '',
            })),
        };
    }

    _payloadMessages() {
        const recent = this.history.slice(-HISTORY_LIMIT).map((message) => ({
            role: message.role,
            content: message.content,
        }));
        while (recent.length > 0 && recent[0].role !== 'user') {
            recent.shift();
        }
        return recent;
    }

    _loadHistory() {
        try {
            const parsed = JSON.parse(sessionStorage.getItem(STORAGE_KEY) || '[]');
            if (!Array.isArray(parsed)) {
                return [];
            }
            return parsed.filter((message) => {
                return message
                    && (message.role === 'user' || message.role === 'assistant')
                    && typeof message.content === 'string'
                    && message.content.length > 0;
            });
        } catch {
            return [];
        }
    }

    _saveHistory() {
        try {
            sessionStorage.setItem(STORAGE_KEY, JSON.stringify(this.history));
        } catch {
            // The chat still works for this page view when storage is unavailable.
        }
    }

    _lastUserIndex() {
        for (let index = this.history.length - 1; index >= 0; index -= 1) {
            if (this.history[index].role === 'user') {
                return index;
            }
        }
        return -1;
    }

    _render() {
        // Model and catalog text is untrusted. Assign it with textContent only.
        this.messages.replaceChildren();
        if (this.history.length === 0 && !this.loading && !this.failed) {
            this._appendEmpty();
            return;
        }

        const lastUserIndex = this._lastUserIndex();
        this.history.forEach((message, index) => {
            this.messages.append(this._createMessage(message));
            if (message.role === 'assistant') {
                const cards = this._createCards(message.recommendations);
                if (cards) {
                    this.messages.append(cards);
                }
            }
            if (this.failed && index === lastUserIndex) {
                this.messages.append(this._createAlert());
            }
        });
        if (this.loading) {
            this.messages.append(this._createLoading());
        }
        // Cards are already in the list. Reading starts at the new answer;
        // the cards sit below it.
        if (this.el.classList.contains('is-open')) {
            this._revealLatestAnswer();
        }
    }

    _revealLatestAnswer() {
        const answers = this.messages.querySelectorAll('.product-advisor-widget__message--assistant');
        const latest = answers[answers.length - 1];
        if (!latest || this.loading || this.failed) {
            this.messages.scrollTop = this.messages.scrollHeight;
            return;
        }
        const listRect = this.messages.getBoundingClientRect();
        const messageRect = latest.getBoundingClientRect();
        this.messages.scrollTop += messageRect.top - listRect.top;
    }

    _appendEmpty() {
        const greeting = this._createMessage({ role: 'assistant', content: GREETING });
        const suggestions = document.createElement('div');
        suggestions.className = 'product-advisor-widget__suggestions';
        SUGGESTIONS.forEach((label) => {
            const chip = document.createElement('button');
            chip.type = 'button';
            chip.className = 'btn btn-sm rounded-pill product-advisor-widget__chip';
            chip.textContent = label;
            chip.addEventListener('click', () => {
                this._send(label);
            });
            suggestions.append(chip);
        });
        this.messages.append(greeting, suggestions);
    }

    _createMessage(message) {
        const item = document.createElement('div');
        const text = document.createElement('p');
        text.textContent = message.content;
        item.append(text);
        item.className = message.role === 'user'
            ? 'product-advisor-widget__message product-advisor-widget__message--user'
            : 'product-advisor-widget__message product-advisor-widget__message--assistant';
        return item;
    }

    _createLoading() {
        const item = document.createElement('div');
        item.className = 'product-advisor-widget__message product-advisor-widget__message--assistant product-advisor-widget__message--loading';

        const dots = document.createElement('span');
        dots.className = 'product-advisor-widget__dots';
        dots.setAttribute('aria-hidden', 'true');
        dots.append(
            document.createElement('span'),
            document.createElement('span'),
            document.createElement('span'),
        );

        const label = document.createElement('span');
        label.className = 'visually-hidden';
        label.textContent = 'Looking for products';
        item.append(dots, label);
        return item;
    }

    _createAlert() {
        const alert = document.createElement('div');
        alert.className = 'product-advisor-widget__alert';
        alert.setAttribute('role', 'alert');

        const text = document.createElement('p');
        text.textContent = ERROR_TEXT;

        const retry = document.createElement('button');
        retry.type = 'button';
        retry.className = 'btn btn-sm product-advisor-widget__chip';
        retry.textContent = 'Try again';
        retry.addEventListener('click', () => {
            this._retry();
        });

        alert.append(text, retry);
        return alert;
    }

    _createCards(recommendations) {
        const items = (Array.isArray(recommendations) ? recommendations : []).filter((item) => {
            return item && typeof item.name === 'string' && item.name !== '';
        });
        if (items.length === 0) {
            return null;
        }
        const stack = document.createElement('div');
        stack.className = 'product-advisor-widget__cards';
        items.forEach((item) => {
            stack.append(this._createCard(item));
        });
        return stack;
    }

    _createCard(recommendation) {
        const href = this._httpUrl(recommendation.url);
        const card = document.createElement('div');
        card.className = 'product-advisor-widget__card';

        const link = document.createElement(href ? 'a' : 'div');
        link.className = 'product-advisor-widget__card-link';

        const priceText = this._formatPrice(recommendation.price);
        const inStock = Number(recommendation.stock) > 0;
        const stockLabel = inStock ? 'In stock' : 'Out of stock';
        if (href) {
            link.href = href;
            const label = [recommendation.name, priceText, stockLabel].filter((part) => part !== '');
            link.setAttribute('aria-label', label.join(', '));
        }

        link.append(this._createTile(recommendation));

        const name = document.createElement('span');
        name.className = 'product-advisor-widget__card-name';
        name.textContent = recommendation.name;
        link.append(name);

        if (href) {
            const chevron = this._strokeIcon('M9 6l6 6-6 6');
            chevron.classList.add('product-advisor-widget__card-chevron');
            link.append(chevron);
        }

        if (typeof recommendation.reason === 'string' && recommendation.reason !== '') {
            const reason = document.createElement('span');
            reason.className = 'product-advisor-widget__card-reason';
            reason.textContent = recommendation.reason;
            link.append(reason);
        }

        const price = document.createElement('span');
        price.className = 'product-advisor-widget__card-price';
        price.textContent = priceText;

        const stock = document.createElement('span');
        stock.className = 'product-advisor-widget__stock';
        const dot = document.createElement('span');
        dot.className = inStock
            ? 'product-advisor-widget__stock-dot product-advisor-widget__stock-dot--in'
            : 'product-advisor-widget__stock-dot product-advisor-widget__stock-dot--out';
        dot.setAttribute('aria-hidden', 'true');
        const stockText = document.createElement('span');
        stockText.textContent = stockLabel;
        stock.append(dot, stockText);

        link.append(price, stock);
        card.append(link);
        if (this.cartAddUrl && canAddToCart(recommendation)) {
            card.append(this._createCartForm(recommendation));
        }
        return card;
    }

    _createCartForm(recommendation) {
        const productId = recommendation.product_id.trim();
        const form = document.createElement('form');
        form.method = 'post';
        form.action = this.cartAddUrl;
        form.className = 'product-advisor-widget__cart-form';
        form.setAttribute('data-add-to-cart', 'true');

        cartLineFields(productId).forEach(([fieldName, value]) => {
            const input = document.createElement('input');
            input.type = 'hidden';
            input.name = fieldName;
            input.value = value;
            form.append(input);
        });

        const button = document.createElement('button');
        button.type = 'submit';
        button.className = 'btn btn-primary btn-buy btn-sm product-advisor-widget__add';
        button.textContent = 'Add to cart';
        button.setAttribute('aria-label', `Add ${recommendation.name} to the cart`);
        button.disabled = true;
        form.append(button);

        let pending = false;
        const enable = () => {
            window.clearTimeout(cartEnableTimers.get(form));
            cartEnableTimers.delete(form);
            button.disabled = false;
        };
        form.addEventListener('submit', () => {
            // The offcanvas cart sits under this panel. Close it first; keep the history.
            this._setOpen(false);
            button.disabled = true;
            pending = true;
            window.clearTimeout(cartEnableTimers.get(form));
            cartEnableTimers.set(form, window.setTimeout(() => {
                if (!pending) {
                    return;
                }
                pending = false;
                enable();
            }, CART_ENABLE_DELAY_MS));
        }, true);

        this._initCartForm(form, button, recommendation.name, () => pending, () => {
            pending = false;
        }, enable);
        return form;
    }

    async _initCartForm(form, button, productName, isPending, clearPending, enable) {
        const manager = window.PluginManager;
        if (!manager || typeof manager.initializePlugin !== 'function') {
            return;
        }
        try {
            await manager.initializePlugin('AddToCart', form);
        } catch (error) {
            console.warn('Product advisor could not prepare add to cart.', error);
            return;
        }
        const instances = typeof manager.getPluginInstancesFromElement === 'function'
            ? manager.getPluginInstancesFromElement(form)
            : null;
        const plugin = instances ? instances.get('AddToCart') : null;
        if (!plugin || !plugin.$emitter || typeof plugin.$emitter.subscribe !== 'function') {
            return;
        }
        const finish = () => {
            if (!isPending()) {
                return;
            }
            clearPending();
            enable();
            this._announceAdded(productName);
        };
        plugin.$emitter.subscribe('openOffCanvasCart.ProductAdvisorWidget', finish);
        plugin.$emitter.subscribe('addToCartWithoutOffcanvas.ProductAdvisorWidget', finish);
        button.disabled = false;
    }

    _announceAdded(name) {
        if (!this.cartStatus) {
            return;
        }
        this.cartStatus.textContent = '';
        window.requestAnimationFrame(() => {
            this.cartStatus.textContent = `Added ${name} to the cart`;
        });
    }

    _createTile(recommendation) {
        const imageUrl = this._httpUrl(recommendation.image_url);
        const tile = document.createElement('span');
        if (imageUrl) {
            tile.className = 'product-advisor-widget__tile product-advisor-widget__tile--image';
            const image = document.createElement('img');
            image.src = imageUrl;
            image.alt = '';
            tile.append(image);
            return tile;
        }
        tile.className = 'product-advisor-widget__tile product-advisor-widget__tile--icon';
        const iconPath = CATEGORY_ICONS[recommendation.category] || GENERIC_ICON;
        tile.append(this._strokeIcon(iconPath));
        return tile;
    }

    _formatPrice(value) {
        const amount = Number(value);
        if (!Number.isFinite(amount)) {
            return '';
        }
        return new Intl.NumberFormat('en-GB', {
            style: 'currency',
            currency: 'EUR',
        }).format(amount);
    }

    _httpUrl(value) {
        if (typeof value !== 'string' || value === '') {
            return '';
        }
        try {
            const url = new URL(value);
            if (url.protocol === 'http:' || url.protocol === 'https:') {
                return url.href;
            }
        } catch {
            return '';
        }
        return '';
    }

    _svg(name) {
        const paths = {
            send: 'M12 19V6M6.5 11.5 12 6l5.5 5.5',
            close: 'M6 9l6 6 6-6',
            chat: 'M6 7.2A2.2 2.2 0 0 1 8.2 5h7.6A2.2 2.2 0 0 1 18 7.2v6.1a2.2 2.2 0 0 1-2.2 2.2H10l-4 3.2v-3.2H8.2A2.2 2.2 0 0 1 6 13.3V7.2z',
        };
        return this._strokeIcon(paths[name] || paths.chat, '1.75');
    }

    _strokeIcon(pathData, strokeWidth = '1.5') {
        const svg = document.createElementNS(SVG_NS, 'svg');
        svg.setAttribute('viewBox', '0 0 24 24');
        svg.setAttribute('aria-hidden', 'true');
        svg.setAttribute('fill', 'none');
        const path = document.createElementNS(SVG_NS, 'path');
        path.setAttribute('stroke', 'currentColor');
        path.setAttribute('stroke-width', strokeWidth);
        path.setAttribute('stroke-linecap', 'round');
        path.setAttribute('stroke-linejoin', 'round');
        path.setAttribute('d', pathData);
        svg.append(path);
        return svg;
    }
}
