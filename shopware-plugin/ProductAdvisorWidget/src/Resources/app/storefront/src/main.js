import ProductAdvisorWidgetPlugin from './product-advisor-widget/product-advisor-widget.plugin';

window.PluginManager.register(
    'ProductAdvisorWidget',
    ProductAdvisorWidgetPlugin,
    '[data-product-advisor-widget]',
);
