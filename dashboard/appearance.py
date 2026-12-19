"""Switch between the dashboard's native light and dark themes."""

from streamlit.components.v2 import component


theme_toggle = component(
    "dashboard_theme_toggle",
    html="""
        <button type="button" role="switch" aria-label="Dark mode" aria-checked="false">
            <span aria-hidden="true">☀</span><span aria-hidden="true">☾</span>
        </button>
        <span class="theme-help" role="status" hidden>Use the top-right ⋮ menu to choose Light or Dark.</span>
    """,
    css="""
        button {
            position: relative;
            display: grid;
            grid-template-columns: 1fr 1fr;
            place-items: center;
            box-sizing: border-box;
            padding: 0;
            width: 3.55rem;
            height: 1.8rem;
            color: var(--st-text-color);
            background: var(--st-secondary-background-color);
            border: 1px solid color-mix(in srgb, currentColor 25%, transparent);
            border-radius: 99px;
            font: inherit;
            cursor: pointer;
        }
        button::before {
            position: absolute;
            top: .13rem;
            left: .14rem;
            width: 1.43rem;
            height: 1.43rem;
            content: '';
            border-radius: 50%;
            background: var(--st-background-color);
            box-shadow: 0 0 0 1px color-mix(in srgb, currentColor 20%, transparent);
            transition: transform 130ms ease;
        }
        button[aria-checked="true"]::before { transform: translateX(1.7rem); }
        button span { position: relative; line-height: 1; }
        button:hover { border-color: currentColor; }
        button:focus-visible { outline: 2px solid var(--st-primary-color); outline-offset: 2px; }
        .theme-help { font-size: .85rem; }
        @media (prefers-reduced-motion: reduce) { button::before { transition: none; } }
    """,
    js="""
        export default function({parentElement}) {
            const button = parentElement.querySelector('button');
            const help = parentElement.querySelector('[role="status"]');
            const system = window.matchMedia('(prefers-color-scheme: dark)');
            let pendingChoice;
            let frame;
            function update() {
                const rgb = getComputedStyle(button).backgroundColor.match(/[\\d.]+/g)?.map(Number) ?? [];
                const dark = (rgb[0] + rgb[1] + rgb[2]) < 384;
                button.setAttribute('aria-checked', String(dark));
                button.title = dark ? 'Switch to light mode' : 'Switch to dark mode';
            }
            function refresh() {
                cancelAnimationFrame(frame);
                frame = requestAnimationFrame(update);
            }
            const styles = new MutationObserver(refresh);
            styles.observe(document.head, {childList: true, subtree: true});
            system.addEventListener('change', refresh);
            document.addEventListener('click', refresh, true);
            update();

            button.onclick = event => {
                event.stopPropagation();
                const menu = document.querySelector('button[aria-label="Main menu"], [data-testid="stMainMenuButton"]');
                if (!menu) {
                    help.hidden = false;
                    return;
                }
                const choice = button.getAttribute('aria-checked') === 'true' ? 'Light' : 'Dark';
                let attempts = 0;
                function selectTheme() {
                    const option = document.querySelector(`[data-testid="stMainMenuItem-theme-${choice}"]`)
                        ?? [...document.querySelectorAll('[role="menuitemradio"]')]
                            .find(item => item.lastChild?.textContent.trim() === choice);
                    if (option) {
                        option.click();
                        pendingChoice = requestAnimationFrame(() => {
                            if (menu.getAttribute('aria-expanded') === 'true') menu.click();
                            button.focus();
                            refresh();
                        });
                    } else if (++attempts < 30) {
                        pendingChoice = requestAnimationFrame(selectTheme);
                    } else {
                        help.hidden = false;
                    }
                }
                if (menu.getAttribute('aria-expanded') !== 'true') menu.click();
                cancelAnimationFrame(pendingChoice);
                selectTheme();
            };
            return () => {
                cancelAnimationFrame(pendingChoice);
                cancelAnimationFrame(frame);
                styles.disconnect();
                system.removeEventListener('change', refresh);
                document.removeEventListener('click', refresh, true);
            };
        }
    """,
)
