"""Open Streamlit's theme chooser from the dashboard sidebar."""

from streamlit.components.v2 import component


theme_shortcut = component(
    "dashboard_theme_shortcut",
    html="""
        <button type="button" aria-haspopup="menu">Theme</button>
        <span role="status" hidden>Choose Light or Dark from the top-right app menu.</span>
    """,
    css="""
        button {
            padding: .3rem .7rem;
            color: var(--st-text-color);
            background: transparent;
            border: 1px solid color-mix(in srgb, currentColor 25%, transparent);
            border-radius: .5rem;
            font: inherit;
            cursor: pointer;
        }
        button:hover { border-color: currentColor; }
        button:focus-visible { outline: 2px solid var(--st-primary-color); outline-offset: 2px; }
        span { font-size: .85rem; }
    """,
    js="""
        export default function({parentElement}) {
            parentElement.querySelector('button').onclick = event => {
                event.stopPropagation();
                const menu = document.querySelector('button[aria-label="Main menu"], [data-testid="stMainMenuButton"]');
                if (menu) {
                    menu.focus();
                    menu.click();
                } else {
                    parentElement.querySelector('[role="status"]').hidden = false;
                }
            };
        }
    """,
)
