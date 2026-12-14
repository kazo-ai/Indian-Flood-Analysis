"""Copy a link that restores the active comparison controls."""

from urllib.parse import urlencode

from streamlit.components.v2 import component

copy_button = component(
    "copy_comparison_view",
    html="""
        <div class="share">
            <button type="button">Copy this view</button>
            <span role="status" aria-live="polite"></span>
            <input type="url" aria-label="Share link" readonly hidden>
        </div>
    """,
    css="""
        .share { display: grid; justify-items: end; gap: .25rem; }
        button {
            font: inherit;
            padding: .35rem .75rem;
            color: var(--st-text-color);
            background: var(--st-background-color);
            border: 1px solid color-mix(in srgb, currentColor 25%, transparent);
            border-radius: .5rem;
            cursor: pointer;
            white-space: nowrap;
        }
        button:hover { border-color: currentColor; }
        button:focus-visible { outline: 2px solid currentColor; outline-offset: 2px; }
        span { font-size: .85rem; }
        span:empty { display: none; }
        input { box-sizing: border-box; width: 100%; font: inherit; }
    """,
    js=r"""
        export default function({parentElement, data}) {
            const url = new URL(window.location.href);
            url.pathname = url.pathname.replace(/\/~\/\+\/?$/, "/");
            url.search = data.query;
            url.hash = "";

            const button = parentElement.querySelector("button");
            const status = parentElement.querySelector("[role=status]");
            const field = parentElement.querySelector("input");
            status.textContent = "";
            field.hidden = true;
            field.value = url.href;
            button.onclick = async () => {
                try {
                    await navigator.clipboard.writeText(url.href);
                    status.textContent = "Link copied";
                    field.hidden = true;
                } catch {
                    status.textContent = "Copy the link below";
                    field.hidden = false;
                    field.focus();
                    field.select();
                }
            };
        }
    """,
)


def copy_view(**params):
    copy_button(data={"query": urlencode(params)}, key="copy_comparison_view")
