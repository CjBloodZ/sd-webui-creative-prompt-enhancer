(function () {
    "use strict";

    const TABS = [
        {
            name: "txt2img",
            origSelector: '#pe_t2i_enable_gen_enhancement input[type="checkbox"]',
            toprowSelector: "#txt2img_toprow",
            promptContainerSelector: "#txt2img_prompt_container",
            promptRowSelector: "#txt2img_prompt_row",
            tokenCounterSelector: "#txt2img_token_counter",
        },
        {
            name: "img2img",
            origSelector: '#pe_i2i_enable_gen_enhancement input[type="checkbox"]',
            toprowSelector: "#img2img_toprow",
            promptContainerSelector: "#img2img_prompt_container",
            promptRowSelector: "#img2img_prompt_row",
            tokenCounterSelector: "#img2img_token_counter",
        },
    ];

    const LABEL_TEXT = "Generation Enhancement";
    const TOOLTIP_TEXT =
        "Enable Generation Enhancement (Krea 2, Qwen 2.1, MOSS Image) — * Experimental feature, may be unstable";

    function appRoot() {
        return typeof gradioApp === "function" ? gradioApp() : document;
    }

    function isQuickToggleEnabled() {
        if (
            typeof opts !== "undefined" &&
            opts &&
            typeof opts.cpe_show_quick_gen_toggle === "boolean"
        ) {
            return opts.cpe_show_quick_gen_toggle;
        }
        return true;
    }

    function isTokenCounterVisible(root, selector) {
        const el = root.querySelector(selector);
        if (!el) {
            return false;
        }
        const style = window.getComputedStyle(el);
        return style.display !== "none" && style.visibility !== "hidden";
    }

    function buildToggleElement(tab, origCheckbox) {
        const wrap = document.createElement("div");
        wrap.id = `cpe_quick_wrap_${tab.name}`;
        wrap.dataset.cpeTab = tab.name;

        const label = document.createElement("label");
        label.className = "cpe-quick-switch";
        label.title = TOOLTIP_TEXT;

        const cb = document.createElement("input");
        cb.type = "checkbox";
        cb.id = `cpe_quick_cb_${tab.name}`;
        cb.checked = origCheckbox.checked;
        cb.disabled = origCheckbox.disabled;
        cb.setAttribute("aria-label", TOOLTIP_TEXT);

        const text = document.createElement("span");
        text.className = "cpe-quick-label";
        text.textContent = LABEL_TEXT;

        label.appendChild(cb);
        label.appendChild(text);
        wrap.appendChild(label);

        cb.addEventListener("change", () => {
            const root = appRoot();
            const currentOrig = root.querySelector(tab.origSelector);
            if (!currentOrig) {
                return;
            }
            if (currentOrig.checked !== cb.checked) {
                // Click the hidden original Gradio checkbox so Svelte updates its reactive state.
                currentOrig.click();
                // Fallback if a browser/state blocked native click toggling inside a collapsed accordion.
                if (currentOrig.checked !== cb.checked) {
                    currentOrig.checked = cb.checked;
                    currentOrig.dispatchEvent(new Event("input", { bubbles: true }));
                    currentOrig.dispatchEvent(new Event("change", { bubbles: true }));
                }
            }
        });

        return wrap;
    }

    function bindOriginalListener(tab, origCheckbox) {
        if (origCheckbox.dataset.cpeQuickBound === "1") {
            return;
        }
        origCheckbox.dataset.cpeQuickBound = "1";
        origCheckbox.addEventListener("change", () => {
            const root = appRoot();
            const quickCb = root.querySelector(`#cpe_quick_cb_${tab.name}`);
            if (quickCb && quickCb.checked !== origCheckbox.checked) {
                quickCb.checked = origCheckbox.checked;
            }
        });
    }

    function mountOrSyncTab(tab) {
        const root = appRoot();
        const existingWrap = root.querySelector(`#cpe_quick_wrap_${tab.name}`);
        if (!isQuickToggleEnabled()) {
            if (existingWrap && existingWrap.parentElement) {
                existingWrap.parentElement.removeChild(existingWrap);
            }
            return;
        }

        const origCheckbox = root.querySelector(tab.origSelector);
        const promptRow = root.querySelector(tab.promptRowSelector);
        if (!origCheckbox || !promptRow) {
            return;
        }

        bindOriginalListener(tab, origCheckbox);

        let wrap = existingWrap;
        if (!wrap) {
            wrap = buildToggleElement(tab, origCheckbox);
        }

        const quickCb = wrap.querySelector(`#cpe_quick_cb_${tab.name}`);
        if (quickCb) {
            if (quickCb.checked !== origCheckbox.checked) {
                quickCb.checked = origCheckbox.checked;
            }
            if (quickCb.disabled !== origCheckbox.disabled) {
                quickCb.disabled = origCheckbox.disabled;
            }
        }

        // Prefer placing cleanly on the right side of small-translate's row if present.
        // Otherwise place a compact bar ABOVE #*_toprow (Default/Scrollable/Accordion)
        // or #*_prompt_container (Compact) so we never disrupt flex layout inside prompt rows.
        const translatorRow = root.querySelector(`.prompt-translator-row[data-tab="${tab.name}"]`);
        const toprow = root.querySelector(tab.toprowSelector);
        const promptContainer = root.querySelector(tab.promptContainerSelector);
        const avoidCounter = isTokenCounterVisible(root, tab.tokenCounterSelector);

        if (translatorRow) {
            wrap.className = avoidCounter
                ? "cpe-quick-inline cpe-has-token-counter"
                : "cpe-quick-inline";
            if (wrap.parentElement !== translatorRow) {
                translatorRow.appendChild(wrap);
            }
        } else {
            const anchor = toprow || promptContainer || promptRow;
            const barHasCounter = avoidCounter && anchor !== toprow;
            wrap.className = barHasCounter
                ? "cpe-quick-bar cpe-has-token-counter"
                : "cpe-quick-bar";
            if (
                anchor &&
                anchor.parentElement &&
                (wrap.parentElement !== anchor.parentElement || wrap.nextElementSibling !== anchor)
            ) {
                anchor.parentElement.insertBefore(wrap, anchor);
            }
        }
    }

    function syncAll() {
        for (const tab of TABS) {
            mountOrSyncTab(tab);
        }
    }

    if (typeof onUiLoaded === "function") {
        onUiLoaded(syncAll);
    }
    if (typeof onOptionsAvailable === "function") {
        onOptionsAvailable(syncAll);
    }
    if (typeof onOptionsChanged === "function") {
        onOptionsChanged(syncAll);
    }
    if (typeof onAfterUiUpdate === "function") {
        onAfterUiUpdate(syncAll);
    }
    if (typeof onUiTabChange === "function") {
        onUiTabChange(syncAll);
    }
    if (document.readyState !== "loading") {
        syncAll();
    } else {
        document.addEventListener("DOMContentLoaded", syncAll);
    }
})();
