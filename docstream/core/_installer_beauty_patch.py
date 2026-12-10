"""Красивый выбор режима (Полный / Минимальный-API) в инсталлере.

Авто-применяется при импорте: monkey-patch LinearInstallerUI.render_mode_select_step
на красивые full-width плашки. Не трогает main_installer_10.py на диске.

Использование в блокноте:
    import core._installer_beauty_patch
    from core.main_installer_10 import main
    controller, ui = main()
"""
import ipywidgets as widgets
from IPython.display import display, HTML
import html as _html


_CARD_CSS = """
<style>
.ds-mode-row { display:flex; gap:14px; width:100%; margin:10px 0 4px 0; }
.ds-mode-card {
    flex: 1 1 0; min-width: 0;
    border: 2px solid rgba(148,163,184,0.25);
    border-radius: 16px; overflow: hidden;
    background: rgba(30,41,59,0.55);
    transition: all 0.2s ease;
    display: flex; flex-direction: column;
}
.ds-mode-card.sel {
    border-color: #10b981;
    background: rgba(16,185,129,0.12);
    box-shadow: 0 0 0 3px rgba(16,185,129,0.14);
}
.ds-mode-body { padding: 18px 20px 14px 20px; }
.ds-mode-head { display:flex; align-items:center; gap:14px; }
.ds-mode-icon {
    font-size: 34px; width: 56px; height: 56px; border-radius: 14px;
    display:flex; align-items:center; justify-content:center; flex-shrink:0;
    color: #fff;
}
.ds-mode-icon.full { background: linear-gradient(135deg,#3b82f6,#8b5cf6); }
.ds-mode-icon.api  { background: linear-gradient(135deg,#0891b2,#0d9488); }
.ds-mode-title { font-size: 17px; font-weight: 700; color: #f1f5f9; line-height:1.2; }
.ds-mode-sub   { font-size: 13px; color: #cbd5e1; margin-top: 3px; }
.ds-mode-badges { display:flex; gap:6px; flex-wrap:wrap; margin-top: 12px; }
.ds-badge {
    font-size: 11px; padding: 4px 10px; border-radius: 999px;
    background: rgba(148,163,184,0.18); color: #e2e8f0; font-family: monospace; font-weight:600;
}
.ds-badge.warn { background: rgba(245,158,11,0.18); color: #fcd34d; }
.ds-badge.ok   { background: rgba(16,185,129,0.18); color: #6ee7b7; }
.ds-badge.info { background: rgba(59,130,246,0.18); color: #93c5fd; }
.ds-mode-details { font-size: 12px; color: #94a3b8; line-height: 1.55; margin-top: 10px; }
.ds-mode-selbtn {
    width: 100%; height: 42px; border: none;
    background: rgba(59,130,246,0.18); color: #93c5fd;
    font-weight: 700; font-size: 14px; cursor: pointer; transition: all 0.15s;
}
.ds-mode-selbtn:hover { background: rgba(59,130,246,0.32); }
.ds-mode-card.sel .ds-mode-selbtn {
    background: linear-gradient(135deg,#10b981,#059669); color: #fff;
}
</style>
"""


def _mode_card_html(icon, icon_cls, title, subtitle, badges, details):
    badges_html = "".join(
        f'<span class="ds-badge {b.get("cls","")}">{_html.escape(str(b["text"]))}</span>'
        for b in badges
    )
    details_esc = _html.escape(details).replace("\n", "<br>")
    return f"""
    <div class="ds-mode-body">
      <div class="ds-mode-head">
        <div class="ds-mode-icon {icon_cls}">{icon}</div>
        <div>
          <div class="ds-mode-title">{_html.escape(title)}</div>
          <div class="ds-mode-sub">{_html.escape(subtitle)}</div>
        </div>
      </div>
      <div class="ds-mode-badges">{badges_html}</div>
      <div class="ds-mode-details">{details_esc}</div>
    </div>
    """


def _beautiful_mode_select(self):
    """Красивый шаг выбора режима: две full-width плашки Full / API."""
    if not hasattr(self, "installer_mode"):
        self.installer_mode = "full"

    display(HTML(_CARD_CSS))
    display(HTML("""
    <div class="step-card">
        <div class="step-header">
            <div class="step-icon">⚙️</div>
            <h2 class="step-title">Режим работы</h2>
        </div>
        <div class="step-description">
            Выберите, как сервис будет работать.
            <b>Минимальный</b> режим ставит значительно меньше библиотек (без vLLM, torch,
            transformers) и запускается в 5–10 раз быстрее.
        </div>
    </div>
    """))

    state = {"mode": self.installer_mode}

    full_html = _mode_card_html(
        "🚀", "full", "Полный режим",
        "GigaChat API + локальная LLM (vLLM)",
        [
            {"text": "~50 пакетов", "cls": "info"},
            {"text": "vLLM + torch", "cls": "info"},
            {"text": "GPU 40+ GB", "cls": "warn"},
            {"text": "старт 1–3 мин", "cls": ""},
        ],
        "Полностью автономная обработка: извлечение сущностей через локальную Qwen-модель и OCR сканов через Nanonets. GigaChat также доступен как fallback.",
    )
    api_html = _mode_card_html(
        "🤖", "api", "Минимальный режим (только API)",
        "GigaChat API + Tesseract OCR",
        [
            {"text": "~15 пакетов", "cls": "ok"},
            {"text": "без vLLM/torch", "cls": "ok"},
            {"text": "без GPU", "cls": "ok"},
            {"text": "старт 5–10 сек", "cls": "info"},
        ],
        "Извлечение сущностей через GigaChat API (внешний сервис). OCR сканов — через Tesseract (всегда доступен). Локальные вкладки скрыты в UI.",
    )

    # Каждая плашка — HTML + кнопка выбора, в VBox с динамической рамкой
    full_btn = widgets.Button(description="Выбрать", button_style="",
                              layout=widgets.Layout(width="100%", height="42px"))
    full_btn.add_class("ds-mode-selbtn")
    api_btn = widgets.Button(description="Выбрать", button_style="",
                             layout=widgets.Layout(width="100%", height="42px"))
    api_btn.add_class("ds-mode-selbtn")

    full_card = widgets.VBox([widgets.HTML(full_html), full_btn],
                             layout=widgets.Layout(flex="1 1 0%", min_width="0"))
    full_card._dom_classes = ("ds-mode-card",)
    api_card = widgets.VBox([widgets.HTML(api_html), api_btn],
                            layout=widgets.Layout(flex="1 1 0%", min_width="0"))
    api_card._dom_classes = ("ds-mode-card",)

    info = widgets.HTML(value="")

    def _update_info():
        m = state["mode"]
        if m == "api":
            info.value = (
                "<div class='status-info' style='margin-top:10px;'>"
                "<b>Минимальный режим выбран.</b> Установка ~15 пакетов, без GPU. "
                "Извлечение через GigaChat API, OCR через Tesseract."
                "</div>"
            )
        else:
            info.value = (
                "<div class='status-warning' style='margin-top:10px;'>"
                "<b>Полный режим выбран.</b> Установка ~50 пакетов (~3 GB), нужен GPU. "
                "Первый старт 1–3 минуты."
                "</div>"
            )

    def _highlight():
        # динамическая рамка через CSS-класс (sel) — обновляем _dom_classes
        full_card._dom_classes = ("ds-mode-card", "sel") if state["mode"] == "full" else ("ds-mode-card",)
        api_card._dom_classes = ("ds-mode-card", "sel") if state["mode"] == "api" else ("ds-mode-card",)
        full_btn.description = "✓ Полный режим выбран" if state["mode"] == "full" else "Выбрать"
        api_btn.description = "✓ Минимальный режим выбран" if state["mode"] == "api" else "Выбрать"

    def on_full(_b):
        state["mode"] = "full"; _highlight(); _update_info()

    def on_api(_b):
        state["mode"] = "api"; _highlight(); _update_info()

    full_btn.on_click(on_full)
    api_btn.on_click(on_api)

    back_btn = widgets.Button(description="← Назад к токену", button_style="",
                              layout=widgets.Layout(width="48%", height="42px", margin="14px 0 0 0"))
    next_btn = widgets.Button(description="Далее →", button_style="primary",
                              layout=widgets.Layout(width="48%", height="42px", margin="14px 0 0 2%"))

    def on_next(_b):
        self.installer_mode = state["mode"]
        try:
            from core.installer import RealInstaller
            import core.main_installer_10 as _mi
            _mi.controller.installer = RealInstaller(_mi.project_root, mode=state["mode"])
        except Exception as e:
            display(HTML(f"<div class='status-error'>❌ Ошибка инициализации: {_html.escape(str(e))}</div>"))
            return
        self.next_step()

    back_btn.on_click(lambda _b: self.show_step(0))
    next_btn.on_click(on_next)

    _highlight()
    _update_info()

    # row of two equal-width cards via HBox
    cards_row = widgets.HBox([full_card, api_card],
                             layout=widgets.Layout(width="100%"))
    cards_row._dom_classes = ("ds-mode-row",)
    display(widgets.VBox([
        cards_row,
        info,
        widgets.HBox([back_btn, next_btn], layout=widgets.Layout(justify_content="center", width="100%")),
    ], layout=widgets.Layout(width="100%")))


def _apply():
    try:
        from core.main_installer_10 import LinearInstallerUI
    except Exception as e:
        print(f"[beauty-patch] cannot import LinearInstallerUI: {e}")
        return False
    LinearInstallerUI.render_mode_select_step = _beautiful_mode_select
    return True


_apply()
