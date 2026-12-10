"""Красивый выбор режима (Полный / Минимальный-API) в инсталлере.

Авто-применяется при импорте: monkey-patch LinearInstallerUI.render_mode_select_step
на красивые карточки с иконками, описанием и бейджами. Не трогает файл
main_installer_10.py на диске — патчит метод в памяти.

Использование в блокноте:
    import core._installer_beauty_patch   # авто-патч красивого выбора режима
    from core.main_installer_10 import main
    controller, ui = main()
"""
import ipywidgets as widgets
from IPython.display import display, HTML
import html as _html


_CARD_CSS = """
<style>
.mode-card-wrap {
    border: 2px solid rgba(148,163,184,0.22);
    border-radius: 14px;
    margin: 8px 0;
    overflow: hidden;
    transition: all 0.2s ease;
    background: rgba(30,41,59,0.55);
}
.mode-card-wrap.selected {
    border-color: #10b981;
    background: rgba(16,185,129,0.10);
    box-shadow: 0 0 0 3px rgba(16,185,129,0.12);
}
.mode-card-inner { padding: 16px 18px; }
.mode-card-head { display:flex; align-items:center; gap:12px; }
.mode-card-icon {
    font-size: 30px; width: 50px; height: 50px; border-radius: 12px;
    display:flex; align-items:center; justify-content:center; flex-shrink:0;
}
.mode-card-icon.full { background: linear-gradient(135deg,#3b82f6,#8b5cf6); }
.mode-card-icon.api  { background: linear-gradient(135deg,#0891b2,#0d9488); }
.mode-card-title { font-size: 15px; font-weight: 700; color: #f1f5f9; }
.mode-card-sub   { font-size: 12px; color: #94a3b8; margin-top: 2px; }
.mode-card-badges { display:flex; gap:6px; flex-wrap:wrap; margin-top: 10px; }
.mode-badge {
    font-size: 10px; padding: 3px 8px; border-radius: 999px;
    background: rgba(148,163,184,0.15); color: #cbd5e1; font-family: monospace;
}
.mode-badge.warn { background: rgba(245,158,11,0.15); color: #fbbf24; }
.mode-badge.ok   { background: rgba(16,185,129,0.15); color: #34d399; }
.mode-badge.info { background: rgba(59,130,246,0.15); color: #93c5fd; }
.mode-card-details { font-size: 11px; color: #64748b; line-height: 1.55; margin-top: 8px; }
.mode-select-btn {
    width: 100%; height: 36px; border: none; border-radius: 0 0 12px 12px;
    background: rgba(59,130,246,0.15); color: #93c5fd; font-weight: 600; cursor: pointer;
    font-size: 13px; transition: all 0.2s;
}
.mode-select-btn:hover { background: rgba(59,130,246,0.3); }
.mode-select-btn.selected { background: linear-gradient(135deg,#10b981,#059669); color: #fff; }
</style>
"""


def _build_mode_card(icon, icon_cls, title, subtitle, badges, details, value):
    badges_html = "".join(
        f'<span class="mode-badge {b.get("cls","")}">{_html.escape(str(b["text"]))}</span>'
        for b in badges
    )
    details_esc = _html.escape(details).replace("\n", "<br>")
    html_w = widgets.HTML(f"""
    <div class="mode-card-inner">
      <div class="mode-card-head">
        <div class="mode-card-icon {icon_cls}">{icon}</div>
        <div>
          <div class="mode-card-title">{_html.escape(title)}</div>
          <div class="mode-card-sub">{_html.escape(subtitle)}</div>
        </div>
      </div>
      <div class="mode-card-badges">{badges_html}</div>
      <div class="mode-card-details">{details_esc}</div>
    </div>
    """)
    btn = widgets.Button(
        description="Выбрать этот режим",
        layout=widgets.Layout(width="100%", height="36px"),
    )
    btn.add_class("mode-select-btn")
    card = widgets.VBox([html_w, btn], layout=widgets.Layout(
        _dom_classes=("mode-card-wrap",),
        border="2px solid rgba(148,163,184,0.22)",
        layout_width="100%",
    ))
    return html_w, btn, value


def _beautiful_mode_select(self):
    """Красивый шаг выбора режима: две карточки Full / API."""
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
    info = widgets.HTML(value="")

    full_html, full_btn, _ = _build_mode_card(
        "🚀", "full", "Полный режим",
        "GigaChat API + локальная LLM (vLLM)",
        [
            {"text": "~50 пакетов", "cls": "info"},
            {"text": "vLLM + torch", "cls": "info"},
            {"text": "GPU 40+ GB", "cls": "warn"},
            {"text": "старт 1–3 мин", "cls": ""},
        ],
        "Полностью автономная обработка: извлечение сущностей через локальную Qwen-модель\nи OCR сканов через Nanonets. GigaChat также доступен как fallback.",
        "full",
    )
    api_html, api_btn, _ = _build_mode_card(
        "🤖", "api", "Минимальный режим (только API)",
        "GigaChat API + Tesseract OCR",
        [
            {"text": "~15 пакетов", "cls": "ok"},
            {"text": "без vLLM/torch", "cls": "ok"},
            {"text": "без GPU", "cls": "ok"},
            {"text": "старт 5–10 сек", "cls": "info"},
        ],
        "Извлечение сущностей через GigaChat API (внешний сервис).\nOCR сканов — через Tesseract (всегда доступен). Локальные вкладки скрыты в UI.",
        "api",
    )

    def _update_info():
        m = state["mode"]
        if m == "api":
            info.value = (
                "<div class='status-info' style='margin-top:12px;'>"
                "<b>Минимальный режим выбран.</b> Установка ~15 пакетов, без GPU. "
                "Извлечение через GigaChat API, OCR через Tesseract."
                "</div>"
            )
        else:
            info.value = (
                "<div class='status-warning' style='margin-top:12px;'>"
                "<b>Полный режим выбран.</b> Установка ~50 пакетов (~3 GB), нужен GPU. "
                "Первый старт 1–3 минуты."
                "</div>"
            )

    def _highlight():
        if state["mode"] == "full":
            full_btn.button_style = "success"
            full_btn.description = "✓ Полный режим выбран"
            api_btn.button_style = ""
            api_btn.description = "Выбрать этот режим"
        else:
            api_btn.button_style = "success"
            api_btn.description = "✓ Минимальный режим выбран"
            full_btn.button_style = ""
            full_btn.description = "Выбрать этот режим"

    def on_full(_b):
        state["mode"] = "full"; _highlight(); _update_info()

    def on_api(_b):
        state["mode"] = "api"; _highlight(); _update_info()

    full_btn.on_click(on_full)
    api_btn.on_click(on_api)

    back_btn = widgets.Button(
        description="← Назад к токену",
        button_style="",
        layout=widgets.Layout(width="48%", height="42px", margin="16px 0 0 0"),
    )
    next_btn = widgets.Button(
        description="Далее →",
        button_style="primary",
        layout=widgets.Layout(width="48%", height="42px", margin="16px 0 0 2%"),
    )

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

    display(widgets.VBox([
        widgets.HBox([widgets.VBox([full_html, full_btn]), widgets.VBox([api_html, api_btn])],
                     layout=widgets.Layout(width="100%")),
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
