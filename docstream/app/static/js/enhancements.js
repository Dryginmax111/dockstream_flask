/* DocStream — Enhancements: темы, resize-сайдбар, settings-шестерёнка,
   глобальный индикатор модели (фичи 6, 7).
   Загружается ПОСЛЕ app.js. */

(function () {
  const ENH_BASE = "/enhancements";

  // ─── ThemeManager (фича 7) ───
  const ThemeManager = {
    current: "aurora",
    swatches: ["aurora", "graphite", "nord", "solarized", "tokyonight", "catppuccin"],
    async load() {
      // 1. из localStorage (быстро)
      let theme = localStorage.getItem("docstream_theme");
      if (!theme) {
        try {
          const r = await fetch(withBase(ENH_BASE + "/api/settings"));
          if (r.ok) {
            const d = await r.json();
            theme = d.theme || "aurora";
          }
        } catch (e) {}
      }
      this.apply(theme || "aurora");
    },
    apply(theme) {
      if (!this.swatches.includes(theme)) theme = "aurora";
      this.current = theme;
      document.documentElement.setAttribute("data-theme", theme);
      localStorage.setItem("docstream_theme", theme);
      document.querySelectorAll(".theme-swatch").forEach(s => {
        s.classList.toggle("active", s.dataset.themeVal === theme);
      });
    },
    set(theme) {
      this.apply(theme);
      // персистим на сервер
      fetch(withBase(ENH_BASE + "/api/settings"), {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ theme })
      }).catch(() => {});
    },
  };

  // ─── SidebarResize (фича 7) ───
  const SidebarResize = {
    async load() {
      let w = parseInt(localStorage.getItem("docstream_sidebar_w")) || 280;
      if (!localStorage.getItem("docstream_sidebar_w")) {
        try {
          const r = await fetch(withBase(ENH_BASE + "/api/settings"));
          if (r.ok) {
            const d = await r.json();
            if (d.sidebar_width) w = parseInt(d.sidebar_width) || 280;
          }
        } catch (e) {}
      }
      this.apply(w);
    },
    apply(w) {
      w = Math.max(220, Math.min(560, parseInt(w) || 280));
      document.documentElement.style.setProperty("--sidebar-w", w + "px");
      localStorage.setItem("docstream_sidebar_w", w);
      const val = document.getElementById("sidebar-width-val");
      const slider = document.getElementById("sidebar-width-slider");
      if (val) val.textContent = w + "px";
      if (slider) slider.value = w;
    },
    set(w) {
      this.apply(w);
      fetch(withBase(ENH_BASE + "/api/settings"), {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sidebar_width: w })
      }).catch(() => {});
    },
    initDrag(handle, sidebar) {
      if (!handle || !sidebar) return;
      let dragging = false;
      let startX = 0, startW = 0;
      handle.addEventListener("mousedown", (e) => {
        dragging = true; startX = e.clientX;
        startW = parseInt(getComputedStyle(document.documentElement).getPropertyValue("--sidebar-w")) || 280;
        handle.classList.add("dragging");
        document.body.style.cursor = "col-resize";
        document.body.style.userSelect = "none";
        e.preventDefault();
      });
      document.addEventListener("mousemove", (e) => {
        if (!dragging) return;
        const delta = e.clientX - startX;
        this.apply(startW + delta);
      });
      document.addEventListener("mouseup", () => {
        if (!dragging) return;
        dragging = false;
        handle.classList.remove("dragging");
        document.body.style.cursor = "";
        document.body.style.userSelect = "";
        // персистим финальную ширину
        const w = parseInt(localStorage.getItem("docstream_sidebar_w")) || 280;
        this.set(w);
      });
    },
  };

  // ─── SettingsGear (фича 7) ───
  const SettingsGear = {
    init(gear, dropdown) {
      if (!gear || !dropdown) return;
      gear.addEventListener("click", (e) => {
        e.stopPropagation();
        dropdown.classList.toggle("open");
      });
      document.addEventListener("click", (e) => {
        if (!dropdown.contains(e.target) && e.target !== gear) {
          dropdown.classList.remove("open");
        }
      });
      // theme swatches
      dropdown.querySelectorAll(".theme-swatch").forEach(s => {
        s.addEventListener("click", () => ThemeManager.set(s.dataset.themeVal));
      });
      // sidebar width slider
      const slider = dropdown.querySelector("#sidebar-width-slider");
      if (slider) {
        slider.addEventListener("input", () => SidebarResize.apply(slider.value));
        slider.addEventListener("change", () => SidebarResize.set(slider.value));
      }
    },
  };

  // ─── GlobalModelStatus (фича 6) ───
  const ModelStatus = {
    chip: null,
    init(chip) {
      if (!chip) return;
      this.chip = chip;
      chip.addEventListener("click", () => {
        window.location.href = withBase("/llm/p/start");
      });
      this.refresh();
      setInterval(() => this.refresh(), 5000);
    },
    async refresh() {
      if (!this.chip) return;
      try {
        const r = await fetch(withBase(ENH_BASE + "/api/model-status"));
        if (!r.ok) return;
        const d = await r.json();
        const labels = {
          ready: "🟢 Модель активна",
          loading: "🟡 Загрузка...",
          idle: "⚪ Модель не запущена",
          error: "🔴 Ошибка",
          disabled: "⚪ Только API (GigaChat)",
        };
        this.chip.className = "topbar-model-chip " + d.status;
        const dot = this.chip.querySelector(".chip-dot");
        const name = this.chip.querySelector(".chip-name");
        if (name) {
          if (d.model_name) name.textContent = d.model_name;
          else name.textContent = labels[d.status] || d.status;
        }
        this.chip.title = labels[d.status] || d.status;
      } catch (e) {}
    },
  };

  // ─── Init ───
  function boot() {
    ThemeManager.load();
    SidebarResize.load();
    SettingsGear.init(
      document.querySelector(".settings-gear"),
      document.querySelector(".settings-dropdown")
    );
    SidebarResize.initDrag(
      document.querySelector(".sidebar-resize-handle"),
      document.querySelector(".sidebar")
    );
    ModelStatus.init(document.getElementById("topbar-model-chip"));
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }

  // Экспорт для использования из шаблонов
  window.DocStreamEnh = { ThemeManager, SidebarResize, SettingsGear, ModelStatus };
})();
