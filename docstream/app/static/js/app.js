/* DocStream — shared JS utilities for the Flask port. */

// withBase/APP_BASE определяются в base.html <head>. Здесь fallback.
if (typeof window.APP_BASE === "undefined") {
  window.APP_BASE = (document.querySelector('meta[name="app-base"]')?.content || "").replace(/\/$/, "");
}
if (typeof window.withBase !== "function") {
  window.withBase = function (url) {
    if (!url) return url;
    if (/^(https?:)?\/\//.test(url)) return url;
    const path = url.startsWith("/") ? url : "/" + url;
    const base = window.APP_BASE;
    if (!base) return path;
    const loc = window.location.pathname;
    return (loc === base || loc.startsWith(base + "/")) ? base + path : path;
  };
}
const withBase = window.withBase;

// ===== Small DOM helpers =====
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k === "style" && typeof v === "object") Object.assign(e.style, v);
    else if (k === "dataset" && typeof v === "object") Object.assign(e.dataset, v);
    else if (k.startsWith("on") && typeof v === "function") e.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined) e.setAttribute(k, v);
  }
  for (const c of children) {
    if (c === null || c === undefined) continue;
    if (typeof c === "string" || typeof c === "number") e.appendChild(document.createTextNode(String(c)));
    else e.appendChild(c);
  }
  return e;
}

// ===== Toast notifications =====
function toast(message, kind = "info", ms = 4000) {
  let container = $(".toast-container");
  if (!container) {
    container = el("div", { class: "toast-container" });
    document.body.appendChild(container);
  }
  const t = el("div", { class: `toast toast-${kind}` }, message);
  container.appendChild(t);
  setTimeout(() => {
    t.style.opacity = "0";
    t.style.transition = "opacity 0.3s ease";
    setTimeout(() => t.remove(), 300);
  }, ms);
}

// ===== Loading overlay =====
function showLoading(text = "Обработка...") {
  let overlay = $(".loading-overlay");
  if (!overlay) {
    overlay = el("div", { class: "loading-overlay" });
    overlay.innerHTML = `<div class="spinner-large"></div><div class="loading-text"></div>`;
    document.body.appendChild(overlay);
  }
  $(".loading-text", overlay).textContent = text;
  overlay.classList.add("open");
}
function hideLoading() {
  const overlay = $(".loading-overlay");
  if (overlay) overlay.classList.remove("open");
}

// ===== Modal dialog =====
function openModal(title, bodyHTML, footerHTML = "") {
  let overlay = $(".modal-overlay");
  if (!overlay) {
    overlay = el("div", { class: "modal-overlay", onclick: (e) => { if (e.target === overlay) closeModal(); } });
    overlay.innerHTML = `<div class="modal"><div class="modal-header"><div class="modal-title"></div><button class="modal-close" onclick="closeModal()">×</button></div><div class="modal-body"></div><div class="modal-footer"></div></div>`;
    document.body.appendChild(overlay);
  }
  $(".modal-title", overlay).textContent = title;
  $(".modal-body", overlay).innerHTML = bodyHTML;
  $(".modal-footer", overlay).innerHTML = footerHTML;
  overlay.classList.add("open");
}
function closeModal() {
  const overlay = $(".modal-overlay");
  if (overlay) overlay.classList.remove("open");
}

// ===== Confirm dialog (Promise-based) =====
function confirmDialog(title, message) {
  return new Promise((resolve) => {
    const footer = `<button class="btn btn-danger" data-confirm="yes">Да</button><button class="btn" data-confirm="no">Отмена</button>`;
    openModal(title, `<p>${message}</p>`, footer);
    const overlay = $(".modal-overlay");
    $$("[data-confirm]", overlay).forEach((btn) => {
      btn.addEventListener("click", () => {
        closeModal();
        resolve(btn.dataset.confirm === "yes");
      });
    });
  });
}

// ===== Collapsible sections =====
function initCollapsibles() {
  $$(".collapsible").forEach((c) => {
    const header = $(".collapsible-header", c);
    if (!header) return;
    header.addEventListener("click", () => c.classList.toggle("expanded"));
  });
  $$(".menu-group-toggle").forEach((t) => {
    t.addEventListener("click", () => {
      t.classList.toggle("expanded");
      const items = t.nextElementSibling;
      if (items && items.classList.contains("menu-group-items")) {
        items.classList.toggle("expanded");
      }
    });
  });
}

// ===== Job polling helper =====
// ВАЖНО: инкрементальная доставка логов через ?since=N — лог больше не «замирает».
async function pollJob(jobId, opts = {}) {
  const {
    interval = 1500,
    onUpdate = () => {},
    onDone = () => {},
    onLog = null,
  } = opts;
  let logOffset = 0;
  let firstPoll = true;
  return new Promise((resolve) => {
    const tick = async () => {
      try {
        const url = firstPoll
          ? `/api/job/${jobId}?logs=500`
          : `/api/job/${jobId}?since=${logOffset}`;
        firstPoll = false;
        const r = await fetch(withBase(url));
        if (!r.ok) throw new Error("HTTP " + r.status);
        const data = await r.json();
        onUpdate(data);
        if (onLog && Array.isArray(data.logs) && data.logs.length) {
          onLog(data.logs, data.log_total || 0);
        }
        if (typeof data.log_total === "number") {
          logOffset = data.log_total;
        } else if (Array.isArray(data.logs)) {
          logOffset += data.logs.length;
        }
        if (["done", "error", "cancelled"].includes(data.status)) {
          onDone(data);
          resolve(data);
          return;
        }
      } catch (e) {
        console.error("pollJob error", e);
      }
      setTimeout(tick, interval);
    };
    tick();
  });
}

function renderLogLine(entry) {
  const ts = new Date(entry.ts * 1000).toLocaleTimeString("ru-RU");
  const icon = ({ info: "🔹", success: "✅", warn: "⚠️", error: "❌", debug: "🔍" })[entry.level] || "🔹";
  return `<div class="log-line log-${entry.level}"><span class="log-time">${ts}</span>${icon} ${escapeHtml(entry.msg)}</div>`;
}

function escapeHtml(s) {
  if (s === null || s === undefined) return "";
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// ===== Form helpers =====
function getFormData(form) {
  const data = {};
  new FormData(form).forEach((v, k) => {
    if (k in data) {
      if (!Array.isArray(data[k])) data[k] = [data[k]];
      data[k].push(v);
    } else {
      data[k] = v;
    }
  });
  return data;
}

async function postJSON(url, data) {
  const r = await fetch(withBase(url), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
  return r.json();
}

async function postForm(url, formData) {
  const r = await fetch(withBase(url), { method: "POST", body: formData });
  return r.json();
}

// ===== AJAX navigation helpers (for sidebar links that don't reload) =====
document.addEventListener("DOMContentLoaded", () => {
  initCollapsibles();
  $$(".collapsible:not(.open)").forEach((c) => c.classList.remove("expanded"));
  $$(".collapsible.open").forEach((c) => c.classList.add("expanded"));
  $$(".menu-group-toggle.expanded").forEach((t) => {
    const items = t.nextElementSibling;
    if (items && items.classList.contains("menu-group-items")) items.classList.add("expanded");
  });
});
