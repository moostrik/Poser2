// The panel's client-side helpers. Each takes its parameters as arguments; the page calls them with
// the values it formats in (the app's name, the drawer height, element ids), nothing is formatted into
// this file.
window.panel = (function () {
  // Waits for NiceGUI's socket, then calls `attach` with it: the socket is created after the page's
  // head scripts run.
  function withSocket(attach) {
    const timer = setInterval(function () {
      if (!window.socket) return;
      clearInterval(timer);
      attach(window.socket);
    }, 100);
  }

  // An overlay over the whole page while the server is gone: shown 1.5 s after the socket drops
  // (an external quit, Ctrl-C, stop() from code) and taken away when it is back. The exit button
  // shows it at once (`showShutdownScreen`). `drawerHeight` is a CSS length: the message is
  // centered in the part of the page above the log drawer.
  function installShutdownOverlay(name, drawerHeight) {
    function show() {
      if (document.getElementById("shutdown-overlay")) return;
      const overlay = document.createElement("div");
      overlay.id = "shutdown-overlay";
      overlay.style.cssText = "position:fixed;inset:0;background:rgba(0,0,0,0.5);z-index:9998;"
        + "backdrop-filter:blur(1px);-webkit-backdrop-filter:blur(1px);";
      const box = document.createElement("div");
      box.style.cssText = "position:absolute;left:50%;top:calc((100vh - " + drawerHeight + ") / 2);"
        + "transform:translate(-50%, -50%);text-align:center;color:var(--poser-text)";
      if (name) {
        const heading = document.createElement("div");
        heading.style.cssText = "font-size:1.5rem;font-weight:bold;color:var(--poser-border);margin-bottom:1rem";
        heading.textContent = name;
        box.appendChild(heading);
      }
      const icon = document.createElement("span");
      icon.className = "material-icons";
      icon.style.cssText = "font-size:64px;color:var(--poser-text-faint);margin-bottom:0.75rem;display:block";
      icon.textContent = "cloud_off";
      box.appendChild(icon);
      const line = document.createElement("div");
      line.style.cssText = "font-size:1rem;font-weight:500;color:var(--poser-text-muted)";
      line.textContent = "No connection";
      box.appendChild(line);
      const sub = document.createElement("div");
      sub.style.cssText = "font-size:0.8rem;color:var(--poser-text-faint);margin-top:0.25rem";
      sub.textContent = "Waiting for server…";
      box.appendChild(sub);
      overlay.appendChild(box);
      document.body.appendChild(overlay);
    }
    window.showShutdownScreen = show;
    let pending = null;
    withSocket(function (socket) {
      socket.on("disconnect", function () { pending = setTimeout(show, 1500); });
      socket.on("connect", function () {
        if (pending) { clearTimeout(pending); pending = null; }
        const overlay = document.getElementById("shutdown-overlay");
        if (overlay) overlay.remove();
      });
    });
  }

  // The pinned bar is scaled with a transform, which keeps its layout size: this gives the frame
  // around it the scaled height, and follows the bar when it wraps.
  function watchPinnedFrame() {
    const timer = setInterval(function () {
      const frame = document.querySelector(".poser-pinned-frame");
      const bar = frame && frame.querySelector(".poser-pinned");
      if (!bar) return;
      clearInterval(timer);
      const scale = parseFloat(getComputedStyle(frame).getPropertyValue("--scale"));
      new ResizeObserver(function () {
        frame.style.height = bar.offsetHeight * scale + "px";
      }).observe(bar);
    }, 100);
  }

  // Each tab keeps its scroll position: a click on another tab remembers where the page was on
  // the active one, and once the clicked tab's panel is drawn (the server switches the panels, and
  // the old one leaves after its slide) the page scrolls back to where it was on that tab.
  function keepTabScroll() {
    const positions = {};   // the page's scroll position on each tab, by the tab's element id
    document.addEventListener("click", function (e) {
      const tab = e.target instanceof Element && e.target.closest(".q-tab");
      const active = document.querySelector(".q-tab--active");
      if (!tab || !active || tab === active) return;
      positions[active.id] = window.scrollY;
      const target = positions[tab.id] || 0;
      const old = document.querySelector(".q-tab-panel");
      const observer = new MutationObserver(function () {
        const shown = Array.from(document.querySelectorAll(".q-tab-panel")).some(function (p) { return p !== old; });
        if (shown) window.scrollTo(0, target);
        if (shown && !(old && old.isConnected)) observer.disconnect();
      });
      observer.observe(document.body, { childList: true, subtree: true });
      setTimeout(function () { observer.disconnect(); }, 2000);
    }, true);
  }

  // A field's span grows from its widget's (`--span`, panel.css) to the smallest span that fits its content, in
  // whole columns of its group's grid (12, or 4 under `narrow` px; columns `gap` px apart), in `--fit`. A
  // field marked `data-fit="natural"` fits its own natural width; one marked `data-fit="texts"` fits the longest
  // text of its box marked `data-fit-texts`, in the box's font, in place of what the box shows. A field is fitted again when it
  // shows (an opened group, a toggle), when its group's width changes, when its texts change and when the fonts
  // are loaded; a hidden one is left as it is.
  function fitSpans(gap, narrow) {
    const canvas = document.createElement("canvas").getContext("2d");
    function textWidth(texts, element) {
      const style = getComputedStyle(element);
      canvas.font = style.fontWeight + " " + style.fontSize + " " + style.fontFamily;
      return texts.reduce(function (most, text) { return Math.max(most, canvas.measureText(text).width); }, 0);
    }
    function need(field) {
      if (field.dataset.fit === "natural") {
        const width = field.style.width;
        field.style.width = "max-content";
        const natural = field.getBoundingClientRect().width;
        field.style.width = width;
        return natural;
      }
      const marked = field.querySelector("[data-fit-texts]");
      if (!marked) return 0;
      const box = marked.querySelector(".q-field__control-container") || marked;
      return field.getBoundingClientRect().width - box.clientWidth
        + Math.ceil(textWidth(JSON.parse(marked.dataset.fitTexts), box));
    }
    function fit(field) {
      const fields = field.closest(".poser-fields");
      const width = fields ? fields.clientWidth : 0;
      if (!width || !field.offsetParent) return;
      const count = width < narrow ? 4 : 12;
      const column = (width - (count - 1) * gap) / count;
      const span = Math.min(count, Math.ceil((need(field) + gap) / (column + gap) - 0.01));
      if (field.style.getPropertyValue("--fit") !== String(span)) field.style.setProperty("--fit", String(span));
    }
    function fitted(root) {
      return root.querySelectorAll(".poser-field[data-fit]");
    }
    const resize = new ResizeObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.target.classList.contains("poser-fields")) {
          fitted(entry.target).forEach(fit);
        } else {
          fit(entry.target);
        }
      });
    });
    const seen = new WeakSet();
    function find(root) {
      if (!root) return;     // the head's script runs before the body is there
      root.querySelectorAll(".poser-fields").forEach(function (fields) {
        if (seen.has(fields)) return;
        seen.add(fields);
        resize.observe(fields);
      });
      fitted(root).forEach(function (field) {
        if (seen.has(field)) return;
        seen.add(field);
        resize.observe(field);
      });
    }
    // A field fits again when its texts change, and a natural one when its content does: a light's word comes
    // after the page is drawn.
    new MutationObserver(function (records) {
      find(document.body);
      const changed = new Set();
      records.forEach(function (record) {
        const node = record.target.nodeType === Node.ELEMENT_NODE ? record.target : record.target.parentElement;
        const field = node && node.closest(".poser-field[data-fit]");
        if (field && (record.type === "attributes" || field.dataset.fit === "natural")) changed.add(field);
      });
      changed.forEach(fit);
    }).observe(document.documentElement, { childList: true, subtree: true, characterData: true, attributes: true,
                                           attributeFilter: ["data-fit-texts"] });
    document.addEventListener("DOMContentLoaded", function () { find(document.body); });
    document.fonts.ready.then(function () { if (document.body) fitted(document.body).forEach(fit); });
  }

  // On a phone (below 600 px, the breakpoint of panel.css) a tap on a field's name shows its description, which a
  // tooltip shows on a hover; the next tap anywhere takes it away.
  function showDescriptions() {
    const phone = matchMedia("(max-width: 599px)");
    let shown = null;
    document.addEventListener("click", function (e) {
      if (shown) { shown.remove(); shown = null; }
      if (!phone.matches || !(e.target instanceof Element)) return;
      const name = e.target.closest(".poser-field-name, .q-toggle__label, label");
      const field = name && name.closest(".poser-field[data-description]");
      if (!field) return;
      shown = document.createElement("div");
      shown.className = "poser-description";
      shown.textContent = field.dataset.description;
      document.body.appendChild(shown);
      const box = name.getBoundingClientRect();
      shown.style.left = Math.max(8, Math.min(box.left, window.innerWidth - shown.offsetWidth - 8)) + "px";
      shown.style.top = Math.min(box.bottom + 4, window.innerHeight - shown.offsetHeight - 8) + "px";
    }, true);
  }

  // A text cut off at its box's edge shows its whole self on a hover, as the box's title.
  function titleCutText() {
    document.addEventListener("mouseover", function (e) {
      const text = e.target instanceof HTMLElement ? e.target : null;
      if (!text || text.title || !text.textContent) return;
      if (text.scrollWidth > text.clientWidth + 1) text.title = text.textContent.trim();
    });
  }

  function element(id) {
    return document.getElementById("c" + id);
  }

  // The log drawer's handle: dragging it up and down sets the drawer's height; it is in the hue while held.
  function dragHandle(handleId, drawerId) {
    const handle = element(handleId);
    const drawer = element(drawerId);
    if (!handle || !drawer) return;
    let startY = 0, startHeight = 0, dragging = false;
    handle.addEventListener("mousedown", function (e) {
      dragging = true;
      handle.classList.add("log-drag-handle-held");
      startY = e.clientY;
      startHeight = drawer.offsetHeight;
      e.preventDefault();
    });
    document.addEventListener("mousemove", function (e) {
      if (!dragging) return;
      const height = startHeight + (startY - e.clientY);
      drawer.style.height = Math.max(100, Math.min(window.innerHeight - 60, height)) + "px";
    });
    document.addEventListener("mouseup", function () {
      dragging = false;
      handle.classList.remove("log-drag-handle-held");
    });
  }

  // The page's foot leaves room as high as the log drawer is, which lies over it: none while it is closed, its height
  // while it is open or dragged, so a tab's end scrolls up above it.
  function drawerRoom(drawerId) {
    const drawer = element(drawerId);
    if (!drawer) return;
    new ResizeObserver(function () {
      document.body.style.paddingBottom = drawer.offsetHeight + "px";
    }).observe(drawer);
  }

  // Tells the server whether the log area is scrolled to its bottom (`log_scroll` event), so it
  // keeps following new lines only while the user has not scrolled up.
  function reportScroll(areaId) {
    const area = element(areaId);
    if (!area) return;
    const atBottom = (area.scrollHeight - area.scrollTop - area.clientHeight) < 30;
    emitEvent("log_scroll", { atBottom: atBottom });
  }

  function scrollToBottom(areaId) {
    const area = element(areaId);
    if (area) area.scrollTop = area.scrollHeight;
  }

  return {
    installShutdownOverlay: installShutdownOverlay,
    watchPinnedFrame: watchPinnedFrame,
    keepTabScroll: keepTabScroll,
    fitSpans: fitSpans,
    showDescriptions: showDescriptions,
    titleCutText: titleCutText,
    dragHandle: dragHandle,
    drawerRoom: drawerRoom,
    reportScroll: reportScroll,
    scrollToBottom: scrollToBottom,
  };
})();
