/**
 * SheetViewController — Dual-Mode Synchronized Sheet Music Viewer
 *
 * Supports two complementary modes inside the "Bản nhạc" side-panel tab:
 *   1. "image" ("Ảnh gốc"): Displays the user's exact uploaded sheet image(s)/PDF pages
 *      with morphological grand-staff system + measure mapping and a live 60fps playhead bar.
 *   2. "engraved" ("Khuông nhạc số"): Renders responsive vector notation from the session's
 *      MusicXML via OpenSheetMusicDisplay (OSMD) with exact stave/note-start coordinates.
 *
 * Both modes share the same beat-interpolation cursor, active-system highlight, auto-scroll,
 * zoom controls, and click-to-seek callback back to PianoRollController.
 */

const OSMD_CDN_URL =
  "https://cdn.jsdelivr.net/npm/opensheetmusicdisplay@1.8.9/build/opensheetmusicdisplay.min.js";

let _osmdScriptPromise = null;

function defaultOsmdLoader() {
  if (globalThis.opensheetmusicdisplay?.OpenSheetMusicDisplay) {
    return Promise.resolve(globalThis.opensheetmusicdisplay);
  }
  if (_osmdScriptPromise) return _osmdScriptPromise;

  _osmdScriptPromise = new Promise((resolve, reject) => {
    const doc = globalThis.document;
    if (!doc?.createElement) {
      reject(new Error("DOM environment unavailable for loading OpenSheetMusicDisplay."));
      return;
    }
    const script = doc.createElement("script");
    script.src = OSMD_CDN_URL;
    script.async = true;
    script.onload = () => {
      if (globalThis.opensheetmusicdisplay?.OpenSheetMusicDisplay) {
        resolve(globalThis.opensheetmusicdisplay);
      } else {
        _osmdScriptPromise = null;
        reject(new Error("OpenSheetMusicDisplay loaded without global namespace."));
      }
    };
    script.onerror = () => {
      _osmdScriptPromise = null;
      reject(new Error("Không tải được thư viện vẽ khuông nhạc (kiểm tra kết nối mạng hoặc xem chế độ Ảnh gốc)."));
    };
    doc.head.appendChild(script);
  });
  return _osmdScriptPromise;
}

export class SheetViewController {
  constructor({
    viewportEl,
    stageEl,
    onSeekBeat = null,
    onStatusChange = null,
    osmdLoader = defaultOsmdLoader,
    xmlFetcher = null,
  } = {}) {
    this.viewportEl = viewportEl;
    this.stageEl = stageEl;
    this.onSeekBeat = onSeekBeat;
    this.onStatusChange = onStatusChange;
    this.osmdLoader = osmdLoader;
    this.xmlFetcher =
      xmlFetcher ||
      (async (sessionId) => {
        const res = await fetch(`/api/score/${encodeURIComponent(sessionId)}/musicxml`);
        if (!res.ok) throw new Error(`Không tải được MusicXML (${res.status})`);
        return await res.text();
      });

    this.sessionId = null;
    this.sheetLayout = null;
    this.hasImages = false;
    this.mode = "image"; // "image" | "engraved"
    this.zoom = 1.0; // 0.75 .. 1.75
    this.autoScroll = true;
    this.currentBeat = 0;
    this.currentMeasure = 1;

    this._imageMeasures = [];
    this._engravedMeasures = [];
    this._pageOverlays = new Map(); // pageIndex -> { pageCard, sysHighlight, measureHighlight, playheadBar }
    this._osmdInstance = null;
    this._xmlCache = null;
    this._engravedReady = false;
    this._engravedLoading = false;
    this._loadToken = 0;
    this._lastScrolledKey = null;
    this._lastScrollAt = 0;
  }

  clear() {
    this._loadToken++;
    this.sessionId = null;
    this.sheetLayout = null;
    this.hasImages = false;
    this._imageMeasures = [];
    this._engravedMeasures = [];
    this._pageOverlays.clear();
    this._osmdInstance = null;
    this._xmlCache = null;
    this._engravedReady = false;
    this._engravedLoading = false;
    this._lastScrolledKey = null;
    this.currentBeat = 0;
    this.currentMeasure = 1;
    if (this.stageEl) {
      this.stageEl.innerHTML = "";
    }
  }

  loadSession({ sessionId, sheetLayout } = {}) {
    this.clear();
    this.sessionId = sessionId || null;
    this.sheetLayout = sheetLayout || { has_images: false, page_count: 0, measures: [] };
    this.hasImages = Boolean(this.sheetLayout.has_images && this.sheetLayout.page_count > 0);
    this._imageMeasures = Array.isArray(this.sheetLayout.measures)
      ? this.sheetLayout.measures.map((m) => ({ ...m }))
      : [];

    this.mode = this.hasImages ? "image" : "engraved";
    this._renderActiveMode();
  }

  setMode(nextMode) {
    if (nextMode !== "image" && nextMode !== "engraved") return this.mode;
    if (nextMode === "image" && !this.hasImages) return this.mode;
    if (this.mode === nextMode && (nextMode === "image" || this._engravedReady)) {
      return this.mode;
    }
    this.mode = nextMode;
    this._lastScrolledKey = null;
    this._renderActiveMode();
    return this.mode;
  }

  setAutoScroll(enabled) {
    this.autoScroll = Boolean(enabled);
    if (this.autoScroll) {
      this._lastScrolledKey = null;
      this._updateOverlayForBeat(this.currentBeat, { forceScroll: true });
    }
    return this.autoScroll;
  }

  setZoom(nextZoom) {
    const clamped = Math.min(1.75, Math.max(0.75, Math.round(Number(nextZoom || 1) * 20) / 20));
    if (Math.abs(clamped - this.zoom) < 0.001) return this.zoom;
    this.zoom = clamped;
    this._applyZoomStyle();
    if (this.mode === "engraved" && this._osmdInstance && this._engravedReady) {
      this._rerenderEngravedZoom();
    } else {
      this._updateOverlayForBeat(this.currentBeat, { forceScroll: false });
    }
    return this.zoom;
  }

  adjustZoom(delta) {
    return this.setZoom(this.zoom + delta);
  }

  refreshLayout() {
    if (!this.sessionId) return;
    if (this.mode === "engraved") {
      if (!this._engravedReady && !this._engravedLoading) {
        this._renderEngravedMode();
      } else if (this._osmdInstance && this._engravedReady) {
        this._rerenderEngravedZoom();
      }
    } else {
      this._updateOverlayForBeat(this.currentBeat, { forceScroll: true });
    }
  }

  setBeat(beat) {
    const val = Number.isFinite(beat) ? Number(beat) : 0;
    this.currentBeat = val;
    this._updateOverlayForBeat(val, { forceScroll: false });
  }

  _applyZoomStyle() {
    if (!this.stageEl) return;
    const pct = Math.round(this.zoom * 100);
    this.stageEl.style.width = `${pct}%`;
  }

  _emitStatus(status) {
    if (typeof this.onStatusChange === "function") {
      this.onStatusChange({
        mode: this.mode,
        hasImages: this.hasImages,
        zoom: this.zoom,
        autoScroll: this.autoScroll,
        measure: this.currentMeasure,
        ...status,
      });
    }
  }

  _renderActiveMode() {
    if (!this.sessionId || !this.stageEl) return;
    this._applyZoomStyle();
    if (this.mode === "image" && this.hasImages) {
      this._renderImageMode();
    } else {
      this._renderEngravedMode();
    }
  }

  _createOverlayElements(overlayEl) {
    const doc = globalThis.document;
    const sysHighlight = doc.createElement("div");
    sysHighlight.className = "sheet-active-system hidden";

    const measureHighlight = doc.createElement("div");
    measureHighlight.className = "sheet-active-measure hidden";

    const playheadBar = doc.createElement("div");
    playheadBar.className = "sheet-playhead-bar hidden";

    overlayEl.append(sysHighlight, measureHighlight, playheadBar);
    return { sysHighlight, measureHighlight, playheadBar };
  }

  _bindHitboxes(overlayEl, measuresOnPage) {
    const doc = globalThis.document;
    for (const m of measuresOnPage) {
      const hit = doc.createElement("div");
      hit.className = "sheet-measure-hitbox";
      hit.style.left = `${(m.x0 * 100).toFixed(3)}%`;
      hit.style.width = `${(Math.max(0.01, m.x1 - m.x0) * 100).toFixed(3)}%`;
      hit.style.top = `${(m.y0 * 100).toFixed(3)}%`;
      hit.style.height = `${(Math.max(0.02, m.y1 - m.y0) * 100).toFixed(3)}%`;
      hit.title = `Ô nhịp ${m.measure} — nhấn để tua đến đây`;
      hit.dataset.measure = String(m.measure);

      hit.addEventListener("click", (e) => {
        if (typeof this.onSeekBeat !== "function") return;
        const rect = hit.getBoundingClientRect?.();
        let frac = 0;
        if (rect && rect.width > 4 && typeof e.clientX === "number") {
          frac = Math.min(0.96, Math.max(0, (e.clientX - rect.left) / rect.width));
        }
        const targetBeat = m.start_beat + frac * Math.max(0, m.end_beat - m.start_beat);
        this.onSeekBeat(Math.round(targetBeat * 100) / 100, m.measure);
      });

      overlayEl.appendChild(hit);
    }
  }

  _buildSystemBoundsMap(measures) {
    const sysMap = new Map();
    for (const m of measures) {
      const key = `${m.page_index}:${m.system_index}`;
      const cur = sysMap.get(key);
      if (!cur) {
        sysMap.set(key, { x0: m.x0, x1: m.x1, y0: m.y0, y1: m.y1 });
      } else {
        cur.x0 = Math.min(cur.x0, m.x0);
        cur.x1 = Math.max(cur.x1, m.x1);
        cur.y0 = Math.min(cur.y0, m.y0);
        cur.y1 = Math.max(cur.y1, m.y1);
      }
    }
    return sysMap;
  }

  _renderImageMode() {
    const doc = globalThis.document;
    this.stageEl.innerHTML = "";
    this._pageOverlays.clear();

    const pageCount = Number(this.sheetLayout?.page_count || 0);
    for (let pIdx = 0; pIdx < pageCount; pIdx++) {
      const card = doc.createElement("div");
      card.className = "sheet-page-card";
      card.dataset.pageIndex = String(pIdx);

      const img = doc.createElement("img");
      img.className = "sheet-page-img";
      img.alt = `Trang bản nhạc ${pIdx + 1}`;
      img.draggable = false;
      img.src = `/api/score/${encodeURIComponent(this.sessionId)}/page/${pIdx}`;

      const overlay = doc.createElement("div");
      overlay.className = "sheet-overlay-layer";

      const pMeasures = this._imageMeasures.filter((m) => Number(m.page_index) === pIdx);
      this._bindHitboxes(overlay, pMeasures);
      const els = this._createOverlayElements(overlay);

      card.append(img, overlay);
      this.stageEl.appendChild(card);
      this._pageOverlays.set(pIdx, { pageCard: card, ...els });
    }

    this._systemBounds = this._buildSystemBoundsMap(this._imageMeasures);
    this._emitStatus({ loading: false, error: null });
    this._updateOverlayForBeat(this.currentBeat, { forceScroll: true });
  }

  async _renderEngravedMode() {
    const token = ++this._loadToken;
    const doc = globalThis.document;
    this.stageEl.innerHTML = "";
    this._pageOverlays.clear();
    this._engravedReady = false;
    this._engravedLoading = true;

    const statusBox = doc.createElement("div");
    statusBox.className = "sheet-loading-state";
    statusBox.innerHTML = `<div class="spinner spinner-sm"></div><span>Đang dựng khuông nhạc số từ MusicXML...</span>`;
    this.stageEl.appendChild(statusBox);
    this._emitStatus({ loading: true, error: null });

    try {
      const [osmdNs, xmlText] = await Promise.all([
        this.osmdLoader(),
        this._xmlCache ? Promise.resolve(this._xmlCache) : this.xmlFetcher(this.sessionId),
      ]);
      if (token !== this._loadToken) return;
      this._xmlCache = xmlText;

      this.stageEl.innerHTML = "";
      const card = doc.createElement("div");
      card.className = "sheet-page-card sheet-engraved-card";
      card.dataset.pageIndex = "0";

      const osmdHost = doc.createElement("div");
      osmdHost.className = "sheet-osmd-host";

      const overlay = doc.createElement("div");
      overlay.className = "sheet-overlay-layer";

      card.append(osmdHost, overlay);
      this.stageEl.appendChild(card);

      const osmd = new osmdNs.OpenSheetMusicDisplay(osmdHost, {
        backend: "svg",
        autoResize: false,
        drawPartNames: false,
        drawPartAbbreviations: false,
        drawTitle: true,
        drawSubtitle: false,
        drawComposer: false,
        drawingParameters: "compacttight",
      });
      await osmd.load(xmlText);
      if (token !== this._loadToken) return;

      osmd.zoom = 0.68;
      osmd.render();

      this._osmdInstance = osmd;
      this._osmdHost = osmdHost;
      this._osmdOverlay = overlay;
      this._osmdCard = card;

      this._rebuildEngravedOverlay();
      this._engravedReady = true;
      this._engravedLoading = false;
      this._emitStatus({ loading: false, error: null });
      this._updateOverlayForBeat(this.currentBeat, { forceScroll: true });
    } catch (err) {
      if (token !== this._loadToken) return;
      this._engravedLoading = false;
      this.stageEl.innerHTML = "";
      const errBox = doc.createElement("div");
      errBox.className = "sheet-error-state";
      errBox.textContent = err?.message || "Không thể dựng khuông nhạc từ MusicXML.";
      this.stageEl.appendChild(errBox);
      this._emitStatus({ loading: false, error: errBox.textContent });
    }
  }

  _rerenderEngravedZoom() {
    if (!this._osmdInstance || !this._engravedReady) return;
    try {
      this._osmdInstance.zoom = 0.68 * this.zoom;
      this.stageEl.style.width = "100%";
      this._osmdInstance.render();
      this._rebuildEngravedOverlay();
      this._updateOverlayForBeat(this.currentBeat, { forceScroll: false });
    } catch (_) {}
  }

  _rebuildEngravedOverlay() {
    if (!this._osmdInstance || !this._osmdHost || !this._osmdOverlay || !this._osmdCard) return;
    this._osmdOverlay.innerHTML = "";
    this._pageOverlays.clear();

    const extracted = this._extractOsmdMeasureBoxes(this._osmdInstance, this._osmdHost);
    this._engravedMeasures = extracted;
    this._bindHitboxes(this._osmdOverlay, extracted);
    const els = this._createOverlayElements(this._osmdOverlay);
    this._pageOverlays.set(0, { pageCard: this._osmdCard, ...els });
    this._systemBounds = this._buildSystemBoundsMap(extracted);
  }

  _extractOsmdMeasureBoxes(osmd, hostEl) {
    const svgEl = hostEl.querySelector?.("svg");
    const vbW =
      svgEl?.viewBox?.baseVal?.width ||
      svgEl?.width?.baseVal?.value ||
      hostEl.scrollWidth ||
      600;
    const vbH =
      svgEl?.viewBox?.baseVal?.height ||
      svgEl?.height?.baseVal?.value ||
      hostEl.scrollHeight ||
      800;

    const measureList = osmd?.GraphicSheet?.MeasureList || [];
    const baseTiming = this._imageMeasures;
    const out = [];

    let curSysY = null;
    let sysIdx = -1;

    for (let idx = 0; idx < measureList.length; idx++) {
      const staves = measureList[idx] || [];
      const valid = staves.filter(Boolean);
      if (!valid.length) continue;

      let sx0 = Infinity;
      let sx1 = -Infinity;
      let sy0 = Infinity;
      let sy1 = -Infinity;
      let noteStartX = null;

      for (const gm of valid) {
        const st = gm.stave;
        if (st && typeof st.x === "number" && typeof st.width === "number") {
          sx0 = Math.min(sx0, st.x);
          sx1 = Math.max(sx1, st.x + st.width);
          sy0 = Math.min(sy0, st.y);
          const sh = typeof st.height === "number" && st.height > 0 ? st.height : 40;
          sy1 = Math.max(sy1, st.y + sh);
          if (typeof st.getNoteStartX === "function") {
            const nsx = st.getNoteStartX();
            if (Number.isFinite(nsx) && nsx > st.x && nsx < st.x + st.width - 4) {
              noteStartX = noteStartX === null ? nsx : Math.max(noteStartX, nsx);
            }
          }
        } else if (gm.PositionAndShape?.AbsolutePosition) {
          const z = 10 * (osmd.zoom || 1);
          const pos = gm.PositionAndShape.AbsolutePosition;
          const b = gm.PositionAndShape;
          sx0 = Math.min(sx0, (pos.x + (b.BorderLeft || 0)) * z);
          sx1 = Math.max(sx1, (pos.x + (b.BorderRight || 10)) * z);
          sy0 = Math.min(sy0, (pos.y + (b.BorderTop || 0)) * z);
          sy1 = Math.max(sy1, (pos.y + (b.BorderBottom || 8)) * z);
        }
      }

      if (!Number.isFinite(sx0) || sx1 <= sx0) continue;
      if (noteStartX !== null && noteStartX < sx1 - 6) {
        sx0 = noteStartX - 2;
      }

      if (curSysY === null || Math.abs(sy0 - curSysY) > 22) {
        sysIdx++;
        curSysY = sy0;
      }

      const padY = Math.max(6, (sy1 - sy0) * 0.14);
      const timing = baseTiming[idx] || {
        measure: idx + 1,
        start_beat: idx * 4,
        end_beat: (idx + 1) * 4,
      };

      out.push({
        measure: Number(timing.measure ?? idx + 1),
        page_index: 0,
        system_index: sysIdx,
        start_beat: Number(timing.start_beat ?? idx * 4),
        end_beat: Number(timing.end_beat ?? (idx + 1) * 4),
        x0: Math.max(0, Math.min(0.99, sx0 / vbW)),
        x1: Math.min(1, Math.max(sx0 / vbW + 0.01, sx1 / vbW)),
        y0: Math.max(0, (sy0 - padY) / vbH),
        y1: Math.min(1, (sy1 + padY) / vbH),
      });
    }

    return out;
  }

  _activeMeasures() {
    return this.mode === "engraved" ? this._engravedMeasures : this._imageMeasures;
  }

  _findMeasureAtBeat(measures, beat) {
    if (!measures.length) return null;
    if (beat <= measures[0].start_beat) {
      return { item: measures[0], progress: 0 };
    }
    const last = measures[measures.length - 1];
    if (beat >= last.end_beat) {
      return { item: last, progress: 1 };
    }

    let lo = 0;
    let hi = measures.length - 1;
    let chosen = measures[0];
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (measures[mid].start_beat <= beat + 1e-4) {
        chosen = measures[mid];
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    const span = Math.max(0.05, chosen.end_beat - chosen.start_beat);
    const progress = Math.min(1, Math.max(0, (beat - chosen.start_beat) / span));
    return { item: chosen, progress };
  }

  _updateOverlayForBeat(beat, { forceScroll = false } = {}) {
    const measures = this._activeMeasures();
    if (!measures.length || !this._pageOverlays.size) return;

    const hit = this._findMeasureAtBeat(measures, beat);
    if (!hit) return;
    const { item, progress } = hit;
    this.currentMeasure = item.measure;

    for (const [pIdx, ov] of this._pageOverlays.entries()) {
      if (pIdx !== item.page_index) {
        ov.sysHighlight.classList.add("hidden");
        ov.measureHighlight.classList.add("hidden");
        ov.playheadBar.classList.add("hidden");
        continue;
      }

      const sysKey = `${item.page_index}:${item.system_index}`;
      const sb = this._systemBounds?.get(sysKey) || item;

      ov.sysHighlight.style.left = `${(sb.x0 * 100).toFixed(3)}%`;
      ov.sysHighlight.style.width = `${(Math.max(0.02, sb.x1 - sb.x0) * 100).toFixed(3)}%`;
      ov.sysHighlight.style.top = `${(sb.y0 * 100).toFixed(3)}%`;
      ov.sysHighlight.style.height = `${(Math.max(0.02, sb.y1 - sb.y0) * 100).toFixed(3)}%`;
      ov.sysHighlight.classList.remove("hidden");

      ov.measureHighlight.style.left = `${(item.x0 * 100).toFixed(3)}%`;
      ov.measureHighlight.style.width = `${(Math.max(0.01, item.x1 - item.x0) * 100).toFixed(3)}%`;
      ov.measureHighlight.style.top = `${(item.y0 * 100).toFixed(3)}%`;
      ov.measureHighlight.style.height = `${(Math.max(0.02, item.y1 - item.y0) * 100).toFixed(3)}%`;
      ov.measureHighlight.classList.remove("hidden");

      const xCur = item.x0 + progress * (item.x1 - item.x0);
      ov.playheadBar.style.left = `${(xCur * 100).toFixed(3)}%`;
      ov.playheadBar.style.top = `${(item.y0 * 100).toFixed(3)}%`;
      ov.playheadBar.style.height = `${(Math.max(0.02, item.y1 - item.y0) * 100).toFixed(3)}%`;
      ov.playheadBar.classList.remove("hidden");

      if (this.autoScroll && this.viewportEl && ov.pageCard) {
        const scrollKey = `${this.mode}:${item.page_index}:${item.system_index}`;
        const now = typeof performance !== "undefined" ? performance.now() : Date.now();
        if (forceScroll || (scrollKey !== this._lastScrolledKey && now - this._lastScrollAt > 240)) {
          this._scrollSystemIntoComfortZone(ov.pageCard, sb);
          this._lastScrolledKey = scrollKey;
          this._lastScrollAt = now;
        }
      }
    }

    this._emitStatus({});
  }

  _scrollSystemIntoComfortZone(pageCard, sysBounds) {
    const vp = this.viewportEl;
    if (!vp || !pageCard) return;
    const vpHeight = vp.clientHeight || 0;
    const cardHeight = pageCard.offsetHeight || pageCard.clientHeight || 0;
    if (vpHeight <= 40 || cardHeight <= 20) return;

    const cardTop = pageCard.offsetTop || 0;
    const sysCenterY = cardTop + ((sysBounds.y0 + sysBounds.y1) * 0.5) * cardHeight;
    const visTop = vp.scrollTop;
    const relY = sysCenterY - visTop;

    if (relY < vpHeight * 0.22 || relY > vpHeight * 0.74) {
      const targetTop = Math.max(0, sysCenterY - vpHeight * 0.36);
      if (typeof vp.scrollTo === "function") {
        vp.scrollTo({ top: targetTop, behavior: "smooth" });
      } else {
        vp.scrollTop = targetTop;
      }
    }
  }
}
