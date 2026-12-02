/**
 * Pianora Studio — Frontend Application Controller
 * Explicit session store guarantees clearing or replacing a score resets all UI views cleanly.
 */

import { PianoRollController, SOUND_PRESETS, DEFAULT_SOUND_PRESET } from "./piano_roll.js?v=20261201g";
import { SheetViewController } from "./sheet_view.js?v=20261201c";

const state = {
  queuedFiles: [],
  omrEngine: "homr",
  uploadAbort: null,
  session: null, // { sessionId, filename, musicxmlName, omrEngine, rollData, analysis, ragReady, ragError }
  chatHistory: [],
  mediaRecorder: null,
  recordedChunks: [],
  recordTimerId: null,
  recordSeconds: 0,
  lastPracticeMeasure: 1,
  lastPracticeRange: null, // { startBeat, endBeat, selectedMeasure }
  recordedAudioUrl: null,
  recordedAudioPlayer: null,
  practiceHand: "both",
  prevVolume: 85,
  demoClip: null,
  activePanelTab: "chat",
  customPanelWidth: null,
  marketOpen: false,
  marketAbort: null,
  librarySongs: [],
  marketGenreFilter: "all",
  marketLevelFilter: "all",
  marketQuery: "",
  openingSongId: null,
  chatBusy: false,
  sidebarOpen: true,
  savedSessions: [],
  historyQuery: "",
  activeChatSessionId: "",
  editingHistoryId: null,
  thumbVersion: Date.now(),
};

const el = (id) => document.getElementById(id);

const dom = {
  // Topbar & Left History Sidebar
  btnToggleSidebar: el("btn-toggle-sidebar"),
  leftSidebar: el("left-sidebar"),
  btnSidebarNew: el("btn-sidebar-new"),
  btnSidebarMarket: el("btn-sidebar-market"),
  sidebarSearchInput: el("sidebar-search-input"),
  sidebarCountPill: el("sidebar-count-pill"),
  historyList: el("history-list"),
  btnBrandHome: el("btn-brand-home"),
  btnOpenMarket: el("btn-open-market"),
  marketCountBadge: el("market-count-badge"),
  scorePill: el("active-score-pill"),
  scoreName: el("active-score-name"),
  scoreEngine: el("active-score-engine"),
  btnClearScore: el("btn-clear-score"),
  btnNewUpload: el("btn-new-upload"),
  btnDownloadXml: el("btn-download-xml"),
  soundDropdown: el("sound-dropdown"),
  soundTrigger: el("sound-trigger"),
  soundMenu: el("sound-menu"),
  soundSelectedLabel: el("sound-selected-label"),
  soundDemoError: el("sound-demo-error"),
  btnModelsModal: el("btn-models-modal"),
  btnToggleTheme: el("btn-toggle-theme"),
  btnTogglePanel: el("btn-toggle-panel"),

  // Views
  uploadView: el("upload-view"),
  marketView: el("market-view"),
  studioView: el("studio-view"),
  sidePanel: el("side-panel"),

  // Market Storefront
  btnBrowseMarket: el("btn-browse-market"),
  btnCloseMarket: el("btn-close-market"),
  labelCloseMarket: el("label-close-market"),
  btnSyncMarket: el("btn-sync-market"),
  marketSyncStatus: el("market-sync-status"),
  marketSearchInput: el("market-search-input"),
  marketGenrePills: el("market-genre-pills"),
  marketLevelSelect: el("market-level-select"),
  marketOpenLoading: el("market-open-loading"),
  marketLoadingText: el("market-loading-text"),
  marketLoadingPct: el("market-loading-pct"),
  marketLoadingEta: el("market-loading-eta"),
  marketProgressFill: el("market-progress-fill"),
  btnCancelMarketOpen: el("btn-cancel-market-open"),
  marketError: el("market-error"),
  marketGrid: el("market-grid"),

  // Upload
  dropzone: el("dropzone"),
  fileInput: el("file-input"),
  queuedWrap: el("queued-files-wrap"),
  queuedCount: el("queued-count"),
  queuedList: el("queued-files-list"),
  btnClearQueue: el("btn-clear-queue"),
  omrDropdown: el("omr-dropdown"),
  omrTrigger: el("omr-trigger"),
  omrMenu: el("omr-menu"),
  omrSelectedLabel: el("omr-selected-label"),
  omrSelectedBadge: el("omr-selected-badge"),
  omrHint: el("omr-hint"),
  chkFixLh: el("chk-fix-lh"),
  uploadError: el("upload-error"),
  btnProcessScore: el("btn-process-score"),
  uploadLoading: el("upload-loading"),
  uploadLoadingText: el("upload-loading-text"),
  uploadLoadingStep: el("upload-loading-step"),
  uploadLoadingEta: el("upload-loading-eta"),
  uploadProgressFill: el("upload-progress-fill"),
  btnCancelProcess: el("btn-cancel-process"),
  studioWarnings: el("studio-warnings"),

  // Metrics & Piano Roll
  metricDifficulty: el("metric-difficulty"),
  metricLevel: el("metric-level"),
  metricKey: el("metric-key"),
  metricTime: el("metric-time"),
  metricMeasures: el("metric-measures"),
  metricNotes: el("metric-notes"),

  btnRollPlay: el("btn-roll-play"),
  iconPlay: el("icon-play"),
  iconPause: el("icon-pause"),
  labelRollPlay: el("label-roll-play"),
  btnRollReset: el("btn-roll-reset"),
  rollReadout: el("roll-readout"),
  rollScrubber: el("roll-scrubber"),
  rollBpm: el("roll-bpm"),
  btnRollMute: el("btn-roll-mute"),
  iconVolOn: el("icon-vol-on"),
  iconVolOff: el("icon-vol-off"),
  rollVolume: el("roll-volume"),
  rollCanvas: el("roll-canvas"),
  keyCanvas: el("key-canvas"),

  // Practice
  measureSelect: el("practice-measure-select"),
  practiceHandDropdown: el("practice-hand-dropdown"),
  practiceHandTrigger: el("practice-hand-trigger"),
  practiceHandMenu: el("practice-hand-menu"),
  practiceHandLabel: el("practice-hand-label"),
  practiceHandBadge: el("practice-hand-badge"),
  practiceLoading: el("practice-loading"),
  btnRecordMic: el("btn-record-mic"),
  recordLabel: el("record-label"),
  btnUploadPractice: el("btn-upload-practice"),
  practiceFileInput: el("practice-file-input"),
  practiceError: el("practice-error"),
  practiceResult: el("practice-result"),
  resScoreBadge: el("res-score-badge"),
  btnJumpDetected: el("btn-jump-detected"),
  resMeasureNum: el("res-measure-num"),
  resModeTag: el("res-mode-tag"),
  resCorrectCount: el("res-correct-count"),
  resMissingCount: el("res-missing-count"),
  resExtraCount: el("res-extra-count"),
  btnPlayPracticeRange: el("btn-play-practice-range"),
  btnPlayRecordedAudio: el("btn-play-recorded-audio"),
  btnToggleOverlay: el("btn-toggle-overlay"),
  resMeasureStrip: el("res-measure-strip"),
  btnFocusSelectedMeasure: el("btn-focus-selected-measure"),
  btnClosePracticeRes: el("btn-close-practice-res"),

  // Side Panel (Sheet, Chat & Analysis) + Vertical Rail & Resizer
  panelResizer: el("panel-resizer"),
  panelDrawerTitle: el("panel-drawer-title"),
  btnCloseDrawer: el("btn-close-drawer"),
  railActivePill: el("rail-active-pill"),
  panelTabs: document.querySelectorAll(".panel-tab"),
  tabSheet: el("tab-sheet"),
  tabChat: el("tab-chat"),
  tabAnalysis: el("tab-analysis"),
  sheetEmptyScore: el("sheet-empty-score"),
  sheetActiveWrap: el("sheet-active-wrap"),
  btnSheetModeImage: el("btn-sheet-mode-image"),
  btnSheetModeEngraved: el("btn-sheet-mode-engraved"),
  sheetMeasureBadge: el("sheet-measure-badge"),
  btnSheetAutoscroll: el("btn-sheet-autoscroll"),
  btnSheetZoomOut: el("btn-sheet-zoom-out"),
  sheetZoomLabel: el("sheet-zoom-label"),
  btnSheetZoomIn: el("btn-sheet-zoom-in"),
  sheetModeNote: el("sheet-mode-note"),
  sheetViewport: el("sheet-viewport"),
  sheetStage: el("sheet-stage"),
  chatEmptyScore: el("chat-empty-score"),
  chatActiveWrap: el("chat-active-wrap"),
  chatRagWarning: el("chat-rag-warning"),
  chatMessages: el("chat-messages"),
  chatSuggestions: el("chat-suggestions"),
  chatForm: el("chat-form"),
  chatInput: el("chat-input"),
  btnClearChat: el("btn-clear-chat"),
  btnSendChat: el("btn-send-chat"),

  analysisEmptyScore: el("analysis-empty-score"),
  analysisActiveWrap: el("analysis-active-wrap"),
  breakdownList: el("breakdown-list"),
  hardestList: el("hardest-list"),
  practicePlanContent: el("practice-plan-content"),

  // Models Modal
  modelsModal: el("models-modal"),
  btnCloseModels: el("btn-close-models"),
  modelsTableBody: el("models-table-body"),
};

/* --------------------------------------------------------------------------
   Initialize Piano Roll Controller
   -------------------------------------------------------------------------- */
const sheetView = new SheetViewController({
  viewportEl: dom.sheetViewport,
  stageEl: dom.sheetStage,
  onSeekBeat: (targetBeat) => {
    pianoRoll.seekToBeat(targetBeat);
  },
  onStatusChange: ({ mode, hasImages, zoom, autoScroll, measure }) => {
    if (dom.btnSheetModeImage) {
      dom.btnSheetModeImage.classList.toggle("active", mode === "image");
      dom.btnSheetModeImage.disabled = !hasImages;
      dom.btnSheetModeImage.title = hasImages
        ? "Hiển thị đúng ảnh/PDF gốc bạn đã tải lên"
        : "Bản nhạc tải trực tiếp từ MusicXML (không có ảnh gốc)";
    }
    if (dom.btnSheetModeEngraved) {
      dom.btnSheetModeEngraved.classList.toggle("active", mode === "engraved");
    }
    if (dom.sheetMeasureBadge && measure) {
      dom.sheetMeasureBadge.textContent = `Ô ${measure}`;
    }
    if (dom.btnSheetAutoscroll) {
      dom.btnSheetAutoscroll.classList.toggle("active", Boolean(autoScroll));
    }
    if (dom.sheetZoomLabel) {
      dom.sheetZoomLabel.textContent = `${Math.round((zoom || 1) * 100)}%`;
    }
    if (dom.sheetModeNote) {
      dom.sheetModeNote.textContent =
        mode === "image"
          ? "Ảnh gốc giữ 100% tờ nhạc tải lên · nhấn vào ô nhịp bất kỳ để tua"
          : "Khuông nhạc số vẽ từ MusicXML AI đọc được (khớp 100% tiếng Piano Roll) · nhấn vào ô để tua";
    }
  },
});

const pianoRoll = new PianoRollController({
  rollCanvas: dom.rollCanvas,
  keyCanvas: dom.keyCanvas,
  onPositionChange: ({ beat, measure }) => {
    dom.rollScrubber.value = beat;
    const bStr = beat < 0 ? beat.toFixed(1) : beat.toFixed(1);
    dom.rollReadout.textContent = `M${measure} · ${bStr}b`;
    sheetView.setBeat(beat);
  },
  onPlayStateChange: (isPlaying) => {
    dom.iconPlay.classList.toggle("hidden", isPlaying);
    dom.iconPause.classList.toggle("hidden", !isPlaying);
    dom.labelRollPlay.textContent = isPlaying ? "Pause" : "Play";
    if (dom.btnPlayPracticeRange) {
      const playingRange = isPlaying && pianoRoll._rangeEndBeat !== null;
      dom.btnPlayPracticeRange.textContent = playingRange ? "■ Dừng mẫu" : "▶ Mẫu đoạn này";
    }
  },
  onDemoStateChange: ({ presetKey, status }) => {
    updateSoundDemoButtons(presetKey, status);
  },
});

/* --------------------------------------------------------------------------
   Header Piano Sound Dropdown & Live Demo ("Cause I Love You" GT 2 lines)
   -------------------------------------------------------------------------- */
function closeSoundMenu() {
  if (!dom.soundMenu || !dom.soundTrigger) return;
  dom.soundMenu.classList.add("hidden");
  dom.soundTrigger.setAttribute("aria-expanded", "false");
}

function toggleSoundMenu() {
  if (!dom.soundMenu || !dom.soundTrigger) return;
  const isHidden = dom.soundMenu.classList.contains("hidden");
  if (isHidden) {
    closeOmrMenu();
    closePracticeHandMenu();
  }
  dom.soundMenu.classList.toggle("hidden", !isHidden);
  dom.soundTrigger.setAttribute("aria-expanded", String(isHidden));
}

function syncSoundPresetUI(presetKey) {
  const safeKey = SOUND_PRESETS[presetKey] ? presetKey : DEFAULT_SOUND_PRESET;
  if (!dom.soundMenu) return;
  dom.soundMenu.querySelectorAll(".sound-option-row").forEach((row) => {
    const active = row.dataset.sound === safeKey;
    row.classList.toggle("active", active);
    row.setAttribute("aria-selected", String(active));
    if (active && dom.soundSelectedLabel) {
      dom.soundSelectedLabel.textContent = row.dataset.label || SOUND_PRESETS[safeKey].label;
    }
  });
}

function updateSoundDemoButtons(activeKey, status) {
  if (!dom.soundMenu) return;
  dom.soundMenu.querySelectorAll(".btn-sound-demo").forEach((btn) => {
    const key = btn.dataset.demoSound;
    const isThis = key === activeKey && status !== "idle";
    const isLoading = isThis && status === "loading";
    const isPlaying = isThis && status === "playing";
    btn.classList.toggle("is-loading", isLoading);
    btn.classList.toggle("is-playing", isPlaying);
    const iconEl = btn.querySelector(".demo-icon");
    const labelEl = btn.querySelector(".demo-label");
    if (iconEl) iconEl.textContent = isPlaying ? "■" : isLoading ? "…" : "▶";
    if (labelEl) labelEl.textContent = isPlaying ? "Dừng" : isLoading ? "Đang tải" : "Demo";
  });
}

async function ensureDemoClip() {
  if (state.demoClip) return state.demoClip;
  const res = await fetch("/api/demo/piano-sample");
  if (!res.ok) {
    const errData = await res.json().catch(() => ({}));
    throw new Error(errData.detail || `Không tải được nhạc demo (${res.status}).`);
  }
  state.demoClip = await res.json();
  return state.demoClip;
}

async function selectSoundPreset(presetKey) {
  pianoRoll.stopDemo();
  dom.soundDemoError?.classList.add("hidden");
  syncSoundPresetUI(presetKey);
  closeSoundMenu();
  await pianoRoll.setSoundPreset(presetKey);
}

dom.soundTrigger?.addEventListener("click", (e) => {
  e.stopPropagation();
  toggleSoundMenu();
});

dom.soundMenu?.querySelectorAll(".sound-option-row").forEach((row) => {
  row.addEventListener("click", () => {
    selectSoundPreset(row.dataset.sound);
  });
  row.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      selectSoundPreset(row.dataset.sound);
    }
  });
});

dom.soundMenu?.querySelectorAll(".btn-sound-demo").forEach((btn) => {
  btn.addEventListener("click", async (e) => {
    e.stopPropagation();
    const key = btn.dataset.demoSound;
    pianoRoll.unlockAudioContext();
    dom.soundDemoError?.classList.add("hidden");

    try {
      const clip = await ensureDemoClip();
      await pianoRoll.playDemoClip(key, clip);
    } catch (err) {
      if (dom.soundDemoError) {
        dom.soundDemoError.textContent = err.message || "Không phát được demo tiếng đàn.";
        dom.soundDemoError.classList.remove("hidden");
      }
    }
  });
});

syncSoundPresetUI(pianoRoll.soundPreset);

/* --------------------------------------------------------------------------
   Theme & Panel Controls
   -------------------------------------------------------------------------- */
dom.btnToggleTheme.addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme") || "light";
  const next = cur === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  try {
    localStorage.setItem("piano_ai_theme", next);
  } catch (_) {}
});

const PANEL_TITLES = {
  sheet: "Bản nhạc",
  chat: "Gia sư AI",
  analysis: "Phân tích & Lịch tập",
};
const PANEL_WIDTH_STORAGE_KEY = "piano_ai_panel_width";

try {
  const savedW = Number(localStorage.getItem(PANEL_WIDTH_STORAGE_KEY));
  if (Number.isFinite(savedW) && savedW >= 260 && savedW <= 1000) {
    state.customPanelWidth = savedW;
    dom.sidePanel?.style.setProperty("--panel-w", `${savedW}px`);
  }
} catch (_) {}

function syncDrawerVisibilityUI() {
  const isOpen = !dom.sidePanel.classList.contains("collapsed");
  dom.btnTogglePanel?.classList.toggle("active", isOpen);

  let activeBtn = null;
  dom.panelTabs.forEach((b) => {
    const active = isOpen && b.dataset.tab === state.activePanelTab;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", String(active));
    if (b.dataset.tab === state.activePanelTab) {
      activeBtn = b;
    }
  });

  if (activeBtn && dom.sidePanel) {
    const iconCenterY = activeBtn.offsetTop + activeBtn.offsetHeight * 0.5;
    dom.sidePanel.style.setProperty("--origin-y", `${Math.round(iconCenterY)}px`);
    if (dom.railActivePill) {
      const pillOffset = activeBtn.offsetTop - 10;
      dom.railActivePill.style.setProperty("--pill-y", `${Math.round(pillOffset)}px`);
      dom.railActivePill.classList.toggle("visible", isOpen);
    }
  } else if (dom.railActivePill) {
    dom.railActivePill.classList.remove("visible");
  }
}

function setDrawerOpen(open) {
  dom.sidePanel.classList.toggle("collapsed", !open);
  syncDrawerVisibilityUI();
  if (open && state.activePanelTab === "sheet" && state.session) {
    setTimeout(() => sheetView.refreshLayout(), 310);
  }
}

function selectSidePanelTab(target, { forceOpen = true } = {}) {
  if (!target) return;
  state.activePanelTab = target;
  if (dom.panelDrawerTitle) {
    dom.panelDrawerTitle.textContent = PANEL_TITLES[target] || "Công cụ";
  }
  dom.tabSheet?.classList.toggle("hidden", target !== "sheet");
  dom.tabChat.classList.toggle("hidden", target !== "chat");
  dom.tabAnalysis.classList.toggle("hidden", target !== "analysis");

  if (!state.customPanelWidth) {
    dom.sidePanel.style.removeProperty("--panel-w");
    dom.sidePanel.classList.toggle("sheet-wide", target === "sheet" && Boolean(state.session));
  } else {
    dom.sidePanel.classList.remove("sheet-wide");
    dom.sidePanel.style.setProperty("--panel-w", `${state.customPanelWidth}px`);
  }

  if (forceOpen) {
    dom.sidePanel.classList.remove("collapsed");
  }
  syncDrawerVisibilityUI();

  if (target === "sheet" && state.session && !dom.sidePanel.classList.contains("collapsed")) {
    setTimeout(() => sheetView.refreshLayout(), 310);
  }
}

requestAnimationFrame(() => syncDrawerVisibilityUI());

dom.btnTogglePanel.addEventListener("click", () => {
  const willOpen = dom.sidePanel.classList.contains("collapsed");
  setDrawerOpen(willOpen);
});

dom.btnCloseDrawer?.addEventListener("click", () => {
  setDrawerOpen(false);
});

dom.panelTabs.forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    const isAlreadyOpenAndActive =
      !dom.sidePanel.classList.contains("collapsed") && state.activePanelTab === target;
    if (isAlreadyOpenAndActive) {
      setDrawerOpen(false);
    } else {
      selectSidePanelTab(target, { forceOpen: true });
    }
  });
});

// Horizontal Drag-to-Resize for Right Drawer Panel
if (dom.panelResizer && dom.sidePanel) {
  let dragging = false;

  dom.panelResizer.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    dragging = true;
    dom.panelResizer.setPointerCapture?.(e.pointerId);
    document.body.classList.add("is-resizing-panel");
  });

  dom.panelResizer.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    const panelRight = dom.sidePanel.getBoundingClientRect().right;
    const maxW = Math.max(320, Math.floor(window.innerWidth * 0.65));
    const nextW = Math.min(maxW, Math.max(260, Math.round(panelRight - e.clientX)));
    state.customPanelWidth = nextW;
    dom.sidePanel.classList.remove("sheet-wide");
    dom.sidePanel.style.setProperty("--panel-w", `${nextW}px`);
  });

  const finishResize = (e) => {
    if (!dragging) return;
    dragging = false;
    try {
      dom.panelResizer.releasePointerCapture?.(e.pointerId);
      if (state.customPanelWidth) {
        localStorage.setItem(PANEL_WIDTH_STORAGE_KEY, String(state.customPanelWidth));
      }
    } catch (_) {}
    document.body.classList.remove("is-resizing-panel");
    if (state.activePanelTab === "sheet" && state.session) {
      sheetView.refreshLayout();
    }
  };

  dom.panelResizer.addEventListener("pointerup", finishResize);
  dom.panelResizer.addEventListener("pointercancel", finishResize);
}

dom.btnSheetModeImage?.addEventListener("click", () => {
  sheetView.setMode("image");
});

dom.btnSheetModeEngraved?.addEventListener("click", () => {
  sheetView.setMode("engraved");
});

dom.btnSheetAutoscroll?.addEventListener("click", () => {
  sheetView.setAutoScroll(!sheetView.autoScroll);
});

dom.btnSheetZoomOut?.addEventListener("click", () => {
  sheetView.adjustZoom(-0.15);
});

dom.btnSheetZoomIn?.addEventListener("click", () => {
  sheetView.adjustZoom(0.15);
});

/* --------------------------------------------------------------------------
   Score Lifecycle — Guaranteed Clean Reset (Fixes Stale Sheet Bug)
   -------------------------------------------------------------------------- */
async function clearActiveScore({ deleteBackend = true } = {}) {
  const prevId = state.session?.sessionId;
  state.session = null;
  state.chatHistory = [];

  stopMicRecordingIfActive();
  pianoRoll.clear();

  // Hide active score UI immediately
  dom.scorePill.classList.add("hidden");
  dom.btnNewUpload.classList.add("hidden");
  dom.btnDownloadXml.classList.add("hidden");
  dom.btnDownloadXml.removeAttribute("href");

  state.marketOpen = false;
  dom.btnOpenMarket?.classList.remove("active");
  dom.marketView?.classList.add("hidden");
  dom.studioView.classList.add("hidden");
  dom.studioWarnings.classList.add("hidden");
  dom.studioWarnings.textContent = "";
  dom.uploadView.classList.remove("hidden");

  // Keep AI Tutor available for song recommendations even when no score is loaded
  dom.chatRagWarning.classList.add("hidden");
  dom.chatEmptyScore.classList.add("hidden");
  dom.chatActiveWrap.classList.remove("hidden");

  // Reset Practice UI
  cleanupRecordedAudioPlayer({ revokeUrl: true });
  state.lastPracticeRange = null;
  dom.practiceResult.classList.add("hidden");
  dom.practiceError.classList.add("hidden");
  dom.practiceFileInput.value = "";

  // Reset Side Panel
  sheetView.clear();
  dom.sheetActiveWrap?.classList.add("hidden");
  dom.sheetEmptyScore?.classList.remove("hidden");
  dom.sidePanel.classList.remove("sheet-wide");

  resetChatThreadUI();

  dom.analysisActiveWrap.classList.add("hidden");
  dom.analysisEmptyScore.classList.remove("hidden");
  dom.breakdownList.innerHTML = "";
  dom.hardestList.innerHTML = "";
  dom.practicePlanContent.innerHTML = "";

  if (deleteBackend && prevId) {
    try {
      await fetch(`/api/score/${encodeURIComponent(prevId)}`, { method: "DELETE" });
    } catch (_) {}
  }
}

function goHomeView() {
  pianoRoll.stop();
  pianoRoll.stopDemo();
  state.marketOpen = false;
  dom.btnOpenMarket?.classList.remove("active");
  dom.marketView?.classList.add("hidden");
  dom.studioView?.classList.add("hidden");
  dom.uploadView?.classList.remove("hidden");
}

function resumeActiveStudioView() {
  if (!state.session) {
    goHomeView();
    return;
  }
  state.marketOpen = false;
  dom.btnOpenMarket?.classList.remove("active");
  dom.marketView?.classList.add("hidden");
  dom.uploadView?.classList.add("hidden");
  dom.studioView?.classList.remove("hidden");
  requestAnimationFrame(() => pianoRoll.draw());
}

dom.btnBrandHome?.addEventListener("click", () => {
  goHomeView();
});

dom.scorePill?.addEventListener("click", (e) => {
  if (e.target.closest?.("#btn-clear-score")) return;
  if (state.session) {
    resumeActiveStudioView();
  }
});

dom.btnClearScore.addEventListener("click", () => {
  state.queuedFiles = [];
  dom.fileInput.value = "";
  renderQueuedFiles();
  clearActiveScore({ deleteBackend: true });
});

dom.btnNewUpload.addEventListener("click", () => {
  state.queuedFiles = [];
  dom.fileInput.value = "";
  renderQueuedFiles();
  clearActiveScore({ deleteBackend: true });
});

/* --------------------------------------------------------------------------
   Upload Queue & Score Processing
   -------------------------------------------------------------------------- */
function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function isDirectMusicXMLQueue(files) {
  return (
    files.length === 1 &&
    /\.(xml|musicxml|mxl)$/i.test(files[0].name)
  );
}

function renderQueuedFiles() {
  const files = state.queuedFiles;
  dom.uploadError.classList.add("hidden");

  if (!files.length) {
    dom.queuedWrap.classList.add("hidden");
    dom.queuedList.innerHTML = "";
    dom.btnProcessScore.disabled = true;
    dom.omrDropdown.classList.remove("disabled");
    if (dom.omrHint) dom.omrHint.textContent = OMR_HINTS[state.omrEngine];
    return;
  }

  dom.queuedWrap.classList.remove("hidden");
  dom.queuedCount.textContent = `Đã chọn ${files.length} tệp`;
  dom.btnProcessScore.disabled = false;

  const directXml = isDirectMusicXMLQueue(files);
  dom.omrDropdown.classList.toggle("disabled", directXml);
  if (directXml) closeOmrMenu();
  if (dom.omrHint) {
    dom.omrHint.textContent = directXml
      ? "File MusicXML trực tiếp — bỏ qua bước nhận diện OMR"
      : OMR_HINTS[state.omrEngine];
  }

  dom.queuedList.innerHTML = "";
  files.forEach((file, idx) => {
    const li = document.createElement("li");
    li.className = "queued-item";

    const nameSpan = document.createElement("span");
    nameSpan.className = "queued-item-name";
    nameSpan.textContent = file.name;

    const metaDiv = document.createElement("div");
    metaDiv.className = "queued-item-meta";

    const sizeSpan = document.createElement("span");
    sizeSpan.className = "tabular";
    sizeSpan.textContent = formatBytes(file.size);

    const rmBtn = document.createElement("button");
    rmBtn.type = "button";
    rmBtn.className = "pill-close";
    rmBtn.title = "Bỏ tệp này";
    rmBtn.innerHTML = `<svg class="icon-xs" viewBox="0 0 14 14" fill="none"><path d="M3.5 3.5l7 7M10.5 3.5l-7 7" stroke="currentColor" stroke-width="1.3" stroke-linecap="round"/></svg>`;
    rmBtn.addEventListener("click", () => {
      state.queuedFiles.splice(idx, 1);
      renderQueuedFiles();
    });

    metaDiv.append(sizeSpan, rmBtn);
    li.append(nameSpan, metaDiv);
    dom.queuedList.appendChild(li);
  });
}

function addFilesToQueue(fileList) {
  const allowed = /\.(pdf|png|jpg|jpeg|xml|musicxml|mxl)$/i;
  const incoming = Array.from(fileList || []).filter((f) => allowed.test(f.name));
  if (!incoming.length) {
    showUploadError("Định dạng tệp không hợp lệ. Hãy chọn PDF, PNG, JPG hoặc MusicXML.");
    return;
  }
  state.queuedFiles = incoming;
  renderQueuedFiles();
}

function showUploadError(msg) {
  dom.uploadError.textContent = msg;
  dom.uploadError.classList.remove("hidden");
}

dom.dropzone.addEventListener("click", () => dom.fileInput.click());
dom.dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    dom.fileInput.click();
  }
});

dom.fileInput.addEventListener("change", (e) => {
  if (e.target.files?.length) {
    addFilesToQueue(e.target.files);
  }
});

dom.dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dom.dropzone.classList.add("dragover");
});
dom.dropzone.addEventListener("dragleave", () => dom.dropzone.classList.remove("dragover"));
dom.dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dom.dropzone.classList.remove("dragover");
  if (e.dataTransfer?.files?.length) {
    addFilesToQueue(e.dataTransfer.files);
  }
});

dom.btnClearQueue.addEventListener("click", () => {
  state.queuedFiles = [];
  dom.fileInput.value = "";
  renderQueuedFiles();
});

const OMR_HINTS = {
  homr: "HOMR (AI GPU): Transformer ~10–15s/trang, đọc nốt & đổi khóa chuẩn ~99%",
  audiveris: "Audiveris (CPU): xử lý nhanh (~3–8s), hợp sheet in rõ nét hoặc khi không dùng GPU",
};

function closeOmrMenu() {
  if (!dom.omrMenu || !dom.omrTrigger) return;
  dom.omrMenu.classList.add("hidden");
  dom.omrTrigger.setAttribute("aria-expanded", "false");
}

function toggleOmrMenu() {
  if (!dom.omrMenu || !dom.omrTrigger || dom.omrDropdown.classList.contains("disabled")) return;
  const isHidden = dom.omrMenu.classList.contains("hidden");
  if (isHidden) {
    closeSoundMenu();
    closePracticeHandMenu();
  }
  dom.omrMenu.classList.toggle("hidden", !isHidden);
  dom.omrTrigger.setAttribute("aria-expanded", String(isHidden));
}

function selectOmrEngine(engineKey) {
  state.omrEngine = engineKey;
  dom.omrMenu.querySelectorAll(".model-option").forEach((opt) => {
    const active = opt.dataset.engine === engineKey;
    opt.classList.toggle("active", active);
    opt.setAttribute("aria-selected", String(active));
    if (active) {
      dom.omrSelectedLabel.textContent = opt.dataset.label || engineKey;
      dom.omrSelectedBadge.textContent = opt.dataset.badge || "";
      dom.omrSelectedBadge.classList.toggle("model-badge-accent", engineKey === "homr");
    }
  });
  if (dom.chkFixLh) {
    dom.chkFixLh.checked = engineKey === "audiveris";
  }
  if (dom.omrHint && !dom.omrDropdown.classList.contains("disabled")) {
    dom.omrHint.textContent = OMR_HINTS[engineKey] || "";
  }
  closeOmrMenu();
}

dom.omrTrigger?.addEventListener("click", (e) => {
  e.stopPropagation();
  toggleOmrMenu();
});

dom.omrMenu?.querySelectorAll(".model-option").forEach((opt) => {
  opt.addEventListener("click", () => {
    selectOmrEngine(opt.dataset.engine);
  });
});

document.addEventListener("click", (e) => {
  if (dom.omrDropdown && !dom.omrDropdown.contains(e.target)) {
    closeOmrMenu();
  }
  if (dom.soundDropdown && !dom.soundDropdown.contains(e.target)) {
    closeSoundMenu();
  }
  if (dom.practiceHandDropdown && !dom.practiceHandDropdown.contains(e.target)) {
    closePracticeHandMenu();
  }
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    closeOmrMenu();
    closeSoundMenu();
    closePracticeHandMenu();
  }
});

function formatEtaLabel(seconds) {
  const sec = Math.max(1, Math.round(seconds));
  if (sec < 60) return `About ${sec}s left`;
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `About ${m}m ${s}s left`;
}

dom.btnCancelProcess.addEventListener("click", () => {
  if (state.uploadAbort) {
    state.uploadAbort.abort();
    state.uploadAbort = null;
  }
});

dom.btnProcessScore.addEventListener("click", async () => {
  if (!state.queuedFiles.length) return;

  // Purge any previous score state before processing new sheet
  const prevId = state.session?.sessionId || "";
  await clearActiveScore({ deleteBackend: false });

  const formData = new FormData();
  state.queuedFiles.forEach((f) => formData.append("files", f));
  formData.append("omr_engine", state.omrEngine);
  formData.append("fix_lh_octave", String(dom.chkFixLh.checked));
  if (prevId) {
    formData.append("previous_session_id", prevId);
  }

  const directXml = isDirectMusicXMLQueue(state.queuedFiles);
  const imgCount = state.queuedFiles.length;
  dom.uploadLoadingText.textContent = directXml
    ? "Đang đọc file MusicXML..."
    : imgCount > 1
      ? `Đang chuẩn bị đọc trang 1/${imgCount}...`
      : "Đang khởi tạo model...";
  dom.uploadLoadingStep.textContent = !directXml && imgCount > 1 ? `0/${imgCount}` : "";
  dom.uploadProgressFill.style.width = "6%";

  dom.uploadError.classList.add("hidden");
  dom.btnProcessScore.classList.add("hidden");
  dom.uploadLoading.classList.remove("hidden");

  const controller = new AbortController();
  state.uploadAbort = controller;

  const isPdfSingle = state.queuedFiles.length === 1 && /\.pdf$/i.test(state.queuedFiles[0].name);
  const perPageSec = state.omrEngine === "homr" ? 13 : 4;
  const initTotalSec = directXml
    ? 4
    : isPdfSingle
      ? (state.omrEngine === "homr" ? 32 : 12)
      : Math.max(8, imgCount * perPageSec + 5);

  const startedAt = performance.now();
  let omrPhaseStart = startedAt;
  let estEndAt = startedAt + initTotalSec * 1000;
  let lastPercent = 6;
  let seenPageStart = false;

  const updateEtaText = () => {
    if (!dom.uploadLoadingEta) return;
    const remSec = Math.max(1, (estEndAt - performance.now()) / 1000);
    dom.uploadLoadingEta.textContent = formatEtaLabel(remSec);
  };
  updateEtaText();
  const etaTicker = setInterval(updateEtaText, 1000);

  try {
    const res = await fetch("/api/score/process", {
      method: "POST",
      headers: { Accept: "application/x-ndjson" },
      body: formData,
      signal: controller.signal,
    });

    if (!res.ok || !res.body) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `Lỗi xử lý (${res.status})`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let finalPayload = null;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const rawLine of lines) {
        const trimmed = rawLine.trim();
        if (!trimmed) continue;
        const evt = JSON.parse(trimmed);
        if (evt.type === "progress") {
          const now = performance.now();
          if (evt.message) dom.uploadLoadingText.textContent = evt.message;
          if (evt.total && evt.total > 1 && evt.current > 0) {
            dom.uploadLoadingStep.textContent = `${evt.current}/${evt.total}`;
          } else {
            dom.uploadLoadingStep.textContent = "";
          }
          if (typeof evt.percent === "number") {
            lastPercent = Math.min(Math.max(evt.percent, 5), 98);
            dom.uploadProgressFill.style.width = `${lastPercent}%`;
          }

          if (evt.current === 0 && evt.total >= 1 && !directXml) {
            estEndAt = now + (evt.total * perPageSec + 5) * 1000;
          } else if (evt.current === 1 && !seenPageStart) {
            seenPageStart = true;
            omrPhaseStart = now;
            if (evt.total > 1) {
              estEndAt = now + (evt.total * perPageSec + 4) * 1000;
            }
          } else if (evt.current >= 2 && evt.total >= evt.current && seenPageStart) {
            const avgPerPageMs = (now - omrPhaseStart) / (evt.current - 1);
            const pagesLeft = Math.max(0.5, evt.total - (evt.current - 1));
            estEndAt = now + pagesLeft * avgPerPageMs + 4000;
          } else if (lastPercent >= 86) {
            const tailRem = lastPercent >= 95 ? 2500 : 4500;
            estEndAt = Math.min(estEndAt, now + tailRem);
          }
          updateEtaText();
        } else if (evt.type === "error") {
          throw new Error(evt.detail || "Không thể xử lý bản nhạc.");
        } else if (evt.type === "result") {
          finalPayload = evt.data;
        }
      }
    }

    if (!finalPayload) {
      throw new Error("Không nhận được kết quả từ máy chủ.");
    }

    dom.uploadProgressFill.style.width = "100%";
    if (dom.uploadLoadingEta) dom.uploadLoadingEta.textContent = "About 0s left";
    state.queuedFiles = [];
    dom.fileInput.value = "";
    renderQueuedFiles();
    activateScoreSession(finalPayload);
  } catch (err) {
    if (err.name !== "AbortError") {
      showUploadError(err.message || "Không thể xử lý bản nhạc.");
    }
  } finally {
    clearInterval(etaTicker);
    state.uploadAbort = null;
    dom.uploadLoading.classList.add("hidden");
    dom.btnProcessScore.classList.remove("hidden");
    dom.btnProcessScore.disabled = state.queuedFiles.length === 0;
  }
});

/* --------------------------------------------------------------------------
   Render Active Studio Session
   -------------------------------------------------------------------------- */
function activateScoreSession(payload, { restoreHistory = null } = {}) {
  state.session = {
    sessionId: payload.session_id,
    filename: payload.filename,
    musicxmlName: payload.musicxml_name,
    omrEngine: payload.omr_engine,
    rollData: payload.roll_data,
    analysis: payload.analysis,
    ragReady: payload.rag_ready,
    ragError: payload.rag_error,
    sheetLayout: payload.sheet_layout || { has_images: false, page_count: 0, measures: [] },
  };
  state.activeChatSessionId = "";
  state.chatHistory = [];

  // Topbar pill & actions
  dom.scoreName.textContent = state.session.filename;
  dom.scoreEngine.textContent = state.session.omrEngine;
  dom.scorePill.classList.remove("hidden");
  dom.btnNewUpload.classList.remove("hidden");
  dom.btnDownloadXml.href = `/api/score/${encodeURIComponent(state.session.sessionId)}/musicxml`;
  dom.btnDownloadXml.setAttribute("download", state.session.musicxmlName);
  dom.btnDownloadXml.classList.remove("hidden");

  // Switch Stage view
  state.marketOpen = false;
  dom.btnOpenMarket?.classList.remove("active");
  dom.marketView?.classList.add("hidden");
  dom.uploadView.classList.add("hidden");
  dom.studioView.classList.remove("hidden");

  const warnings = payload.warnings || [];
  if (warnings.length) {
    dom.studioWarnings.textContent = warnings.join(" ");
    dom.studioWarnings.classList.remove("hidden");
  } else {
    dom.studioWarnings.classList.add("hidden");
  }

  // Summary Metrics
  const m = state.session.analysis?.metrics || {};
  const overall = Number(m.overall ?? 0);
  const level = overall <= 3 ? "Cơ bản" : overall <= 6 ? "Trung bình" : "Nâng cao";
  dom.metricDifficulty.textContent = `${overall}/10`;
  dom.metricLevel.textContent = level;
  dom.metricKey.textContent = m.key || "—";
  dom.metricTime.textContent = m.time_signature || state.session.rollData?.time_signature || "4/4";
  dom.metricMeasures.textContent = String(m.total_measures ?? 0);
  dom.metricNotes.textContent = String(state.session.rollData?.notes?.length ?? 0);

  // Piano Roll setup
  const roll = state.session.rollData || { notes: [], tempo_bpm: 120, total_beats: 32 };
  syncBpmInput(roll.tempo_bpm || 120);
  dom.rollScrubber.max = Math.max(Number(roll.total_beats) || 16, 4);
  dom.rollScrubber.value = -2;
  requestAnimationFrame(() => pianoRoll.loadScore(roll));

  // Populate Practice Measure selector
  populateMeasureSelect(roll.notes || [], m.total_measures || 1);

  // Side Panel — Synchronized Sheet Viewer (auto-open Sheet tab so Play immediately tracks)
  dom.sheetEmptyScore?.classList.add("hidden");
  dom.sheetActiveWrap?.classList.remove("hidden");
  sheetView.loadSession({
    sessionId: state.session.sessionId,
    sheetLayout: state.session.sheetLayout,
  });
  selectSidePanelTab("sheet");

  // Side Panel — Analysis
  renderAnalysisPanel(state.session.analysis);

  // Side Panel — Chat
  dom.chatEmptyScore.classList.add("hidden");
  dom.chatActiveWrap.classList.remove("hidden");
  resetChatThreadUI();
  if (Array.isArray(restoreHistory) && restoreHistory.length) {
    applyRestoredChatHistory(restoreHistory);
  }
  if (!state.session.ragReady) {
    dom.chatRagWarning.textContent = `Gia sư AI chưa sẵn sàng: ${state.session.ragError || "Kiểm tra Ollama / Embeddings."}`;
    dom.chatRagWarning.classList.remove("hidden");
  } else {
    dom.chatRagWarning.classList.add("hidden");
  }
  loadSavedSessions();
}

function populateMeasureSelect(notes, totalMeasures) {
  dom.measureSelect.innerHTML = `<option value="auto">Tự dò đoạn (DTW)</option>`;
  const measureNums = Array.from(new Set(notes.map((n) => n.measure))).sort((a, b) => a - b);
  const list = measureNums.length
    ? measureNums
    : Array.from({ length: Math.max(totalMeasures, 1) }, (_, i) => i + 1);

  for (const num of list) {
    const opt = document.createElement("option");
    opt.value = String(num);
    opt.textContent = `Ô nhịp ${num}`;
    dom.measureSelect.appendChild(opt);
  }
}

function renderAnalysisPanel(analysis) {
  dom.analysisEmptyScore.classList.add("hidden");
  dom.analysisActiveWrap.classList.remove("hidden");

  const metrics = analysis?.metrics || {};
  const labels = [
    ["key_complexity", "Hóa biểu (Key)"],
    ["rhythmic_complexity", "Tiết tấu (Rhythm)"],
    ["chord_density", "Mật độ hợp âm"],
    ["hand_span", "Độ giãn tay"],
    ["note_density", "Mật độ nốt"],
    ["range", "Âm vực (Range)"],
  ];

  dom.breakdownList.innerHTML = "";
  for (const [key, label] of labels) {
    const val = Number(metrics[key] ?? 0);
    const pct = Math.min(Math.max(val * 10, 0), 100);
    const row = document.createElement("div");
    row.className = "breakdown-item";
    row.innerHTML = `
      <div class="breakdown-row">
        <span>${escapeHtml(label)}</span>
        <span class="tabular">${val}/10</span>
      </div>
      <div class="breakdown-bar"><div class="breakdown-fill" style="width:${pct}%"></div></div>
    `;
    dom.breakdownList.appendChild(row);
  }

  dom.hardestList.innerHTML = "";
  const hardest = analysis?.hardest_measures || [];
  for (const item of hardest) {
    const li = document.createElement("li");
    li.className = "hardest-item";
    li.innerHTML = `
      <div class="hardest-head">
        <span>Ô nhịp ${escapeHtml(String(item.measure))} · ${escapeHtml(item.part || "")}</span>
        <span class="tabular">Điểm ${escapeHtml(String(item.difficulty))}</span>
      </div>
      <div class="hardest-reasons">${escapeHtml((item.reasons || []).join(", "))}</div>
    `;
    li.addEventListener("click", () => {
      pianoRoll.seekToMeasure(item.measure);
    });
    dom.hardestList.appendChild(li);
  }

  dom.practicePlanContent.innerHTML = renderSimpleMarkdown(analysis?.practice_plan || "");
}

/* --------------------------------------------------------------------------
   Piano Roll Transport Bindings
   -------------------------------------------------------------------------- */
dom.btnRollPlay.addEventListener("click", () => {
  cleanupRecordedAudioPlayer({ revokeUrl: false });
  pianoRoll.togglePlay();
});
dom.btnRollReset.addEventListener("click", () => pianoRoll.reset());

dom.rollScrubber.addEventListener("input", (e) => {
  pianoRoll.seekToBeat(parseFloat(e.target.value));
});

function syncBpmInput(rawBpm) {
  const clamped = Math.max(20, Math.min(300, Math.round(Number(rawBpm) || 120)));
  if (dom.rollBpm) {
    const stepMod = (((clamped - 20) % 5) + 5) % 5;
    dom.rollBpm.min = String(20 + stepMod);
    dom.rollBpm.max = "300";
    dom.rollBpm.step = "5";
    dom.rollBpm.value = String(clamped);
  }
  return clamped;
}

dom.rollBpm.addEventListener("input", (e) => {
  const v = Number(e.target.value);
  if (Number.isFinite(v) && v >= 20 && v <= 300) {
    const rounded = Math.round(v);
    const stepMod = (((rounded - 20) % 5) + 5) % 5;
    dom.rollBpm.min = String(20 + stepMod);
    pianoRoll.setBpm(rounded);
  }
});

dom.rollBpm.addEventListener("change", (e) => {
  const actual = pianoRoll.setBpm(e.target.value);
  syncBpmInput(actual);
});

dom.rollBpm.addEventListener("keydown", (e) => {
  if (e.key === "ArrowUp" || e.key === "ArrowDown") {
    e.preventDefault();
    const cur = Math.round(Number(dom.rollBpm.value) || pianoRoll.bpm || 120);
    const delta = e.key === "ArrowUp" ? 5 : -5;
    syncBpmInput(pianoRoll.setBpm(cur + delta));
  }
});

function syncVolumeUI(vol) {
  if (dom.rollVolume) dom.rollVolume.value = String(vol);
  const muted = Number(vol) <= 0;
  dom.iconVolOn?.classList.toggle("hidden", muted);
  dom.iconVolOff?.classList.toggle("hidden", !muted);
}

dom.rollVolume?.addEventListener("input", (e) => {
  const next = pianoRoll.setVolume(e.target.value);
  if (next > 0) state.prevVolume = next;
  syncVolumeUI(next);
});

dom.btnRollMute?.addEventListener("click", () => {
  if (pianoRoll.volume > 0) {
    state.prevVolume = pianoRoll.volume;
    syncVolumeUI(pianoRoll.setVolume(0));
  } else {
    syncVolumeUI(pianoRoll.setVolume(state.prevVolume || 85));
  }
});

if (pianoRoll.volume > 0) state.prevVolume = pianoRoll.volume;
syncVolumeUI(pianoRoll.volume);

/* --------------------------------------------------------------------------
   Practice Mode (Browser MediaRecorder + File Upload)
   -------------------------------------------------------------------------- */
function stopMicRecordingIfActive() {
  if (state.recordTimerId) {
    clearInterval(state.recordTimerId);
    state.recordTimerId = null;
  }
  if (state.mediaRecorder && state.mediaRecorder.state !== "inactive") {
    try {
      state.mediaRecorder.stop();
    } catch (_) {}
  }
  dom.btnRecordMic.classList.remove("recording");
  dom.recordLabel.textContent = "Thu âm Mic";
}

dom.btnRecordMic.addEventListener("click", async () => {
  if (!state.session) return;

  if (state.mediaRecorder && state.mediaRecorder.state === "recording") {
    state.mediaRecorder.stop();
    return;
  }

  if (!navigator.mediaDevices?.getUserMedia) {
    showPracticeError("Trình duyệt không hỗ trợ thu âm Microphone.");
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    state.recordedChunks = [];
    const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
      ? "audio/webm;codecs=opus"
      : "";
    const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
    state.mediaRecorder = recorder;

    recorder.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) state.recordedChunks.push(ev.data);
    };

    recorder.onstop = () => {
      stream.getTracks().forEach((t) => t.stop());
      if (state.recordTimerId) {
        clearInterval(state.recordTimerId);
        state.recordTimerId = null;
      }
      dom.btnRecordMic.classList.remove("recording");
      dom.recordLabel.textContent = "Thu âm Mic";

      if (state.recordedChunks.length && state.session) {
        const blob = new Blob(state.recordedChunks, { type: recorder.mimeType || "audio/webm" });
        const ext = (recorder.mimeType || "").includes("ogg") ? "ogg" : "webm";
        const file = new File([blob], `mic_recording.${ext}`, { type: blob.type });
        submitPracticeAudio(file);
      }
    };

    recorder.start();
    state.recordSeconds = 0;
    dom.btnRecordMic.classList.add("recording");
    dom.recordLabel.textContent = "Dừng · 00:00";
    state.recordTimerId = setInterval(() => {
      state.recordSeconds += 1;
      const mm = String(Math.floor(state.recordSeconds / 60)).padStart(2, "0");
      const ss = String(state.recordSeconds % 60).padStart(2, "0");
      dom.recordLabel.textContent = `Dừng · ${mm}:${ss}`;
    }, 1000);
  } catch (err) {
    showPracticeError(`Không thể truy cập Microphone: ${err.message}`);
  }
});

dom.btnUploadPractice.addEventListener("click", () => dom.practiceFileInput.click());
dom.practiceFileInput.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (file) {
    submitPracticeAudio(file);
    e.target.value = "";
  }
});

const HAND_LABELS = {
  both: "Cả 2 tay",
  cover: "Đệm tự do (Cover)",
  rh: "Tay phải",
  lh: "Tay trái",
};

function closePracticeHandMenu() {
  if (!dom.practiceHandMenu || !dom.practiceHandTrigger) return;
  dom.practiceHandMenu.classList.add("hidden");
  dom.practiceHandTrigger.setAttribute("aria-expanded", "false");
}

function togglePracticeHandMenu() {
  if (!dom.practiceHandMenu || !dom.practiceHandTrigger) return;
  const isHidden = dom.practiceHandMenu.classList.contains("hidden");
  if (isHidden) {
    closeOmrMenu();
    closeSoundMenu();
  }
  dom.practiceHandMenu.classList.toggle("hidden", !isHidden);
  dom.practiceHandTrigger.setAttribute("aria-expanded", String(isHidden));
}

function selectPracticeHand(handKey) {
  const safeKey = HAND_LABELS[handKey] ? handKey : "both";
  state.practiceHand = safeKey;
  dom.practiceHandMenu?.querySelectorAll(".model-option").forEach((opt) => {
    const active = opt.dataset.hand === safeKey;
    opt.classList.toggle("active", active);
    opt.setAttribute("aria-selected", String(active));
    if (active) {
      if (dom.practiceHandLabel) dom.practiceHandLabel.textContent = opt.dataset.label || safeKey;
      if (dom.practiceHandBadge) {
        dom.practiceHandBadge.textContent = opt.dataset.badge || "";
        dom.practiceHandBadge.classList.toggle("model-badge-accent", safeKey === "both" || safeKey === "cover");
      }
    }
  });
  closePracticeHandMenu();
}

dom.practiceHandTrigger?.addEventListener("click", (e) => {
  e.stopPropagation();
  togglePracticeHandMenu();
});

dom.practiceHandMenu?.querySelectorAll(".model-option").forEach((opt) => {
  opt.addEventListener("click", () => {
    selectPracticeHand(opt.dataset.hand);
  });
});

function showPracticeError(msg) {
  dom.practiceError.textContent = msg;
  dom.practiceError.classList.remove("hidden");
}

function cleanupRecordedAudioPlayer({ revokeUrl = false } = {}) {
  if (state.recordedAudioPlayer) {
    try {
      state.recordedAudioPlayer.pause();
      state.recordedAudioPlayer.currentTime = 0;
    } catch (_) {}
    state.recordedAudioPlayer = null;
  }
  if (dom.btnPlayRecordedAudio) {
    dom.btnPlayRecordedAudio.textContent = "🔊 Nghe bản thu";
  }
  if (revokeUrl && state.recordedAudioUrl) {
    try {
      URL.revokeObjectURL(state.recordedAudioUrl);
    } catch (_) {}
    state.recordedAudioUrl = null;
    dom.btnPlayRecordedAudio?.classList.add("hidden");
  }
}

async function submitPracticeAudio(file) {
  if (!state.session) return;

  cleanupRecordedAudioPlayer({ revokeUrl: true });
  try {
    state.recordedAudioUrl = URL.createObjectURL(file);
  } catch (_) {
    state.recordedAudioUrl = null;
  }

  dom.practiceError.classList.add("hidden");
  dom.practiceLoading.classList.remove("hidden");
  dom.btnRecordMic.disabled = true;
  dom.btnUploadPractice.disabled = true;

  const formData = new FormData();
  formData.append("session_id", state.session.sessionId);
  formData.append("target_measure", dom.measureSelect.value || "auto");
  formData.append("target_hand", state.practiceHand || "both");
  formData.append("audio", file);

  try {
    const res = await fetch("/api/practice/evaluate", {
      method: "POST",
      body: formData,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || `Lỗi chấm điểm (${res.status})`);
    }
    renderPracticeResult(data);
    loadSavedSessions();
  } catch (err) {
    showPracticeError(err.message || "Không thể phân tích file âm thanh.");
  } finally {
    dom.practiceLoading.classList.add("hidden");
    dom.btnRecordMic.disabled = false;
    dom.btnUploadPractice.disabled = false;
  }
}

function formatMeasurePillLabel(ms) {
  const m = ms.measure;
  if (ms.missing === 0 && ms.extra === 0) return `Ô ${m} ✓`;
  const parts = [];
  if (ms.missing > 0) parts.push(`thiếu ${ms.missing}`);
  if (ms.extra > 0) parts.push(`nhầm ${ms.extra}`);
  return `Ô ${m} · ${parts.join(", ")}`;
}

function selectMeasurePillInStrip(measureNum) {
  if (!dom.resMeasureStrip) return;
  dom.resMeasureStrip.querySelectorAll(".measure-pill").forEach((btn) => {
    btn.classList.toggle("selected", Number(btn.dataset.measure) === Number(measureNum));
  });
  if (state.lastPracticeRange) {
    state.lastPracticeRange.selectedMeasure = Number(measureNum);
  }
  if (dom.btnFocusSelectedMeasure) {
    dom.btnFocusSelectedMeasure.textContent = `Tập riêng Ô nhịp ${measureNum}`;
    dom.btnFocusSelectedMeasure.classList.remove("hidden");
  }
  if (pianoRoll.practiceOverlay && !pianoRoll.practiceOverlay.visible) {
    pianoRoll.setPracticeOverlayVisible(true);
    if (dom.btnToggleOverlay) dom.btnToggleOverlay.textContent = "Ẩn màu lỗi";
  }
  pianoRoll.seekToMeasure(measureNum);
}

function renderPracticeResult(result) {
  const mStart = Number(result.measure_start ?? result.target_measure ?? 1);
  const mEnd = Number(result.measure_end ?? mStart);
  const startBeat = Number(result.measure_start_beat ?? 0);
  const endBeat = Math.max(Number(result.region_end_beat ?? startBeat + 4), startBeat + 1);
  state.lastPracticeMeasure = mStart;
  state.lastPracticeRange = { startBeat, endBeat, selectedMeasure: mStart };

  dom.resMeasureNum.textContent = mEnd > mStart ? `Ô nhịp ${mStart}–${mEnd}` : `Ô nhịp ${mStart}`;
  const pct = Math.round((Number(result.sequence_accuracy ?? result.alignment_similarity ?? 0)) * 100);
  const handName = HAND_LABELS[result.target_hand] || "Cả 2 tay";
  const prefix = result.auto_detected ? "Tự dò" : "Cố định";

  if (dom.resScoreBadge) {
    dom.resScoreBadge.textContent = `Đạt ${pct}%`;
    dom.resScoreBadge.classList.remove("grade-good", "grade-warn", "grade-bad");
    dom.resScoreBadge.classList.add(pct >= 85 ? "grade-good" : pct >= 55 ? "grade-warn" : "grade-bad");
  }

  if (result.matched === false) {
    dom.resModeTag.textContent = `(! Độ khớp thấp · ${handName} · thử đánh không pedal hoặc chọn đúng ô nhịp)`;
  } else {
    dom.resModeTag.textContent = `(${prefix} · ${handName})`;
  }

  dom.resCorrectCount.textContent = String(result.correct?.length ?? 0);
  dom.resMissingCount.textContent = String(result.missing?.length ?? 0);
  dom.resExtraCount.textContent = String(result.extra?.length ?? 0);

  if (dom.btnPlayRecordedAudio) {
    dom.btnPlayRecordedAudio.classList.toggle("hidden", !state.recordedAudioUrl);
    dom.btnPlayRecordedAudio.textContent = "🔊 Nghe bản thu";
  }
  if (dom.btnToggleOverlay) {
    dom.btnToggleOverlay.textContent = "Ẩn màu lỗi";
  }

  if (dom.resMeasureStrip) {
    dom.resMeasureStrip.innerHTML = "";
    const summaries = Array.isArray(result.measure_summaries) && result.measure_summaries.length
      ? result.measure_summaries
      : [{ measure: mStart, correct: result.correct?.length ?? 0, missing: result.missing?.length ?? 0, extra: result.extra?.length ?? 0, status: pct >= 85 ? "good" : pct >= 55 ? "warn" : "bad" }];

    let firstProblemMeasure = null;
    for (const ms of summaries) {
      if (firstProblemMeasure === null && ms.status !== "good") {
        firstProblemMeasure = ms.measure;
      }
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `measure-pill tabular m-${ms.status || "good"}`;
      btn.dataset.measure = String(ms.measure);
      btn.textContent = formatMeasurePillLabel(ms);
      btn.title = `Ô nhịp ${ms.measure}: Đúng ${ms.correct}, Thiếu ${ms.missing}, Nhầm ${ms.extra} — bấm để xem trên Piano Roll`;
      btn.addEventListener("click", () => selectMeasurePillInStrip(ms.measure));
      dom.resMeasureStrip.appendChild(btn);
    }

    const focusM = firstProblemMeasure ?? mStart;
    pianoRoll.setPracticeOverlay(result);
    selectMeasurePillInStrip(focusM);
  } else {
    pianoRoll.setPracticeOverlay(result);
    pianoRoll.seekToMeasure(mStart);
  }

  dom.practiceResult.classList.remove("hidden");
  requestAnimationFrame(() => {
    dom.practiceResult.scrollIntoView?.({ behavior: "smooth", block: "nearest" });
  });
}

dom.btnJumpDetected.addEventListener("click", () => {
  selectMeasurePillInStrip(state.lastPracticeMeasure);
});

dom.btnPlayPracticeRange?.addEventListener("click", async () => {
  cleanupRecordedAudioPlayer({ revokeUrl: false });
  if (pianoRoll.playing && pianoRoll._rangeEndBeat !== null) {
    pianoRoll.stop();
    return;
  }
  if (dom.btnToggleOverlay) dom.btnToggleOverlay.textContent = "Ẩn màu lỗi";
  const r = state.lastPracticeRange;
  if (r) {
    await pianoRoll.playRange(r.startBeat, r.endBeat);
  }
});

dom.btnPlayRecordedAudio?.addEventListener("click", () => {
  if (!state.recordedAudioUrl) return;
  if (state.recordedAudioPlayer && !state.recordedAudioPlayer.paused) {
    cleanupRecordedAudioPlayer({ revokeUrl: false });
    return;
  }
  if (pianoRoll.playing) pianoRoll.stop();
  pianoRoll.stopDemo();
  cleanupRecordedAudioPlayer({ revokeUrl: false });

  const audio = new Audio(state.recordedAudioUrl);
  state.recordedAudioPlayer = audio;
  dom.btnPlayRecordedAudio.textContent = "■ Dừng thu âm";
  audio.onended = () => cleanupRecordedAudioPlayer({ revokeUrl: false });
  audio.onerror = () => cleanupRecordedAudioPlayer({ revokeUrl: false });
  audio.play().catch(() => cleanupRecordedAudioPlayer({ revokeUrl: false }));
});

dom.btnToggleOverlay?.addEventListener("click", () => {
  if (!pianoRoll.practiceOverlay) return;
  const next = !pianoRoll.practiceOverlay.visible;
  pianoRoll.setPracticeOverlayVisible(next);
  dom.btnToggleOverlay.textContent = next ? "Ẩn màu lỗi" : "Hiện màu lỗi";
});

dom.btnFocusSelectedMeasure?.addEventListener("click", () => {
  const m = state.lastPracticeRange?.selectedMeasure ?? state.lastPracticeMeasure;
  if (dom.measureSelect && m) {
    dom.measureSelect.value = String(m);
  }
  pianoRoll.seekToMeasure(m);
});

dom.btnClosePracticeRes.addEventListener("click", () => {
  cleanupRecordedAudioPlayer({ revokeUrl: true });
  state.lastPracticeRange = null;
  dom.practiceResult.classList.add("hidden");
  pianoRoll.clearPracticeHighlight();
});

/* --------------------------------------------------------------------------
   RAG Tutor Chat
   -------------------------------------------------------------------------- */
function resetChatThreadUI() {
  Array.from(dom.chatMessages.querySelectorAll(".msg")).forEach((n) => n.remove());
  dom.chatSuggestions.classList.remove("hidden");
}

const COPY_ICON_SVG = `<svg viewBox="0 0 16 16" fill="none" aria-hidden="true"><rect x="5.2" y="5.2" width="8.2" height="8.2" rx="1.5" stroke="currentColor" stroke-width="1.35"/><path d="M3.4 10.6H2.9a1.3 1.3 0 0 1-1.3-1.3V2.9a1.3 1.3 0 0 1 1.3-1.3h6.4a1.3 1.3 0 0 1 1.3 1.3v.5" stroke="currentColor" stroke-width="1.35" stroke-linecap="round"/></svg>`;
const CHECK_ICON_SVG = `<svg viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M3.2 8.4l3.1 3.1 6.5-6.6" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
const RETRY_ICON_SVG = `<svg viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M13.2 7.9a5.2 5.2 0 1 1-1.4-3.6L13.5 6" stroke="currentColor" stroke-width="1.35" stroke-linecap="round" stroke-linejoin="round"/><path d="M13.6 2.8v3.3h-3.3" stroke="currentColor" stroke-width="1.35" stroke-linecap="round" stroke-linejoin="round"/></svg>`;

async function copyTextToClipboard(text) {
  const value = String(text ?? "");
  if (!value) return false;
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(value);
      return true;
    } catch (_) {}
  }
  const ta = document.createElement("textarea");
  ta.value = value;
  ta.setAttribute("readonly", "");
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  let ok = false;
  try {
    ok = document.execCommand("copy");
  } catch (_) {}
  document.body.removeChild(ta);
  return ok;
}

function setAssistantNodeState(node, { html = "", rawAnswer = "", showActions = false, canCopy = true, streaming = false } = {}) {
  const body = node.querySelector(".msg-body");
  const actions = node.querySelector(".msg-actions");
  const copyBtn = node.querySelector(".btn-msg-copy");
  node.classList.toggle("msg-streaming", Boolean(streaming));
  if (rawAnswer !== undefined) {
    node.dataset.rawAnswer = rawAnswer;
  }
  if (body) {
    body.innerHTML = html;
  }
  if (copyBtn) {
    copyBtn.classList.toggle("hidden", !canCopy);
  }
  if (actions) {
    actions.classList.toggle("hidden", !showActions);
  }
}

function appendChatMessage(role, content, { prompt = "" } = {}) {
  dom.chatSuggestions.classList.add("hidden");
  const div = document.createElement("div");
  div.className = `msg msg-${role}`;
  if (role === "assistant") {
    div.dataset.prompt = prompt;
    div.dataset.rawAnswer = content;
    div.dataset.historyStart = "-1";
    div.innerHTML = `
      <div class="msg-body">${renderSimpleMarkdown(content)}</div>
      <div class="msg-actions ${content ? "" : "hidden"}">
        <button type="button" class="msg-action-btn btn-msg-copy ${content ? "" : "hidden"}" title="Sao chép câu trả lời" aria-label="Sao chép câu trả lời">
          ${COPY_ICON_SVG}
        </button>
        <button type="button" class="msg-action-btn btn-msg-retry" title="Gửi lại câu hỏi này" aria-label="Gửi lại câu hỏi này">
          ${RETRY_ICON_SVG}
        </button>
      </div>
    `;
  } else {
    div.textContent = content;
  }
  dom.chatMessages.appendChild(div);
  dom.chatMessages.scrollTop = dom.chatMessages.scrollHeight;
  return div;
}

async function sendChatQuestion(questionText, { retryAssistantNode = null } = {}) {
  if (state.chatBusy) return;
  const q = (questionText || "").trim();
  if (!q) return;
  if (!state.librarySongs.length) {
    ensureLibraryLoaded();
  }

  let pendingNode = retryAssistantNode;
  let histIdx = -1;
  let historyForReq = state.chatHistory;

  if (pendingNode) {
    histIdx = Number(pendingNode.dataset.historyStart ?? -1);
    if (Number.isInteger(histIdx) && histIdx >= 0 && histIdx < state.chatHistory.length) {
      historyForReq = state.chatHistory.slice(0, histIdx);
    }
    pendingNode.dataset.prompt = q;
  } else {
    dom.chatInput.value = "";
    appendChatMessage("user", q);
    pendingNode = appendChatMessage("assistant", "", { prompt: q });
  }

  setAssistantNodeState(pendingNode, {
    html: `<span class="muted-note">Đang suy nghĩ</span><span class="streaming-cursor"></span>`,
    rawAnswer: "",
    showActions: false,
    canCopy: false,
    streaming: true,
  });
  state.chatBusy = true;
  dom.btnSendChat.disabled = true;

  let fullAnswer = "";
  let renderedLen = 0;
  let rafId = null;
  let streamEnded = false;
  let streamFailed = false;
  let drainResolve = null;

  const stopRenderPump = () => {
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  };

  const paintVisibleSlice = () => {
    const visible = fullAnswer.slice(0, renderedLen);
    setAssistantNodeState(pendingNode, {
      html: renderSimpleMarkdown(visible) + `<span class="streaming-cursor"></span>`,
      rawAnswer: fullAnswer,
      showActions: false,
      canCopy: false,
      streaming: true,
    });
    dom.chatMessages.scrollTop = dom.chatMessages.scrollHeight;
  };

  const startRenderPump = () => {
    if (rafId !== null || streamFailed) return;
    const step = () => {
      if (streamFailed) {
        rafId = null;
        if (drainResolve) drainResolve();
        return;
      }
      const backlog = fullAnswer.length - renderedLen;
      if (backlog > 0) {
        const inc = streamEnded
          ? Math.max(6, Math.ceil(backlog / 4))
          : backlog <= 10
            ? Math.max(2, Math.ceil(backlog / 3))
            : Math.ceil(backlog / 5);
        renderedLen = Math.min(fullAnswer.length, renderedLen + inc);
        paintVisibleSlice();
      }
      if (!streamEnded || renderedLen < fullAnswer.length) {
        rafId = requestAnimationFrame(step);
      } else {
        rafId = null;
        if (drainResolve) drainResolve();
      }
    };
    rafId = requestAnimationFrame(step);
  };

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream, application/x-ndjson",
      },
      body: JSON.stringify({
        session_id: state.session?.sessionId || "",
        chat_session_id: state.session ? "" : state.activeChatSessionId || "",
        message: q,
        history: historyForReq,
      }),
    });

    if (!res.ok || !res.body) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `Lỗi (${res.status})`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const rawLine of lines) {
        let trimmed = rawLine.trim();
        if (!trimmed) continue;
        if (trimmed.startsWith("data:")) {
          trimmed = trimmed.slice(5).trim();
        }
        if (!trimmed || trimmed === "[DONE]" || !trimmed.startsWith("{")) continue;
        const evt = JSON.parse(trimmed);
        if (evt.type === "token" && evt.delta) {
          fullAnswer += evt.delta;
          startRenderPump();
        } else if (evt.type === "error") {
          throw new Error(evt.detail || "Không thể kết nối tới Gia sư AI.");
        } else if (evt.type === "done" && typeof evt.answer === "string") {
          fullAnswer = evt.answer;
          if (!state.session && evt.chat_session_id) {
            state.activeChatSessionId = evt.chat_session_id;
          }
        }
      }
    }

    streamEnded = true;
    if (renderedLen < fullAnswer.length) {
      await new Promise((resolve) => {
        drainResolve = resolve;
        startRenderPump();
      });
    }
    stopRenderPump();

    const cleanAnswer = fullAnswer || "(Không có phản hồi)";
    setAssistantNodeState(pendingNode, {
      html: renderSimpleMarkdown(cleanAnswer),
      rawAnswer: fullAnswer,
      showActions: true,
      canCopy: Boolean(fullAnswer.trim()),
      streaming: false,
    });

    if (Number.isInteger(histIdx) && histIdx >= 0 && histIdx + 1 < state.chatHistory.length) {
      state.chatHistory[histIdx] = { role: "user", content: q };
      state.chatHistory[histIdx + 1] = { role: "assistant", content: fullAnswer };
    } else {
      pendingNode.dataset.historyStart = String(state.chatHistory.length);
      state.chatHistory.push(
        { role: "user", content: q },
        { role: "assistant", content: fullAnswer }
      );
    }
    loadSavedSessions();
  } catch (err) {
    streamFailed = true;
    stopRenderPump();
    const errText = err.message || "Không thể kết nối tới Gia sư AI.";
    const errHtml = fullAnswer
      ? renderSimpleMarkdown(fullAnswer) + `<p class="msg-error-text">(${escapeHtml(errText)})</p>`
      : `<p class="msg-error-text">${escapeHtml(errText)}</p>`;
    setAssistantNodeState(pendingNode, {
      html: errHtml,
      rawAnswer: fullAnswer,
      showActions: true,
      canCopy: Boolean(fullAnswer.trim()),
      streaming: false,
    });
  } finally {
    state.chatBusy = false;
    dom.btnSendChat.disabled = false;
    dom.chatMessages.scrollTop = dom.chatMessages.scrollHeight;
  }
}

dom.chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sendChatQuestion(dom.chatInput.value);
});

dom.chatInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendChatQuestion(dom.chatInput.value);
  }
});

dom.chatSuggestions.querySelectorAll(".suggestion-chip").forEach((chip) => {
  chip.addEventListener("click", () => sendChatQuestion(chip.dataset.prompt));
});

dom.btnClearChat.addEventListener("click", () => {
  if (state.chatBusy) return;
  state.chatHistory = [];
  if (!state.session) {
    state.activeChatSessionId = "";
    renderHistoryList();
  }
  resetChatThreadUI();
});

dom.chatMessages.addEventListener("click", async (e) => {
  const pill = e.target.closest?.(".chat-song-pill");
  if (pill?.dataset?.openSong) {
    openSongFromLibrary(pill.dataset.openSong);
    return;
  }

  const copyBtn = e.target.closest?.(".btn-msg-copy");
  if (copyBtn) {
    const msgEl = copyBtn.closest(".msg-assistant");
    const raw = msgEl?.dataset?.rawAnswer || msgEl?.querySelector(".msg-body")?.innerText || "";
    const ok = await copyTextToClipboard(raw);
    if (ok) {
      copyBtn.classList.add("copied");
      copyBtn.innerHTML = `${CHECK_ICON_SVG}<span>Đã chép</span>`;
      setTimeout(() => {
        copyBtn.classList.remove("copied");
        copyBtn.innerHTML = COPY_ICON_SVG;
      }, 1500);
    }
    return;
  }

  const retryBtn = e.target.closest?.(".btn-msg-retry");
  if (retryBtn) {
    const msgEl = retryBtn.closest(".msg-assistant");
    const prompt = msgEl?.dataset?.prompt || "";
    if (prompt && msgEl) {
      sendChatQuestion(prompt, { retryAssistantNode: msgEl });
    }
  }
});

/* --------------------------------------------------------------------------
   Song Library Market (Storefront Window + Benchmark Sync)
   -------------------------------------------------------------------------- */
async function ensureLibraryLoaded({ forceSync = false } = {}) {
  try {
    const url = forceSync ? "/api/library/sync" : "/api/library";
    const res = await fetch(url, { method: forceSync ? "POST" : "GET" });
    if (!res.ok) throw new Error(`Không tải được kho nhạc (${res.status})`);
    const data = await res.json();
    if (forceSync) {
      state.thumbVersion = Date.now();
    }
    state.librarySongs = Array.isArray(data.songs) ? data.songs : [];
    if (dom.marketCountBadge) {
      dom.marketCountBadge.textContent = String(state.librarySongs.length);
    }
    if (state.marketOpen) {
      renderMarketGrid();
    }
    return data;
  } catch (err) {
    if (dom.marketError && state.marketOpen) {
      dom.marketError.textContent = err.message || "Không thể tải danh sách Kho bản nhạc.";
      dom.marketError.classList.remove("hidden");
    }
    return { songs: [], total: 0, added: 0 };
  }
}

function openMarketView() {
  pianoRoll.stop();
  state.marketOpen = true;
  dom.btnOpenMarket?.classList.add("active");
  if (dom.labelCloseMarket) {
    dom.labelCloseMarket.textContent = state.session ? "Quay lại Piano Roll" : "Quay lại";
  }
  dom.uploadView.classList.add("hidden");
  dom.studioView.classList.add("hidden");
  dom.marketError?.classList.add("hidden");
  dom.marketView?.classList.remove("hidden");

  if (!state.librarySongs.length) {
    if (dom.marketGrid) {
      dom.marketGrid.innerHTML = `<div class="market-empty">Đang tải Kho bản nhạc...</div>`;
    }
    ensureLibraryLoaded();
  } else {
    renderMarketGrid();
  }
}

function closeMarketView() {
  state.marketOpen = false;
  dom.btnOpenMarket?.classList.remove("active");
  dom.marketView?.classList.add("hidden");
  if (state.session) {
    dom.studioView.classList.remove("hidden");
    requestAnimationFrame(() => pianoRoll.draw());
  } else {
    dom.uploadView.classList.remove("hidden");
  }
}

function renderMarketGrid() {
  if (!dom.marketGrid) return;
  const q = (state.marketQuery || "").trim().toLowerCase();
  const genreFilter = state.marketGenreFilter || "all";
  const levelFilter = state.marketLevelFilter || "all";

  const filtered = state.librarySongs.filter((s) => {
    if (genreFilter !== "all" && !String(s.genre || "").toLowerCase().includes(genreFilter.toLowerCase())) {
      return false;
    }
    if (levelFilter !== "all" && s.level !== levelFilter) {
      return false;
    }
    if (!q) return true;
    const hay = [
      s.title,
      s.artist,
      s.genre,
      s.key,
      s.time_signature,
      s.lh_style,
      s.mood,
      s.song_id,
    ]
      .join(" ")
      .toLowerCase();
    return hay.includes(q);
  });

  if (!filtered.length) {
    dom.marketGrid.innerHTML = `<div class="market-empty">Không tìm thấy bản nhạc nào khớp bộ lọc hiện tại.</div>`;
    return;
  }

  dom.marketGrid.innerHTML = filtered
    .map((s) => {
      const lvlClass =
        s.level === "Cơ bản"
          ? "market-level-easy"
          : s.level === "Trung bình"
            ? "market-level-mid"
            : "market-level-hard";
      const opening = state.openingSongId === s.song_id;
      const ctaLabel = opening
        ? `<span class="spinner spinner-xs"></span><span>Đang mở bài...</span>`
        : "▶ Tập ngay";
      const v = encodeURIComponent(state.thumbVersion || s.score_mtime || 1);
      const thumbUrl = `/api/library/${encodeURIComponent(s.song_id)}/thumbnail?v=${v}`;
      return `
        <article class="market-card ${opening ? "is-opening" : ""}" data-song-id="${escapeHtml(s.song_id)}" tabindex="0">
          <div class="market-card-cover">
            <span class="market-level-pill ${lvlClass}">${escapeHtml(s.level || "Trung bình")} · ${escapeHtml(String(s.difficulty ?? ""))}</span>
            <img src="${thumbUrl}" alt="${escapeHtml(s.title)}" loading="lazy" />
            <div class="market-card-hover">
              <button type="button" class="market-play-cta" data-play-song="${escapeHtml(s.song_id)}">
                ${ctaLabel}
              </button>
            </div>
          </div>
          <div class="market-card-body">
            <span class="market-card-genre">${escapeHtml(s.genre || "Piano")}</span>
            <h3 class="market-card-title" title="${escapeHtml(s.title)}">${escapeHtml(s.title)}</h3>
            <div class="market-card-artist">${escapeHtml(s.artist || "")}</div>
            <div class="market-card-specs">
              <span class="market-spec-tag tabular">${escapeHtml(s.key || "C")} · ${escapeHtml(s.time_signature || "4/4")}</span>
              <span class="market-spec-tag">${escapeHtml(s.lh_style_short || "Arpeggio")}</span>
            </div>
          </div>
        </article>`;
    })
    .join("");
}

dom.btnCancelMarketOpen?.addEventListener("click", () => {
  if (state.marketAbort) {
    state.marketAbort.abort();
    state.marketAbort = null;
  }
});

async function openSongFromLibrary(songId) {
  if (!songId || state.openingSongId) return;
  const songMeta = state.librarySongs.find((s) => s.song_id === songId);
  const songTitle = songMeta?.title || songId;

  state.openingSongId = songId;
  dom.marketError?.classList.add("hidden");
  if (state.marketOpen) renderMarketGrid();

  const controller = new AbortController();
  state.marketAbort = controller;

  let pct = 10;
  const startedAt = performance.now();
  let estEndAt = startedAt + 4200;

  const setMarketProgress = (nextPct, msg) => {
    pct = Math.max(pct, Math.min(100, Math.round(nextPct)));
    if (dom.marketProgressFill) dom.marketProgressFill.style.width = `${pct}%`;
    if (dom.marketLoadingPct) dom.marketLoadingPct.textContent = `${pct}%`;
    if (msg && dom.marketLoadingText) dom.marketLoadingText.textContent = msg;
  };

  const updateMarketEta = () => {
    if (!dom.marketLoadingEta) return;
    const remSec = Math.max(1, (estEndAt - performance.now()) / 1000);
    dom.marketLoadingEta.textContent = formatEtaLabel(remSec);
  };

  if (dom.marketOpenLoading) {
    setMarketProgress(10, `Đang mở ${songTitle}...`);
    updateMarketEta();
    dom.marketOpenLoading.classList.remove("hidden");
  }

  const etaTicker = setInterval(() => {
    updateMarketEta();
  }, 400);

  const prevId = state.session?.sessionId || "";
  try {
    const res = await fetch(`/api/library/${encodeURIComponent(songId)}/open`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/x-ndjson",
      },
      body: JSON.stringify({ previous_session_id: prevId }),
      signal: controller.signal,
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `Không thể mở bài nhạc (${res.status})`);
    }

    let finalPayload = null;
    const ctype = (res.headers.get("content-type") || "").toLowerCase();
    if (ctype.includes("application/x-ndjson") && res.body) {
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        for (const rawLine of lines) {
          const trimmed = rawLine.trim();
          if (!trimmed) continue;
          const evt = JSON.parse(trimmed);
          if (evt.type === "progress") {
            const p = Number(evt.percent) || pct;
            setMarketProgress(Math.min(98, p), evt.message);
            const elapsedMs = Math.max(200, performance.now() - startedAt);
            if (p > 12 && p < 98) {
              const projectedTotalMs = elapsedMs / (p / 100);
              estEndAt = startedAt + Math.max(projectedTotalMs, elapsedMs + 600);
            }
            updateMarketEta();
          } else if (evt.type === "error") {
            throw new Error(evt.detail || "Không thể mở bài nhạc.");
          } else if (evt.type === "result") {
            finalPayload = evt.data;
          }
        }
      }
    } else {
      finalPayload = await res.json();
    }

    if (!finalPayload) {
      throw new Error("Không nhận được dữ liệu bản nhạc từ máy chủ.");
    }

    setMarketProgress(100, "Hoàn tất!");
    if (dom.marketLoadingEta) dom.marketLoadingEta.textContent = "About 0s left";
    await clearActiveScore({ deleteBackend: false });
    activateScoreSession(finalPayload);
  } catch (err) {
    if (err.name !== "AbortError") {
      if (dom.marketError && state.marketOpen) {
        dom.marketError.textContent = err.message || "Không thể mở bản nhạc đã chọn.";
        dom.marketError.classList.remove("hidden");
      } else {
        showUploadError(err.message || "Không thể mở bản nhạc từ kho.");
      }
    }
  } finally {
    clearInterval(etaTicker);
    state.marketAbort = null;
    state.openingSongId = null;
    dom.marketOpenLoading?.classList.add("hidden");
    if (state.marketOpen) renderMarketGrid();
  }
}

dom.btnOpenMarket?.addEventListener("click", () => {
  if (state.marketOpen) {
    closeMarketView();
  } else {
    openMarketView();
  }
});

dom.btnBrowseMarket?.addEventListener("click", () => openMarketView());
dom.btnCloseMarket?.addEventListener("click", () => closeMarketView());

dom.marketSearchInput?.addEventListener("input", (e) => {
  state.marketQuery = e.target.value || "";
  renderMarketGrid();
});

dom.marketGenrePills?.querySelectorAll(".market-pill").forEach((pill) => {
  pill.addEventListener("click", () => {
    state.marketGenreFilter = pill.dataset.genre || "all";
    dom.marketGenrePills.querySelectorAll(".market-pill").forEach((p) => {
      p.classList.toggle("active", p === pill);
    });
    renderMarketGrid();
  });
});

dom.marketLevelSelect?.addEventListener("change", (e) => {
  state.marketLevelFilter = e.target.value || "all";
  renderMarketGrid();
});

dom.marketGrid?.addEventListener("click", (e) => {
  const card = e.target.closest?.(".market-card");
  if (card?.dataset?.songId) {
    openSongFromLibrary(card.dataset.songId);
  }
});

dom.btnSyncMarket?.addEventListener("click", async () => {
  if (!dom.btnSyncMarket) return;
  dom.btnSyncMarket.disabled = true;
  if (dom.marketSyncStatus) {
    dom.marketSyncStatus.textContent = "Đang quét thư mục benchmark...";
    dom.marketSyncStatus.classList.remove("hidden");
  }
  const data = await ensureLibraryLoaded({ forceSync: true });
  dom.btnSyncMarket.disabled = false;
  if (dom.marketSyncStatus) {
    const added = Number(data.added || 0);
    dom.marketSyncStatus.textContent =
      added > 0
        ? `Đã thêm ${added} bài mới (Tổng ${data.total} bài)`
        : `Kho đã đồng bộ (${data.total || state.librarySongs.length} bài)`;
    setTimeout(() => dom.marketSyncStatus?.classList.add("hidden"), 4500);
  }
});

// Preload library catalog count & song titles silently at startup
ensureLibraryLoaded();

/* --------------------------------------------------------------------------
   Left History Sidebar & Persistent Session Restoration (Gemini-style)
   -------------------------------------------------------------------------- */
const PIN_ICON_SVG = `<svg viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M5.5 2.5h5l-.8 4.2 2 1.8v1.2H8.5v4l-.5.8-.5-.8v-4H4.3V8.5l2-1.8-.8-4.2Z" stroke="currentColor" stroke-width="1.3" stroke-linejoin="round"/></svg>`;
const EDIT_ICON_SVG = `<svg viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M11.4 2.6a1.4 1.4 0 0 1 2 2L5.6 12.4l-2.8.8.8-2.8 7.8-7.8Z" stroke="currentColor" stroke-width="1.3" stroke-linejoin="round"/></svg>`;
const TRASH_ICON_SVG = `<svg viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M3.2 4.5h9.6M6.2 2.5h3.6M5 4.5l.6 8.6a1 1 0 0 0 1 .9h2.8a1 1 0 0 0 1-.9l.6-8.6" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round"/></svg>`;

function applyRestoredChatHistory(historyList) {
  state.chatHistory = [];
  resetChatThreadUI();
  let lastUserPrompt = "";
  let lastUserStartIdx = -1;
  for (const item of historyList || []) {
    const role = item?.role;
    const content = String(item?.content || "");
    if (!content) continue;
    if (role === "user") {
      lastUserPrompt = content;
      lastUserStartIdx = state.chatHistory.length;
      state.chatHistory.push({ role: "user", content });
      appendChatMessage("user", content);
    } else if (role === "assistant") {
      if (lastUserStartIdx < 0) {
        lastUserStartIdx = state.chatHistory.length;
      }
      state.chatHistory.push({ role: "assistant", content });
      const node = appendChatMessage("assistant", content, { prompt: lastUserPrompt });
      node.dataset.historyStart = String(lastUserStartIdx);
      lastUserStartIdx = -1;
    }
  }
}

function setSidebarOpen(open, { persist = true } = {}) {
  state.sidebarOpen = Boolean(open);
  dom.leftSidebar?.classList.toggle("collapsed", !state.sidebarOpen);
  if (dom.btnToggleSidebar) {
    dom.btnToggleSidebar.classList.toggle("active", state.sidebarOpen);
    dom.btnToggleSidebar.setAttribute("aria-expanded", String(state.sidebarOpen));
  }
  if (persist) {
    try {
      localStorage.setItem("pianora_sidebar_open", state.sidebarOpen ? "1" : "0");
    } catch (_) {}
  }
  if (state.activePanelTab === "sheet" && state.session) {
    setTimeout(() => sheetView.refreshLayout(), 310);
  }
}

(() => {
  let initialOpen = window.innerWidth > 980;
  try {
    const saved = localStorage.getItem("pianora_sidebar_open");
    if (saved === "1") initialOpen = true;
    else if (saved === "0") initialOpen = false;
  } catch (_) {}
  setSidebarOpen(initialOpen, { persist: false });
})();

function formatRelativeTimeVi(tsSeconds) {
  if (!tsSeconds) return "";
  const diffSec = Math.max(0, Math.round(Date.now() / 1000 - Number(tsSeconds)));
  if (diffSec < 60) return "Vừa xong";
  if (diffSec < 3600) return `${Math.floor(diffSec / 60)} phút trước`;
  if (diffSec < 86400) return `${Math.floor(diffSec / 3600)} giờ trước`;
  const days = Math.floor(diffSec / 86400);
  if (days === 1) return "Hôm qua";
  if (days < 7) return `${days} ngày trước`;
  const d = new Date(Number(tsSeconds) * 1000);
  return `${d.getDate()}/${d.getMonth() + 1}`;
}

async function loadSavedSessions() {
  try {
    const res = await fetch("/api/sessions");
    if (!res.ok) return;
    const data = await res.json();
    state.savedSessions = Array.isArray(data.sessions) ? data.sessions : [];
    renderHistoryList();
  } catch (_) {}
}

function renderHistoryList() {
  if (!dom.historyList) return;
  if (dom.sidebarCountPill) {
    dom.sidebarCountPill.textContent = String(state.savedSessions.length);
  }
  const q = (state.historyQuery || "").trim().toLowerCase();
  const filtered = state.savedSessions.filter((s) => {
    if (!q) return true;
    const hay = [s.title, s.omr_engine, s.key, s.last_prompt].join(" ").toLowerCase();
    return hay.includes(q);
  });

  if (!filtered.length) {
    dom.historyList.innerHTML = state.savedSessions.length
      ? `<div class="history-empty">Không tìm thấy phiên nào khớp "${escapeHtml(state.historyQuery)}".</div>`
      : `<div class="history-empty">Chưa có bài nhạc hay cuộc trò chuyện nào được lưu.</div>`;
    return;
  }

  const activeId = state.session?.sessionId || state.activeChatSessionId || "";
  dom.historyList.innerHTML = filtered
    .map((s) => {
      const isActive = s.session_id === activeId;
      const isEditing = s.session_id === state.editingHistoryId;
      const badgeText =
        s.source_kind === "library"
          ? "Kho"
          : s.source_kind === "chat"
            ? "Chat"
            : s.omr_engine || "Score";
      const specs = [s.key, s.time_signature].filter(Boolean).join(" · ");
      const metaParts = [`<span class="history-badge">${escapeHtml(badgeText)}</span>`];
      if (specs) metaParts.push(`<span>${escapeHtml(specs)}</span>`);
      else if (s.chat_count > 0) metaParts.push(`<span>${s.chat_count} câu hỏi</span>`);
      if (typeof s.last_accuracy === "number") {
        metaParts.push(`<span class="history-acc tabular">Đạt ${s.last_accuracy}%</span>`);
      }
      metaParts.push(`<span>${escapeHtml(formatRelativeTimeVi(s.updated_at))}</span>`);

      const titleArea = isEditing
        ? `<input class="history-rename-input" type="text" value="${escapeHtml(s.title)}" data-rename-id="${escapeHtml(s.session_id)}" />`
        : `<div class="history-item-title-row">${s.pinned ? `<span class="history-pin-dot" title="Đã ghim"></span>` : ""}<span class="history-item-title" title="${escapeHtml(s.title)}">${escapeHtml(s.title)}</span></div>`;

      return `
        <div class="history-item ${isActive ? "active" : ""} ${isEditing ? "is-editing" : ""}" data-session-id="${escapeHtml(s.session_id)}" role="button" tabindex="0">
          <div class="history-item-head">
            ${titleArea}
            <div class="history-item-actions">
              <button type="button" class="history-act-btn btn-history-pin ${s.pinned ? "pinned" : ""}" data-sid="${escapeHtml(s.session_id)}" title="${s.pinned ? "Bỏ ghim" : "Ghim lên đầu"}">
                ${PIN_ICON_SVG}
              </button>
              <button type="button" class="history-act-btn btn-history-rename" data-sid="${escapeHtml(s.session_id)}" title="Đổi tên">
                ${EDIT_ICON_SVG}
              </button>
              <button type="button" class="history-act-btn btn-history-delete" data-sid="${escapeHtml(s.session_id)}" title="Xóa khỏi lịch sử">
                ${TRASH_ICON_SVG}
              </button>
            </div>
          </div>
          <div class="history-item-meta">${metaParts.join("")}</div>
        </div>
      `;
    })
    .join("");

  if (state.editingHistoryId) {
    const inp = dom.historyList.querySelector(`.history-rename-input[data-rename-id="${CSS.escape(state.editingHistoryId)}"]`);
    if (inp) {
      inp.focus();
      inp.select();
    }
  }
}

async function restoreHistorySession(sessionId) {
  if (!sessionId || state.openingSongId) return;
  try {
    const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/restore`, {
      method: "POST",
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || "Không thể khôi phục phiên đã lưu.");
    }

    if (data.source_kind === "chat") {
      await clearActiveScore({ deleteBackend: false });
      state.activeChatSessionId = data.session_id;
      applyRestoredChatHistory(data.chat_history || []);
      selectSidePanelTab("chat", { forceOpen: true });
      renderHistoryList();
      return;
    }

    await clearActiveScore({ deleteBackend: false });
    activateScoreSession(data, { restoreHistory: data.chat_history || [] });
    if (data.chat_history?.length && (!data.sheet_layout?.page_count)) {
      selectSidePanelTab("chat", { forceOpen: true });
    }
    renderHistoryList();
  } catch (err) {
    showUploadError(err.message || "Không thể khôi phục phiên này.");
  }
}

async function commitHistoryRename(sessionId, newTitle) {
  state.editingHistoryId = null;
  const trimmed = (newTitle || "").trim();
  if (!trimmed) {
    renderHistoryList();
    return;
  }
  try {
    const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: trimmed }),
    });
    if (res.ok) {
      if (state.session?.sessionId === sessionId) {
        state.session.filename = trimmed;
        if (dom.scoreName) dom.scoreName.textContent = trimmed;
      }
      await loadSavedSessions();
      return;
    }
  } catch (_) {}
  renderHistoryList();
}

dom.btnToggleSidebar?.addEventListener("click", () => {
  setSidebarOpen(!state.sidebarOpen);
});

dom.btnSidebarNew?.addEventListener("click", async () => {
  state.queuedFiles = [];
  dom.fileInput.value = "";
  renderQueuedFiles();
  state.activeChatSessionId = "";
  await clearActiveScore({ deleteBackend: true });
  resetChatThreadUI();
  renderHistoryList();
});

dom.btnSidebarMarket?.addEventListener("click", () => {
  openMarketView();
});

dom.sidebarSearchInput?.addEventListener("input", (e) => {
  state.historyQuery = e.target.value || "";
  renderHistoryList();
});

dom.historyList?.addEventListener("click", async (e) => {
  if (e.target.closest?.(".history-rename-input")) return;

  const pinBtn = e.target.closest?.(".btn-history-pin");
  if (pinBtn?.dataset?.sid) {
    const sid = pinBtn.dataset.sid;
    const item = state.savedSessions.find((x) => x.session_id === sid);
    if (!item) return;
    await fetch(`/api/sessions/${encodeURIComponent(sid)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pinned: !item.pinned }),
    }).catch(() => {});
    loadSavedSessions();
    return;
  }

  const renameBtn = e.target.closest?.(".btn-history-rename");
  if (renameBtn?.dataset?.sid) {
    state.editingHistoryId = renameBtn.dataset.sid;
    renderHistoryList();
    return;
  }

  const delBtn = e.target.closest?.(".btn-history-delete");
  if (delBtn?.dataset?.sid) {
    const sid = delBtn.dataset.sid;
    await fetch(`/api/sessions/${encodeURIComponent(sid)}`, { method: "DELETE" }).catch(() => {});
    if (state.session?.sessionId === sid) {
      await clearActiveScore({ deleteBackend: false });
    } else if (state.activeChatSessionId === sid) {
      state.activeChatSessionId = "";
      state.chatHistory = [];
      resetChatThreadUI();
    }
    loadSavedSessions();
    return;
  }

  const card = e.target.closest?.(".history-item");
  if (card?.dataset?.sessionId) {
    restoreHistorySession(card.dataset.sessionId);
  }
});

dom.historyList?.addEventListener("keydown", (e) => {
  const inp = e.target.closest?.(".history-rename-input");
  if (!inp) return;
  if (e.key === "Enter") {
    e.preventDefault();
    commitHistoryRename(inp.dataset.renameId, inp.value);
  } else if (e.key === "Escape") {
    e.preventDefault();
    state.editingHistoryId = null;
    renderHistoryList();
  }
});

dom.historyList?.addEventListener("focusout", (e) => {
  const inp = e.target.closest?.(".history-rename-input");
  if (inp && state.editingHistoryId === inp.dataset.renameId) {
    commitHistoryRename(inp.dataset.renameId, inp.value);
  }
});

loadSavedSessions();

/* --------------------------------------------------------------------------
   Pipeline Models Modal
   -------------------------------------------------------------------------- */
dom.btnModelsModal.addEventListener("click", async () => {
  dom.modelsModal.classList.remove("hidden");
  dom.modelsTableBody.innerHTML = `<tr><td colspan="4" class="muted-note">Đang tải danh sách model...</td></tr>`;
  try {
    const res = await fetch("/api/models");
    const data = await res.json();
    const models = data.models || [];
    dom.modelsTableBody.innerHTML = models
      .map(
        (m) => `
        <tr>
          <td><strong>${escapeHtml(m.stage)}</strong><div class="muted-note">${escapeHtml(m.kind)}</div></td>
          <td>${escapeHtml(m.name)}</td>
          <td><code>${escapeHtml(m.runtime)}</code><div class="muted-note">${escapeHtml(m.notes)}</div></td>
          <td><code>${escapeHtml(m.module)}</code></td>
        </tr>`
      )
      .join("");
  } catch (_) {
    dom.modelsTableBody.innerHTML = `<tr><td colspan="4">Không thể tải thông tin model.</td></tr>`;
  }
});

dom.btnCloseModels.addEventListener("click", () => dom.modelsModal.classList.add("hidden"));
dom.modelsModal.addEventListener("click", (e) => {
  if (e.target === dom.modelsModal) dom.modelsModal.classList.add("hidden");
});
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") dom.modelsModal.classList.add("hidden");
});

/* --------------------------------------------------------------------------
   Safe Minimal Markdown & HTML Escaping Helpers
   -------------------------------------------------------------------------- */
function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderSimpleMarkdown(text) {
  const rawStr = String(text ?? "");
  const citedIds = new Set();

  const formatInline = (escapedLine) =>
    escapedLine
      .replace(/\[\[song:([a-zA-Z0-9_-]+)\|([^\]]+)\]\]/g, (_, sid, label) => {
        citedIds.add(sid);
        return `<button type="button" class="chat-song-pill" data-open-song="${sid}">▶ Tập ngay: ${label}</button>`;
      })
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>");

  const lines = escapeHtml(rawStr).split(/\r?\n/);
  const html = [];
  let listTag = null;

  const closeList = () => {
    if (listTag) {
      html.push(`</${listTag}>`);
      listTag = null;
    }
  };

  for (const raw of lines) {
    const line = formatInline(raw);

    if (/^\s*#{1,4}\s+/.test(line)) {
      closeList();
      html.push(`<h4>${line.replace(/^\s*#{1,4}\s+/, "")}</h4>`);
    } else if (/^\s*[-*]\s+/.test(line)) {
      if (listTag !== "ul") {
        closeList();
        html.push("<ul>");
        listTag = "ul";
      }
      html.push(`<li>${line.replace(/^\s*[-*]\s+/, "")}</li>`);
    } else if (/^\s*\d+\.\s+/.test(line)) {
      if (listTag !== "ol") {
        closeList();
        html.push("<ol>");
        listTag = "ol";
      }
      html.push(`<li>${line.replace(/^\s*\d+\.\s+/, "")}</li>`);
    } else {
      closeList();
      if (line.trim()) {
        html.push(`<p>${line}</p>`);
      }
    }
  }
  closeList();

  // Auto-surface clickable "Tập ngay" pills if the LLM mentioned library song titles in plain text
  if (state.librarySongs.length) {
    const lowerText = rawStr.toLowerCase();
    const autoPills = [];
    for (const s of state.librarySongs) {
      if (citedIds.has(s.song_id)) continue;
      const tLow = String(s.title || "").toLowerCase();
      if (tLow.length >= 4 && lowerText.includes(tLow)) {
        citedIds.add(s.song_id);
        autoPills.push(
          `<button type="button" class="chat-song-pill" data-open-song="${escapeHtml(s.song_id)}">▶ Tập ngay: ${escapeHtml(s.title)}</button>`
        );
      }
      if (autoPills.length >= 5) break;
    }
    if (autoPills.length) {
      html.push(`<div class="chat-song-actions">${autoPills.join("")}</div>`);
    }
  }

  return html.join("");
}
