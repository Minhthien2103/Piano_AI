/**
 * PianoRollController — HiDPI 88-key Canvas renderer + smplr / Tone.js multi-voice playback.
 * Supports clean reset between scores, seeking to any measure, practice highlights, and GT demo playback.
 */

const MIDI_MIN = 21; // A0
const MIDI_MAX = 108; // C8
const WHITE_COUNT = 52;
const PIXELS_PER_BEAT = 92;
const LEAD_IN_BEATS = -2;

const WHITE_IDX = [0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6];
const IS_BLACK = [0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0];

const SOUND_STORAGE_KEY = "piano_ai_sound";
const VOLUME_STORAGE_KEY = "piano_ai_volume";
const DEFAULT_VOLUME = 85;
export const DEFAULT_SOUND_PRESET = "splendid_grand";
export const SOUND_PRESETS = {
  splendid_grand: { key: "splendid_grand", label: "Splendid Grand" },
  bright_acoustic_piano: { key: "bright_acoustic_piano", label: "Bright Acoustic" },
  electric_piano: { key: "electric_piano", label: "Electric Piano" },
};

let _smplrModulePromise = null;
async function loadSmplrModule() {
  if (!_smplrModulePromise) {
    _smplrModulePromise = import("https://cdn.jsdelivr.net/npm/smplr/+esm")
      .catch(() => import("https://esm.sh/smplr"))
      .catch((err) => {
        _smplrModulePromise = null;
        throw err;
      });
  }
  return _smplrModulePromise;
}

function createSmplrInstrument(CtorOrFactory, ctx, options) {
  try {
    return CtorOrFactory(ctx, options);
  } catch (err) {
    if (err instanceof TypeError) {
      return new CtorOrFactory(ctx, options);
    }
    throw err;
  }
}

function readStoredSoundPreset() {
  try {
    const saved = globalThis.localStorage?.getItem?.(SOUND_STORAGE_KEY);
    if (saved && SOUND_PRESETS[saved]) return saved;
  } catch (_) {}
  return DEFAULT_SOUND_PRESET;
}

function readStoredVolume() {
  try {
    const raw = globalThis.localStorage?.getItem?.(VOLUME_STORAGE_KEY);
    if (raw !== null && raw !== undefined && raw !== "") {
      const num = Number(raw);
      if (Number.isFinite(num)) {
        return Math.min(Math.max(Math.round(num), 0), 100);
      }
    }
  } catch (_) {}
  return DEFAULT_VOLUME;
}

export class PianoRollController {
  constructor({ rollCanvas, keyCanvas, onPositionChange, onPlayStateChange, onDemoStateChange, smplrLoader }) {
    this.rollCanvas = rollCanvas;
    this.keyCanvas = keyCanvas;
    this.rollCtx = rollCanvas.getContext("2d");
    this.keyCtx = keyCanvas.getContext("2d");
    this.onPositionChange = onPositionChange || (() => {});
    this.onPlayStateChange = onPlayStateChange || (() => {});
    this.onDemoStateChange = onDemoStateChange || (() => {});
    this._smplrLoader = smplrLoader || loadSmplrModule;

    this.notes = [];
    this.bpm = 100;
    this.totalBeats = 32;
    this.beatsPerMeasure = 4;
    this.measureStartBeats = new Map();
    this.sortedMeasureBounds = [];

    this.playing = false;
    this.currentBeat = LEAD_IN_BEATS;
    this.baseBeat = LEAD_IN_BEATS;
    this.fallbackStartPerf = 0;
    this.usingToneClock = false;

    this.practiceHighlight = null; // { correct: Set, missing: Set, extra: Set }
    this.practiceOverlay = null; // { visible, measureStart, measureEnd, startBeat, endBeat, hand, statusMap, ghostNotes, byMeasureKeys }
    this._rangeEndBeat = null;

    this.soundPreset = readStoredSoundPreset();
    this.volume = readStoredVolume();
    this.audioCtx = null;
    this._masterGain = null;
    this._instrumentPromises = new Map();
    this._resolvedInstruments = new Map();
    this._activeInstrument = null;
    this._playGen = 0;
    this._demoToken = 0;
    this._demoEndTimer = null;
    this._demoPlayback = { presetKey: null, status: "idle" };

    this.sampler = null;
    this.samplerReady = false;
    this._cssRollW = 0;
    this._cssRollH = 0;
    this._cssKeyW = 0;
    this._cssKeyH = 92;

    this._initResizeObserver();
    this._animate = this._animate.bind(this);
    requestAnimationFrame(this._animate);
  }

  unlockAudioContext() {
    if (!this.audioCtx) {
      const Ctx = globalThis.AudioContext || globalThis.webkitAudioContext;
      if (Ctx) {
        try {
          this.audioCtx = new Ctx();
        } catch (_) {
          this.audioCtx = null;
        }
      }
    }
    if (this.audioCtx && !this._masterGain && typeof this.audioCtx.createGain === "function") {
      try {
        this._masterGain = this.audioCtx.createGain();
        this._masterGain.gain.value = this.volume === 0 ? 0 : this.volume / DEFAULT_VOLUME;
        this._masterGain.connect(this.audioCtx.destination);
      } catch (_) {
        this._masterGain = null;
      }
    }
    if (this.audioCtx && this.audioCtx.state === "suspended") {
      this.audioCtx.resume().catch(() => {});
    }
    if (globalThis.Tone?.start) {
      Promise.resolve(globalThis.Tone.start()).catch(() => {});
    }
    return this.audioCtx;
  }

  _applyVolumeToOutputs() {
    if (this._masterGain?.gain) {
      this._masterGain.gain.value = this.volume === 0 ? 0 : this.volume / DEFAULT_VOLUME;
    } else {
      for (const inst of this._resolvedInstruments.values()) {
        if (inst?.output && "volume" in inst.output) {
          inst.output.volume = Math.round((this.volume / 100) * 120);
        }
      }
    }
    if (this.sampler?.volume) {
      this.sampler.volume.value =
        this.volume <= 0 ? -Infinity : 20 * Math.log10(this.volume / DEFAULT_VOLUME) - 3;
    }
  }

  _buildSmplrSpec(smplr, ctx, presetKey) {
    const dest = this._masterGain || ctx.destination;
    if (presetKey === "bright_acoustic_piano") {
      return createSmplrInstrument(smplr.Soundfont, ctx, {
        instrument: "bright_acoustic_piano",
        kit: "MusyngKite",
        volume: 105,
        destination: dest,
      });
    }
    if (presetKey === "electric_piano") {
      return createSmplrInstrument(smplr.ElectricPiano, ctx, {
        instrument: "CP80",
        volume: 100,
        destination: dest,
      });
    }
    return createSmplrInstrument(smplr.SplendidGrandPiano, ctx, {
      volume: 100,
      destination: dest,
    });
  }

  async _loadSmplrInstrument(presetKey) {
    if (!SOUND_PRESETS[presetKey]) return null;
    if (this._resolvedInstruments.has(presetKey)) {
      return this._resolvedInstruments.get(presetKey);
    }
    if (!this._instrumentPromises.has(presetKey)) {
      const loadTask = (async () => {
        try {
          const ctx = this.unlockAudioContext();
          if (!ctx) return null;
          if (ctx.state === "suspended") {
            await ctx.resume().catch(() => {});
          }
          const smplr = await this._smplrLoader();
          const inst = this._buildSmplrSpec(smplr, ctx, presetKey);
          const ready = inst?.ready || inst?.load;
          if (ready) await ready;
          this._resolvedInstruments.set(presetKey, inst);
          this._applyVolumeToOutputs();
          return inst;
        } catch (_) {
          this._instrumentPromises.delete(presetKey);
          return null;
        }
      })();
      this._instrumentPromises.set(presetKey, loadTask);
    }
    return this._instrumentPromises.get(presetKey);
  }

  _ensureToneFallbackSampler() {
    if (this.sampler || !globalThis.Tone) return;
    try {
      const Tone = globalThis.Tone;
      const reverb = new Tone.Freeverb({ roomSize: 0.72, dampening: 3200 }).toDestination();
      reverb.wet.value = 0.3;

      this.sampler = new Tone.Sampler({
        urls: {
          A0: "A0.mp3", C1: "C1.mp3", "D#1": "Ds1.mp3", "F#1": "Fs1.mp3",
          A1: "A1.mp3", C2: "C2.mp3", "D#2": "Ds2.mp3", "F#2": "Fs2.mp3",
          A2: "A2.mp3", C3: "C3.mp3", "D#3": "Ds3.mp3", "F#3": "Fs3.mp3",
          A3: "A3.mp3", C4: "C4.mp3", "D#4": "Ds4.mp3", "F#4": "Fs4.mp3",
          A4: "A4.mp3", C5: "C5.mp3", "D#5": "Ds5.mp3", "F#5": "Fs5.mp3",
          A5: "A5.mp3", C6: "C6.mp3", "D#6": "Ds6.mp3", "F#6": "Fs6.mp3",
          A6: "A6.mp3", C7: "C7.mp3", "D#7": "Ds7.mp3", "F#7": "Fs7.mp3",
          A7: "A7.mp3", C8: "C8.mp3",
        },
        release: 1.8,
        baseUrl: "https://tonejs.github.io/audio/salamander/",
        onload: () => {
          this.samplerReady = true;
        },
      }).connect(reverb);
      this._applyVolumeToOutputs();
    } catch (_) {
      this.sampler = null;
    }
  }

  async _ensureAudioSampler() {
    const inst = await this._loadSmplrInstrument(this.soundPreset);
    if (inst) {
      this._activeInstrument = { kind: "smplr", presetKey: this.soundPreset, inst };
      return this._activeInstrument;
    }
    this._ensureToneFallbackSampler();
    if (this.sampler) {
      this._activeInstrument = { kind: "tone", presetKey: "salamander", inst: this.sampler };
      return this._activeInstrument;
    }
    return null;
  }

  async setSoundPreset(presetKey) {
    if (!SOUND_PRESETS[presetKey]) return this.soundPreset;
    const changed = this.soundPreset !== presetKey;
    this.soundPreset = presetKey;
    try {
      globalThis.localStorage?.setItem?.(SOUND_STORAGE_KEY, presetKey);
    } catch (_) {}

    if (this.playing && (changed || !this._activeInstrument || this._activeInstrument.presetKey !== presetKey)) {
      this._clearScheduledAudio();
      await this._ensureAudioSampler();
      if (this.playing) {
        this._scheduleAudioFromCurrentBeat();
      }
    }
    return this.soundPreset;
  }

  _emitDemoState(nextState) {
    this._demoPlayback = nextState;
    this.onDemoStateChange(this._demoPlayback);
  }

  stopDemo() {
    this._demoToken += 1;
    if (this._demoEndTimer) {
      clearTimeout(this._demoEndTimer);
      this._demoEndTimer = null;
    }
    this._stopAllInstruments();
    if (this._demoPlayback.status !== "idle" || this._demoPlayback.presetKey !== null) {
      this._emitDemoState({ presetKey: null, status: "idle" });
    }
  }

  async playDemoClip(presetKey, clip) {
    if (!SOUND_PRESETS[presetKey] || !clip || !Array.isArray(clip.notes) || !clip.notes.length) {
      return;
    }

    this.unlockAudioContext();
    if (this._demoPlayback.presetKey === presetKey && this._demoPlayback.status !== "idle") {
      this.stopDemo();
      return;
    }

    if (this.playing) {
      this.stop();
    }
    this.stopDemo();

    const token = ++this._demoToken;
    this._emitDemoState({ presetKey, status: "loading" });

    const inst = await this._loadSmplrInstrument(presetKey);
    if (token !== this._demoToken) return;

    if (!inst) {
      this._emitDemoState({ presetKey: null, status: "idle" });
      throw new Error("Không tải được bộ tiếng piano. Hãy kiểm tra kết nối mạng.");
    }

    const ctx = this.audioCtx;
    if (ctx && ctx.state === "suspended") {
      await ctx.resume().catch(() => {});
    }
    if (token !== this._demoToken) return;

    const bpm = Math.max(Number(clip.tempo_bpm) || 80, 20);
    const secPerBeat = 60 / bpm;
    const startBase = (ctx ? ctx.currentTime : 0) + 0.06;

    for (const n of clip.notes) {
      const noteTime = startBase + (Number(n.start_beat) || 0) * secPerBeat;
      const durSec = Math.max((Number(n.duration_beats) || 0.25) * secPerBeat * 1.45, 0.42);
      const velocity = n.part_index === 0 ? 92 : 76;
      inst.start({ note: n.midi, velocity, time: noteTime, duration: durSec });
    }

    this._emitDemoState({ presetKey, status: "playing" });
    const totalBeats = Number(clip.total_beats) || 16;
    const stopDelayMs = Math.ceil((totalBeats * secPerBeat + 0.8) * 1000);
    this._demoEndTimer = setTimeout(() => {
      if (token === this._demoToken) {
        this.stopDemo();
      }
    }, stopDelayMs);
  }

  _initResizeObserver() {
    const resize = () => {
      const dpr = window.devicePixelRatio || 1;
      const rRect = this.rollCanvas.getBoundingClientRect();
      const kRect = this.keyCanvas.getBoundingClientRect();

      if (rRect.width > 0 && rRect.height > 0) {
        this._cssRollW = rRect.width;
        this._cssRollH = rRect.height;
        this.rollCanvas.width = Math.round(rRect.width * dpr);
        this.rollCanvas.height = Math.round(rRect.height * dpr);
        this.rollCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }

      if (kRect.width > 0 && kRect.height > 0) {
        this._cssKeyW = kRect.width;
        this._cssKeyH = kRect.height;
        this.keyCanvas.width = Math.round(kRect.width * dpr);
        this.keyCanvas.height = Math.round(kRect.height * dpr);
        this.keyCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }

      this.draw();
    };

    this._resizeObserver = new ResizeObserver(resize);
    this._resizeObserver.observe(this.rollCanvas);
    this._resizeObserver.observe(this.keyCanvas);
    window.addEventListener("resize", resize);
  }

  _parseBeatsPerMeasure(timeSig) {
    if (!timeSig || typeof timeSig !== "string") return 4;
    const parts = timeSig.split("/").map(Number);
    if (parts.length === 2 && parts[0] > 0 && parts[1] > 0) {
      return parts[0] * (4 / parts[1]);
    }
    return 4;
  }

  loadScore(rollData) {
    this.stop();
    this.practiceHighlight = null;
    this.practiceOverlay = null;
    this._rangeEndBeat = null;

    this.notes = Array.isArray(rollData?.notes) ? rollData.notes : [];
    this.bpm = Number(rollData?.tempo_bpm) || 120;
    this.totalBeats = Math.max(Number(rollData?.total_beats) || 16, 4);
    this.beatsPerMeasure = this._parseBeatsPerMeasure(rollData?.time_signature || "4/4");

    this.measureStartBeats.clear();
    for (const n of this.notes) {
      const m = n.measure;
      const sb = Number(n.start_beat) || 0;
      if (!this.measureStartBeats.has(m) || sb < this.measureStartBeats.get(m)) {
        this.measureStartBeats.set(m, sb);
      }
    }
    this.sortedMeasureBounds = Array.from(this.measureStartBeats.entries())
      .sort((a, b) => a[1] - b[1]);

    this.currentBeat = LEAD_IN_BEATS;
    this.baseBeat = LEAD_IN_BEATS;
    this._emitPosition();
    this.draw();
  }

  clear() {
    this.stop();
    this.notes = [];
    this.totalBeats = 32;
    this.measureStartBeats.clear();
    this.sortedMeasureBounds = [];
    this.practiceHighlight = null;
    this.practiceOverlay = null;
    this._rangeEndBeat = null;
    this.currentBeat = LEAD_IN_BEATS;
    this.baseBeat = LEAD_IN_BEATS;
    this._emitPosition();
    this.draw();
  }

  _stopAllInstruments() {
    for (const inst of this._resolvedInstruments.values()) {
      try {
        inst?.stop?.();
      } catch (_) {}
    }
    if (this.sampler) {
      try {
        this.sampler.releaseAll();
      } catch (_) {}
    }
  }

  _clearScheduledAudio() {
    if (globalThis.Tone?.Transport) {
      try {
        globalThis.Tone.Transport.stop();
        globalThis.Tone.Transport.cancel();
      } catch (_) {}
    }
    this._stopAllInstruments();
  }

  _scheduleAudioFromCurrentBeat() {
    this._clearScheduledAudio();
    const Tone = globalThis.Tone;
    const active = this._activeInstrument;
    if (!Tone || (!active && !this.sampler)) {
      this.usingToneClock = false;
      this.fallbackStartPerf = performance.now();
      return;
    }

    Tone.Transport.bpm.value = this.bpm;
    const secPerBeat = 60 / this.bpm;

    for (const n of this.notes) {
      if (this._rangeEndBeat !== null && n.start_beat >= this._rangeEndBeat) continue;
      const offsetBeats = n.start_beat - this.currentBeat;
      if (offsetBeats < 0) continue;

      const durSec = Math.max(n.duration_beats * secPerBeat * 0.9, 0.05);
      const noteName = Tone.Frequency(n.midi, "midi").toNote();
      const startTicks = `${Math.round(offsetBeats * Tone.Transport.PPQ)}i`;

      Tone.Transport.schedule((time) => {
        if (active?.kind === "smplr" && active.inst) {
          const ctx = this.audioCtx;
          const delay = ctx ? Math.max(0, time - Tone.context.currentTime) : 0;
          const triggerAt = ctx ? ctx.currentTime + delay : 0;
          const velocity = n.part_index === 0 ? 92 : 76;
          active.inst.start({
            note: n.midi,
            velocity,
            time: triggerAt,
            duration: Math.max(durSec * 1.25, 0.25),
          });
        } else if (this.sampler && this.samplerReady) {
          this.sampler.triggerAttackRelease(noteName, durSec, time);
        }
      }, startTicks);
    }

    Tone.Transport.start();
    this.usingToneClock = true;
  }

  async togglePlay() {
    if (this.playing) {
      this.stop();
    } else {
      await this.play();
    }
  }

  async play() {
    this._rangeEndBeat = null;
    await this._startPlaybackInternal();
  }

  async playRange(startBeat, endBeat) {
    if (!this.notes.length) return;
    if (this.practiceOverlay) {
      this.practiceOverlay.visible = true;
    }
    const safeStart = Math.max(LEAD_IN_BEATS, Number(startBeat || 0) - 0.5);
    const safeEnd = Math.min(this.totalBeats, Math.max(Number(endBeat || 0) + 0.35, safeStart + 1));
    this.currentBeat = safeStart;
    this.baseBeat = safeStart;
    this._rangeEndBeat = safeEnd;
    this._emitPosition();
    await this._startPlaybackInternal();
  }

  async _startPlaybackInternal() {
    if (!this.notes.length) return;
    this.stopDemo();
    this.unlockAudioContext();

    if (this._rangeEndBeat === null && this.currentBeat >= this.totalBeats) {
      this.currentBeat = LEAD_IN_BEATS;
    }
    this.practiceHighlight = null;
    this.baseBeat = this.currentBeat;

    const gen = ++this._playGen;
    if (globalThis.Tone?.start) {
      try {
        await globalThis.Tone.start();
      } catch (_) {}
    }

    await this._ensureAudioSampler();
    if (gen !== this._playGen) return;

    this._scheduleAudioFromCurrentBeat();
    this.fallbackStartPerf = performance.now();
    this.playing = true;
    this.onPlayStateChange(true);
  }

  stop() {
    this._playGen += 1;
    this.playing = false;
    this._rangeEndBeat = null;
    this._clearScheduledAudio();
    this.onPlayStateChange(false);
    this.draw();
  }

  reset() {
    this.stop();
    this.currentBeat = LEAD_IN_BEATS;
    this.baseBeat = LEAD_IN_BEATS;
    this._emitPosition();
    this.draw();
  }

  seekToBeat(beat) {
    const clamped = Math.min(Math.max(Number(beat) || 0, LEAD_IN_BEATS), this.totalBeats);
    this.currentBeat = clamped;
    this.baseBeat = clamped;
    this.fallbackStartPerf = performance.now();
    if (this.playing) {
      this._scheduleAudioFromCurrentBeat();
    } else {
      this.draw();
    }
    this._emitPosition();
  }

  seekToMeasure(measureNum) {
    const target = Number(measureNum);
    let beat = this.measureStartBeats.get(target);
    if (beat === undefined) {
      beat = Math.max(0, (target - 1) * this.beatsPerMeasure);
    }
    this.seekToBeat(beat);
  }

  setBpm(newBpm) {
    const val = Math.min(Math.max(parseInt(newBpm, 10) || 120, 20), 300);
    this.bpm = val;
    this.baseBeat = this.currentBeat;
    this.fallbackStartPerf = performance.now();
    if (this.playing) {
      this._scheduleAudioFromCurrentBeat();
    }
    return val;
  }

  setVolume(newVolume) {
    const parsed = Number(newVolume);
    const val = Number.isFinite(parsed) ? Math.min(Math.max(Math.round(parsed), 0), 100) : DEFAULT_VOLUME;
    this.volume = val;
    try {
      globalThis.localStorage?.setItem?.(VOLUME_STORAGE_KEY, String(val));
    } catch (_) {}
    this._applyVolumeToOutputs();
    return val;
  }

  setPracticeHighlight({ correct = [], missing = [], extra = [] } = {}) {
    this.practiceHighlight = {
      correct: new Set(correct.map((x) => x.midi)),
      missing: new Set(missing.map((x) => x.midi)),
      extra: new Set(extra.map((x) => x.midi)),
    };
    this.draw();
  }

  _noteOverlayKey(measure, partIndex, midi, startBeat) {
    return `${Number(measure)}:${Number(partIndex ?? 0)}:${Number(midi)}:${Math.round(Number(startBeat) * 100)}`;
  }

  setPracticeOverlay(evalResult) {
    if (!evalResult) {
      this.clearPracticeHighlight();
      return;
    }
    const statusMap = new Map();
    const byMeasureKeys = new Map();

    const ensureMeasureBucket = (m) => {
      const mk = Number(m);
      if (!byMeasureKeys.has(mk)) {
        byMeasureKeys.set(mk, { correct: new Set(), missing: new Set(), extra: new Set() });
      }
      return byMeasureKeys.get(mk);
    };

    for (const item of evalResult.note_feedback || []) {
      const k = this._noteOverlayKey(item.measure, item.part_index, item.midi, item.start_beat);
      if (!statusMap.has(k)) statusMap.set(k, []);
      statusMap.get(k).push(item.status);
      const bucket = ensureMeasureBucket(item.measure);
      if (item.status === "correct") bucket.correct.add(Number(item.midi));
      else bucket.missing.add(Number(item.midi));
    }

    const ghosts = Array.isArray(evalResult.ghost_notes) ? evalResult.ghost_notes : [];
    for (const g of ghosts) {
      ensureMeasureBucket(g.measure ?? evalResult.measure_start ?? 1).extra.add(Number(g.midi));
    }

    const mStart = Number(evalResult.measure_start ?? evalResult.target_measure ?? 1);
    const mEnd = Number(evalResult.measure_end ?? mStart);
    const startBeat = Number(evalResult.measure_start_beat ?? 0);
    const endBeat = Math.max(Number(evalResult.region_end_beat ?? startBeat + 4), startBeat + 1);

    this.practiceHighlight = null;
    this.practiceOverlay = {
      visible: true,
      measureStart: mStart,
      measureEnd: mEnd,
      startBeat,
      endBeat,
      hand: evalResult.target_hand || "both",
      statusMap,
      ghostNotes: ghosts,
      byMeasureKeys,
    };
    this.draw();
  }

  setPracticeOverlayVisible(visible) {
    if (!this.practiceOverlay) return false;
    this.practiceOverlay.visible = Boolean(visible);
    this.draw();
    return this.practiceOverlay.visible;
  }

  clearPracticeHighlight() {
    this.practiceHighlight = null;
    this.practiceOverlay = null;
    this._rangeEndBeat = null;
    this.draw();
  }

  _estimateCurrentMeasure(beat) {
    if (beat < 0) return 1;
    let currentM = 1;
    for (const [m, sb] of this.sortedMeasureBounds) {
      if (beat + 0.01 >= sb) {
        currentM = m;
      } else {
        break;
      }
    }
    return currentM;
  }

  _emitPosition() {
    const m = this._estimateCurrentMeasure(this.currentBeat);
    this.onPositionChange({
      beat: this.currentBeat,
      measure: m,
      totalBeats: this.totalBeats,
    });
  }

  _keyGeometry(midi, totalWidth, keyHeight) {
    const whiteW = totalWidth / WHITE_COUNT;
    const blackW = whiteW * 0.6;
    const blackH = keyHeight * 0.62;

    const pc = midi % 12;
    const absWhiteIdx = Math.floor(midi / 12) * 7 + WHITE_IDX[pc];
    const drawnWhiteIdx = absWhiteIdx - 12; // A0 (21) -> index 0

    if (IS_BLACK[pc]) {
      return {
        x: drawnWhiteIdx * whiteW + whiteW - blackW / 2,
        width: blackW,
        height: blackH,
        isBlack: true,
      };
    }
    return {
      x: drawnWhiteIdx * whiteW,
      width: whiteW,
      height: keyHeight,
      isBlack: false,
    };
  }

  _beatToY(beat, height) {
    return height - (beat - this.currentBeat) * PIXELS_PER_BEAT;
  }

  draw() {
    const W = this._cssRollW;
    const H = this._cssRollH;
    const KW = this._cssKeyW;
    const KH = this._cssKeyH;
    if (!W || !H || !KW || !KH) return;

    const ctx = this.rollCtx;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#0d0d10";
    ctx.fillRect(0, 0, W, H);

    // Subtle black-key vertical lanes
    for (let midi = MIDI_MIN; midi <= MIDI_MAX; midi++) {
      const g = this._keyGeometry(midi, W, KH);
      if (g.isBlack) {
        ctx.fillStyle = "rgba(255, 255, 255, 0.018)";
        ctx.fillRect(g.x, 0, g.width, H);
      }
    }

    // White-key octave & pitch dividers
    for (let midi = MIDI_MIN; midi <= MIDI_MAX; midi++) {
      const g = this._keyGeometry(midi, W, KH);
      if (g.isBlack || g.x <= 0) continue;
      const isC = midi % 12 === 0;
      ctx.strokeStyle = isC ? "rgba(255, 255, 255, 0.085)" : "rgba(255, 255, 255, 0.032)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(g.x, 0);
      ctx.lineTo(g.x, H);
      ctx.stroke();
    }

    // Horizontal beat & measure grid
    const maxVisibleBeat = this.currentBeat + H / PIXELS_PER_BEAT + 1;
    const bpmStep = Math.max(Math.round(this.beatsPerMeasure), 1);
    for (let beat = Math.floor(this.currentBeat) - 1; beat <= maxVisibleBeat; beat++) {
      if (beat < 0) continue;
      const y = this._beatToY(beat, H);
      if (y < 0 || y > H) continue;
      const isMeasureLine = beat % bpmStep === 0;
      ctx.strokeStyle = isMeasureLine ? "rgba(255, 255, 255, 0.12)" : "rgba(255, 255, 255, 0.04)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(W, y);
      ctx.stroke();
    }

    const ov = this.practiceOverlay && this.practiceOverlay.visible ? this.practiceOverlay : null;
    if (ov) {
      const yRegTop = Math.max(0, this._beatToY(ov.endBeat, H));
      const yRegBot = Math.min(H, this._beatToY(ov.startBeat, H));
      if (yRegBot > yRegTop) {
        ctx.fillStyle = "rgba(255, 255, 255, 0.026)";
        ctx.fillRect(0, yRegTop, W, yRegBot - yRegTop);
      }
      ctx.save?.();
      ctx.setLineDash?.([5, 4]);
      ctx.strokeStyle = "rgba(250, 204, 21, 0.42)";
      ctx.lineWidth = 1;
      for (const bMark of [ov.startBeat, ov.endBeat]) {
        const ym = this._beatToY(bMark, H);
        if (ym >= 0 && ym <= H) {
          ctx.beginPath();
          ctx.moveTo(0, ym);
          ctx.lineTo(W, ym);
          ctx.stroke();
        }
      }
      ctx.restore?.();
    }

    // Falling note bars
    const activeHands = new Map(); // midi -> "rh" | "lh" | "both"
    const activePracticeKeys = new Map(); // midi -> "correct" | "missing" | "extra"
    const consumedCounts = ov ? new Map() : null;

    for (const n of this.notes) {
      const isRH = n.part_index === 0;
      const hand = isRH ? "rh" : "lh";
      let ovStatus = null;

      if (ov) {
        const handMatches = ov.hand === "both" || ov.hand === "cover" || ov.hand === hand;
        if (handMatches) {
          const k = this._noteOverlayKey(n.measure, n.part_index, n.midi, n.start_beat);
          const list = ov.statusMap.get(k);
          if (list && list.length) {
            const idx = consumedCounts.get(k) || 0;
            ovStatus = list[Math.min(idx, list.length - 1)];
            consumedCounts.set(k, idx + 1);
          }
        }
      }

      const yTop = this._beatToY(n.start_beat + n.duration_beats, H);
      const yBottom = this._beatToY(n.start_beat, H);
      if (yTop > H || yBottom < 0) continue;

      const noteH = Math.max(yBottom - yTop - 1, 3.5);
      const g = this._keyGeometry(n.midi, W, KH);
      const nx = g.x + 1;
      const nw = Math.max(g.width - 2, 2);

      const isActive =
        n.start_beat <= this.currentBeat &&
        this.currentBeat < n.start_beat + n.duration_beats;

      if (isActive) {
        const prev = activeHands.get(n.midi);
        activeHands.set(n.midi, prev && prev !== hand ? "both" : hand);
        if (ovStatus) {
          activePracticeKeys.set(n.midi, ovStatus);
        }
      }

      const radius = Math.min(3, noteH / 2);
      if (ovStatus === "correct") {
        ctx.globalAlpha = isActive ? 1.0 : 0.9;
        ctx.fillStyle = isActive ? "#86efac" : "#22c55e";
        ctx.beginPath();
        ctx.roundRect(nx, yTop, nw, noteH, radius);
        ctx.fill();
      } else if (ovStatus === "missing") {
        ctx.globalAlpha = 1.0;
        ctx.fillStyle = isActive ? "rgba(251, 191, 36, 0.46)" : "rgba(245, 158, 11, 0.24)";
        ctx.beginPath();
        ctx.roundRect(nx, yTop, nw, noteH, radius);
        ctx.fill();
        ctx.save?.();
        ctx.setLineDash?.([4, 3]);
        ctx.strokeStyle = isActive ? "#fde047" : "#fbbf24";
        ctx.lineWidth = 1.5;
        ctx.stroke?.();
        ctx.restore?.();
      } else {
        const fill = isRH
          ? (isActive ? "#93c5fd" : "#60a5fa")
          : (isActive ? "#c4b5fd" : "#a78bfa");
        ctx.globalAlpha = ov ? (isActive ? 0.85 : 0.28) : (isActive ? 1.0 : 0.86);
        ctx.fillStyle = fill;
        ctx.beginPath();
        ctx.roundRect(nx, yTop, nw, noteH, radius);
        ctx.fill();
      }
    }

    // Ghost notes (extra / wrong keys pressed in the recording)
    if (ov && ov.ghostNotes?.length) {
      ctx.globalAlpha = 0.94;
      for (const gNote of ov.ghostNotes) {
        const dur = Number(gNote.duration_beats) || 0.28;
        const sb = Number(gNote.start_beat) || 0;
        const yTop = this._beatToY(sb + dur, H);
        const yBottom = this._beatToY(sb, H);
        if (yTop > H || yBottom < 0) continue;

        const isActive = sb <= this.currentBeat && this.currentBeat < sb + dur;
        if (isActive && !activePracticeKeys.has(gNote.midi)) {
          activePracticeKeys.set(gNote.midi, "extra");
        }

        const noteH = Math.max(yBottom - yTop - 1, 5);
        const geom = this._keyGeometry(gNote.midi, W, KH);
        const nx = geom.x + 1;
        const nw = Math.max(geom.width - 2, 2);

        ctx.fillStyle = isActive ? "#fb7185" : "rgba(244, 63, 94, 0.86)";
        ctx.beginPath();
        ctx.roundRect(nx, yTop, nw, noteH, Math.min(3, noteH / 2));
        ctx.fill();
        ctx.strokeStyle = "#fecdd3";
        ctx.lineWidth = 1;
        ctx.stroke?.();
      }
    }
    ctx.globalAlpha = 1;

    this._drawKeyboard(KW, KH, activeHands, activePracticeKeys);
  }

  _resolveKeyFill(midi, isBlack, activeHands, activePracticeKeys) {
    if (activePracticeKeys && activePracticeKeys.size > 0) {
      const pState = activePracticeKeys.get(midi);
      if (pState === "correct") return isBlack ? "#16a34a" : "#22c55e";
      if (pState === "missing") return isBlack ? "#d97706" : "#f59e0b";
      if (pState === "extra") return isBlack ? "#e11d48" : "#f43f5e";
    }
    const activeHand = activeHands.get(midi);
    if (activeHand === "lh") {
      return isBlack ? "#8b5cf6" : "#a78bfa";
    }
    if (activeHand === "both") {
      return isBlack ? "#6366f1" : "#818cf8";
    }
    if (activeHand === "rh") {
      return isBlack ? "#3b82f6" : "#60a5fa";
    }
    if (!this.playing && this.practiceOverlay && this.practiceOverlay.visible) {
      const curM = this._estimateCurrentMeasure(this.currentBeat);
      const mBucket = this.practiceOverlay.byMeasureKeys.get(curM);
      if (mBucket) {
        if (mBucket.missing.has(midi)) return isBlack ? "#d97706" : "#f59e0b";
        if (mBucket.extra.has(midi)) return isBlack ? "#e11d48" : "#f43f5e";
        if (mBucket.correct.has(midi)) return isBlack ? "#16a34a" : "#4ade80";
      }
    }
    if (this.practiceHighlight) {
      if (this.practiceHighlight.correct.has(midi)) return "#22c55e";
      if (this.practiceHighlight.missing.has(midi)) return "#f59e0b";
      if (this.practiceHighlight.extra.has(midi)) return "#f43f5e";
    }
    return isBlack ? "#18181b" : "#f4f4f5";
  }

  _drawKeyboard(W, H, activeHands, activePracticeKeys = null) {
    const kctx = this.keyCtx;
    kctx.clearRect(0, 0, W, H);

    // Top hairline separator
    kctx.fillStyle = "#27272a";
    kctx.fillRect(0, 0, W, 1);

    const whiteW = W / WHITE_COUNT;

    // White keys
    for (let midi = MIDI_MIN; midi <= MIDI_MAX; midi++) {
      const g = this._keyGeometry(midi, W, H);
      if (g.isBlack) continue;

      kctx.fillStyle = this._resolveKeyFill(midi, false, activeHands, activePracticeKeys);
      kctx.fillRect(g.x + 0.4, 1, g.width - 0.8, g.height - 1.5);

      kctx.strokeStyle = "#d4d4d8";
      kctx.lineWidth = 0.6;
      kctx.strokeRect(g.x + 0.4, 1, g.width - 0.8, g.height - 1.5);

      if (midi % 12 === 0) {
        const oct = Math.floor(midi / 12) - 1;
        const isColored = activeHands.has(midi) || Boolean(activePracticeKeys?.has(midi));
        kctx.fillStyle = isColored ? "#09090b" : "#71717a";
        kctx.font = `500 ${Math.max(8, Math.min(10, whiteW * 0.44))}px Inter, sans-serif`;
        kctx.textAlign = "center";
        kctx.fillText(`C${oct}`, g.x + g.width / 2, H - 5);
      }
    }

    // Black keys
    for (let midi = MIDI_MIN; midi <= MIDI_MAX; midi++) {
      const g = this._keyGeometry(midi, W, H);
      if (!g.isBlack) continue;

      kctx.fillStyle = this._resolveKeyFill(midi, true, activeHands, activePracticeKeys);
      kctx.beginPath();
      kctx.roundRect(g.x, 1, g.width, g.height, [0, 0, 2.5, 2.5]);
      kctx.fill();
    }
  }

  _animate() {
    if (this.playing) {
      let nextBeat = this.currentBeat;
      if (this.usingToneClock && globalThis.Tone) {
        const Tone = globalThis.Tone;
        const latencySecs = Tone.context.lookAhead + (Tone.context.outputLatency || 0.025);
        const latencyBeats = latencySecs * (this.bpm / 60);
        nextBeat = this.baseBeat + Tone.Transport.ticks / Tone.Transport.PPQ - latencyBeats;
        if (nextBeat < this.baseBeat && Tone.Transport.ticks < 10) {
          nextBeat = this.baseBeat;
        }
      } else {
        const elapsedSec = (performance.now() - this.fallbackStartPerf) / 1000;
        nextBeat = this.baseBeat + elapsedSec * (this.bpm / 60);
      }

      const stopBeat = this._rangeEndBeat !== null ? Math.min(this._rangeEndBeat, this.totalBeats) : this.totalBeats;
      this.currentBeat = nextBeat;
      if (this.currentBeat >= stopBeat) {
        this.currentBeat = stopBeat;
        this.stop();
      }
      this._emitPosition();
      this.draw();
    }
    requestAnimationFrame(this._animate);
  }
}
