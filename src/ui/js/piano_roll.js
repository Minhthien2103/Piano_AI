/**
 * PianoRollController — HiDPI 88-key Canvas renderer + Tone.js Sampler playback.
 * Supports clean reset between scores, seeking to any measure, and practice note highlights.
 */

const MIDI_MIN = 21; // A0
const MIDI_MAX = 108; // C8
const WHITE_COUNT = 52;
const PIXELS_PER_BEAT = 92;
const LEAD_IN_BEATS = -2;

const WHITE_IDX = [0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6];
const IS_BLACK = [0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0];

export class PianoRollController {
  constructor({ rollCanvas, keyCanvas, onPositionChange, onPlayStateChange }) {
    this.rollCanvas = rollCanvas;
    this.keyCanvas = keyCanvas;
    this.rollCtx = rollCanvas.getContext("2d");
    this.keyCtx = keyCanvas.getContext("2d");
    this.onPositionChange = onPositionChange || (() => {});
    this.onPlayStateChange = onPlayStateChange || (() => {});

    this.notes = [];
    this.bpm = 120;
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

  _ensureAudioSampler() {
    if (this.sampler || !window.Tone) return;
    try {
      const Tone = window.Tone;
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
      this.sampler.volume.value = -3;
    } catch (_) {
      this.sampler = null;
    }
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
    this.currentBeat = LEAD_IN_BEATS;
    this.baseBeat = LEAD_IN_BEATS;
    this._emitPosition();
    this.draw();
  }

  _clearScheduledAudio() {
    if (!window.Tone) return;
    try {
      window.Tone.Transport.stop();
      window.Tone.Transport.cancel();
      if (this.sampler) this.sampler.releaseAll();
    } catch (_) {}
  }

  _scheduleAudioFromCurrentBeat() {
    this._clearScheduledAudio();
    const Tone = window.Tone;
    if (!Tone || !this.sampler) {
      this.usingToneClock = false;
      this.fallbackStartPerf = performance.now();
      return;
    }

    Tone.Transport.bpm.value = this.bpm;
    const secPerBeat = 60 / this.bpm;

    for (const n of this.notes) {
      const offsetBeats = n.start_beat - this.currentBeat;
      if (offsetBeats < 0) continue;

      const durSec = Math.max(n.duration_beats * secPerBeat * 0.9, 0.05);
      const noteName = Tone.Frequency(n.midi, "midi").toNote();
      const startTicks = `${Math.round(offsetBeats * Tone.Transport.PPQ)}i`;

      Tone.Transport.schedule((time) => {
        if (this.samplerReady) {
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
    if (!this.notes.length) return;
    if (this.currentBeat >= this.totalBeats) {
      this.currentBeat = LEAD_IN_BEATS;
    }
    this.practiceHighlight = null;
    this.baseBeat = this.currentBeat;
    this._ensureAudioSampler();

    if (window.Tone) {
      try {
        await window.Tone.start();
      } catch (_) {}
    }

    this._scheduleAudioFromCurrentBeat();
    this.fallbackStartPerf = performance.now();
    this.playing = true;
    this.onPlayStateChange(true);
  }

  stop() {
    this.playing = false;
    this._clearScheduledAudio();
    this.onPlayStateChange(false);
    this.draw();
  }

  reset() {
    this.stop();
    this.practiceHighlight = null;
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

  setPracticeHighlight({ correct = [], missing = [], extra = [] } = {}) {
    this.practiceHighlight = {
      correct: new Set(correct.map((x) => x.midi)),
      missing: new Set(missing.map((x) => x.midi)),
      extra: new Set(extra.map((x) => x.midi)),
    };
    this.draw();
  }

  clearPracticeHighlight() {
    this.practiceHighlight = null;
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

    // Falling note bars
    const activeMidis = new Set();
    for (const n of this.notes) {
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
      if (isActive) activeMidis.add(n.midi);

      const isRH = n.part_index === 0;
      const fill = isRH
        ? (isActive ? "#93c5fd" : "#60a5fa")
        : (isActive ? "#cbd5e1" : "#818cf8");

      ctx.globalAlpha = isActive ? 1.0 : 0.86;
      ctx.fillStyle = fill;
      ctx.beginPath();
      ctx.roundRect(nx, yTop, nw, noteH, Math.min(3, noteH / 2));
      ctx.fill();
    }
    ctx.globalAlpha = 1;

    this._drawKeyboard(KW, KH, activeMidis);
  }

  _resolveKeyFill(midi, isBlack, activeMidis) {
    if (activeMidis.has(midi)) {
      return isBlack ? "#3b82f6" : "#60a5fa";
    }
    if (this.practiceHighlight) {
      if (this.practiceHighlight.correct.has(midi)) return "#22c55e";
      if (this.practiceHighlight.missing.has(midi)) return "#f59e0b";
      if (this.practiceHighlight.extra.has(midi)) return "#f43f5e";
    }
    return isBlack ? "#18181b" : "#f4f4f5";
  }

  _drawKeyboard(W, H, activeMidis) {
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

      kctx.fillStyle = this._resolveKeyFill(midi, false, activeMidis);
      kctx.fillRect(g.x + 0.4, 1, g.width - 0.8, g.height - 1.5);

      kctx.strokeStyle = "#d4d4d8";
      kctx.lineWidth = 0.6;
      kctx.strokeRect(g.x + 0.4, 1, g.width - 0.8, g.height - 1.5);

      if (midi % 12 === 0) {
        const oct = Math.floor(midi / 12) - 1;
        kctx.fillStyle = activeMidis.has(midi) ? "#09090b" : "#71717a";
        kctx.font = `500 ${Math.max(8, Math.min(10, whiteW * 0.44))}px Inter, sans-serif`;
        kctx.textAlign = "center";
        kctx.fillText(`C${oct}`, g.x + g.width / 2, H - 5);
      }
    }

    // Black keys
    for (let midi = MIDI_MIN; midi <= MIDI_MAX; midi++) {
      const g = this._keyGeometry(midi, W, H);
      if (!g.isBlack) continue;

      kctx.fillStyle = this._resolveKeyFill(midi, true, activeMidis);
      kctx.beginPath();
      kctx.roundRect(g.x, 1, g.width, g.height, [0, 0, 2.5, 2.5]);
      kctx.fill();
    }
  }

  _animate() {
    if (this.playing) {
      let nextBeat = this.currentBeat;
      if (this.usingToneClock && window.Tone) {
        const Tone = window.Tone;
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

      this.currentBeat = nextBeat;
      if (this.currentBeat >= this.totalBeats) {
        this.currentBeat = this.totalBeats;
        this.stop();
      }
      this._emitPosition();
      this.draw();
    }
    requestAnimationFrame(this._animate);
  }
}
