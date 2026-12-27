(() => {
  "use strict";

  const MIN_VIEW_SEC = 0.0015; // 1.5 ms (~66 samples at 44.1 kHz)
  const MAX_SAMPLE_DOTS = 220;
  const RULER_HEIGHT = 24;
  const WAVE_PAD_Y = 14;
  const MIN_AUDIBLE_PLAY_SEC = 1.5;
  const MAX_STRETCH_OUT_SEC = 60.0;
  const MAX_SLOW_FACTOR = 20.0;

  const LAYER_CAPTIONS = {
    hills: "1. Just the Hills: One smooth peak per word and a valley for each breath. Press Play — it's nearly silent because pushing air slowly once per word is too slow for your ears to hear.",
    pitch: "2. + Main Vibration (Pitch): Vibrating back-and-forth ~150–600 times/sec inside those exact same hills makes the sound audible and creates the musical melody.",
    vowels: "3. + Vowel Ripples: Stacking smaller medium ripples onto each main wave bends its shape into recognizable human vowels ('ah', 'oo', 'ee') — try zooming to 30 ms or 6 ms!",
    full: "4. Full Vocal (+ Consonants): Adding fast jagged spikes on top finishes the words with crisp consonants ('s', 't', breath).",
  };

  const state = {
    clipName: "vocal_10s.wav",
    sampleRate: 44100,
    duration: 0,
    samples: null, // Float32Array mono (full original vocal)
    layers: null, // { hills, pitch, vowels, full }
    f0Frames: null, // Float32Array per hop
    f0Hop: 0,
    f0WinLen: 0,
    activeLayer: "full", // "hills" | "pitch" | "vowels" | "full"
    showHillsOverlay: true,
    showMainWaveOverlay: false,
    hoverSec: null,
    overviewPeaks: null, // precomputed min/max cache for current width & layer

    viewStart: 0,
    viewEnd: 10,

    selStart: null,
    selEnd: null,
    selInfo: null, // { periodic, freqHz, periodMs, samplesCount, corr }

    slowFactor: 1.0, // 1.0 (normal) .. 20.0 (20× slower)
    mode: "audible", // "audible" | "raw"
    isLooping: false,
    autoExtendShort: true,

    // Playback state
    audioCtx: null,
    sourceNode: null,
    isPlaying: false,
    playKind: null, // "view" | "selection" | "full"
    playStartSec: 0,
    playEndSec: 0,
    playBufDurSec: 0,
    playCtxStart: 0,
    playRate: 1,
    playheadSec: null,
    rafId: null,
    noticeTimer: null,
  };

  // DOM references
  const clipMetaEl = document.getElementById("clipMeta");
  const audioFileInput = document.getElementById("audioFileInput");
  const overviewCanvas = document.getElementById("overviewCanvas");
  const waveCanvas = document.getElementById("waveCanvas");
  const coneCanvas = document.getElementById("coneCanvas");
  const conePressureEl = document.getElementById("conePressure");
  const coneMotionEl = document.getElementById("coneMotion");
  const layerBtns = Array.from(document.querySelectorAll(".layer-btn[data-layer]"));
  const showHillsToggle = document.getElementById("showHillsToggle");
  const showMainWaveToggle = document.getElementById("showMainWaveToggle");
  const layerCaptionEl = document.getElementById("layerCaption");
  const viewReadoutEl = document.getElementById("viewReadout");
  const selReadoutEl = document.getElementById("selReadout");
  const clearSelBtn = document.getElementById("clearSelBtn");
  const statusNoticeEl = document.getElementById("statusNotice");

  const zoomPresetBtns = Array.from(document.querySelectorAll(".zoom-presets [data-zoom]"));
  const zoomOutBtn = document.getElementById("zoomOutBtn");
  const zoomInBtn = document.getElementById("zoomInBtn");
  const zoomSlider = document.getElementById("zoomSlider");
  const panLeftBtn = document.getElementById("panLeftBtn");
  const panRightBtn = document.getElementById("panRightBtn");

  const playViewBtn = document.getElementById("playViewBtn");
  const playSelBtn = document.getElementById("playSelBtn");
  const playFullBtn = document.getElementById("playFullBtn");
  const loopToggle = document.getElementById("loopToggle");
  const autoExtendToggle = document.getElementById("autoExtendToggle");
  const playDurBadgeEl = document.getElementById("playDurBadge");

  const selectWaveBtn = document.getElementById("selectWaveBtn");
  const prevWaveBtn = document.getElementById("prevWaveBtn");
  const nextWaveBtn = document.getElementById("nextWaveBtn");

  const speedPresetBtns = Array.from(document.querySelectorAll(".speed-presets [data-slow]"));
  const speedSlider = document.getElementById("speedSlider");
  const speedValueEl = document.getElementById("speedValue");
  const modeBtns = Array.from(document.querySelectorAll(".mode-toggle [data-mode]"));

  function ensureAudioContext() {
    if (!state.audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      state.audioCtx = new AC();
    }
    return state.audioCtx;
  }

  function showNotice(msg, ms = 3200) {
    statusNoticeEl.textContent = msg;
    if (state.noticeTimer) clearTimeout(state.noticeTimer);
    if (msg && ms > 0) {
      state.noticeTimer = setTimeout(() => {
        statusNoticeEl.textContent = "";
      }, ms);
    }
  }

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function formatDuration(sec) {
    if (sec >= 1) return `${sec.toFixed(2)} s`;
    if (sec >= 0.01) return `${(sec * 1000).toFixed(1)} ms`;
    return `${(sec * 1000).toFixed(2)} ms`;
  }

  function formatTime(sec, spanSec) {
    if (spanSec >= 1) return `${sec.toFixed(2)} s`;
    if (spanSec >= 0.05) return `${(sec * 1000).toFixed(1)} ms`;
    return `${(sec * 1000).toFixed(2)} ms`;
  }

  function resizeCanvasHiDPI(canvas) {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const targetW = Math.max(1, Math.round(rect.width * dpr));
    const targetH = Math.max(1, Math.round(rect.height * dpr));
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, width: rect.width, height: rect.height };
  }

  // --- 4-Layer Vocal Decomposition ---

  function getActiveSamples() {
    if (state.layers && state.layers[state.activeLayer]) {
      return state.layers[state.activeLayer];
    }
    return state.samples;
  }

  function boxcarSmooth(arr, rad) {
    const n = arr.length;
    const out = new Float32Array(n);
    if (n === 0 || rad <= 0) {
      out.set(arr);
      return out;
    }
    let sum = 0;
    const initEnd = Math.min(n - 1, rad);
    for (let i = 0; i <= initEnd; i++) sum += arr[i];
    for (let i = 0; i < n; i++) {
      if (i > 0) {
        const r = i + rad;
        const l = i - rad - 1;
        if (r < n) sum += arr[r];
        if (l >= 0) sum -= arr[l];
      }
      const lo = Math.max(0, i - rad);
      const hi = Math.min(n - 1, i + rad);
      out[i] = sum / (hi - lo + 1);
    }
    return out;
  }

  function zeroPhaseLowPass(samples, sr, cutoffHz) {
    const n = samples.length;
    const w0 = (2 * Math.PI * cutoffHz) / sr;
    const cosw = Math.cos(w0);
    const alpha = Math.sin(w0) / (2 * Math.SQRT1_2);
    const a0 = 1 + alpha;
    const b0 = ((1 - cosw) * 0.5) / a0;
    const b1 = (1 - cosw) / a0;
    const b2 = b0;
    const a1 = (-2 * cosw) / a0;
    const a2 = (1 - alpha) / a0;

    // Forward pass
    const fwd = new Float32Array(n);
    let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    for (let i = 0; i < n; i++) {
      const x0 = samples[i];
      const y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
      fwd[i] = y0;
      x2 = x1; x1 = x0;
      y2 = y1; y1 = y0;
    }

    // Backward pass (zero phase shift)
    const out = new Float32Array(n);
    x1 = 0; x2 = 0; y1 = 0; y2 = 0;
    for (let i = n - 1; i >= 0; i--) {
      const x0 = fwd[i];
      const y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
      out[i] = y0;
      x2 = x1; x1 = x0;
      y2 = y1; y1 = y0;
    }

    return out;
  }

  function computeVocalLayers(samples, sr) {
    const n = samples.length;

    // Layer 1: Hills (smooth loudness envelope — one hill per word, valley for breath)
    const block = Math.max(1, Math.round(sr * 0.008));
    const blockMax = new Float32Array(n);
    for (let i = 0; i < n; i += block) {
      let m = 0;
      const end = Math.min(n, i + block);
      for (let j = i; j < end; j++) {
        const a = Math.abs(samples[j]);
        if (a > m) m = a;
      }
      for (let j = i; j < end; j++) blockMax[j] = m;
    }
    const smoothRad = Math.max(1, Math.round(sr * 0.02));
    const hills = boxcarSmooth(boxcarSmooth(blockMax, smoothRad), smoothRad);

    // Layer 2: Phase-locked fundamental vibration (Pitch only, single smooth wave per vocal-cord buzz)
    const winLen = Math.max(64, Math.round(sr * 0.03));
    const hop = Math.max(32, Math.floor(winLen / 2));
    const minLag = Math.max(4, Math.floor(sr / 750));
    const maxLag = Math.min(Math.ceil(sr / 110), Math.floor(winLen * 0.85));
    const nFrames = Math.max(0, Math.floor((n - winLen) / hop) + 1);
    const f0Raw = new Float32Array(nFrames);
    const voiceds = new Float32Array(nFrames);
    const corrs = new Float32Array(maxLag + 2);

    for (let f = 0; f < nFrames; f++) {
      const off = f * hop;
      let e0 = 0;
      for (let i = 0; i < winLen; i += 2) {
        const v = samples[off + i];
        e0 += v * v;
      }
      if (e0 < 0.02) continue;

      let bestLag = 0;
      let bestCorr = 0;
      corrs.fill(0);
      for (let lag = minLag; lag <= maxLag; lag += 2) {
        let num = 0, e1 = 0, e2 = 0;
        const lim = winLen - lag;
        for (let i = 0; i < lim; i += 3) {
          const a = samples[off + i];
          const b = samples[off + i + lag];
          num += a * b;
          e1 += a * a;
          e2 += b * b;
        }
        const c = num / Math.sqrt(e1 * e2 + 1e-12);
        corrs[lag] = c;
        if (c > bestCorr) {
          bestCorr = c;
          bestLag = lag;
        }
      }

      if (bestCorr > 0.35 && bestLag > 0) {
        let chosenLag = bestLag;
        const thresh = bestCorr * 0.88;
        for (let lag = minLag + 2; lag <= maxLag - 2; lag += 2) {
          if (corrs[lag] >= thresh && corrs[lag] >= corrs[lag - 2] && corrs[lag] >= corrs[lag + 2]) {
            chosenLag = lag;
            break;
          }
        }
        let refineLag = chosenLag;
        let refineCorr = -1;
        const rLo = Math.max(minLag, chosenLag - 2);
        const rHi = Math.min(maxLag, chosenLag + 2);
        for (let lag = rLo; lag <= rHi; lag++) {
          let num = 0, e1 = 0, e2 = 0;
          const lim = winLen - lag;
          for (let i = 0; i < lim; i += 2) {
            const a = samples[off + i];
            const b = samples[off + i + lag];
            num += a * b;
            e1 += a * a;
            e2 += b * b;
          }
          const c = num / Math.sqrt(e1 * e2 + 1e-12);
          if (c > refineCorr) {
            refineCorr = c;
            refineLag = lag;
          }
        }
        f0Raw[f] = sr / refineLag;
        voiceds[f] = refineCorr;
      }
    }

    // 3-frame median smoother on voiced f0 frames to remove stray octave jumps
    const f0Frames = new Float32Array(f0Raw);
    for (let f = 1; f < nFrames - 1; f++) {
      if (voiceds[f] < 0.35 || f0Raw[f] <= 0) continue;
      if (voiceds[f - 1] >= 0.35 && f0Raw[f - 1] > 0 && voiceds[f + 1] >= 0.35 && f0Raw[f + 1] > 0) {
        const a = f0Raw[f - 1], b = f0Raw[f], c = f0Raw[f + 1];
        f0Frames[f] = Math.max(Math.min(a, b), Math.min(Math.max(a, b), c));
      }
    }

    const pitch = new Float32Array(n);
    const win = new Float32Array(winLen);
    let winSum = 0;
    for (let i = 0; i < winLen; i++) {
      win[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / winLen));
      winSum += win[i];
    }
    const scale = 2.0 / Math.max(1, winSum);
    for (let f = 0; f < nFrames; f++) {
      if (voiceds[f] < 0.35 || f0Frames[f] <= 0) continue;
      const off = f * hop;
      const wFreq = (2 * Math.PI * f0Frames[f]) / sr;
      let re = 0, im = 0;
      for (let i = 0; i < winLen; i++) {
        const v = samples[off + i] * win[i];
        const ang = wFreq * i;
        re += v * Math.cos(ang);
        im += v * Math.sin(ang);
      }
      const cRe = re * scale;
      const cIm = im * scale;
      for (let i = 0; i < winLen; i++) {
        const ang = wFreq * i;
        pitch[off + i] += win[i] * (cRe * Math.cos(ang) + cIm * Math.sin(ang));
      }
    }

    // Layer 3: Pitch + Vowel Ripples (zero-phase 4th-order Butterworth low-pass at 1,800 Hz)
    const vowels = zeroPhaseLowPass(samples, sr, 1800);

    return {
      layers: { hills, pitch, vowels, full: samples },
      f0Frames,
      f0Hop: hop,
      f0WinLen: winLen,
    };
  }

  // --- Audio Loading ---

  async function loadAudioFromArrayBuffer(arrayBuffer, name) {
    stopPlayback();
    const ac = ensureAudioContext();
    const decoded = await ac.decodeAudioData(arrayBuffer.slice(0));
    const len = decoded.length;
    const mono = new Float32Array(len);
    const nCh = decoded.numberOfChannels;
    for (let ch = 0; ch < nCh; ch++) {
      const data = decoded.getChannelData(ch);
      for (let i = 0; i < len; i++) mono[i] += data[i];
    }
    if (nCh > 1) {
      const inv = 1 / nCh;
      for (let i = 0; i < len; i++) mono[i] *= inv;
    }

    const decomp = computeVocalLayers(mono, decoded.sampleRate);

    state.clipName = name;
    state.sampleRate = decoded.sampleRate;
    state.samples = mono;
    state.layers = decomp.layers;
    state.f0Frames = decomp.f0Frames;
    state.f0Hop = decomp.f0Hop;
    state.f0WinLen = decomp.f0WinLen;
    state.duration = len / decoded.sampleRate;
    state.overviewPeaks = null;
    state.viewStart = 0;
    state.viewEnd = state.duration;
    state.selStart = null;
    state.selEnd = null;
    state.selInfo = null;
    state.playheadSec = null;
    state.hoverSec = null;

    clipMetaEl.textContent = `${name} · ${state.duration.toFixed(2)} s · ${state.sampleRate.toLocaleString()} Hz`;
    playFullBtn.textContent =
      Math.abs(state.duration - 10) < 0.05
        ? "Play Full 10s"
        : `Play Full ${state.duration.toFixed(1)}s`;

    enableLoadedControls();
    updateUI();
    renderAll();
  }

  async function loadDefaultClip() {
    try {
      const res = await fetch("vocal_10s.wav");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const buf = await res.arrayBuffer();
      await loadAudioFromArrayBuffer(buf, "vocal_10s.wav");
    } catch (err) {
      clipMetaEl.textContent = `Failed to load vocal_10s.wav (${err.message})`;
      showNotice("Could not load default vocal clip. Try Load Audio.", 0);
    }
  }

  function enableLoadedControls() {
    playViewBtn.disabled = false;
    playFullBtn.disabled = false;
    selectWaveBtn.disabled = false;
    prevWaveBtn.disabled = false;
    nextWaveBtn.disabled = false;
  }

  // --- View & Zoom Math ---

  function getMaxViewSec() {
    return Math.max(MIN_VIEW_SEC, state.duration || 10);
  }

  function getMinViewSec() {
    return Math.min(MIN_VIEW_SEC, getMaxViewSec());
  }

  function setView(start, end) {
    const maxV = getMaxViewSec();
    const minV = getMinViewSec();
    let span = clamp(end - start, minV, maxV);
    let s = clamp(start, 0, Math.max(0, maxV - span));
    state.viewStart = s;
    state.viewEnd = s + span;
    updateUI();
    renderAll();
  }

  function zoomToSpan(targetSpan, anchorSec = null) {
    const maxV = getMaxViewSec();
    const minV = getMinViewSec();
    const oldStart = state.viewStart;
    const oldEnd = state.viewEnd;
    const oldSpan = Math.max(minV, oldEnd - oldStart);
    const newSpan = clamp(targetSpan, minV, maxV);

    let anchor = anchorSec;
    if (anchor === null || Number.isNaN(anchor)) {
      anchor = (oldStart + oldEnd) * 0.5;
    }
    const ratio = clamp((anchor - oldStart) / oldSpan, 0, 1);
    const newStart = anchor - ratio * newSpan;
    setView(newStart, newStart + newSpan);
  }

  function spanToSliderVal(span) {
    const maxV = getMaxViewSec();
    const minV = getMinViewSec();
    if (maxV <= minV) return 0;
    const frac = Math.log(maxV / clamp(span, minV, maxV)) / Math.log(maxV / minV);
    return Math.round(clamp(frac, 0, 1) * 1000);
  }

  function sliderValToSpan(val) {
    const maxV = getMaxViewSec();
    const minV = getMinViewSec();
    const frac = clamp(val / 1000, 0, 1);
    return maxV * Math.pow(minV / maxV, frac);
  }

  // --- Single-Wave Detection ---

  function findNearestRisingZeroCrossing(samples, targetIdx, searchRadius) {
    const n = samples.length;
    const lo = Math.max(1, Math.floor(targetIdx - searchRadius));
    const hi = Math.min(n - 1, Math.ceil(targetIdx + searchRadius));
    let bestIdx = -1;
    let bestDist = Infinity;

    for (let i = lo; i <= hi; i++) {
      if (samples[i - 1] <= 0 && samples[i] > 0) {
        const d = Math.abs(i - targetIdx);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = i;
        }
      }
    }
    if (bestIdx !== -1) return bestIdx;
    return clamp(Math.round(targetIdx), 0, n - 1);
  }

  function findSingleWaveCycle(centerSample) {
    const s = state.activeLayer === "hills" ? state.samples : getActiveSamples();
    const sr = state.sampleRate;
    const n = s.length;
    const center = clamp(Math.round(centerSample), 0, n - 1);

    const minLag = Math.max(4, Math.floor(sr / 850));
    const maxLag = Math.min(Math.floor(sr / 75), Math.floor(n / 4));
    const winLen = Math.min(Math.round(sr * 0.025), Math.floor(n / 2));
    const winStart = clamp(center - Math.floor(winLen / 2), 0, Math.max(0, n - winLen - maxLag - 1));

    let baseEnergy = 0;
    for (let i = 0; i < winLen; i++) {
      const v = s[winStart + i];
      baseEnergy += v * v;
    }

    let bestLag = -1;
    let bestCorr = -1;

    if (baseEnergy > 1e-6) {
      for (let lag = minLag; lag <= maxLag; lag++) {
        let num = 0;
        let denB = 0;
        for (let i = 0; i < winLen; i++) {
          const a = s[winStart + i];
          const b = s[winStart + i + lag];
          num += a * b;
          denB += b * b;
        }
        const denom = Math.sqrt(baseEnergy * denB);
        if (denom > 1e-8) {
          const corr = num / denom;
          if (corr > bestCorr) {
            bestCorr = corr;
            bestLag = lag;
          }
        }
      }
    }

    const periodic = bestCorr >= 0.35 && bestLag > 0;
    let startIdx;
    let endIdx;

    if (periodic) {
      const zcRadius = Math.max(12, Math.floor(bestLag * 0.45));
      startIdx = findNearestRisingZeroCrossing(s, center - bestLag * 0.5, zcRadius);
      endIdx = findNearestRisingZeroCrossing(s, startIdx + bestLag, Math.max(8, Math.floor(bestLag * 0.3)));
      if (endIdx - startIdx < Math.max(4, Math.floor(bestLag * 0.45))) {
        endIdx = clamp(startIdx + bestLag, startIdx + 4, n - 1);
      }
    } else {
      const sliceLen = Math.max(16, Math.round(sr * 0.004));
      const zcRadius = Math.max(12, Math.round(sliceLen * 0.5));
      startIdx = findNearestRisingZeroCrossing(s, center - sliceLen * 0.5, zcRadius);
      endIdx = findNearestRisingZeroCrossing(s, startIdx + sliceLen, zcRadius);
      if (endIdx - startIdx < 8) {
        endIdx = clamp(startIdx + sliceLen, startIdx + 4, n - 1);
      }
    }

    const samplesCount = endIdx - startIdx;
    const periodMs = (samplesCount / sr) * 1000;
    const freqHz = periodic && samplesCount > 0 ? sr / samplesCount : null;

    return {
      startIdx,
      endIdx,
      startSec: startIdx / sr,
      endSec: endIdx / sr,
      samplesCount,
      periodMs,
      freqHz,
      periodic,
      corr: Math.max(0, bestCorr),
    };
  }

  function applyWaveSelection(wave, recenter = true, ensureZoomedIn = false) {
    state.selStart = wave.startSec;
    state.selEnd = wave.endSec;
    state.selInfo = {
      periodic: wave.periodic,
      freqHz: wave.freqHz,
      periodMs: wave.periodMs,
      samplesCount: wave.samplesCount,
      corr: wave.corr,
    };

    const mid = (wave.startSec + wave.endSec) * 0.5;
    const curSpan = state.viewEnd - state.viewStart;

    if (ensureZoomedIn && curSpan > 0.15) {
      const targetSpan = wave.periodic
        ? clamp((wave.endSec - wave.startSec) * 5.5, 0.012, 0.045)
        : 0.02;
      setView(mid - targetSpan * 0.5, mid + targetSpan * 0.5);
      return;
    }

    if (recenter) {
      if (ensureZoomedIn) {
        setView(mid - curSpan * 0.5, mid + curSpan * 0.5);
      } else {
        const margin = curSpan * 0.15;
        if (wave.startSec < state.viewStart + margin || wave.endSec > state.viewEnd - margin) {
          setView(mid - curSpan * 0.5, mid + curSpan * 0.5);
        } else {
          updateUI();
          renderAll();
        }
      }
      return;
    }

    updateUI();
    renderAll();
  }

  function selectSingleWaveAt(timeSec, zoomIfWide = true) {
    if (!state.samples) return;
    if (state.activeLayer === "hills") {
      showNotice("Layer 1 has only slow word hills — switch to Layers 2–4 to snap repeating waves.");
      return;
    }
    const centerSample = clamp(Math.round(timeSec * state.sampleRate), 0, state.samples.length - 1);
    const wave = findSingleWaveCycle(centerSample);
    applyWaveSelection(wave, true, zoomIfWide);
    if (wave.periodic) {
      showNotice(`Snapped 1 wave: ${wave.periodMs.toFixed(2)} ms (~${Math.round(wave.freqHz)} Hz)`);
    } else {
      showNotice("Irregular / consonant-like region (no clean repeating wave)");
    }
  }

  function stepWave(dir) {
    if (!state.samples) return;
    if (state.activeLayer === "hills") {
      showNotice("Layer 1 has no repeating waves — switch to Layers 2–4 to step wave-by-wave.");
      return;
    }
    if (state.selStart === null || state.selEnd === null) {
      selectSingleWaveAt((state.viewStart + state.viewEnd) * 0.5, true);
      return;
    }

    const activeS = getActiveSamples();
    const sr = state.sampleRate;
    const n = activeS.length;
    const curStart = Math.round(state.selStart * sr);
    const curEnd = Math.round(state.selEnd * sr);
    const curLen = Math.max(8, curEnd - curStart);
    const targetCenter = dir > 0 ? curEnd + curLen * 0.5 : curStart - curLen * 0.5;
    if (targetCenter < 0 || targetCenter >= n) {
      showNotice(dir > 0 ? "Reached end of clip." : "Reached start of clip.");
      return;
    }

    const wave = findSingleWaveCycle(targetCenter);
    // Keep stepping cleanly adjacent when periodic
    if (wave.periodic && dir > 0 && wave.startIdx !== curEnd) {
      const snappedEnd = findNearestRisingZeroCrossing(
        activeS,
        curEnd + wave.samplesCount,
        Math.max(8, Math.floor(wave.samplesCount * 0.3))
      );
      if (snappedEnd > curEnd + 4) {
        wave.startIdx = curEnd;
        wave.endIdx = snappedEnd;
        wave.startSec = curEnd / sr;
        wave.endSec = snappedEnd / sr;
        wave.samplesCount = snappedEnd - curEnd;
        wave.periodMs = (wave.samplesCount / sr) * 1000;
        wave.freqHz = sr / wave.samplesCount;
      }
    } else if (wave.periodic && dir < 0 && wave.endIdx !== curStart) {
      const snappedStart = findNearestRisingZeroCrossing(
        activeS,
        curStart - wave.samplesCount,
        Math.max(8, Math.floor(wave.samplesCount * 0.3))
      );
      if (snappedStart < curStart - 4) {
        wave.startIdx = snappedStart;
        wave.endIdx = curStart;
        wave.startSec = snappedStart / sr;
        wave.endSec = curStart / sr;
        wave.samplesCount = curStart - snappedStart;
        wave.periodMs = (wave.samplesCount / sr) * 1000;
        wave.freqHz = sr / wave.samplesCount;
      }
    }

    const curSpan = state.viewEnd - state.viewStart;
    if (curSpan > 0.15) {
      applyWaveSelection(wave, true, true);
    } else {
      state.selStart = wave.startSec;
      state.selEnd = wave.endSec;
      state.selInfo = {
        periodic: wave.periodic,
        freqHz: wave.freqHz,
        periodMs: wave.periodMs,
        samplesCount: wave.samplesCount,
        corr: wave.corr,
      };
      const mid = (wave.startSec + wave.endSec) * 0.5;
      setView(mid - curSpan * 0.5, mid + curSpan * 0.5);
    }

    if (state.isPlaying && state.playKind === "selection") {
      playRange(state.selStart, state.selEnd, "selection");
    }
  }

  function analyzeSelection(startSec, endSec) {
    if (!state.samples) return null;
    const sr = state.sampleRate;
    const lenSec = endSec - startSec;
    const samplesCount = Math.max(0, Math.round(endSec * sr) - Math.round(startSec * sr));
    if (lenSec > 0.12 || samplesCount < 16) {
      return { periodic: null, freqHz: null, periodMs: lenSec * 1000, samplesCount };
    }
    const midSample = Math.round(((startSec + endSec) * 0.5) * sr);
    const detected = findSingleWaveCycle(midSample);
    return {
      periodic: detected.periodic,
      freqHz: detected.freqHz,
      periodMs: lenSec * 1000,
      samplesCount,
      corr: detected.corr,
    };
  }

  // --- Playback Engine ---

  function stopPlayback() {
    if (state.rafId !== null) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
    if (state.sourceNode) {
      state.sourceNode.onended = null;
      try {
        state.sourceNode.stop();
      } catch (_) {}
      try {
        state.sourceNode.disconnect();
      } catch (_) {}
      state.sourceNode = null;
    }
    state.isPlaying = false;
    state.playKind = null;
    state.playheadSec = null;
    updatePlayButtons();
    renderAll();
  }

  function formatSlowFactor(factor) {
    if (factor <= 1.02) return "Normal (1×)";
    const label = factor < 10 ? factor.toFixed(1) : String(Math.round(factor));
    return `${label}× slower`;
  }

  function sliderValToSlowFactor(val) {
    const frac = clamp(val / 1000, 0, 1);
    return Math.pow(MAX_SLOW_FACTOR, frac);
  }

  function slowFactorToSliderVal(factor) {
    const f = clamp(factor, 1, MAX_SLOW_FACTOR);
    return Math.round((Math.log(f) / Math.log(MAX_SLOW_FACTOR)) * 1000);
  }

  function computePlaybackPlan(startSec, endSec) {
    const sr = state.sampleRate || 44100;
    const inDur = Math.max(4 / sr, endSec - startSec);
    const rawOutDur = inDur * state.slowFactor;
    if (state.activeLayer === "hills") {
      const capped = rawOutDur > MAX_STRETCH_OUT_SEC;
      return {
        inDur,
        rawOutDur,
        targetDur: capped ? MAX_STRETCH_OUT_SEC : rawOutDur,
        autoExtended: false,
        capped,
      };
    }
    let targetDur = state.autoExtendShort
      ? Math.max(MIN_AUDIBLE_PLAY_SEC, rawOutDur)
      : rawOutDur;
    const autoExtended = state.autoExtendShort && rawOutDur < MIN_AUDIBLE_PLAY_SEC - 1e-3;
    let capped = false;
    if (targetDur > MAX_STRETCH_OUT_SEC) {
      targetDur = MAX_STRETCH_OUT_SEC;
      capped = true;
    }
    return { inDur, rawOutDur, targetDur, autoExtended, capped };
  }

  function buildRawBuffer(ac, samples, startIdx, endIdx, applyTaper, gain = 1.0, fadeSec = null) {
    const sr = state.sampleRate;
    const len = Math.max(4, endIdx - startIdx);
    const buf = ac.createBuffer(1, len, sr);
    const out = buf.getChannelData(0);
    for (let i = 0; i < len; i++) {
      const idx = startIdx + i;
      out[i] = (idx >= 0 && idx < samples.length ? samples[idx] : 0) * gain;
    }
    if (applyTaper) {
      if (fadeSec !== null) {
        const fadeLen = Math.min(Math.round(sr * fadeSec), Math.floor(len * 0.15));
        for (let i = 0; i < fadeLen; i++) {
          const g = 0.5 * (1 - Math.cos((Math.PI * i) / Math.max(1, fadeLen)));
          out[i] *= g;
          out[len - 1 - i] *= g;
        }
      } else {
        const taper = Math.min(Math.floor(len * 0.12), 24);
        for (let i = 0; i < taper; i++) {
          const g = i / taper;
          out[i] *= g;
          out[len - 1 - i] *= g;
        }
      }
    }
    return buf;
  }

  function buildSustainedSliceSamples(samples, startIdx, endIdx, sr, targetDurSec, gain, applyEdgeFades) {
    const inLen = Math.max(4, endIdx - startIdx);
    const outLen = Math.max(inLen, Math.round(targetDurSec * sr));
    const out = new Float32Array(outLen);

    const xfade = Math.min(Math.floor(inLen * 0.2), 20);
    const period = Math.max(2, inLen - xfade);

    // Fill repeated slice with smooth crossfade at every repeat boundary
    let writePos = 0;
    let firstCopy = true;
    while (writePos < outLen) {
      if (firstCopy) {
        const copyLen = Math.min(inLen, outLen - writePos);
        for (let i = 0; i < copyLen; i++) {
          const idx = startIdx + i;
          out[writePos + i] = idx >= 0 && idx < samples.length ? samples[idx] : 0;
        }
        writePos += period;
        firstCopy = false;
      } else {
        const copyLen = Math.min(inLen, outLen - writePos);
        for (let i = 0; i < copyLen; i++) {
          const idx = startIdx + i;
          const nextVal = idx >= 0 && idx < samples.length ? samples[idx] : 0;
          if (i < xfade && writePos + i < outLen) {
            const t = i / xfade;
            out[writePos + i] = out[writePos + i] * (1 - t) + nextVal * t;
          } else {
            out[writePos + i] = nextVal;
          }
        }
        writePos += period;
      }
    }

    // Apply gain and smooth peak limiting
    let peak = 0;
    for (let i = 0; i < outLen; i++) {
      out[i] *= gain;
      const a = Math.abs(out[i]);
      if (a > peak) peak = a;
    }
    if (peak > 0.95) {
      const scale = 0.95 / peak;
      for (let i = 0; i < outLen; i++) out[i] *= scale;
    }

    if (applyEdgeFades) {
      const fadeLen = Math.min(Math.round(sr * 0.015), Math.floor(outLen * 0.15));
      for (let i = 0; i < fadeLen; i++) {
        const g = 0.5 * (1 - Math.cos((Math.PI * i) / Math.max(1, fadeLen)));
        out[i] *= g;
        out[outLen - 1 - i] *= g;
      }
    }

    return out;
  }

  function buildSustainedSliceBuffer(ac, samples, startIdx, endIdx, targetDurSec, gain) {
    const outSamples = buildSustainedSliceSamples(
      samples,
      startIdx,
      endIdx,
      state.sampleRate,
      targetDurSec,
      gain,
      !state.isLooping
    );
    const buf = ac.createBuffer(1, outSamples.length, state.sampleRate);
    buf.getChannelData(0).set(outSamples);
    return buf;
  }

  function buildWsolaSamples(samples, startIdx, endIdx, sr, targetDurSec, gain, applyEdgeFades) {
    const inLen = Math.max(4, endIdx - startIdx);
    let grainLen;
    if (inLen / sr >= 0.045) {
      grainLen = Math.round(sr * 0.032);
    } else {
      grainLen = Math.min(Math.round(sr * 0.014), Math.floor(inLen * 0.45));
      grainLen = Math.max(Math.max(32, Math.round(sr * 0.005)), grainLen);
    }
    if (grainLen % 2 !== 0) grainLen += 1;
    if (grainLen > inLen - 2) {
      return buildSustainedSliceSamples(samples, startIdx, endIdx, sr, targetDurSec, gain, applyEdgeFades);
    }

    const synthHop = grainLen / 2;
    const win = new Float32Array(grainLen);
    for (let i = 0; i < grainLen; i++) {
      win[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / grainLen));
    }

    const rawOutLen = Math.max(grainLen, Math.round(targetDurSec * sr));
    const numGrains = Math.max(1, Math.floor((rawOutLen - grainLen) / synthHop) + 1);
    const outLen = (numGrains - 1) * synthHop + grainLen;
    const out = new Float32Array(outLen);

    const maxShift = Math.min(Math.floor(grainLen * 0.4), Math.round(sr * 0.005));
    const corrStep = targetDurSec > 10 ? 8 : 4;
    const lagStep = targetDurSec > 10 ? 4 : 2;
    const maxStart = Math.max(0, inLen - grainLen);

    for (let g = 0; g < numGrains; g++) {
      const frac = numGrains > 1 ? g / (numGrains - 1) : 0;
      const idealPos = Math.round(frac * maxStart);
      const outPos = g * synthHop;
      let bestPos = idealPos;

      if (g > 0 && maxShift > 0) {
        let energyA = 0;
        for (let i = 0; i < synthHop; i += corrStep) {
          const a = out[outPos + i];
          energyA += a * a;
        }
        if (energyA > 1e-10) {
          const lo = Math.max(0, idealPos - maxShift);
          const hi = Math.min(maxStart, idealPos + maxShift);
          let bestCorr = -Infinity;
          for (let cand = lo; cand <= hi; cand += lagStep) {
            let num = 0;
            let energyB = 0;
            const srcBase = startIdx + cand;
            for (let i = 0; i < synthHop; i += corrStep) {
              const b = samples[srcBase + i];
              num += out[outPos + i] * b;
              energyB += b * b;
            }
            const corr = num / Math.sqrt(energyA * energyB + 1e-12);
            if (corr > bestCorr) {
              bestCorr = corr;
              bestPos = cand;
            }
          }
        }
      }

      const srcBase = startIdx + bestPos;
      for (let i = 0; i < grainLen; i++) {
        out[outPos + i] += samples[srcBase + i] * win[i];
      }
    }

    let peak = 0;
    for (let i = 0; i < outLen; i++) {
      out[i] *= gain;
      const a = Math.abs(out[i]);
      if (a > peak) peak = a;
    }
    if (peak > 0.95) {
      const scale = 0.95 / peak;
      for (let i = 0; i < outLen; i++) out[i] *= scale;
    }

    if (applyEdgeFades) {
      const fadeLen = Math.min(Math.round(sr * 0.012), Math.floor(outLen * 0.1));
      for (let i = 0; i < fadeLen; i++) {
        const g = 0.5 * (1 - Math.cos((Math.PI * i) / Math.max(1, fadeLen)));
        out[i] *= g;
        out[outLen - 1 - i] *= g;
      }
    }

    return out;
  }

  function buildWsolaBuffer(ac, samples, startIdx, endIdx, targetDurSec, gain) {
    const outSamples = buildWsolaSamples(
      samples,
      startIdx,
      endIdx,
      state.sampleRate,
      targetDurSec,
      gain,
      !state.isLooping
    );
    const buf = ac.createBuffer(1, outSamples.length, state.sampleRate);
    buf.getChannelData(0).set(outSamples);
    return buf;
  }

  async function playRange(startSec, endSec, kind) {
    const activeS = getActiveSamples();
    if (!activeS) return;
    stopPlayback();

    const ac = ensureAudioContext();
    if (ac.state === "suspended") {
      try {
        await ac.resume();
      } catch (_) {}
    }

    const sr = state.sampleRate;
    const clampedStart = clamp(startSec, 0, state.duration);
    const clampedEnd = clamp(endSec, clampedStart + 4 / sr, state.duration);
    const startIdx = Math.floor(clampedStart * sr);
    const endIdx = Math.min(activeS.length, Math.max(startIdx + 4, Math.ceil(clampedEnd * sr)));
    const inDur = (endIdx - startIdx) / sr;

    let buffer;
    let rate;

    if (state.activeLayer === "hills") {
      // Layer 1 plays raw slow air-pressure contour — intentionally no WSOLA/sustain/boost
      rate = 1 / state.slowFactor;
      buffer = buildRawBuffer(ac, activeS, startIdx, endIdx, true, 1.0, 0.015);
      showNotice(
        "Layer 1 plays the slow hills directly — watch the speaker drift gently out and back (nearly silent!).",
        5000
      );
    } else {
      // Measure peak amplitude for silence warning & gentle micro-slice gain
      let peak = 0;
      for (let i = startIdx; i < endIdx; i++) {
        const a = Math.abs(activeS[i]);
        if (a > peak) peak = a;
      }

      let gain = 1.0;
      if (peak < 0.003) {
        showNotice("This section is nearly silent (pause/breath) — pan to a taller wave to hear sound.", 4500);
      } else if (inDur < 0.1 && peak < 0.22) {
        gain = Math.min(3.0, 0.55 / peak);
      }

      const plan = computePlaybackPlan(startIdx / sr, endIdx / sr);
      if (plan.capped) {
        showNotice(`Capped playback to ${MAX_STRETCH_OUT_SEC.toFixed(0)} s to keep the browser responsive.`);
      }

      if (state.mode === "audible") {
        rate = 1.0;
        if (plan.targetDur <= inDur * 1.02) {
          buffer = buildRawBuffer(ac, activeS, startIdx, endIdx, !state.isLooping, gain);
        } else if (inDur < 0.01) {
          buffer = buildSustainedSliceBuffer(ac, activeS, startIdx, endIdx, plan.targetDur, gain);
        } else {
          buffer = buildWsolaBuffer(ac, activeS, startIdx, endIdx, plan.targetDur, gain);
        }
      } else {
        rate = 1 / state.slowFactor;
        const playDurAtRate = inDur / rate;
        if (state.autoExtendShort && playDurAtRate < MIN_AUDIBLE_PLAY_SEC) {
          const rawNeedSec = Math.min(MAX_STRETCH_OUT_SEC * rate, MIN_AUDIBLE_PLAY_SEC * rate);
          buffer = buildSustainedSliceBuffer(ac, activeS, startIdx, endIdx, rawNeedSec, gain);
        } else {
          buffer = buildRawBuffer(ac, activeS, startIdx, endIdx, !state.isLooping, gain);
        }
        if (state.slowFactor >= 4.5 && peak >= 0.003) {
          const estHz = Math.round(250 / state.slowFactor);
          showNotice(
            `Raw wave at ${formatSlowFactor(state.slowFactor)} drops vocal pitch below speaker/hearing range (~${estHz} Hz) — switch to Natural Pitch to hear it slowly.`,
            5500
          );
        }
      }
    }

    const src = ac.createBufferSource();
    src.buffer = buffer;
    src.playbackRate.value = rate;
    src.loop = state.isLooping;
    src.connect(ac.destination);

    state.sourceNode = src;
    state.isPlaying = true;
    state.playKind = kind;
    state.playStartSec = startIdx / sr;
    state.playEndSec = endIdx / sr;
    state.playBufDurSec = buffer.duration;
    state.playRate = rate;
    state.playCtxStart = ac.currentTime;
    state.playheadSec = state.playStartSec;

    src.onended = () => {
      if (state.sourceNode === src && !state.isLooping) {
        stopPlayback();
      }
    };

    src.start(0);
    updatePlayButtons();
    tickPlayhead();
  }

  function tickPlayhead() {
    if (!state.isPlaying || !state.audioCtx) return;
    const elapsedWall = Math.max(0, state.audioCtx.currentTime - state.playCtxStart);
    const elapsedBuf = elapsedWall * state.playRate;
    const bufDur = Math.max(1e-6, state.playBufDurSec);

    let frac;
    if (state.isLooping) {
      frac = (elapsedBuf % bufDur) / bufDur;
    } else {
      frac = clamp(elapsedBuf / bufDur, 0, 1);
      if (elapsedBuf >= bufDur) {
        stopPlayback();
        return;
      }
    }

    state.playheadSec = state.playStartSec + frac * (state.playEndSec - state.playStartSec);
    renderOverview();
    renderMainWave();
    renderCone();
    state.rafId = requestAnimationFrame(tickPlayhead);
  }

  // --- UI Updates ---

  function updatePlayButtons() {
    if (state.isPlaying) {
      playViewBtn.textContent = "Stop";
      playViewBtn.classList.add("playing");
    } else {
      playViewBtn.textContent = "Play View";
      playViewBtn.classList.remove("playing");
    }
    const hasSel = state.selStart !== null && state.selEnd !== null && state.selEnd > state.selStart;
    playSelBtn.disabled = !state.samples || !hasSel;
  }

  function updateUI() {
    const viewSpan = state.viewEnd - state.viewStart;
    const viewSamples = Math.round(viewSpan * state.sampleRate);
    viewReadoutEl.textContent =
      `View: ${formatTime(state.viewStart, viewSpan)} – ${formatTime(state.viewEnd, viewSpan)} ` +
      `(${formatDuration(viewSpan)} · ${viewSamples.toLocaleString()} samples)`;

    if (state.selStart !== null && state.selEnd !== null && state.selEnd > state.selStart) {
      const selDur = state.selEnd - state.selStart;
      const selSamples = Math.max(1, Math.round(selDur * state.sampleRate));
      let extra = "";
      if (state.selInfo && state.selInfo.periodic === true && state.selInfo.freqHz) {
        extra = ` · ~${Math.round(state.selInfo.freqHz)} Hz`;
      } else if (state.selInfo && state.selInfo.periodic === false) {
        extra = " · irregular / consonant-like";
      }
      selReadoutEl.textContent =
        `Selection: ${formatDuration(selDur)} · ${selSamples.toLocaleString()} samples${extra}`;
      clearSelBtn.hidden = false;
    } else {
      selReadoutEl.textContent = "Selection: none";
      clearSelBtn.hidden = true;
    }

    zoomSlider.value = String(spanToSliderVal(viewSpan));
    for (const btn of zoomPresetBtns) {
      const z = parseFloat(btn.dataset.zoom);
      const isMatch = Math.abs(Math.log(viewSpan / z)) < 0.06;
      btn.classList.toggle("active", isMatch);
    }

    speedSlider.value = String(slowFactorToSliderVal(state.slowFactor));
    speedValueEl.textContent = formatSlowFactor(state.slowFactor);
    for (const btn of speedPresetBtns) {
      const f = parseFloat(btn.dataset.slow);
      const isMatch = Math.abs(Math.log(state.slowFactor / f)) < 0.04;
      btn.classList.toggle("active", isMatch);
    }

    for (const btn of modeBtns) {
      btn.classList.toggle("active", btn.dataset.mode === state.mode);
    }

    for (const btn of layerBtns) {
      btn.classList.toggle("active", btn.dataset.layer === state.activeLayer);
    }
    if (layerCaptionEl) {
      layerCaptionEl.textContent = LAYER_CAPTIONS[state.activeLayer] || "";
    }
    showHillsToggle.checked = state.showHillsOverlay;
    showMainWaveToggle.checked = state.showMainWaveOverlay;

    const hasSel = state.selStart !== null && state.selEnd !== null && state.selEnd > state.selStart;
    const planStart = hasSel ? state.selStart : state.viewStart;
    const planEnd = hasSel ? state.selEnd : state.viewEnd;
    const plan = computePlaybackPlan(planStart, planEnd);
    const durText = formatDuration(plan.targetDur);
    if (plan.capped) {
      playDurBadgeEl.textContent = `Plays for ${durText} (capped)`;
    } else if (plan.autoExtended) {
      playDurBadgeEl.textContent = `Plays for ${durText} (auto-stretched)`;
    } else {
      playDurBadgeEl.textContent = `Plays for ${durText}`;
    }

    updatePlayButtons();
  }

  // --- Rendering ---

  function ensureOverviewPeaks(pixelWidth) {
    const s = getActiveSamples();
    if (!s) return null;
    const cols = Math.max(1, Math.floor(pixelWidth));
    const layer = state.activeLayer;
    if (state.overviewPeaks && state.overviewPeaks.cols === cols && state.overviewPeaks.layer === layer) {
      return state.overviewPeaks;
    }
    const n = s.length;
    const mins = new Float32Array(cols);
    const maxs = new Float32Array(cols);
    for (let x = 0; x < cols; x++) {
      const a = Math.floor((x / cols) * n);
      const b = Math.min(n, Math.max(a + 1, Math.floor(((x + 1) / cols) * n)));
      let lo = layer === "hills" ? 0 : 1;
      let hi = layer === "hills" ? 0 : -1;
      for (let i = a; i < b; i++) {
        const v = s[i];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      mins[x] = lo;
      maxs[x] = hi;
    }
    state.overviewPeaks = { cols, layer, mins, maxs };
    return state.overviewPeaks;
  }

  function renderOverview() {
    const { ctx, width, height } = resizeCanvasHiDPI(overviewCanvas);
    ctx.clearRect(0, 0, width, height);

    ctx.fillStyle = "#11161d";
    ctx.fillRect(0, 0, width, height);

    const midY = height * 0.5;
    ctx.strokeStyle = "#232c38";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(width, midY);
    ctx.stroke();

    if (!state.samples || state.duration <= 0) return;

    const peaks = ensureOverviewPeaks(width);
    const amp = height * 0.44;
    if (state.activeLayer === "hills") {
      ctx.fillStyle = "rgba(251, 191, 36, 0.28)";
      ctx.strokeStyle = "#fbbf24";
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.moveTo(0, midY);
      for (let x = 0; x < peaks.cols; x++) {
        ctx.lineTo(x + 0.5, midY - peaks.maxs[x] * amp);
      }
      ctx.lineTo(peaks.cols, midY);
      ctx.closePath();
      ctx.fill();
      ctx.beginPath();
      for (let x = 0; x < peaks.cols; x++) {
        const y = midY - peaks.maxs[x] * amp;
        if (x === 0) ctx.moveTo(x + 0.5, y);
        else ctx.lineTo(x + 0.5, y);
      }
      ctx.stroke();
    } else {
      ctx.strokeStyle = state.activeLayer === "pitch" ? "#9d6bd6" : "#4b7fa3";
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let x = 0; x < peaks.cols; x++) {
        const y1 = midY - peaks.maxs[x] * amp;
        const y2 = midY - peaks.mins[x] * amp;
        ctx.moveTo(x + 0.5, y1);
        ctx.lineTo(x + 0.5, y2);
      }
      ctx.stroke();
    }

    // Selection tint on overview
    if (state.selStart !== null && state.selEnd !== null && state.selEnd > state.selStart) {
      const sx = (state.selStart / state.duration) * width;
      const ex = (state.selEnd / state.duration) * width;
      ctx.fillStyle = "rgba(251, 191, 36, 0.28)";
      ctx.fillRect(sx, 0, Math.max(2, ex - sx), height);
    }

    // Viewport rectangle
    const vx = (state.viewStart / state.duration) * width;
    const vw = Math.max(2, ((state.viewEnd - state.viewStart) / state.duration) * width);
    ctx.fillStyle = "rgba(56, 189, 248, 0.14)";
    ctx.fillRect(vx, 0, vw, height);
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(vx + 0.75, 0.75, Math.max(1, vw - 1.5), height - 1.5);

    // Playhead
    if (state.playheadSec !== null) {
      const px = (state.playheadSec / state.duration) * width;
      ctx.strokeStyle = "#fb7185";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, height);
      ctx.stroke();
    }
  }

  function pickNiceStep(spanSec, targetTicks) {
    const raw = spanSec / Math.max(2, targetTicks);
    const exp = Math.floor(Math.log10(raw));
    const base = Math.pow(10, exp);
    const frac = raw / base;
    if (frac <= 1) return 1 * base;
    if (frac <= 2) return 2 * base;
    if (frac <= 2.5) return 2.5 * base;
    if (frac <= 5) return 5 * base;
    return 10 * base;
  }

  function formatTickLabel(t, step) {
    if (step >= 1) return `${t.toFixed(step >= 1 ? 0 : 1)} s`;
    if (step >= 0.1) return `${t.toFixed(1)} s`;
    if (step >= 0.001) {
      const ms = t * 1000;
      return `${ms.toFixed(step >= 0.01 ? 0 : 1)} ms`;
    }
    return `${(t * 1000).toFixed(2)} ms`;
  }

  function renderMainWave() {
    const { ctx, width, height } = resizeCanvasHiDPI(waveCanvas);
    ctx.clearRect(0, 0, width, height);

    ctx.fillStyle = "#11161d";
    ctx.fillRect(0, 0, width, height);

    // Ruler background
    ctx.fillStyle = "#151c25";
    ctx.fillRect(0, 0, width, RULER_HEIGHT);
    ctx.strokeStyle = "#26303d";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, RULER_HEIGHT + 0.5);
    ctx.lineTo(width, RULER_HEIGHT + 0.5);
    ctx.stroke();

    const plotTop = RULER_HEIGHT;
    const plotH = Math.max(10, height - RULER_HEIGHT);
    const midY = plotTop + plotH * 0.5;
    const amp = plotH * 0.5 - WAVE_PAD_Y;

    const span = Math.max(1e-6, state.viewEnd - state.viewStart);
    const targetTicks = Math.max(4, Math.floor(width / 110));
    const step = pickNiceStep(span, targetTicks);
    const firstTick = Math.ceil(state.viewStart / step) * step;

    ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";

    for (let t = firstTick; t <= state.viewEnd + step * 0.001; t += step) {
      const x = ((t - state.viewStart) / span) * width;
      ctx.strokeStyle = "#1d2530";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x + 0.5, plotTop);
      ctx.lineTo(x + 0.5, height);
      ctx.stroke();

      ctx.strokeStyle = "#3b4757";
      ctx.beginPath();
      ctx.moveTo(x + 0.5, RULER_HEIGHT - 6);
      ctx.lineTo(x + 0.5, RULER_HEIGHT);
      ctx.stroke();

      const label = formatTickLabel(Math.abs(t) < 1e-12 ? 0 : t, step);
      ctx.fillStyle = "#8b98a8";
      const labelX = clamp(x + 4, 2, width - 58);
      ctx.fillText(label, labelX, RULER_HEIGHT * 0.5);
    }

    // Center 0 air-pressure axis
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, midY + 0.5);
    ctx.lineTo(width, midY + 0.5);
    ctx.stroke();

    ctx.fillStyle = "#536275";
    ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';
    ctx.fillText("0", 6, midY - 8);
    ctx.fillText("+1", 6, plotTop + 10);
    ctx.fillText("-1", 6, height - 10);

    if (!state.samples) return;

    // Selection overlay
    if (state.selStart !== null && state.selEnd !== null && state.selEnd > state.selStart) {
      const sx = ((state.selStart - state.viewStart) / span) * width;
      const ex = ((state.selEnd - state.viewStart) / span) * width;
      if (ex >= 0 && sx <= width) {
        const rx = Math.max(0, sx);
        const rw = Math.min(width, ex) - rx;
        ctx.fillStyle = "rgba(251, 191, 36, 0.16)";
        ctx.fillRect(rx, plotTop, Math.max(1, rw), plotH);

        ctx.strokeStyle = "#fbbf24";
        ctx.lineWidth = 1.5;
        if (sx >= -1 && sx <= width + 1) {
          ctx.beginPath();
          ctx.moveTo(sx, plotTop);
          ctx.lineTo(sx, height);
          ctx.stroke();
        }
        if (ex >= -1 && ex <= width + 1) {
          ctx.beginPath();
          ctx.moveTo(ex, plotTop);
          ctx.lineTo(ex, height);
          ctx.stroke();
        }
      }
    }

    // Waveform drawing
    const s = getActiveSamples();
    const sr = state.sampleRate;
    const startSampleFloat = state.viewStart * sr;
    const endSampleFloat = state.viewEnd * sr;
    const visibleSamples = endSampleFloat - startSampleFloat;
    const samplesPerPixel = visibleSamples / Math.max(1, width);
    const waveColor =
      state.activeLayer === "hills"
        ? "#fbbf24"
        : state.activeLayer === "pitch"
        ? "#c084fc"
        : "#38bdf8";

    // Optional Layer 2 (Main Wave) ghost curve behind Layers 3–4
    if (
      state.showMainWaveOverlay &&
      state.layers &&
      state.layers.pitch &&
      (state.activeLayer === "vowels" || state.activeLayer === "full")
    ) {
      const p = state.layers.pitch;
      ctx.save();
      if (samplesPerPixel > 3.0) {
        ctx.strokeStyle = "rgba(192, 132, 252, 0.35)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        const cols = Math.floor(width);
        for (let x = 0; x < cols; x++) {
          const i0 = Math.max(0, Math.floor(startSampleFloat + (x / width) * visibleSamples));
          const i1 = Math.min(
            p.length,
            Math.max(i0 + 1, Math.floor(startSampleFloat + ((x + 1) / width) * visibleSamples))
          );
          if (i0 >= p.length) break;
          let lo = p[i0], hi = p[i0];
          for (let i = i0 + 1; i < i1; i++) {
            const v = p[i];
            if (v < lo) lo = v;
            if (v > hi) hi = v;
          }
          ctx.moveTo(x + 0.5, midY - hi * amp);
          ctx.lineTo(x + 0.5, midY - lo * amp);
        }
        ctx.stroke();
      } else {
        const i0 = Math.max(0, Math.floor(startSampleFloat) - 1);
        const i1 = Math.min(p.length - 1, Math.ceil(endSampleFloat) + 1);
        ctx.strokeStyle = "rgba(192, 132, 252, 0.82)";
        ctx.lineWidth = 1.75;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        for (let i = i0; i <= i1; i++) {
          const x = ((i / sr - state.viewStart) / span) * width;
          const y = midY - p[i] * amp;
          if (i === i0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
      ctx.restore();
    }

    if (state.activeLayer === "hills") {
      // Draw smooth hills & breath valleys filled upward from the 0 axis
      const cols = Math.floor(width);
      ctx.fillStyle = "rgba(251, 191, 36, 0.22)";
      ctx.strokeStyle = "#fbbf24";
      ctx.lineWidth = 2.25;
      ctx.beginPath();
      ctx.moveTo(0, midY);
      for (let x = 0; x <= cols; x++) {
        const idx = clamp(Math.floor(startSampleFloat + (x / width) * visibleSamples), 0, s.length - 1);
        ctx.lineTo(x, midY - s[idx] * amp);
      }
      ctx.lineTo(cols, midY);
      ctx.closePath();
      ctx.fill();

      ctx.beginPath();
      for (let x = 0; x <= cols; x++) {
        const idx = clamp(Math.floor(startSampleFloat + (x / width) * visibleSamples), 0, s.length - 1);
        const y = midY - s[idx] * amp;
        if (x === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    } else if (samplesPerPixel > 1.5) {
      // Exact min/max envelope per pixel — no peak aliasing
      ctx.strokeStyle = waveColor;
      ctx.lineWidth = 1;
      ctx.beginPath();
      const cols = Math.floor(width);
      for (let x = 0; x < cols; x++) {
        const i0 = Math.max(0, Math.floor(startSampleFloat + (x / width) * visibleSamples));
        const i1 = Math.min(
          s.length,
          Math.max(i0 + 1, Math.floor(startSampleFloat + ((x + 1) / width) * visibleSamples))
        );
        if (i0 >= s.length) break;
        let lo = s[i0];
        let hi = s[i0];
        for (let i = i0 + 1; i < i1; i++) {
          const v = s[i];
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
        const y1 = midY - hi * amp;
        const y2 = midY - lo * amp;
        ctx.moveTo(x + 0.5, y1);
        ctx.lineTo(x + 0.5, Math.abs(y2 - y1) < 1 ? y1 + 1 : y2);
      }
      ctx.stroke();
    } else {
      // Connected polyline through every exact sample point
      const i0 = Math.max(0, Math.floor(startSampleFloat) - 1);
      const i1 = Math.min(s.length - 1, Math.ceil(endSampleFloat) + 1);
      ctx.strokeStyle = waveColor;
      ctx.lineWidth = 1.85;
      ctx.lineJoin = "round";
      ctx.beginPath();
      for (let i = i0; i <= i1; i++) {
        const t = i / sr;
        const x = ((t - state.viewStart) / span) * width;
        const y = midY - s[i] * amp;
        if (i === i0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      // Individual sample dots when zoomed deeply
      if (visibleSamples <= MAX_SAMPLE_DOTS) {
        const dotR = visibleSamples <= 90 ? 3.0 : 2.1;
        ctx.fillStyle = state.activeLayer === "pitch" ? "#f3e8ff" : "#e0f2fe";
        const d0 = Math.max(0, Math.floor(startSampleFloat));
        const d1 = Math.min(s.length - 1, Math.ceil(endSampleFloat));
        for (let i = d0; i <= d1; i++) {
          const t = i / sr;
          const x = ((t - state.viewStart) / span) * width;
          const y = midY - s[i] * amp;
          ctx.beginPath();
          ctx.arc(x, y, dotR, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // Optional amber Hills Outline overlay on top of Layers 2–4
    if (state.showHillsOverlay && state.layers && state.layers.hills && state.activeLayer !== "hills") {
      const h = state.layers.hills;
      const cols = Math.floor(width);
      ctx.save();
      ctx.strokeStyle = "rgba(251, 191, 36, 0.9)";
      ctx.lineWidth = 1.65;
      ctx.beginPath();
      for (let x = 0; x <= cols; x++) {
        const idx = clamp(Math.floor(startSampleFloat + (x / width) * visibleSamples), 0, h.length - 1);
        const y = midY - h[idx] * amp;
        if (x === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      ctx.strokeStyle = "rgba(251, 191, 36, 0.42)";
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      for (let x = 0; x <= cols; x++) {
        const idx = clamp(Math.floor(startSampleFloat + (x / width) * visibleSamples), 0, h.length - 1);
        const y = midY + h[idx] * amp;
        if (x === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    }

    // Hover guide when not playing
    if (!state.isPlaying && state.hoverSec !== null && state.hoverSec >= state.viewStart && state.hoverSec <= state.viewEnd) {
      const hx = ((state.hoverSec - state.viewStart) / span) * width;
      const hIdx = clamp(Math.round(state.hoverSec * sr), 0, s.length - 1);
      const hy = midY - s[hIdx] * amp;
      ctx.save();
      ctx.strokeStyle = "rgba(226, 232, 240, 0.35)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(hx, plotTop);
      ctx.lineTo(hx, height);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#f8fafc";
      ctx.beginPath();
      ctx.arc(hx, hy, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // Playhead
    if (state.playheadSec !== null) {
      const px = ((state.playheadSec - state.viewStart) / span) * width;
      if (px >= -1 && px <= width + 1) {
        ctx.strokeStyle = "#fb7185";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(px, plotTop);
        ctx.lineTo(px, height);
        ctx.stroke();
      }
    }
  }

  function renderCone() {
    if (!coneCanvas) return;
    const { ctx, width, height } = resizeCanvasHiDPI(coneCanvas);
    ctx.clearRect(0, 0, width, height);

    const activeS = getActiveSamples();
    let sampleTime = null;
    if (state.playheadSec !== null) sampleTime = state.playheadSec;
    else if (state.hoverSec !== null) sampleTime = state.hoverSec;
    else if (state.selStart !== null && state.selEnd !== null) sampleTime = (state.selStart + state.selEnd) * 0.5;
    else sampleTime = (state.viewStart + state.viewEnd) * 0.5;

    let val = 0;
    let f0 = 0;
    let idx = 0;
    if (activeS && activeS.length > 0 && sampleTime !== null) {
      idx = clamp(Math.round(sampleTime * state.sampleRate), 0, activeS.length - 1);
      val = clamp(activeS[idx], -1, 1);
      if (state.f0Frames && state.f0Hop > 0) {
        const frame = clamp(
          Math.floor((idx - state.f0WinLen * 0.5) / state.f0Hop),
          0,
          state.f0Frames.length - 1
        );
        f0 = state.f0Frames[frame] || 0;
      }
    }

    const cx = width * 0.5;
    const midY = height * 0.5;
    const maxTravel = Math.max(18, height * 0.31);
    const dispY = midY - val * maxTravel; // +val pushes UP, -val pulls DOWN

    // Background guide track
    ctx.strokeStyle = "#1e2733";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(10, midY - maxTravel);
    ctx.lineTo(width - 10, midY - maxTravel);
    ctx.moveTo(10, midY + maxTravel);
    ctx.lineTo(width - 10, midY + maxTravel);
    ctx.stroke();

    // Rest axis
    ctx.strokeStyle = "#334155";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(8, midY);
    ctx.lineTo(width - 8, midY);
    ctx.stroke();
    ctx.setLineDash([]);

    // Labels for Push / Pull / Rest
    ctx.font = '9.5px ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';
    ctx.textAlign = "center";
    ctx.fillStyle = "#64748b";
    ctx.fillText("+ PUSH", cx, 10);
    ctx.fillText("− PULL", cx, height - 6);

    // Subtle displacement bar from rest to cone
    const barColor =
      state.activeLayer === "hills"
        ? "rgba(251, 191, 36, 0.28)"
        : val >= 0
        ? "rgba(56, 189, 248, 0.28)"
        : "rgba(251, 113, 133, 0.26)";
    ctx.fillStyle = barColor;
    const barTop = Math.min(midY, dispY);
    const barH = Math.abs(dispY - midY);
    ctx.fillRect(cx - 22, barTop, 44, Math.max(1, barH));

    // Air-pressure pulse arcs when pushed/pulled
    const mag = Math.abs(val);
    if (mag > 0.04) {
      const dir = val > 0 ? -1 : 1;
      const strokeRgb =
        state.activeLayer === "hills"
          ? "251, 191, 36"
          : val > 0
          ? "56, 189, 248"
          : "251, 113, 133";
      for (let k = 1; k <= 2; k++) {
        const arcY = dispY + dir * (10 + k * 9 * mag);
        const arcW = 14 + k * 7;
        ctx.strokeStyle = `rgba(${strokeRgb}, ${(0.55 - k * 0.16) * Math.min(1, mag * 1.4)})`;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(cx - arcW, arcY);
        ctx.quadraticCurveTo(cx, arcY + dir * 5, cx + arcW, arcY);
        ctx.stroke();
      }
    }

    // Speaker frame / piston base
    const rimW = Math.min(44, width * 0.4);
    ctx.strokeStyle = "#475569";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(cx - rimW, midY);
    ctx.lineTo(cx - rimW + 10, midY);
    ctx.moveTo(cx + rimW - 10, midY);
    ctx.lineTo(cx + rimW, midY);
    ctx.stroke();

    // Moving diaphragm cone
    const coneColor =
      state.activeLayer === "hills"
        ? "#fbbf24"
        : state.activeLayer === "pitch"
        ? "#c084fc"
        : val >= -0.02
        ? "#38bdf8"
        : "#fb7185";

    ctx.strokeStyle = coneColor;
    ctx.lineWidth = 2.6;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(cx - rimW + 6, midY);
    ctx.lineTo(cx - 12, dispY);
    ctx.lineTo(cx + 12, dispY);
    ctx.lineTo(cx + rimW - 6, midY);
    ctx.stroke();

    // Center dust cap dot
    ctx.fillStyle = coneColor;
    ctx.beginPath();
    ctx.arc(cx, dispY, 4.5, 0, Math.PI * 2);
    ctx.fill();

    // Update live text readouts
    if (conePressureEl) {
      if (Math.abs(val) < 0.02) {
        conePressureEl.textContent = "Rest 0.00";
        conePressureEl.style.color = "#cbd5e1";
      } else if (val > 0) {
        conePressureEl.textContent = `Push +${val.toFixed(2)}`;
        conePressureEl.style.color = state.activeLayer === "hills" ? "#fde68a" : "#7dd3fc";
      } else {
        conePressureEl.textContent = `Pull ${val.toFixed(2)}`;
        conePressureEl.style.color = "#fda4af";
      }
    }
    if (coneMotionEl) {
      if (state.activeLayer === "hills") {
        coneMotionEl.textContent = "Slow drift (silent)";
      } else if (f0 > 0) {
        coneMotionEl.textContent = `~${Math.round(f0)} Hz buzz`;
      } else if (Math.abs(val) < 0.02) {
        coneMotionEl.textContent = "Quiet / rest";
      } else {
        coneMotionEl.textContent = "Irregular burst";
      }
    }
  }

  function renderAll() {
    renderOverview();
    renderMainWave();
    renderCone();
  }

  // --- Pointer Interactions ---

  function canvasXToTime(canvas, clientX) {
    const rect = canvas.getBoundingClientRect();
    const frac = clamp((clientX - rect.left) / Math.max(1, rect.width), 0, 1);
    return state.viewStart + frac * (state.viewEnd - state.viewStart);
  }

  let dragMode = null; // "select" | "pan"
  let dragStartX = 0;
  let dragStartTime = 0;
  let panStartViewStart = 0;
  let panStartViewEnd = 0;

  waveCanvas.addEventListener("pointerdown", (e) => {
    if (!state.samples) return;
    waveCanvas.setPointerCapture(e.pointerId);
    dragStartX = e.clientX;
    if (e.shiftKey || e.button === 1) {
      dragMode = "pan";
      panStartViewStart = state.viewStart;
      panStartViewEnd = state.viewEnd;
      waveCanvas.style.cursor = "grabbing";
    } else {
      dragMode = "select";
      dragStartTime = canvasXToTime(waveCanvas, e.clientX);
    }
  });

  waveCanvas.addEventListener("pointermove", (e) => {
    if (!state.samples) return;
    state.hoverSec = canvasXToTime(waveCanvas, e.clientX);
    if (!dragMode) {
      renderMainWave();
      renderCone();
      return;
    }
    const rect = waveCanvas.getBoundingClientRect();
    if (dragMode === "pan") {
      const dx = e.clientX - dragStartX;
      const dt = -(dx / Math.max(1, rect.width)) * (panStartViewEnd - panStartViewStart);
      setView(panStartViewStart + dt, panStartViewEnd + dt);
    } else if (dragMode === "select") {
      if (Math.abs(e.clientX - dragStartX) >= 4) {
        const curTime = canvasXToTime(waveCanvas, e.clientX);
        state.selStart = Math.min(dragStartTime, curTime);
        state.selEnd = Math.max(dragStartTime, curTime);
        state.selInfo = null;
        updateUI();
        renderAll();
      }
    }
  });

  waveCanvas.addEventListener("pointerleave", () => {
    state.hoverSec = null;
    if (!dragMode) {
      renderMainWave();
      renderCone();
    }
  });

  function finishWaveDrag(e) {
    if (!dragMode) return;
    if (dragMode === "select") {
      if (Math.abs(e.clientX - dragStartX) < 4) {
        // Plain click — ignore tiny accidental drag
      } else if (state.selStart !== null && state.selEnd !== null && state.selEnd > state.selStart) {
        state.selInfo = analyzeSelection(state.selStart, state.selEnd);
        updateUI();
        renderAll();
      }
    }
    dragMode = null;
    waveCanvas.style.cursor = "crosshair";
  }

  waveCanvas.addEventListener("pointerup", finishWaveDrag);
  waveCanvas.addEventListener("pointercancel", finishWaveDrag);

  waveCanvas.addEventListener("dblclick", (e) => {
    if (!state.samples) return;
    const t = canvasXToTime(waveCanvas, e.clientX);
    selectSingleWaveAt(t, true);
  });

  waveCanvas.addEventListener(
    "wheel",
    (e) => {
      if (!state.samples) return;
      e.preventDefault();
      const anchor = canvasXToTime(waveCanvas, e.clientX);
      const span = state.viewEnd - state.viewStart;
      const factor = Math.exp(clamp(e.deltaY, -300, 300) * 0.0022);
      zoomToSpan(span * factor, anchor);
    },
    { passive: false }
  );

  // Overview drag/click to move viewport
  let overviewDragging = false;

  function moveViewportFromOverview(clientX) {
    if (!state.samples || state.duration <= 0) return;
    const rect = overviewCanvas.getBoundingClientRect();
    const frac = clamp((clientX - rect.left) / Math.max(1, rect.width), 0, 1);
    const center = frac * state.duration;
    const span = state.viewEnd - state.viewStart;
    setView(center - span * 0.5, center + span * 0.5);
  }

  overviewCanvas.addEventListener("pointerdown", (e) => {
    if (!state.samples) return;
    overviewDragging = true;
    overviewCanvas.setPointerCapture(e.pointerId);
    moveViewportFromOverview(e.clientX);
  });

  overviewCanvas.addEventListener("pointermove", (e) => {
    if (!overviewDragging) return;
    moveViewportFromOverview(e.clientX);
  });

  overviewCanvas.addEventListener("pointerup", () => {
    overviewDragging = false;
  });
  overviewCanvas.addEventListener("pointercancel", () => {
    overviewDragging = false;
  });

  // --- Controls Wiring ---

  audioFileInput.addEventListener("change", async () => {
    const file = audioFileInput.files && audioFileInput.files[0];
    if (!file) return;
    try {
      const buf = await file.arrayBuffer();
      await loadAudioFromArrayBuffer(buf, file.name);
      showNotice(`Loaded ${file.name}`);
    } catch (err) {
      showNotice(`Failed to decode audio: ${err.message}`, 4500);
    }
    audioFileInput.value = "";
  });

  clearSelBtn.addEventListener("click", () => {
    state.selStart = null;
    state.selEnd = null;
    state.selInfo = null;
    updateUI();
    renderAll();
  });

  for (const btn of zoomPresetBtns) {
    btn.addEventListener("click", () => {
      if (!state.samples) return;
      const target = parseFloat(btn.dataset.zoom);
      const anchor =
        state.selStart !== null && state.selEnd !== null
          ? (state.selStart + state.selEnd) * 0.5
          : (state.viewStart + state.viewEnd) * 0.5;
      zoomToSpan(target, anchor);
    });
  }

  zoomSlider.addEventListener("input", () => {
    if (!state.samples) return;
    const span = sliderValToSpan(Number(zoomSlider.value));
    zoomToSpan(span, (state.viewStart + state.viewEnd) * 0.5);
  });

  zoomInBtn.addEventListener("click", () => {
    if (!state.samples) return;
    zoomToSpan((state.viewEnd - state.viewStart) * 0.55);
  });

  zoomOutBtn.addEventListener("click", () => {
    if (!state.samples) return;
    zoomToSpan((state.viewEnd - state.viewStart) / 0.55);
  });

  panLeftBtn.addEventListener("click", () => {
    if (!state.samples) return;
    const span = state.viewEnd - state.viewStart;
    const shift = span * 0.25;
    setView(state.viewStart - shift, state.viewEnd - shift);
  });

  panRightBtn.addEventListener("click", () => {
    if (!state.samples) return;
    const span = state.viewEnd - state.viewStart;
    const shift = span * 0.25;
    setView(state.viewStart + shift, state.viewEnd + shift);
  });

  playViewBtn.addEventListener("click", () => {
    if (state.isPlaying) {
      stopPlayback();
    } else {
      playRange(state.viewStart, state.viewEnd, "view");
    }
  });

  playSelBtn.addEventListener("click", () => {
    if (state.selStart !== null && state.selEnd !== null && state.selEnd > state.selStart) {
      playRange(state.selStart, state.selEnd, "selection");
    }
  });

  playFullBtn.addEventListener("click", () => {
    playRange(0, state.duration, "full");
  });

  loopToggle.addEventListener("change", () => {
    state.isLooping = loopToggle.checked;
    if (state.sourceNode) {
      state.sourceNode.loop = state.isLooping;
    }
  });

  autoExtendToggle.addEventListener("change", () => {
    state.autoExtendShort = autoExtendToggle.checked;
    updateUI();
  });

  selectWaveBtn.addEventListener("click", () => {
    if (!state.samples) return;
    const targetSec =
      state.selStart !== null && state.selEnd !== null
        ? (state.selStart + state.selEnd) * 0.5
        : (state.viewStart + state.viewEnd) * 0.5;
    selectSingleWaveAt(targetSec, true);
  });

  prevWaveBtn.addEventListener("click", () => stepWave(-1));
  nextWaveBtn.addEventListener("click", () => stepWave(1));

  function setSlowFactor(val, rebuildAudible = true) {
    state.slowFactor = clamp(Number(val), 1.0, MAX_SLOW_FACTOR);
    updateUI();
    if (state.isPlaying && state.mode === "raw" && state.sourceNode) {
      const newRate = 1 / state.slowFactor;
      const now = state.audioCtx.currentTime;
      const oldRate = state.playRate;
      const elapsedBuf = Math.max(0, now - state.playCtxStart) * oldRate;
      state.playCtxStart = now - elapsedBuf / newRate;
      state.playRate = newRate;
      state.sourceNode.playbackRate.value = newRate;
    } else if (state.isPlaying && state.mode === "audible" && rebuildAudible) {
      playRange(state.playStartSec, state.playEndSec, state.playKind);
    }
  }

  for (const btn of speedPresetBtns) {
    btn.addEventListener("click", () => setSlowFactor(parseFloat(btn.dataset.slow), true));
  }

  speedSlider.addEventListener("input", () => {
    setSlowFactor(sliderValToSlowFactor(parseFloat(speedSlider.value)), false);
  });

  speedSlider.addEventListener("change", () => {
    setSlowFactor(sliderValToSlowFactor(parseFloat(speedSlider.value)), true);
  });

  for (const btn of modeBtns) {
    btn.addEventListener("click", () => {
      state.mode = btn.dataset.mode;
      updateUI();
      if (state.isPlaying) {
        playRange(state.playStartSec, state.playEndSec, state.playKind);
      }
    });
  }

  for (const btn of layerBtns) {
    btn.addEventListener("click", () => {
      const nextLayer = btn.dataset.layer;
      if (!nextLayer || nextLayer === state.activeLayer) return;
      state.activeLayer = nextLayer;
      state.overviewPeaks = null;
      updateUI();
      renderAll();
      if (state.isPlaying) {
        playRange(state.playStartSec, state.playEndSec, state.playKind);
      }
    });
  }

  showHillsToggle.addEventListener("change", () => {
    state.showHillsOverlay = showHillsToggle.checked;
    renderMainWave();
  });

  showMainWaveToggle.addEventListener("change", () => {
    state.showMainWaveOverlay = showMainWaveToggle.checked;
    renderMainWave();
  });

  // Keyboard shortcuts
  window.addEventListener("keydown", (e) => {
    if (!state.samples) return;
    const tag = e.target && e.target.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;

    if (e.code === "Space") {
      e.preventDefault();
      if (state.isPlaying) {
        stopPlayback();
      } else if (state.selStart !== null && state.selEnd !== null && state.selEnd > state.selStart) {
        playRange(state.selStart, state.selEnd, "selection");
      } else {
        playRange(state.viewStart, state.viewEnd, "view");
      }
    } else if (e.key === "s" || e.key === "S") {
      if (state.selStart !== null && state.selEnd !== null && state.selEnd > state.selStart) {
        e.preventDefault();
        playRange(state.selStart, state.selEnd, "selection");
      }
    } else if (e.key === "l" || e.key === "L") {
      e.preventDefault();
      loopToggle.checked = !loopToggle.checked;
      state.isLooping = loopToggle.checked;
      if (state.sourceNode) state.sourceNode.loop = state.isLooping;
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      const span = state.viewEnd - state.viewStart;
      setView(state.viewStart - span * 0.2, state.viewEnd - span * 0.2);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      const span = state.viewEnd - state.viewStart;
      setView(state.viewStart + span * 0.2, state.viewEnd + span * 0.2);
    } else if (e.key === "+" || e.key === "=") {
      e.preventDefault();
      zoomToSpan((state.viewEnd - state.viewStart) * 0.65);
    } else if (e.key === "-" || e.key === "_") {
      e.preventDefault();
      zoomToSpan((state.viewEnd - state.viewStart) / 0.65);
    }
  });

  window.addEventListener("resize", () => renderAll());

  // Initial draw & load
  updateUI();
  renderAll();
  loadDefaultClip();
})();
