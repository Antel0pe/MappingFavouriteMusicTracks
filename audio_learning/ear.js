(() => {
  "use strict";

  const MIN_FREQ_HZ = 20;
  const MAX_FREQ_HZ = 20000;
  const NUM_POINTS = 220; // linear points along the straight membrane line

  const state = {
    clipName: "vocal_10s.wav",
    sampleRate: 44100,
    duration: 0,
    samples: null, // Float32Array mono
    audioBuffer: null,
    overviewPeaks: null,

    // Playback state
    audioCtx: null,
    sourceNode: null,
    isPlaying: false,
    isLooping: true,
    playOffsetSec: 0,
    playCtxStart: 0,
    lastSampleIdx: 0,
    rafId: null,

    // Spring-resonator bank (one damped spring per point along the membrane)
    freqs: new Float64Array(NUM_POINTS),
    a1: new Float64Array(NUM_POINTS), // 2 * r * cos(w)
    a2: new Float64Array(NUM_POINTS), // r * r
    gain: new Float64Array(NUM_POINTS), // exact unity-peak-gain input scale
    y1: new Float64Array(NUM_POINTS), // previous displacement
    y2: new Float64Array(NUM_POINTS), // two samples ago displacement
    env: new Float64Array(NUM_POINTS), // smoothed vibration amplitude
    phase: new Float64Array(NUM_POINTS), // visual oscillation phase
    activeMask: new Uint8Array(NUM_POINTS), // 1 if resonator freq < Nyquist

    // Human hearing threshold per frequency (amplitude required for a human to hear it)
    humanThreshold: new Float64Array(NUM_POINTS),
    hoverIdx: null,
  };

  // DOM
  const clipMetaEl = document.getElementById("clipMeta");
  const audioFileInput = document.getElementById("audioFileInput");
  const overviewCanvas = document.getElementById("earOverviewCanvas");
  const membraneCanvas = document.getElementById("membraneCanvas");
  const playBtn = document.getElementById("playBtn");
  const restartBtn = document.getElementById("restartBtn");
  const loopToggle = document.getElementById("loopToggle");
  const timeReadoutEl = document.getElementById("timeReadout");
  const heardReadoutEl = document.getElementById("heardReadout");
  const hoverReadoutEl = document.getElementById("hoverReadout");

  function ensureAudioContext() {
    if (!state.audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      state.audioCtx = new AC();
    }
    return state.audioCtx;
  }

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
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

  // --- Simulated Spring Resonator Bank (No FFT) ---
  // Each point i along the line is a tiny damped spring tuned to freqs[i].
  // At every audio sample x[n], the wave pushes every spring:
  //   y[n] = a1 * y[n-1] - a2 * y[n-2] + gain * x[n]
  // If x[n] pushes in sync with the spring's natural frequency, it resonates and swings wide.

  // Human absolute threshold of hearing in quiet (Terhardt approximation of ISO 226),
  // converted to linear amplitude assuming normal comfortable listening (~62 dB SPL at full scale).
  // Humans are most sensitive around 2–5 kHz, and much less sensitive at very low (<100 Hz)
  // and very high (>14 kHz) frequencies.
  function humanHearingThresholdAmp(freqHz) {
    const fKhz = Math.max(0.02, freqHz / 1000);
    const tqDbSpl =
      3.64 * Math.pow(fKhz, -0.8) -
      6.5 * Math.exp(-0.6 * Math.pow(fKhz - 3.3, 2)) +
      0.001 * Math.pow(fKhz, 4);
    const listeningRefDbSpl = 62;
    return Math.pow(10, (tqDbSpl - listeningRefDbSpl) / 20);
  }

  function initSprings(sampleRate) {
    const nyquistLimit = sampleRate * 0.485;
    const freqRatio = MAX_FREQ_HZ / MIN_FREQ_HZ;
    for (let i = 0; i < NUM_POINTS; i++) {
      const t = i / (NUM_POINTS - 1);
      // Equal-ratio (logarithmic) spacing like the real cochlea: every octave gets equal length
      const f = MIN_FREQ_HZ * Math.pow(freqRatio, t);
      state.freqs[i] = f;
      state.humanThreshold[i] = humanHearingThresholdAmp(f);
      state.y1[i] = 0;
      state.y2[i] = 0;
      state.env[i] = 0;
      state.phase[i] = i * 0.7;

      if (f >= nyquistLimit) {
        state.activeMask[i] = 0;
        state.a1[i] = 0;
        state.a2[i] = 0;
        state.gain[i] = 0;
        continue;
      }

      state.activeMask[i] = 1;
      // Constant-Q (proportional) bandwidth like cochlear tuning: sharp enough to separate harmonics
      const bandwidthHz = Math.max(10, f * 0.065);
      const w = (2 * Math.PI * f) / sampleRate;
      const r = Math.exp((-Math.PI * bandwidthHz) / sampleRate);

      state.a1[i] = 2 * r * Math.cos(w);
      state.a2[i] = r * r;
      // Exact input scale so a unit sine wave at frequency f gives steady-state amplitude 1.0
      state.gain[i] = (1 - r) * Math.sqrt(1 - 2 * r * Math.cos(2 * w) + r * r);
    }
  }

  function resetSprings() {
    state.y1.fill(0);
    state.y2.fill(0);
    state.env.fill(0);
  }

  function stepSpringsRange(startIdx, endIdx) {
    const samples = state.samples;
    if (!samples) return;
    const total = samples.length;
    const s0 = clamp(startIdx, 0, total);
    const s1 = clamp(endIdx, 0, total);
    const count = s1 - s0;
    if (count <= 0) return;

    // Cap catch-up if tab was backgrounded so we never freeze the UI
    const maxStep = Math.round(state.sampleRate * 0.08);
    const runStart = count > maxStep ? s1 - maxStep : s0;

    const a1 = state.a1;
    const a2 = state.a2;
    const gain = state.gain;
    const y1Arr = state.y1;
    const y2Arr = state.y2;
    const envArr = state.env;
    const active = state.activeMask;

    for (let i = 0; i < NUM_POINTS; i++) {
      if (!active[i]) {
        envArr[i] *= 0.85;
        continue;
      }
      const c1 = a1[i];
      const c2 = a2[i];
      const g = gain[i];
      let y1 = y1Arr[i];
      let y2 = y2Arr[i];
      let peak = 0;

      for (let n = runStart; n < s1; n++) {
        const y0 = c1 * y1 - c2 * y2 + g * samples[n];
        y2 = y1;
        y1 = y0;
        const a = y0 < 0 ? -y0 : y0;
        if (a > peak) peak = a;
      }

      y1Arr[i] = y1;
      y2Arr[i] = y2;
      // Fast attack, smooth decay so vibrations read clearly to the eye
      envArr[i] = peak > envArr[i] ? envArr[i] * 0.25 + peak * 0.75 : envArr[i] * 0.82 + peak * 0.18;
    }
  }

  function decaySpringsIdle() {
    let any = false;
    for (let i = 0; i < NUM_POINTS; i++) {
      state.env[i] *= 0.84;
      if (state.env[i] < 1e-4) state.env[i] = 0;
      else any = true;
    }
    return any;
  }

  // --- Audio Loading & Playback ---

  async function loadAudioFromArrayBuffer(arrayBuffer, name) {
    stopPlayback(true);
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

    state.clipName = name;
    state.sampleRate = decoded.sampleRate;
    state.samples = mono;
    state.audioBuffer = decoded;
    state.duration = len / decoded.sampleRate;
    state.overviewPeaks = null;
    state.playOffsetSec = 0;
    state.lastSampleIdx = 0;

    initSprings(decoded.sampleRate);

    clipMetaEl.textContent = `${name} · ${state.duration.toFixed(2)} s · ${state.sampleRate.toLocaleString()} Hz`;
    playBtn.disabled = false;
    restartBtn.disabled = false;
    updateTimeReadout(0);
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
    }
  }

  function getCurrentTimeSec() {
    if (!state.isPlaying || !state.audioCtx || !state.duration) {
      return state.playOffsetSec;
    }
    const elapsed = state.audioCtx.currentTime - state.playCtxStart;
    const t = state.playOffsetSec + elapsed;
    if (state.isLooping) {
      return ((t % state.duration) + state.duration) % state.duration;
    }
    return clamp(t, 0, state.duration);
  }

  function startPlayback(fromSec = state.playOffsetSec) {
    if (!state.audioBuffer) return;
    stopSourceOnly();

    const ac = ensureAudioContext();
    if (ac.state === "suspended") ac.resume();

    const offset = clamp(fromSec, 0, Math.max(0, state.duration - 0.005));
    const src = ac.createBufferSource();
    src.buffer = state.audioBuffer;
    src.loop = state.isLooping;
    src.connect(ac.destination);

    state.sourceNode = src;
    state.isPlaying = true;
    state.playOffsetSec = offset;
    state.playCtxStart = ac.currentTime;
    state.lastSampleIdx = Math.floor(offset * state.sampleRate);

    src.onended = () => {
      if (state.sourceNode === src && !state.isLooping) {
        state.isPlaying = false;
        state.sourceNode = null;
        state.playOffsetSec = 0;
        playBtn.textContent = "Play";
        playBtn.classList.remove("playing");
        updateTimeReadout(0);
      }
    };

    src.start(0, offset);
    playBtn.textContent = "Pause";
    playBtn.classList.add("playing");
    scheduleFrame();
  }

  function stopSourceOnly() {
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
  }

  function pausePlayback() {
    if (!state.isPlaying) return;
    state.playOffsetSec = getCurrentTimeSec();
    stopSourceOnly();
    state.isPlaying = false;
    playBtn.textContent = "Play";
    playBtn.classList.remove("playing");
    scheduleFrame();
  }

  function stopPlayback(resetPos = false) {
    stopSourceOnly();
    state.isPlaying = false;
    if (resetPos) {
      state.playOffsetSec = 0;
      state.lastSampleIdx = 0;
      resetSprings();
    }
    playBtn.textContent = "Play";
    playBtn.classList.remove("playing");
    renderAll();
  }

  function scheduleFrame() {
    if (state.rafId !== null) return;
    state.rafId = requestAnimationFrame(tick);
  }

  function tick() {
    state.rafId = null;

    if (state.isPlaying && state.samples) {
      const curSec = getCurrentTimeSec();
      const curIdx = clamp(Math.floor(curSec * state.sampleRate), 0, state.samples.length);

      if (curIdx >= state.lastSampleIdx) {
        stepSpringsRange(state.lastSampleIdx, curIdx);
      } else {
        // Looped around end of clip
        stepSpringsRange(state.lastSampleIdx, state.samples.length);
        stepSpringsRange(0, curIdx);
      }
      state.lastSampleIdx = curIdx;

      // Advance visual oscillation phases so higher frequencies visibly buzz faster
      for (let i = 0; i < NUM_POINTS; i++) {
        const t = i / (NUM_POINTS - 1);
        state.phase[i] += 0.35 + t * 1.65;
      }

      updateTimeReadout(curSec);
      renderAll();
      scheduleFrame();
    } else {
      const stillMoving = decaySpringsIdle();
      for (let i = 0; i < NUM_POINTS; i++) {
        const t = i / (NUM_POINTS - 1);
        state.phase[i] += 0.35 + t * 1.65;
      }
      renderAll();
      if (stillMoving) scheduleFrame();
    }
  }

  // --- Rendering ---

  function updateTimeReadout(sec) {
    timeReadoutEl.textContent = `${sec.toFixed(2)} s / ${state.duration.toFixed(2)} s`;
  }

  function formatFreq(hz) {
    if (hz >= 1000) {
      const k = hz / 1000;
      return Number.isInteger(k) ? `${k} kHz` : `${k.toFixed(1)} kHz`;
    }
    return `${Math.round(hz)} Hz`;
  }

  function renderOverview() {
    const { ctx, width, height } = resizeCanvasHiDPI(overviewCanvas);
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#12171f";
    ctx.fillRect(0, 0, width, height);

    const midY = height * 0.5;
    ctx.strokeStyle = "#243040";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(width, midY);
    ctx.stroke();

    if (!state.samples || width <= 0) return;

    const wPx = Math.max(1, Math.floor(width));
    if (!state.overviewPeaks || state.overviewPeaks.width !== wPx) {
      const mins = new Float32Array(wPx);
      const maxs = new Float32Array(wPx);
      const n = state.samples.length;
      for (let x = 0; x < wPx; x++) {
        const i0 = Math.floor((x / wPx) * n);
        const i1 = Math.max(i0 + 1, Math.floor(((x + 1) / wPx) * n));
        let lo = 0;
        let hi = 0;
        for (let i = i0; i < i1; i++) {
          const v = state.samples[i];
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
        mins[x] = lo;
        maxs[x] = hi;
      }
      state.overviewPeaks = { width: wPx, mins, maxs };
    }

    const { mins, maxs } = state.overviewPeaks;
    const amp = height * 0.42;
    ctx.strokeStyle = "#4b627d";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = 0; x < wPx; x++) {
      const y1 = midY - maxs[x] * amp;
      const y2 = midY - mins[x] * amp;
      ctx.moveTo(x + 0.5, y1);
      ctx.lineTo(x + 0.5, y2);
    }
    ctx.stroke();

    // Playhead
    if (state.duration > 0) {
      const curSec = getCurrentTimeSec();
      const px = (curSec / state.duration) * width;
      ctx.strokeStyle = "#fb7185";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, height);
      ctx.stroke();
    }
  }

  function renderMembrane() {
    const { ctx, width, height } = resizeCanvasHiDPI(membraneCanvas);
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#10151c";
    ctx.fillRect(0, 0, width, height);

    const padX = 28;
    const plotW = Math.max(10, width - padX * 2);
    const axisBottom = 34;
    const centerY = (height - axisBottom) * 0.52;
    const maxDispPx = Math.max(24, (height - axisBottom) * 0.42);

    // Map vibration amplitude -> vertical pixels
    const visualGain = 3.2;
    const ampToPx = (a) => Math.min(maxDispPx, a * visualGain * maxDispPx);

    // Subtle vertical frequency grid lines (ratio / log scale: 20 Hz .. 20k)
    const ticks = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000];
    const logSpan = Math.log(MAX_FREQ_HZ / MIN_FREQ_HZ);
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";

    for (const hz of ticks) {
      const frac = Math.log(hz / MIN_FREQ_HZ) / logSpan;
      const x = padX + frac * plotW;

      ctx.strokeStyle = "#1b2330";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, 10);
      ctx.lineTo(x, height - axisBottom);
      ctx.stroke();

      ctx.fillStyle = "#8b98a8";
      const label = hz === 20 ? "20 Hz" : hz >= 1000 ? `${hz / 1000}k` : String(hz);
      ctx.fillText(label, x, height - axisBottom + 8);
    }

    // Compute x, displaced y, and heard state for every point along the membrane
    const xs = new Float32Array(NUM_POINTS);
    const ys = new Float32Array(NUM_POINTS);
    const envPx = new Float32Array(NUM_POINTS);
    const heard = new Uint8Array(NUM_POINTS);

    let heardCount = 0;
    let minHeardHz = Infinity;
    let maxHeardHz = 0;
    let peakHz = 0;
    let peakEnv = 0;

    for (let i = 0; i < NUM_POINTS; i++) {
      const frac = i / (NUM_POINTS - 1);
      xs[i] = padX + frac * plotW;
      const e = state.env[i];
      const px = ampToPx(e);
      envPx[i] = px;
      ys[i] = centerY + Math.sin(state.phase[i]) * px;

      if (e >= state.humanThreshold[i]) {
        heard[i] = 1;
        heardCount++;
        const f = state.freqs[i];
        if (f < minHeardHz) minHeardHz = f;
        if (f > maxHeardHz) maxHeardHz = f;
      }
      if (e > peakEnv) {
        peakEnv = e;
        peakHz = state.freqs[i];
      }
    }

    // Human hearing threshold dashed curve (+threshold and -threshold around center)
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "rgba(56, 189, 248, 0.25)";
    ctx.lineWidth = 1;
    for (const sign of [-1, 1]) {
      ctx.beginPath();
      for (let i = 0; i < NUM_POINTS; i++) {
        const ty = centerY + sign * ampToPx(state.humanThreshold[i]);
        if (i === 0) ctx.moveTo(xs[i], ty);
        else ctx.lineTo(xs[i], ty);
      }
      ctx.stroke();
    }
    ctx.restore();

    ctx.fillStyle = "rgba(125, 211, 252, 0.55)";
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText("human hearing threshold", padX + plotW * 0.5, centerY - ampToPx(state.humanThreshold[Math.floor(NUM_POINTS / 2)]) - 6);

    // Soft vibration envelope band behind the vibrating membrane line
    for (let i = 0; i < NUM_POINTS - 1; i++) {
      if (envPx[i] < 0.6 && envPx[i + 1] < 0.6) continue;
      const isBlue = heard[i] || heard[i + 1];
      ctx.fillStyle = isBlue ? "rgba(56, 189, 248, 0.20)" : "rgba(148, 163, 184, 0.12)";
      ctx.beginPath();
      ctx.moveTo(xs[i], centerY - envPx[i]);
      ctx.lineTo(xs[i + 1], centerY - envPx[i + 1]);
      ctx.lineTo(xs[i + 1], centerY + envPx[i + 1]);
      ctx.lineTo(xs[i], centerY + envPx[i]);
      ctx.closePath();
      ctx.fill();
    }

    // Draw the membrane line itself, segment-by-segment:
    // grey when below hearing threshold, bright blue when vibrating beyond threshold
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    for (let i = 0; i < NUM_POINTS - 1; i++) {
      const isBlue = heard[i] || heard[i + 1];
      ctx.strokeStyle = isBlue ? "#38bdf8" : "#64748b";
      ctx.lineWidth = isBlue ? 3.2 : 2.2;
      ctx.beginPath();
      ctx.moveTo(xs[i], ys[i]);
      ctx.lineTo(xs[i + 1], ys[i + 1]);
      ctx.stroke();
    }

    // Hover crosshair + marker
    if (state.hoverIdx !== null && state.hoverIdx >= 0 && state.hoverIdx < NUM_POINTS) {
      const idx = state.hoverIdx;
      const hx = xs[idx];
      const hy = ys[idx];
      const isBlue = heard[idx] === 1;

      ctx.strokeStyle = "rgba(255, 255, 255, 0.2)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hx, 10);
      ctx.lineTo(hx, height - axisBottom);
      ctx.stroke();

      ctx.fillStyle = isBlue ? "#38bdf8" : "#cbd5e1";
      ctx.beginPath();
      ctx.arc(hx, hy, 4.5, 0, Math.PI * 2);
      ctx.fill();

      const statusText = isBlue ? "HEARD (blue)" : "below threshold (grey)";
      hoverReadoutEl.textContent = `${formatFreq(state.freqs[idx])} · vibration ${state.env[idx].toFixed(3)} · ${statusText}`;
    } else {
      hoverReadoutEl.textContent = "Hover line to inspect a frequency";
    }

    // Update top readout
    if (heardCount > 0) {
      heardReadoutEl.textContent = `Heard: ${formatFreq(minHeardHz)} – ${formatFreq(maxHeardHz)} · strongest ${formatFreq(peakHz)}`;
    } else if (state.isPlaying) {
      heardReadoutEl.textContent = "Heard: none (all below threshold)";
    } else {
      heardReadoutEl.textContent = "Heard: press Play to vibrate the membrane";
    }
  }

  function renderAll() {
    renderOverview();
    renderMembrane();
  }

  // --- Events ---

  playBtn.addEventListener("click", () => {
    if (state.isPlaying) pausePlayback();
    else startPlayback(state.playOffsetSec);
  });

  restartBtn.addEventListener("click", () => {
    resetSprings();
    state.playOffsetSec = 0;
    state.lastSampleIdx = 0;
    if (state.isPlaying) {
      startPlayback(0);
    } else {
      updateTimeReadout(0);
      renderAll();
    }
  });

  loopToggle.addEventListener("change", () => {
    state.isLooping = loopToggle.checked;
    if (state.sourceNode) {
      state.sourceNode.loop = state.isLooping;
    }
  });

  overviewCanvas.addEventListener("pointerdown", (e) => {
    if (!state.duration) return;
    const rect = overviewCanvas.getBoundingClientRect();
    const frac = clamp((e.clientX - rect.left) / Math.max(1, rect.width), 0, 1);
    const targetSec = frac * state.duration;
    resetSprings();
    state.playOffsetSec = targetSec;
    state.lastSampleIdx = Math.floor(targetSec * state.sampleRate);
    updateTimeReadout(targetSec);
    if (state.isPlaying) {
      startPlayback(targetSec);
    } else {
      renderAll();
    }
  });

  membraneCanvas.addEventListener("pointermove", (e) => {
    const rect = membraneCanvas.getBoundingClientRect();
    const padX = 28;
    const plotW = Math.max(10, rect.width - padX * 2);
    const frac = clamp((e.clientX - rect.left - padX) / plotW, 0, 1);
    state.hoverIdx = Math.round(frac * (NUM_POINTS - 1));
    if (!state.isPlaying) renderMembrane();
  });

  membraneCanvas.addEventListener("pointerleave", () => {
    state.hoverIdx = null;
    if (!state.isPlaying) renderMembrane();
  });

  audioFileInput.addEventListener("change", async () => {
    const file = audioFileInput.files && audioFileInput.files[0];
    if (!file) return;
    try {
      const buf = await file.arrayBuffer();
      await loadAudioFromArrayBuffer(buf, file.name);
    } catch (err) {
      clipMetaEl.textContent = `Could not decode ${file.name}`;
    }
    audioFileInput.value = "";
  });

  window.addEventListener("keydown", (e) => {
    if (e.code === "Space" && e.target.tagName !== "INPUT" && e.target.tagName !== "BUTTON") {
      e.preventDefault();
      if (!state.audioBuffer) return;
      if (state.isPlaying) pausePlayback();
      else startPlayback(state.playOffsetSec);
    }
  });

  window.addEventListener("resize", () => {
    state.overviewPeaks = null;
    renderAll();
  });

  // Init
  initSprings(state.sampleRate);
  renderAll();
  loadDefaultClip();
})();
