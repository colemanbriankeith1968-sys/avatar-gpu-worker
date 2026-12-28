/* Single-canvas double-buffered idle loop.
 *
 * Two hidden <video> elements hold the same idle clip. The visible surface is
 * one <canvas>. Frames are copied with requestVideoFrameCallback, so the
 * element the user sees never seeks and never swaps a hardware video layer.
 * Near the end of the active copy, the other copy is started from 0 while
 * still hidden, and drawing switches to it. Handoff to a talking stream is an
 * 80-120 ms crossfade on the canvas. If the talking stream is not ready
 * within 1500 ms, the idle loop keeps playing.
 */
(function () {
  const canvas = document.getElementById("stage");
  const ctx = canvas.getContext("2d", { alpha: false });
  const idleA = document.getElementById("idleA");
  const idleB = document.getElementById("idleB");
  const talk = document.getElementById("talk");
  const logEl = document.getElementById("log");

  const CROSSFADE_MS = 100; // within 80-120 ms
  const COLD_START_FALLBACK_MS = 1500;
  const PREROLL_S = 0.18;

  let active = idleA;
  let standby = idleB;
  let talking = false;
  let talkAlpha = 0;
  let talkStartedAt = 0;
  let fallback = false;
  let lastLuma = null;
  let flashes = [];
  let wraps = 0;
  let framesDrawn = 0;
  let running = false;

  function log(msg, cls) {
    logEl.textContent = msg;
    logEl.className = cls || "";
  }

  function meanLuma() {
    const w = 48, h = 64;
    const tmp = meanLuma.canvas || (meanLuma.canvas = document.createElement("canvas"));
    tmp.width = w; tmp.height = h;
    const tctx = tmp.getContext("2d", { willReadFrequently: true });
    tctx.drawImage(canvas, 0, 0, w, h);
    const data = tctx.getImageData(0, 0, w, h).data;
    let sum = 0;
    for (let i = 0; i < data.length; i += 4) {
      sum += 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2];
    }
    return sum / (w * h);
  }

  function detectFlash(nearWrap) {
    const luma = meanLuma();
    if (lastLuma !== null) {
      const delta = Math.abs(luma - lastLuma);
      // A wrap flash is a sudden full-frame luma jump, often toward black.
      if (nearWrap && (delta > 28 || luma < 8)) {
        flashes.push({ t: performance.now(), delta: +delta.toFixed(2), luma: +luma.toFixed(2), wraps });
      }
    }
    lastLuma = luma;
  }

  function drawVideo(video, alpha) {
    if (video.readyState < 2) return;
    ctx.globalAlpha = alpha;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    ctx.globalAlpha = 1;
  }

  function schedule(video) {
    if (!video.requestVideoFrameCallback) {
      requestAnimationFrame(() => onFrame(video));
      return;
    }
    video.requestVideoFrameCallback(() => onFrame(video));
  }

  function onFrame(video) {
    if (!running || video !== active) return;
    const duration = video.duration || 0;
    const remaining = duration - video.currentTime;
    const nearWrap = duration > 0 && (remaining < 0.12 || video.currentTime < 0.08);

    if (duration > 0 && remaining <= PREROLL_S && standby.paused) {
      // Prepare the hidden standby from the start. It is not visible, so its seek cannot flash.
      try { standby.currentTime = 0; } catch (e) {}
      standby.play().catch(() => {});
    }

    if (duration > 0 && remaining <= 0.04 && !standby.paused && standby.readyState >= 2) {
      const prev = active;
      active = standby;
      standby = prev;
      wraps += 1;
      standby.pause();
      schedule(active);
    }

    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    drawVideo(active, talking ? 1 - talkAlpha : 1);

    if (talking) {
      const elapsed = performance.now() - talkStartedAt;
      talkAlpha = Math.min(1, elapsed / CROSSFADE_MS);
      if (talk.readyState >= 2) drawVideo(talk, talkAlpha);
    } else if (talkAlpha > 0) {
      talkAlpha = Math.max(0, talkAlpha - 16 / CROSSFADE_MS);
      if (talk.readyState >= 2 && talkAlpha > 0) drawVideo(talk, talkAlpha);
    }

    framesDrawn += 1;
    detectFlash(nearWrap);
    schedule(active);
    renderStatus();
  }

  function renderStatus() {
    const flashLine = flashes.length === 0
      ? "wrap flashes detected: 0"
      : "wrap flashes detected: " + flashes.length;
    log(
      [
        "frames drawn: " + framesDrawn,
        "loop wraps: " + wraps,
        flashLine,
        "talking: " + talking + (fallback ? " (cold-start fallback, idle continues)" : ""),
        "crossfade: " + CROSSFADE_MS + " ms",
      ].join("\n"),
      flashes.length ? "bad" : "ok"
    );
  }

  function bindFile(input, videos) {
    input.addEventListener("change", () => {
      const file = input.files && input.files[0];
      if (!file) return;
      const url = URL.createObjectURL(file);
      videos.forEach((v) => { v.src = url; v.load(); });
    });
  }

  bindFile(document.getElementById("idleFile"), [idleA, idleB]);
  bindFile(document.getElementById("talkFile"), [talk]);

  document.getElementById("start").addEventListener("click", async () => {
    if (!idleA.src) { log("Choose an idle loop first."); return; }
    running = true;
    flashes = [];
    wraps = 0;
    framesDrawn = 0;
    active = idleA;
    standby = idleB;
    idleB.pause();
    idleA.currentTime = 0;
    await idleA.play();
    schedule(active);
  });

  function beginTalk(simulateCold) {
    fallback = false;
    const requestedAt = performance.now();
    const ready = () => talk.src && talk.readyState >= 2 && !simulateCold;
    const tick = () => {
      const waited = performance.now() - requestedAt;
      if (ready()) {
        talking = true;
        talkStartedAt = performance.now();
        talk.currentTime = 0;
        talk.play().catch(() => {});
        return;
      }
      if (waited >= COLD_START_FALLBACK_MS) {
        // Keep the client idle loop. Do not blank the canvas.
        fallback = true;
        talking = false;
        return;
      }
      setTimeout(tick, 50);
    };
    tick();
  }

  document.getElementById("speak").addEventListener("click", () => beginTalk(false));
  document.getElementById("cold").addEventListener("click", () => beginTalk(true));

  window.canvasIdleLoop = {
    get flashes() { return flashes.slice(); },
    get wraps() { return wraps; },
  };
})();
