(() => {
  'use strict';

  const motionMQ = window.matchMedia('(prefers-reduced-motion: reduce)');
  const osThemeMQ = window.matchMedia('(prefers-color-scheme: light)');
  const $ = (s, root = document) => root.querySelector(s);
  const $$ = (s, root = document) => Array.from(root.querySelectorAll(s));
  const esc = (s) =>
    String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({
      '&': '&amp;',
      '<': '&lt;',
      '>': '&gt;',
      '"': '&quot;',
      "'": '&#39;',
    }[c]));

  const isLightTheme = () => document.documentElement.getAttribute('data-theme') === 'light';

  /* -------------------------------------------------------------------------
   * Theme toggle (persisted, respects OS preference if unset)
   * ---------------------------------------------------------------------- */
  const MOON_PATH = '<path d="M20.8 14.5A9.3 9.3 0 0 1 9.5 3.2a9.3 9.3 0 1 0 11.3 11.3Z"/>';
  const SUN_PATH =
    '<circle cx="12" cy="12" r="4.1"/><path d="M12 1v3m0 16v3M1 12h3m16 0h3M4 4l2.3 2.3m11.4 11.4L20 20M4 20l2.3-2.3M17.7 6.3 20 4"/>';

  function syncThemeButton() {
    const btn = $('#btnTheme');
    const icon = $('#themeIcon');
    if (!btn || !icon) return;
    const light = isLightTheme();
    btn.setAttribute('aria-label', light ? 'Switch to dark theme' : 'Switch to light theme');
    icon.innerHTML = light ? MOON_PATH : SUN_PATH;
  }

  function applyTheme(theme, persist = false) {
    document.documentElement.setAttribute('data-theme', theme);
    if (persist) {
      try {
        localStorage.setItem('sandrune_theme', theme);
      } catch (_) {}
    }
    syncThemeButton();
    renderAllArt(true);
  }

  const btnTheme = $('#btnTheme');
  if (btnTheme) {
    btnTheme.addEventListener('click', () => {
      applyTheme(isLightTheme() ? 'dark' : 'light', true);
    });
  }

  if (osThemeMQ && osThemeMQ.addEventListener) {
    osThemeMQ.addEventListener('change', () => {
      let saved = null;
      try {
        saved = localStorage.getItem('sandrune_theme');
      } catch (_) {}
      if (saved !== 'light' && saved !== 'dark') {
        applyTheme(osThemeMQ.matches ? 'light' : 'dark', false);
      }
    });
  }

  /* -------------------------------------------------------------------------
   * Copy button with Clipboard API + fallback + polite live announcement
   * ---------------------------------------------------------------------- */
  const copyLive = $('#copyLive');
  async function copyText(text, btn) {
    let ok = false;
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
        ok = true;
      }
    } catch (_) {}
    if (!ok) {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      try {
        ok = document.execCommand('copy');
      } catch (_) {}
      ta.remove();
    }
    if (btn) {
      if (!btn.dataset.origLabel) btn.dataset.origLabel = btn.textContent;
      if (btn._copyTimer) clearTimeout(btn._copyTimer);
      btn.classList.toggle('copied', ok);
      btn.textContent = ok ? 'Copied' : 'Failed';
      btn._copyTimer = setTimeout(() => {
        btn.classList.remove('copied');
        btn.textContent = btn.dataset.origLabel;
        btn._copyTimer = null;
      }, 1600);
    }
    if (copyLive) {
      copyLive.textContent = ok ? 'Command copied to clipboard.' : 'Copy failed. Select and copy the command manually.';
    }
  }

  document.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-copy]');
    if (!btn) return;
    copyText(btn.dataset.copy, btn);
  });

  /* -------------------------------------------------------------------------
   * Accessible ARIA tablist helper with keyboard arrow navigation
   * ---------------------------------------------------------------------- */
  function initTablist(tablistEl, onSelect) {
    if (!tablistEl) return null;
    const tabs = $$('[role="tab"]', tablistEl);
    function activate(target, focusTab = false) {
      tabs.forEach((t) => {
        const selected = t === target;
        t.setAttribute('aria-selected', selected ? 'true' : 'false');
        t.setAttribute('tabindex', selected ? '0' : '-1');
        const panelId = t.getAttribute('aria-controls');
        if (panelId && panelId !== 'benchViewport') {
          const panel = document.getElementById(panelId);
          if (panel) panel.hidden = !selected;
        }
      });
      if (focusTab) target.focus();
      if (onSelect) onSelect(target);
    }
    tablistEl.addEventListener('click', (e) => {
      const tab = e.target.closest('[role="tab"]');
      if (tab && tablistEl.contains(tab)) activate(tab, false);
    });
    tablistEl.addEventListener('keydown', (e) => {
      const idx = tabs.indexOf(e.target);
      if (idx === -1) return;
      let next = -1;
      if (e.key === 'ArrowRight') next = (idx + 1) % tabs.length;
      else if (e.key === 'ArrowLeft') next = (idx - 1 + tabs.length) % tabs.length;
      else if (e.key === 'Home') next = 0;
      else if (e.key === 'End') next = tabs.length - 1;
      if (next !== -1) {
        e.preventDefault();
        activate(tabs[next], true);
      }
    });
    return { activate, tabs };
  }

  // OS detection for install tablist
  function detectOsTab() {
    const uaData = navigator.userAgentData && navigator.userAgentData.platform ? navigator.userAgentData.platform : '';
    const plat = (uaData || navigator.platform || navigator.userAgent || '').toLowerCase();
    if (plat.includes('win')) return 'windows';
    if (plat.includes('mac') || plat.includes('darwin')) return 'macos';
    return 'linux';
  }

  const installTablist = $('[data-tabgroup="install"]');
  const installCtrl = initTablist(installTablist);
  if (installCtrl) {
    const detected = detectOsTab();
    const match = installCtrl.tabs.find((t) => t.dataset.os === detected);
    if (match) installCtrl.activate(match, false);
  }

  /* -------------------------------------------------------------------------
   * Chladni 9,000-grain Sand-on-Wafer Physics (identical to ui_assets/index.html)
   * ---------------------------------------------------------------------- */
  const curM = 3;
  const curN = 7;
  let paused = false;
  let elapsed = 0;
  let bgTime = 0;
  let bgLastDraw = -1;
  let rafId = 0;
  let lastNow = performance.now();

  const chladni = (u, v, m, n) =>
    Math.cos(m * Math.PI * u) * Math.cos(n * Math.PI * v) -
    Math.cos(n * Math.PI * u) * Math.cos(m * Math.PI * v);

  const N_SAND = 9000;
  const su = new Float32Array(N_SAND);
  const sv = new Float32Array(N_SAND);
  const sTone = new Float32Array(N_SAND);
  let rng = 0x9E3779B9;
  const fastRnd = () => {
    rng ^= rng << 13;
    rng ^= rng >>> 17;
    rng ^= rng << 5;
    return ((rng >>> 0) / 4294967296) - 0.5;
  };
  for (let i = 0; i < N_SAND; i++) {
    su[i] = fastRnd() * 1.96;
    sv[i] = fastRnd() * 1.96;
    sTone[i] = fastRnd() + 0.5;
  }

  function stepChladniSand(m, n, dt) {
    const PI = Math.PI;
    const mp = m * PI;
    const np = n * PI;
    const freqScale = Math.sqrt((m * m + n * n) / 34.0);
    const settle = Math.min(0.24, dt * 5.4);
    const damp = Math.max(0, 1 - elapsed / 6);

    for (let i = 0; i < N_SAND; i++) {
      let u = su[i];
      let v = sv[i];
      const cmU = Math.cos(mp * u), smU = Math.sin(mp * u);
      const cnU = Math.cos(np * u), snU = Math.sin(np * u);
      const cmV = Math.cos(mp * v), smV = Math.sin(mp * v);
      const cnV = Math.cos(np * v), snV = Math.sin(np * v);

      const z = cmU * cnV - cnU * cmV;
      const a = Math.abs(z);
      const gU = -mp * smU * cnV + np * snU * cmV;
      const gV = -np * cmU * snV + mp * cnU * smV;
      const g2 = gU * gU + gV * gV + 0.55;

      const corr = -(z / g2) * settle * (0.45 + Math.min(1.0, a * 2.2));
      const vib = a * 0.044 * freqScale * damp;
      u += gU * corr + fastRnd() * vib;
      v += gV * corr + fastRnd() * vib;

      if (u < -0.985) u = -0.985 + Math.abs(fastRnd()) * 0.03;
      else if (u > 0.985) u = 0.985 - Math.abs(fastRnd()) * 0.03;
      if (v < -0.985) v = -0.985 + Math.abs(fastRnd()) * 0.03;
      else if (v > 0.985) v = 0.985 - Math.abs(fastRnd()) * 0.03;

      su[i] = u;
      sv[i] = v;
    }
  }

  function settlePlate(steps = 48) {
    for (let k = 0; k < steps; k++) stepChladniSand(curM, curN, 0.035);
  }

  // Pre-settle cold frame so nodal ridges are crisp at frame 0 (and immediately static under reduced motion)
  settlePlate(motionMQ.matches ? 56 : 24);

  const plateBufs = {};
  function renderPhysicalChladni(key, size, lightPlate, tintRgb, grainCount) {
    let rec = plateBufs[key];
    if (!rec || rec.size !== size) {
      const off = document.createElement('canvas');
      off.width = size;
      off.height = size;
      const octx = off.getContext('2d');
      rec = { off, octx, img: octx.createImageData(size, size), acc: new Float32Array(size * size), size };
      plateBufs[key] = rec;
    }
    const acc = rec.acc;
    const d = rec.img.data;
    acc.fill(0);

    const half = (size - 2) * 0.5;
    const nUse = Math.min(N_SAND, grainCount);
    for (let i = 0; i < nUse; i++) {
      const fx = (su[i] + 1) * half + 0.5;
      const fy = (sv[i] + 1) * half + 0.5;
      const ix = fx | 0;
      const iy = fy | 0;
      if (ix < 0 || iy < 0 || ix >= size - 1 || iy >= size - 1) continue;
      const tx = fx - ix;
      const ty = fy - iy;
      const w00 = (1 - tx) * (1 - ty);
      const w10 = tx * (1 - ty);
      const w01 = (1 - tx) * ty;
      const w11 = tx * ty;
      const idx = iy * size + ix;
      const mass = 0.72 + sTone[i] * 0.55;
      acc[idx] += w00 * mass;
      acc[idx + 1] += w10 * mass;
      acc[idx + size] += w01 * mass;
      acc[idx + size + 1] += w11 * mass;
    }

    const normScale = size > 150 ? (lightPlate ? 0.66 : 0.56) : (lightPlate ? 0.44 : 0.36);
    for (let py = 0; py < size; py++) {
      const row = py * size;
      for (let px = 0; px < size; px++) {
        const idx = row + px;
        const grid = px % 16 === 0 || py % 16 === 0 ? 1 : 0;
        const major = px % 48 === 0 || py % 48 === 0 ? 1 : 0;
        const raw = acc[idx] * normScale;
        const dens = raw > 0.01 ? 1.0 - Math.exp(-raw * 1.45) : 0.0;
        const dxG = (px + 1 < size ? acc[idx + 1] : 0) - (px > 0 ? acc[idx - 1] : 0);
        const dyG = (py + 1 < size ? acc[idx + size] : 0) - (py > 0 ? acc[idx - size] : 0);
        const lit = Math.max(0.55, Math.min(1.38, 0.96 - (dxG + dyG) * 0.16));

        let r, g, b;
        if (lightPlate) {
          // Sunlit Travertine Ceramic Wafer Plate (#FAF3E4) with dark iron-oxide magnetite/copper sand
          r = 250 - grid * 10 - major * 16;
          g = 244 - grid * 12 - major * 20;
          b = 230 - grid * 15 - major * 24;
          if (dens > 0.02) {
            const core = Math.max(0, (dens - 0.55) * 2.0);
            const sr = Math.min(255, Math.max(84, tintRgb[0] * (1 - core * 0.52) * lit));
            const sg = Math.min(255, Math.max(42, tintRgb[1] * (1 - core * 0.52) * lit));
            const sb = Math.min(255, Math.max(20, tintRgb[2] * (1 - core * 0.45) * lit));
            r = r * (1 - dens) + sr * dens;
            g = g * (1 - dens) + sg * dens;
            b = b * (1 - dens) + sb * dens;
          }
        } else {
          // Obsidian Basalt Silicon Wafer (#090807) with golden quartz sand
          r = 9 + grid * 11 + major * 26;
          g = 8 + grid * 9 + major * 22;
          b = 7 + grid * 7 + major * 18;
          if (dens > 0.02) {
            const crest = Math.max(0, (dens - 0.45) * 1.9);
            const sr = Math.min(255, (tintRgb[0] + 72 * crest) * lit);
            const sg = Math.min(255, (tintRgb[1] + 98 * crest) * lit);
            const sb = Math.min(255, (tintRgb[2] + 108 * crest) * lit);
            r = r * (1 - dens) + sr * dens;
            g = g * (1 - dens) + sg * dens;
            b = b * (1 - dens) + sb * dens;
          }
        }
        const o = idx * 4;
        d[o] = r;
        d[o + 1] = g;
        d[o + 2] = b;
        d[o + 3] = 255;
      }
    }
    rec.octx.putImageData(rec.img, 0, 0);
    return rec.off;
  }

  function drawManhattanTrace(ctx, x0, y0, x1, y1, elbowX, col, pulseCol, phase) {
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(elbowX, y0);
    ctx.lineTo(elbowX + Math.sign(x1 - elbowX) * Math.abs(y1 - y0), y1);
    ctx.lineTo(x1, y1);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(x1, y1, 2.0, 0, Math.PI * 2);
    ctx.fillStyle = col;
    ctx.fill();

    if (!motionMQ.matches && !paused) {
      const u = ((phase % 1) + 1) % 1;
      const alpha = Math.sin(u * Math.PI);
      const px = x0 + (elbowX - x0) * u;
      ctx.save();
      ctx.globalAlpha = 0.85 * alpha;
      ctx.fillStyle = pulseCol;
      ctx.fillRect(px - 4, y0 - 1.1, 8, 2.2);
      ctx.restore();
    }
  }

  function plateStateText() {
    if (motionMQ.matches) return 'STATIC';
    if (paused) return 'PAUSED';
    return elapsed >= 6 ? 'SETTLED' : 'SETTLING';
  }

  function syncPlateControls() {
    const bp = $('#btnPause');
    const st = $('#plateState');
    const stateTxt = plateStateText();
    if (st) st.textContent = stateTxt;
    if (!bp) return;
    if (motionMQ.matches) {
      bp.disabled = true;
      bp.textContent = 'Static';
      bp.setAttribute('aria-pressed', 'true');
      bp.setAttribute('aria-label', 'Chladni sand animation stopped due to reduced motion preference');
    } else {
      bp.disabled = false;
      bp.textContent = paused ? 'Resume' : 'Pause';
      bp.setAttribute('aria-pressed', paused ? 'true' : 'false');
      bp.setAttribute('aria-label', paused ? 'Resume Chladni sand animation' : 'Pause Chladni sand animation');
    }
  }

  function drawHero(heroCv, t) {
    const hctx = heroCv.getContext('2d');
    const light = isLightTheme();
    const W = heroCv.width;
    const H = heroCv.height;

    const bg = hctx.createLinearGradient(0, 0, 0, H);
    if (light) {
      bg.addColorStop(0, '#FCF8EE');
      bg.addColorStop(0.58, '#F2E7D2');
      bg.addColorStop(1, '#E2CCA6');
    } else {
      bg.addColorStop(0, '#090807');
      bg.addColorStop(0.58, '#14110E');
      bg.addColorStop(1, '#160D08');
    }
    hctx.fillStyle = bg;
    hctx.fillRect(0, 0, W, H);

    const drift = motionMQ.matches ? 0 : t * 0.12;
    const dune = (baseY, amp, freq, ph, cTop, cBot, crest) => {
      hctx.beginPath();
      hctx.moveTo(0, H);
      for (let x = 0; x <= W; x += 3) {
        const u = x / W;
        const r = Math.sin(u * Math.PI * freq + ph + drift * 0.06);
        const y = baseY - Math.sign(r) * Math.pow(Math.abs(r), 0.78) * amp;
        hctx.lineTo(x, y);
      }
      hctx.lineTo(W, H);
      hctx.closePath();
      const g = hctx.createLinearGradient(0, baseY - amp, 0, H);
      g.addColorStop(0, cTop);
      g.addColorStop(1, cBot);
      hctx.fillStyle = g;
      hctx.fill();
      hctx.strokeStyle = crest;
      hctx.lineWidth = 1.25;
      hctx.stroke();
    };

    if (light) {
      dune(152, 26, 2.1, 0.35, '#E9CA97', '#D6B17B', 'rgba(255,253,245,0.88)');
      dune(186, 21, 2.6, 1.95, '#D49A5E', '#B8773D', 'rgba(255,248,234,0.92)');
      dune(218, 15, 3.0, 3.7, '#B56B36', '#8C481D', 'rgba(255,244,220,0.95)');
    } else {
      dune(152, 26, 2.1, 0.35, '#2B180D', '#090708', 'rgba(242,203,120,0.42)');
      dune(186, 21, 2.6, 1.95, '#4F2812', '#0C0706', 'rgba(227,139,72,0.74)');
      dune(218, 15, 3.0, 3.7, '#743B18', '#090605', 'rgba(255,242,204,0.86)');
    }

    const dieS = 204;
    const dieX = Math.round(W * 0.67 - dieS / 2);
    const dieY = Math.round((H - dieS) / 2);

    for (let i = 0; i < 12; i++) {
      const py = dieY + 17 + i * 15.4;
      const isCyan = i % 3 === 0;
      const col = light
        ? (isCyan ? 'rgba(13,95,103,0.42)' : 'rgba(154,70,23,0.32)')
        : (isCyan ? 'rgba(95,211,216,0.36)' : 'rgba(227,139,72,0.28)');
      const pCol = light ? (isCyan ? '#0D5F67' : '#9A4617') : (isCyan ? '#5FD3D8' : '#FFF2CC');
      const lenL = 48 + ((i * 31) % 72);
      const dyOff = i % 2 === 0 ? -6 : 6;
      drawManhattanTrace(hctx, dieX - 7, py, dieX - 7 - lenL, py + dyOff, dieX - 7 - lenL * 0.55, col, pCol, t * 0.16 + i * 0.19);
      const lenR = W - (dieX + dieS + 18) - ((i * 23) % 36);
      drawManhattanTrace(hctx, dieX + dieS + 7, py, dieX + dieS + 7 + lenR, py - dyOff, dieX + dieS + 7 + lenR * 0.58, col, pCol, t * 0.14 + i * 0.27);
    }

    // Left etched reticle readout block (clean contrast in both themes)
    const rx = 20;
    const ry = 22;
    const rw = 276;
    const rh = 136;
    hctx.fillStyle = light ? 'rgba(251,247,239,0.96)' : 'rgba(9,8,7,0.92)';
    hctx.fillRect(rx, ry, rw, rh);
    hctx.strokeStyle = light ? '#8E7D63' : '#50463D';
    hctx.lineWidth = 1;
    hctx.strokeRect(rx + 0.5, ry + 0.5, rw - 1, rh - 1);

    const eg = hctx.createLinearGradient(rx, ry, rx + rw, ry);
    if (light) {
      eg.addColorStop(0, '#9A4617');
      eg.addColorStop(0.55, '#C47A36');
      eg.addColorStop(1, '#0D5F67');
    } else {
      eg.addColorStop(0, '#E38B48');
      eg.addColorStop(0.5, '#FFF2CC');
      eg.addColorStop(1, '#5FD3D8');
    }
    hctx.fillStyle = eg;
    hctx.fillRect(rx, ry, rw, 2.5);

    hctx.font = '700 12px ui-monospace, Menlo, Consolas, monospace';
    hctx.fillStyle = light ? '#0D5F67' : '#5FD3D8';
    hctx.fillText('+', rx - 4, ry + 5);
    hctx.fillText('+', rx + rw - 4, ry + 5);
    hctx.fillText('+', rx - 4, ry + rh + 4);
    hctx.fillText('+', rx + rw - 4, ry + rh + 4);

    hctx.fillText('[ SILICON / WAFER PLATE ]', rx + 14, ry + 26);

    hctx.font = '700 32px ui-monospace, Menlo, Consolas, monospace';
    hctx.fillStyle = light ? '#191612' : '#F5EFE4';
    hctx.fillText('SiO2 -> Si', rx + 14, ry + 68);

    hctx.font = '700 12.5px ui-monospace, Menlo, Consolas, monospace';
    hctx.fillStyle = light ? '#0E6D45' : '#3DD08F';
    hctx.fillText('Vulkan · Metal · CUDA', rx + 14, ry + 96);

    hctx.font = '600 12px ui-monospace, Menlo, Consolas, monospace';
    hctx.fillStyle = light ? '#4E453B' : '#B2A695';
    hctx.fillText(':: CHLADNI (' + curM + ',' + curN + ') // ' + plateStateText(), rx + 14, ry + 118);

    // Wafer die cavity & wirebond perimeter
    hctx.fillStyle = light ? '#EFE5D1' : '#090807';
    hctx.fillRect(dieX - 6, dieY - 6, dieS + 12, dieS + 12);
    const rg = hctx.createLinearGradient(dieX - 6, dieY - 6, dieX + dieS + 6, dieY + dieS + 6);
    if (light) {
      rg.addColorStop(0, '#9A4617');
      rg.addColorStop(0.5, '#C4843E');
      rg.addColorStop(1, '#0D5F67');
    } else {
      rg.addColorStop(0, '#E38B48');
      rg.addColorStop(0.45, '#FFF2CC');
      rg.addColorStop(0.75, '#5FD3D8');
      rg.addColorStop(1, '#E38B48');
    }
    hctx.strokeStyle = rg;
    hctx.lineWidth = 1.5;
    hctx.strokeRect(dieX - 5.5, dieY - 5.5, dieS + 11, dieS + 11);

    hctx.font = '700 12px ui-monospace, Menlo, Consolas, monospace';
    hctx.fillStyle = light ? '#9A4617' : '#F2CB78';
    hctx.fillText('+', dieX - 12, dieY - 8);
    hctx.fillText('+', dieX + dieS + 4, dieY - 8);
    hctx.fillText('+', dieX - 12, dieY + dieS + 15);
    hctx.fillText('+', dieX + dieS + 4, dieY + dieS + 15);

    for (let k = 8; k < dieS - 6; k += 8) {
      hctx.fillStyle = light ? (k % 24 === 8 ? '#0D5F67' : '#9A4617') : (k % 24 === 8 ? '#5FD3D8' : '#E38B48');
      hctx.fillRect(dieX + k, dieY - 4, 3, 2.5);
      hctx.fillRect(dieX + k, dieY + dieS + 1.5, 3, 2.5);
      hctx.fillRect(dieX - 4, dieY + k, 2.5, 3);
      hctx.fillRect(dieX + dieS + 1.5, dieY + k, 2.5, 3);
    }

    const tint = light ? [132, 56, 18] : [192, 128, 48];
    const plate = renderPhysicalChladni('hero', dieS, light, tint, N_SAND);
    hctx.drawImage(plate, dieX, dieY);

    // Optical center Vernier crosshair
    const cx = dieX + dieS / 2;
    const cy = dieY + dieS / 2;
    hctx.strokeStyle = light ? 'rgba(13,95,103,0.58)' : 'rgba(95,211,216,0.52)';
    hctx.lineWidth = 1;
    hctx.beginPath();
    hctx.arc(cx, cy, 9, 0, Math.PI * 2);
    hctx.stroke();
    hctx.beginPath();
    hctx.moveTo(cx - 14, cy);
    hctx.lineTo(cx - 5, cy);
    hctx.moveTo(cx + 5, cy);
    hctx.lineTo(cx + 14, cy);
    hctx.moveTo(cx, cy - 14);
    hctx.lineTo(cx, cy - 5);
    hctx.moveTo(cx, cy + 5);
    hctx.lineTo(cx, cy + 14);
    hctx.stroke();
  }

  /* -------------------------------------------------------------------------
   * Bayer 8x8 Pixel-Art Monolith & 32x32 Hardware Die Sprites
   * ---------------------------------------------------------------------- */
  const b8 = [
     0, 32,  8, 40,  2, 34, 10, 42,
    48, 16, 56, 24, 50, 18, 58, 26,
    12, 44,  4, 36, 14, 46,  6, 38,
    60, 28, 52, 20, 62, 30, 54, 22,
     3, 35, 11, 43,  1, 33,  9, 41,
    51, 19, 59, 27, 49, 17, 57, 25,
    15, 47,  7, 39, 13, 45,  5, 37,
    63, 31, 55, 23, 61, 29, 53, 21,
  ];
  const palDark = [[9,8,7],[29,24,20],[72,38,18],[158,78,30],[227,139,72],[255,238,184],[95,211,216]];
  const palLight = [[245,237,222],[226,216,196],[138,70,30],[186,108,52],[222,162,98],[255,250,236],[13,95,103]];

  function drawPixelScene(dpCv, frame) {
    const dpCtx = dpCv.getContext('2d');
    const light = isLightTheme();
    const pal = light ? palLight : palDark;
    const W = dpCv.width;
    const H = dpCv.height;
    const img = dpCtx.createImageData(W, H);
    const d = img.data;
    const setPx = (x, y, pi) => {
      if (x < 0 || y < 0 || x >= W || y >= H) return;
      const o = (y * W + x) * 4;
      const c = pal[pi];
      d[o] = c[0];
      d[o + 1] = c[1];
      d[o + 2] = c[2];
      d[o + 3] = 255;
    };

    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const th = b8[(y & 7) * 8 + (x & 7)] / 64.0;
        const dist = Math.hypot(x - 144, y - 18);
        if (dist < 10) setPx(x, y, dist < 7 ? 5 : 4);
        else setPx(x, y, y / 44 + th * 0.45 > 0.85 ? 1 : 0);
        if (!light && y < 28 && (x * 73 + y * 139) % 193 === 0) setPx(x, y, (x + Math.floor(frame / 3)) % 6 === 0 ? 5 : 6);
        if (light && y < 22 && (x * 53 + y * 97) % 173 === 0) setPx(x, y, 5);

        const d1 = 42 - Math.abs(Math.sin(x * 0.028 + 0.4)) * 12;
        if (y >= d1) {
          const sl = Math.cos(x * 0.028 + 0.4) * Math.sign(Math.sin(x * 0.028 + 0.4));
          setPx(x, y, y - d1 < 1.5 && sl > 0 ? 4 : sl > 0 ? 3 : 2);
        }
        const d2 = 55 - Math.sin(x * 0.036 + 2.2) * 10 - Math.cos(x * 0.072) * 3;
        if (y >= d2) {
          const sl = Math.cos(x * 0.036 + 2.2);
          if (y - d2 < 2) setPx(x, y, 5);
          else if (sl > -0.15) setPx(x, y, (y - d2) / 14 + th * 0.55 > 0.82 ? 3 : 4);
          else setPx(x, y, (y - d2) / 12 + th * 0.5 > 0.65 ? (light ? 2 : 0) : 2);
        }
        if (y > 26 && y < 60 && (x - frame + y * 19) % 79 === 0 && (x + y) % 3 === 0) setPx(x, y, light ? 2 : 5);

        if (y >= 64) {
          const pulseX = (frame * 3) % W;
          const isPulse = Math.abs(x - pulseX) < 5 && y === 68;
          const trace = (y === 68 && x > 10 && x < 170) || (y === 72 && x % 12 < 8) || (x % 22 === 0 && y > 65);
          if (isPulse) setPx(x, y, light ? 2 : 5);
          else if (trace) setPx(x, y, x % 44 < 22 ? 6 : light ? 3 : 4);
          else setPx(x, y, y === 64 && th > 0.4 ? 2 : 0);
        }
      }
    }

    for (let y = 14; y <= 64; y++) {
      for (let x = 54; x <= 80; x++) {
        const border = x === 54 || x === 80 || y === 14;
        if (light) setPx(x, y, border ? (y === 14 ? 6 : 2) : (x + y) % 6 === 0 ? 1 : 5);
        else setPx(x, y, border ? (y === 14 ? 6 : 4) : (x + y) % 6 === 0 ? 1 : 0);
      }
    }
    const runeCol = light ? (frame % 18 < 3 ? 2 : 6) : frame % 18 < 3 ? 6 : 5;
    [[61,22,12,2],[61,24,2,6],[61,30,12,2],[71,32,2,6],[61,38,12,2]].forEach(([rx,ry,rw,rh]) => {
      for (let y = ry; y < ry + rh; y++) {
        for (let x = rx; x < rx + rw; x++) setPx(x, y, runeCol);
      }
    });
    const activeTickY = 18 + ((frame * 2) % 44);
    for (let y = 18; y <= 60; y += 4) {
      const c = Math.abs(y - activeTickY) < 4 ? (light ? 2 : 5) : 6;
      setPx(52, y, c);
      setPx(82, y, c);
    }
    dpCtx.putImageData(img, 0, 0);
  }

  function drawSprites(light, frame) {
    const bg = light ? '#FAF5EA' : '#090807';
    const cu = light ? '#9A4617' : '#E38B48';
    const hi = light ? '#864220' : '#FFF2CC';
    const cy = light ? '#0D5F67' : '#5FD3D8';
    const dm = light ? '#D7CBB6' : '#2E2720';
    const dm2 = light ? '#E8DFCA' : '#1D1814';
    const glint = frame % 48;

    const makeSprite = (id, fn) => {
      const cv = document.getElementById(id);
      if (!cv) return;
      const ctx = cv.getContext('2d');
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, 32, 32);
      fn((x, y, c) => {
        ctx.fillStyle = c;
        ctx.fillRect(x, y, 1, 1);
      });
    };

    makeSprite('sprAgx', (px) => {
      for (let i = 6; i < 26; i++) {
        px(i, 6, cu); px(i, 25, cu); px(6, i, cu); px(25, i, cu);
      }
      for (let i = 8; i < 24; i += 3) {
        const gPin = Math.abs(i - (glint % 32)) < 2 ? cy : hi;
        px(i, 3, gPin); px(i, 4, cu); px(i, 27, cu); px(i, 28, gPin);
        px(3, i, gPin); px(4, i, cu); px(27, i, cu); px(28, i, gPin);
      }
      for (let y = 9; y < 23; y++) {
        for (let x = 9; x < 23; x++) {
          px(x, y, x === 15 || x === 16 || y === 15 || y === 16 ? dm : (x + y) % 2 === 0 ? cy : dm2);
        }
      }
      for (let y = 14; y < 18; y++) {
        for (let x = 14; x < 18; x++) px(x, y, hi);
      }
    });

    makeSprite('sprDune', (px) => {
      for (let y = 2; y < 30; y++) {
        for (let x = 2; x < 30; x++) {
          const z = chladni((x - 15.5) / 13.5, (y - 15.5) / 13.5, curM, curN);
          if (Math.abs(z) < 0.18) px(x, y, Math.abs(z) < 0.07 ? hi : cu);
          else if (x === 2 || x === 29 || y === 2 || y === 29) px(x, y, dm);
        }
      }
      px(2, 2, cy); px(29, 2, cy); px(2, 29, cy); px(29, 29, cy);
    });

    makeSprite('sprRune', (px) => {
      for (let i = 3; i <= 8; i++) {
        px(i, 3, cy); px(3, i, cy); px(31 - i, 3, cy); px(28, i, cy);
        px(i, 28, cy); px(3, 31 - i, cy); px(31 - i, 28, cy); px(28, 31 - i, cy);
      }
      const r = (x0, y0, w, h, c) => {
        for (let y = y0; y < y0 + h; y++) {
          for (let x = x0; x < x0 + w; x++) px(x, y, Math.abs(x + y - glint) < 2 ? cy : c);
        }
      };
      r(9, 7, 14, 3, hi);
      r(9, 10, 3, 5, cu);
      r(9, 15, 14, 3, hi);
      r(20, 18, 3, 5, cu);
      r(9, 22, 14, 3, hi);
    });
  }

  /* -------------------------------------------------------------------------
   * Subtle Photolithographic ASCII Dune & Reticle Backdrop
   * ---------------------------------------------------------------------- */
  function drawAsciiBg(t) {
    const cv = $('#asciiBg');
    if (!cv) return;
    const vw = Math.max(320, document.documentElement.clientWidth || window.innerWidth || 1280);
    const vh = Math.max(window.innerHeight || 800, document.body.scrollHeight || 800);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const drawH = Math.min(vh, 3600);
    const tw = Math.round(vw * dpr);
    const th = Math.round(drawH * dpr);
    if (cv.width !== tw || cv.height !== th) {
      cv.width = tw;
      cv.height = th;
    }
    const ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, vw, drawH);

    const light = isLightTheme();
    const cw = 16;
    const ch = 22;
    const cols = Math.ceil(vw / cw);
    const rows = Math.ceil(drawH / ch);
    const ph = motionMQ.matches ? 0 : t * 0.65;
    const cDot = light ? 'rgba(77,67,57,0.11)' : 'rgba(178,166,149,0.10)';
    const cMid = light ? 'rgba(138,76,34,0.14)' : 'rgba(227,139,72,0.14)';
    const cEuv = light ? 'rgba(13,95,103,0.18)' : 'rgba(95,211,216,0.18)';
    const ramp = '   .,:-=+*';

    ctx.font = '600 11px ui-monospace, Menlo, Consolas, monospace';
    ctx.textBaseline = 'top';

    for (let r = 0; r < rows; r++) {
      const v = (r / Math.max(1, rows)) * 2 - 1;
      const py = r * ch + 4;
      for (let c = 0; c < cols; c++) {
        const px = c * cw + 2;
        if (c % 10 === 0 && r % 6 === 0) {
          ctx.fillStyle = cEuv;
          ctx.fillText('+', px, py);
          continue;
        }
        const u = (c / Math.max(1, cols)) * 2 - 1;
        const dune = Math.sin(u * 3.4 - ph + Math.cos(v * 2.1 + ph * 0.4) * 0.7) * Math.cos(v * 2.2 - ph * 0.3);
        const wave = chladni(u * 0.68, v * 0.68, curM, curN) * 0.28;
        const mag = Math.abs(dune * 0.56 + wave);
        const idx = Math.min(ramp.length - 1, Math.floor(mag * ramp.length));
        const chOut = ramp[idx];
        if (chOut === ' ') continue;
        ctx.fillStyle = idx >= 6 ? cMid : cDot;
        ctx.fillText(chOut, px, py);
      }
    }
  }

  function renderAllArt(forceBg) {
    if (forceBg || bgLastDraw < 0 || bgTime - bgLastDraw >= 0.08) {
      drawAsciiBg(bgTime);
      bgLastDraw = bgTime;
    }
    const hero = $('#heroCanvas');
    if (hero) drawHero(hero, elapsed);
    const pixel = $('#dunePixel');
    const tick = motionMQ.matches ? 4 : Math.floor(bgTime * 7);
    if (pixel) drawPixelScene(pixel, tick);
    drawSprites(isLightTheme(), tick);
  }

  function stopLoop() {
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
  }

  function startLoop() {
    stopLoop();
    if (motionMQ.matches || paused) {
      syncPlateControls();
      renderAllArt(true);
      return;
    }
    lastNow = performance.now();
    const tick = (now) => {
      const dt = Math.max(0, (now - lastNow) / 1000);
      lastNow = now;
      const step = Math.min(0.05, dt);
      bgTime += step;
      if (elapsed < 6) {
        elapsed = Math.min(6, elapsed + dt);
        stepChladniSand(curM, curN, step);
        if (elapsed >= 6) syncPlateControls();
      }
      renderAllArt(false);
      // Finite 6.0s damped settle: stop rAF once settled to save battery and respect WCAG 2.2.2
      if (!motionMQ.matches && !paused && elapsed < 6) {
        rafId = requestAnimationFrame(tick);
      } else {
        rafId = 0;
      }
    };
    syncPlateControls();
    rafId = requestAnimationFrame(tick);
  }

  const btnPause = $('#btnPause');
  if (btnPause) {
    btnPause.addEventListener('click', () => {
      if (motionMQ.matches) return;
      paused = !paused;
      if (!paused && elapsed >= 6) {
        elapsed = 0;
      }
      if (paused) stopLoop();
      else startLoop();
      syncPlateControls();
    });
  }

  if (motionMQ.addEventListener) {
    motionMQ.addEventListener('change', () => {
      if (motionMQ.matches) {
        stopLoop();
        settlePlate(56);
      }
      syncPlateControls();
      renderAllArt(true);
    });
  }

  window.addEventListener('resize', () => drawAsciiBg(bgTime));

  /* -------------------------------------------------------------------------
   * Benchmarks Loader & Tufte-Clean Zero-Baseline Horizontal Bar Chart
   * ---------------------------------------------------------------------- */
  let benchData = null;
  let activeSuiteId = 'pp512';

  function renderBenchSuite(suiteId) {
    const vp = $('#benchViewport');
    const unitNote = $('#benchUnitNote');
    if (!vp || !benchData || !Array.isArray(benchData.suites)) return;
    const suite = benchData.suites.find((s) => s.id === suiteId) || benchData.suites[0];
    if (!suite) return;
    activeSuiteId = suite.id;
    vp.setAttribute('aria-labelledby', 'btab-' + suite.id);
    if (unitNote) {
      unitNote.textContent = 'Unit: ' + suite.unit + ' (zero baseline, higher is better)';
    }

    const maxVal = Number(suite.axis_max) || Math.max(...suite.rows.map((r) => Math.max(Number(r.baseline) || 0, Number(r.sandrunes) || 0)), 1);
    const ticks = Array.isArray(suite.axis_ticks) && suite.axis_ticks.length
      ? suite.axis_ticks
      : [0, Math.round(maxVal / 2), maxVal];

    const axisHtml = `<div class="axis-row" aria-hidden="true">
      <span class="axis-label">Hardware / Workload</span>
      <div class="axis-ticks">${ticks.map((t) => `<span>${esc(t)}</span>`).join('')}</div>
      <span class="axis-label" style="text-align:right">Gain</span>
    </div>`;

    const rowsHtml = suite.rows
      .map((r) => {
        const bPct = Math.max(0, Math.min(100, (Number(r.baseline) / maxVal) * 100));
        const sPct = Math.max(0, Math.min(100, (Number(r.sandrunes) / maxVal) * 100));
        return `<div class="bench-row">
          <div class="bench-meta">
            <span class="bench-hw">${esc(r.hardware)}</span>
            <span class="bench-wl">${esc(r.workload)} · ${esc(r.driver)}</span>
          </div>
          <div class="bar-stack" role="img" aria-label="${esc(r.hardware)}, ${esc(r.workload)}: ${esc(r.baseline_label)} ${esc(r.baseline)} ${esc(suite.unit)}, ${esc(r.sandrunes_label)} ${esc(r.sandrunes)} ${esc(suite.unit)} (${esc(r.gain_label)})">
            <div class="bar-line">
              <div class="bar-track"><i class="bar-fill base" style="width:${bPct.toFixed(1)}%"></i></div>
              <span class="bar-val muted">${esc(Number(r.baseline).toFixed(2))}</span>
            </div>
            <div class="bar-line">
              <div class="bar-track"><i class="bar-fill sr" style="width:${sPct.toFixed(1)}%"></i></div>
              <span class="bar-val">${esc(Number(r.sandrunes).toFixed(2))}</span>
            </div>
          </div>
          <span class="gain-pill">${esc(r.gain_label)}</span>
        </div>`;
      })
      .join('');

    let extraHtml = '';
    if (Array.isArray(suite.extra_receipts) && suite.extra_receipts.length) {
      extraHtml = `<div class="extra-receipts">
        <p class="extra-receipts-title">Additional discrete GPU receipts (TFLOPS / GB/s, v0.7.0)</p>
        <div class="table-scroll">
          <table>
            <thead><tr><th scope="col">Hardware</th><th scope="col">Workload</th><th scope="col">Stock</th><th scope="col">SandRunes</th><th scope="col">Gain</th></tr></thead>
            <tbody>${suite.extra_receipts.map((x) => `<tr>
              <th scope="row">${esc(x.hardware)}</th>
              <td>${esc(x.workload)}</td>
              <td>${esc(x.baseline)}</td>
              <td>${esc(x.sandrunes)}</td>
              <td>${esc(x.gain)}</td>
            </tr>`).join('')}</tbody>
          </table>
        </div>
      </div>`;
    }

    vp.innerHTML = `<p class="sr-only">${esc(suite.description)}</p>${axisHtml}${rowsHtml}${extraHtml}`;
  }

  function renderBenchTable() {
    const mount = $('#benchTableMount');
    if (!mount || !benchData || !Array.isArray(benchData.suites)) return;
    const allRows = [];
    benchData.suites.forEach((s) => {
      s.rows.forEach((r) => {
        allRows.push({
          suite: s.label,
          unit: s.unit,
          hardware: r.hardware,
          workload: r.workload,
          driver: r.driver,
          baseline: `${r.baseline} ${s.unit} (${r.baseline_label})`,
          sandrunes: `${r.sandrunes} ${s.unit} (${r.sandrunes_label})`,
          gain: r.gain_label,
          provenance: `${r.release} (${r.commit}, ${r.date})`,
        });
      });
    });

    mount.innerHTML = `<table>
      <caption>Verified cross-vendor receipts from BENCHMARKS.md (${esc(benchData.command_template)})</caption>
      <thead>
        <tr>
          <th scope="col">Suite</th>
          <th scope="col">Hardware</th>
          <th scope="col">Workload</th>
          <th scope="col">Baseline</th>
          <th scope="col">SandRunes</th>
          <th scope="col">Gain</th>
          <th scope="col">Provenance</th>
        </tr>
      </thead>
      <tbody>
        ${allRows.map((r) => `<tr>
          <td>${esc(r.suite)}</td>
          <th scope="row">${esc(r.hardware)}</th>
          <td>${esc(r.workload)}</td>
          <td>${esc(r.baseline)}</td>
          <td>${esc(r.sandrunes)}</td>
          <td>${esc(r.gain)}</td>
          <td>${esc(r.provenance)}</td>
        </tr>`).join('')}
      </tbody>
    </table>`;
  }

  const benchTabs = $('#benchTabs');
  initTablist(benchTabs, (tab) => {
    if (tab.dataset.suite) renderBenchSuite(tab.dataset.suite);
  });

  async function loadBenchmarks() {
    const vp = $('#benchViewport');
    try {
      const resp = await fetch('./benchmarks.json', { cache: 'no-store' });
      if (!resp.ok) throw new Error('HTTP ' + resp.status);
      const data = await resp.json();
      if (!data || !Array.isArray(data.suites) || !data.suites.length) {
        throw new Error('Empty benchmark dataset');
      }
      benchData = data;
      renderBenchSuite(activeSuiteId);
      renderBenchTable();
    } catch (err) {
      if (vp) {
        vp.innerHTML = `<div class="bench-error" role="alert">Unable to load ./benchmarks.json (${esc(err && err.message ? err.message : err)}). Serve site/ over HTTP or view the full tables in <a href="https://github.com/KyaniteLabs/SandRunes/blob/main/BENCHMARKS.md">BENCHMARKS.md</a>.</div>`;
      }
    }
  }

  // Boot
  if (typeof MutationObserver === 'function') {
    new MutationObserver(() => {
      syncThemeButton();
      renderAllArt(true);
    }).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  }
  syncThemeButton();
  syncPlateControls();
  renderAllArt(true);
  startLoop();
  loadBenchmarks();
})();
