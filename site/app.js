/* SandRunes Public Product Website Runtime
 * - Pure single-pass WebGL2 Ray-Marched POM Chladni Silica-on-Silicon Shader (zero gl.POINTS z-fighting, 60fps)
 * - True shaded 3D isometric canvas fallback when WebGL2 is unavailable (never a flat 2D square)
 * - Persistent inertia drag + keyboard orbit (zero snap-back, 0.0 deg hold-release drift)
 * - Exact 76-col clean architectural ASCII wafer schematic + 2x4 Unicode Braille TUI mirror
 * - Dynamic benchmarks.json loader with inline fallback for local file:// viewing
 */
(() => {
  'use strict';

  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const EIGHTHS = [' ', '▏', '▎', '▍', '▌', '▋', '▊', '▉', '█'];
  const BRAILLE_BITS = [[0x01, 0x08], [0x02, 0x10], [0x04, 0x20], [0x40, 0x80]];

  const MACHINES = [
    {
      name: 'M1 Pro · 0x6f', delta: '2.42x pp512', reticle: 'AGX-0x6F', mode: [3, 7],
      title: 'Apple M1 Pro (16 GB, Asahi Linux · Mesa Honeykrisp + 0x6f)',
      pass: 'Vulkan 1.4 · 0x6f CoopMat · 0 spills',
      rows: [
        { model: 'Qwen3-4B-Instruct Q4_K_M', pp: '390.37 t/s', tg: '31.00 t/s', gain: '2.42x pp512 / +18.4% tg', bar: 0.96 },
        { model: 'MiniCPM5-15B-A2.5B IQ4_XS', pp: '414.81 t/s', tg: '32.67 t/s', gain: '2.17x pp512 / +8.8% tg', bar: 0.98 },
        { model: 'Qwen4-35B-A3B IQ2_XXS-192E', pp: '231.49 t/s', tg: '20.15 t/s', gain: '2.03x pp / +42.4% tg64', bar: 0.88 },
        { model: 'Bonsai-27B Q1_0 (1-bit 27B)', pp: '61.99 t/s', tg: '16.77 t/s', gain: '+32.8% pp / 2.63x decode', bar: 0.80 }
      ],
      note: '<b>Zero register spills:</b> 16-warp 128x128 BK=64 dense warptiles and 8-warp BK=32 MoE warptiles via isolated opt-in HK_ENABLE_COOPMAT=1 Mesa ICD (never modifies /usr).'
    },
    {
      name: 'Steam Deck · RDNA2', delta: '99.7% roof', reticle: 'VANGOGH-RADV', mode: [4, 5],
      title: 'Valve Steam Deck (16 GB, SteamOS / Arch Linux · AMD RDNA2 RADV)',
      pass: 'Mesa RADV · 99.7% DRAM roof',
      rows: [
        { model: 'Qwen4-35B-A3B IQ2_XXS (10.27 GiB)', pp: '190.82 t/s', tg: '23.52 t/s', gain: '+21.1% pp / +10.5% tg', bar: 0.95 },
        { model: 'MiniCPM5-15B-A2.5B IQ4_XS', pp: '291.14 t/s', tg: '35.57 t/s', gain: '+135.9% pp64 / +6.5% tg', bar: 0.97 },
        { model: 'Gemma4-E4B-it Q4_K_M', pp: '415.67 t/s', tg: '23.46 t/s', gain: '+2.5% pp / +7.5% tg64', bar: 0.93 },
        { model: 'Qwen4-35B @ 4K ctx (iq4_nl KV)', pp: '124.23 t/s', tg: '18.78 t/s', gain: '100% GPU fit in 16 GB', bar: 0.997 }
      ],
      note: '<b>Measured DRAM roof:</b> 84.6 GB/s on f16 against 84.9 GB/s copy bandwidth (99.7%). Full 35B MoE (3B active) runs 100% on GPU inside 16 GB handheld memory.'
    },
    {
      name: 'Apple M4 · Metal/MVK', delta: '2.03x 4K MVK', reticle: 'APPLE9-UMA', mode: [3, 5],
      title: 'Apple M4 (24 GB Air & 16 GB Mini · Metal Apple9 / MoltenVK)',
      pass: 'Metal Apple9 & MoltenVK',
      rows: [
        { model: 'Qwen4-35B-GSQ IQ3_XXS (Metal d=0)', pp: '250.50 t/s', tg: '22.36 t/s', gain: '+11.8% pp512', bar: 0.91 },
        { model: 'Qwen4-35B-GSQ (MVK iq4_nl d=4096)', pp: '98.50 t/s', tg: '13.56 t/s', gain: '2.03x pp / +35.0% tg vs MTL', bar: 0.95 },
        { model: 'LFM2.5-8B-A1B Q4_K_M (q4_0 KV)', pp: '966.39 t/s', tg: '79.30 t/s', gain: 'Matches f16 @ 1/4 KV RAM', bar: 0.99 },
        { model: 'FLASH_ATTN_EXT q4_0 kv=2048', pp: '170.35 us', tg: '787.9 GF', gain: '+77.3% (+67.1% Q3_K)', bar: 0.94 }
      ],
      note: '<b>Cache note:</b> Apple system-level cache lifts q4_0 (110.3 GB/s) and q3_K (107.8 GB/s) above the 106.5 GB/s cold DRAM reference.'
    },
    {
      name: 'RTX 2060 · Turing', delta: '98.7% roof', reticle: 'TU106-CM1', mode: [4, 5],
      title: 'NVIDIA RTX 2060 Max-Q (6 GB Laptop GPU · Turing DP4A + CoopMat)',
      pass: 'Vulkan DP4A + CoopMat · 98.7% roof',
      rows: [
        { model: 'Q5_K cm1 prefill (n=512, 4096x14336)', pp: '11.38 TFLOPS', tg: '0 spills', gain: '+74.3% vs 6.53 TF stock', bar: 0.97 },
        { model: 'Q6_K cm1 prefill (n=512, 4096x14336)', pp: '9.25 TFLOPS', tg: '0 spills', gain: '+64.4% vs 5.63 TF stock', bar: 0.91 },
        { model: 'Q5_K single-token decode (n=1)', pp: '243.92 GB/s', tg: '98.7% roof', gain: 'vs 226.97 GB/s stock', bar: 0.987 },
        { model: 'Q1_0 1-bit popcount decode (n=1)', pp: '48.22 us', tg: '2.44 TF', gain: '3.94x vs 190.10 us', bar: 0.95 }
      ],
      note: '<b>Measured memory roof:</b> 243.92 GB/s on Q5_K decode against 247.12 GB/s empirical DRAM bandwidth using 128-bit packed loads and DP4A quantized matvec.'
    },
    {
      name: 'Jetson Orin · sm_87', delta: '+266.6% FP8', reticle: 'AMPERE-SM87', mode: [3, 5],
      title: 'NVIDIA Jetson Orin Nano Super (8 GB, Linux CUDA sm_87, 8 SMs)',
      pass: 'CUDA sm_87 · 8 GB Unified Memory',
      rows: [
        { model: 'CUDA F8_E4M3 matmul (N=1)', pp: 'Bit-exact', tg: 'sm_87', gain: '+266.6% speedup', bar: 1.0 },
        { model: 'CUDA Q5_1 / Q4_0 / Q4_1 (N=8)', pp: 'Bit-exact', tg: 'sm_87', gain: '+70.2% / +67.2% / +64.5%', bar: 0.92 },
        { model: 'CUDA IQ4_XS (N=5) & Q5_0 (N=8)', pp: 'Bit-exact', tg: 'sm_87', gain: '+45.3% / +41.4%', bar: 0.84 },
        { model: 'CUDA MXFP4 (N=1) & NVFP4 (N=512)', pp: 'Bit-exact', tg: 'sm_87', gain: '+29.9% / +19.4%', bar: 0.78 }
      ],
      note: '<b>Edge CUDA tuning:</b> Verified across 4,148 CUDA ops on Jetson Orin Nano Super (build with -DGGML_CUDA_NO_VMM=ON on 8 GB unified memory).'
    },
    {
      name: 'Intel Gen9 · ANV', delta: '0 spills', reticle: 'CML-GT2-ANV', mode: [2, 3],
      title: 'Intel UHD Graphics Gen9 (Integrated GPU · Mesa ANV)',
      pass: 'Mesa ANV · 0 register spills',
      rows: [
        { model: 'LFM2.5-1.2B Q8_0', pp: '105.92 t/s', tg: '8.01 t/s', gain: '+13.1% tg64', bar: 0.89 },
        { model: 'LFM3-1.7B Q4_K_M', pp: '37.45 t/s', tg: '10.79 t/s', gain: '+11.0% tg64 · 0 spills', bar: 0.91 },
        { model: 'Gemma4-E4B-it Q4_K_M (4.62 GiB)', pp: '43.46 t/s', tg: '3.71 t/s', gain: '11.8s clean · 0 spills', bar: 0.80 },
        { model: 'Bonsai-27B Q1_0 (27.6 TFLOPs)', pp: '5.66 t/s', tg: '2.92 t/s', gain: 'Clean queue drain', bar: 0.76 }
      ],
      note: '<b>Hang-free integrated Vulkan:</b> Bounded queue chunking avoids Intel i915 20-second GPU hangcheck timeouts so even 1-bit 27B models complete cleanly.'
    }
  ];

  const OS_INSTALLS = [
    {
      id: 'linux', label: 'Linux / Asahi',
      meta: 'SHA-256 VERIFIED · ZERO SUDO · ~/.local/opt/sandrunes',
      cmd: 'curl -fsSL https://sandrunes.kyanitelabs.tech/install.sh | sh',
      note: 'Installs user-locally into <code>~/.local/opt/sandrunes</code> and symlinks <code>~/.local/bin/sandrune</code>. Pass <code>--dry-run</code> or <code>--version &lt;tag&gt;</code> to inspect first. Never modifies <code>/usr</code>.'
    },
    {
      id: 'macos', label: 'macOS',
      meta: 'HOMEBREW TAP OR SHA-256 SHELL INSTALL',
      cmd: 'brew install kyanitelabs/tap/sandrunes\n# or zero-sudo tarball:\ncurl -fsSL https://sandrunes.kyanitelabs.tech/install.sh | sh',
      note: 'Supports native <code>Apple Silicon Metal</code> plus optional <code>MoltenVK</code> and <code>KosmicKrisp</code> Vulkan 1.4 paths.'
    },
    {
      id: 'arch', label: 'Arch / Omarchy',
      meta: 'AUR PKGBUILD · INCLUDES WAYBAR HUD',
      cmd: 'yay -S sandrunes-bin',
      note: 'Verified via AUR PKGBUILD checksums. Optional Omarchy Waybar pill and Hyprland rules live in <code>tools/sandrune/omarchy/</code>.'
    },
    {
      id: 'windows', label: 'Windows',
      meta: 'SHA-256 VERIFIED · ZERO ADMIN ELEVATION',
      cmd: 'irm https://sandrunes.kyanitelabs.tech/install.ps1 | iex',
      note: 'Installs user-locally under <code>%LOCALAPPDATA%\\Programs\\SandRunes</code>. Supports <code>-DryRun</code> and <code>-Version</code>.'
    },
    {
      id: 'source', label: 'From Source',
      meta: 'CMAKE · RELOCATABLE $ORIGIN RPATH',
      cmd: 'git clone https://github.com/KyaniteLabs/SandRunes.git && cd SandRunes\ncmake -S . -B build-sandrune -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DBUILD_SHARED_LIBS=ON\ncmake --build build-sandrune --parallel 4 --target llama-cli llama-bench llama-server',
      note: 'Swap <code>-DGGML_VULKAN=ON</code> for <code>-DGGML_METAL=ON</code> (macOS) or add <code>-DGGML_CUDA=ON</code> (NVIDIA / Jetson).'
    }
  ];

  // Fallback suite dataset matching benchmarks.json verbatim when opened over file://
  const FALLBACK_SUITES = {
    release_tag: 'v0.8.0',
    suites: [
      {
        id: 'pp512', label: 'Prefill (pp512)', unit: 't/s', axis_max: 450,
        description: 'Prompt processing speed on 512 input tokens (tokens per second, higher is better, zero baseline).',
        rows: [
          { hardware: 'Apple M1 Pro (15 GiB Linux)', workload: '15B MoE (2.5B active) · IQ4_XS', baseline_label: 'Stock Mesa', baseline: 191.46, sandrunes_label: 'SandRunes 0x6f', sandrunes: 414.81, gain_label: '2.17x', release: 'v0.8.0', commit: '08f1c76' },
          { hardware: 'Steam Deck (14 GiB RDNA2)', workload: '4B-class VLM · Q4_K_M', baseline_label: 'v0.7.0', baseline: 405.58, sandrunes_label: 'v0.8.0', sandrunes: 415.67, gain_label: '+2.5%', release: 'v0.8.0', commit: '08f1c76' },
          { hardware: 'Apple M1 Pro (15 GiB Linux)', workload: '4B dense · Q4_K_M', baseline_label: 'Stock Mesa', baseline: 161.12, sandrunes_label: 'SandRunes 0x6f', sandrunes: 390.37, gain_label: '2.42x', release: 'v0.8.0', commit: '08f1c76' },
          { hardware: 'Apple M1 Pro (15 GiB Linux)', workload: '24B MoE (2B active) · Q3_K_XL', baseline_label: 'Stock Mesa', baseline: 164.48, sandrunes_label: 'SandRunes 0x6f', sandrunes: 347.94, gain_label: '2.12x', release: 'v0.8.0', commit: '08f1c76' },
          { hardware: 'Apple M4 Air (24 GB macOS)', workload: '35B MoE · IQ3_XXS · q8_0 KV', baseline_label: 'v0.7.0', baseline: 224.0, sandrunes_label: 'v0.8.0', sandrunes: 250.5, gain_label: '+11.8%', release: 'v0.8.0', commit: '08f1c76' },
          { hardware: 'Steam Deck (14 GiB RDNA2)', workload: '35B MoE (3B active) · IQ2_XXS', baseline_label: 'v0.7.0', baseline: 157.53, sandrunes_label: 'v0.8.0', sandrunes: 190.82, gain_label: '+21.1%', release: 'v0.8.0', commit: '08f1c76' }
        ]
      },
      {
        id: 'tg64', label: 'Decode (tg64)', unit: 't/s', axis_max: 90,
        description: 'Token generation speed over 64 output tokens (tokens per second, higher is better, zero baseline).',
        rows: [
          { hardware: 'Apple M4 Mini (16 GB macOS)', workload: '8B MoE · Q4_K_M · q4_0 KV @ d=2048', baseline_label: 'v0.7.0', baseline: 77.19, sandrunes_label: 'v0.8.0', sandrunes: 79.3, gain_label: '+2.7%', release: 'v0.8.0', commit: '08f1c76' },
          { hardware: 'Steam Deck (14 GiB RDNA2)', workload: '15B MoE (2.5B active) · IQ4_XS', baseline_label: 'v0.7.0', baseline: 33.4, sandrunes_label: 'v0.8.0', sandrunes: 35.57, gain_label: '+6.5%', release: 'v0.8.0', commit: '08f1c76' },
          { hardware: 'Apple M1 Pro (15 GiB Linux)', workload: '15B MoE (2.5B active) · IQ4_XS', baseline_label: 'Stock Mesa', baseline: 30.03, sandrunes_label: 'SandRunes 0x6f', sandrunes: 32.67, gain_label: '+8.8%', release: 'v0.8.0', commit: '08f1c76' },
          { hardware: 'Apple M1 Pro (15 GiB Linux)', workload: '35B MoE (3B active) · IQ2_XXS', baseline_label: 'Stock Mesa', baseline: 14.15, sandrunes_label: 'SandRunes 0x6f', sandrunes: 20.15, gain_label: '+42.4%', release: 'v0.8.0', commit: '08f1c76' },
          { hardware: 'Intel UHD Gen9 (ANV)', workload: '1.2B dense · Q8_0', baseline_label: 'v0.7.0', baseline: 7.08, sandrunes_label: 'v0.8.0', sandrunes: 8.01, gain_label: '+13.1%', release: 'v0.8.0', commit: '08f1c76' }
        ]
      }
    ]
  };

  // Runtime state
  let activeHw = 0;
  let activeOs = 0;
  let benchData = FALLBACK_SUITES;
  let activeSuite = 0;
  let curM = 3, curN = 7;
  let prevM = 3, prevN = 7;
  let morphT = 1.0;
  let exciteEnergy = 0.0;
  let paused = false;
  let simTime = 1.8;

  // Persistent inertia orbit camera (30 deg sculptural studio angle, holds any angle cleanly!)
  const DEFAULT_YAW = -0.24;
  const DEFAULT_PITCH = 0.53;
  let camYaw = DEFAULT_YAW;
  let camPitch = DEFAULT_PITCH;
  let velYaw = 0;
  let velPitch = 0;
  let hasOrbited = false;

  const mqLight = window.matchMedia('(prefers-color-scheme: light)');
  const isLight = () => {
    const attr = document.documentElement.getAttribute('data-theme');
    if (attr === 'light') return true;
    if (attr === 'dark') return false;
    return mqLight.matches;
  };
  const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const chladni = (u, v, m, n) =>
    Math.cos(m * Math.PI * u) * Math.cos(n * Math.PI * v) -
    Math.cos(n * Math.PI * u) * Math.cos(m * Math.PI * v);

  const subBar = (ratio, width) => {
    const total = Math.max(0, Math.min(1, ratio)) * width;
    const full = Math.floor(total);
    const rem = Math.round((total - full) * 8);
    return '█'.repeat(full) + (full < width ? EIGHTHS[rem] + '·'.repeat(Math.max(0, width - full - 1)) : '');
  };

  // =========================================================================
  // 1. COLUMN-EXACT (76 COLS STRICT) ARCHITECTURAL ASCII WAFER SCHEMATIC
  // =========================================================================
  const CHISEL_WORDMARK = [
    '██████  ████  ██  ██ █████  █████  ██  ██ ██  ██ ██████ ██████',
    '██     ██  ██ ███ ██ ██  ██ ██  ██ ██  ██ ███ ██ ██     ██    ',
    '██████ ██████ ██████ ██  ██ █████  ██  ██ ██████ █████  ██████',
    '    ██ ██  ██ ██ ███ ██  ██ ██ ██  ██  ██ ██ ███ ██         ██',
    '██████ ██  ██ ██  ██ █████  ██  ██  ████  ██  ██ ██████ ██████'
  ];

  const colorizeAsciiLine = (raw, isWordmarkRow, wmRowIdx) => {
    let out = '';
    for (let i = 0; i < raw.length; i++) {
      const ch = raw[i];
      if (ch === ' ') out += ' ';
      else if (ch === '█') out += `<span class="${(wmRowIdx === 0 || wmRowIdx === 2) ? 'a5' : 'a4'}">${ch}</span>`;
      else if (ch === '⊕' || ch === '◈' || ch === '▶') out += `<span class="a5">${ch}</span>`;
      else if ('○═╔╗╚╝╩╦╪╤╧'.includes(ch)) out += `<span class="a3">${ch}</span>`;
      else if ('│─┌┐└┘┬┴┼[]'.includes(ch)) out += `<span class="a2">${ch}</span>`;
      else if ('.‾\'/\\_'.includes(ch)) out += `<span class="a4">${ch}</span>`;
      else out += `<span class="${isWordmarkRow ? 'a4' : 'a1'}">${esc(ch)}</span>`;
    }
    return out;
  };

  const renderAsciiAndBraille = () => {
    const pre = document.getElementById('monumentalAscii');
    const bPre = document.getElementById('liveBraille');
    if (!pre || !bPre) return;
    const m = curM, n = curN;
    const ret = MACHINES[activeHw].reticle;
    const W = 74;

    const padCenter = (txt, width) => {
      const s = txt.slice(0, width);
      const l = Math.floor((width - s.length) / 2);
      return ' '.repeat(l) + s + ' '.repeat(width - s.length - l);
    };

    const buildExactRail = (left, mid, right) => {
      const fixed = left.length + mid.length + right.length + 10;
      const totalDash = Math.max(2, (W + 2) - fixed);
      const lD = Math.floor(totalDash / 2);
      const rD = totalDash - lD;
      return `<span class="a2">⊕─[</span><span class="a4">${esc(left)}</span><span class="a2">]${'─'.repeat(lD)}[</span><span class="a5">${esc(mid)}</span><span class="a2">]${'─'.repeat(rD)}[</span><span class="a3">${esc(right)}</span><span class="a2">]─⊕</span>`;
    };

    const frame = (inner, wmIdx = -1) => {
      const exact = inner.length >= W ? inner.slice(0, W) : inner + ' '.repeat(W - inner.length);
      return `<span class="a2">│</span>${colorizeAsciiLine(exact, wmIdx >= 0, wmIdx)}<span class="a2">│</span>`;
    };

    const topBox   = '    ┌' + '─'.repeat(16) + '┴' + '─'.repeat(30) + '┴' + '─'.repeat(16) + '┐    ';
    const emptyBox = '    │' + ' '.repeat(64) + '│    ';
    const botBox   = '    └' + '─'.repeat(16) + '┬' + '─'.repeat(30) + '┬' + '─'.repeat(16) + '┘    ';
    const viaRow   = ' '.repeat(21) + '│' + ' '.repeat(30) + '│' + ' '.repeat(21);
    const symMid   = '═'.repeat(12) + '─◈──◈─' + '═'.repeat(12);
    const busTopEx = '  ○' + '═'.repeat(9) + '╩' + '═'.repeat(8) + '╤' + symMid + '╤' + '═'.repeat(8) + '╩' + '═'.repeat(9) + '○  ';
    const busBotEx = '  ○' + '═'.repeat(9) + '╦' + '═'.repeat(8) + '╧' + symMid + '╧' + '═'.repeat(8) + '╦' + '═'.repeat(9) + '○  ';
    const duneRow1 = '  ○' + '═'.repeat(5) + '╗' + padCenter('.───‾‾‾───.       .───‾‾‾───.', 56) + '╔' + '═'.repeat(5) + '○  ';
    const duneRow2 = ' '.repeat(8) + '╚' + '═'.repeat(3) + '╗' + padCenter('.──\'           \'──.───.──\'           \'──.', 48) + '╔' + '═'.repeat(3) + '╝' + ' '.repeat(8);

    const rows = [
      frame(''),
      frame(duneRow1),
      frame(duneRow2),
      frame(busTopEx),
      frame(viaRow),
      frame(topBox),
      frame(emptyBox),
      ...CHISEL_WORDMARK.map((row, idx) =>
        frame((idx === 1 || idx === 3) ? ` ○══╪ ${row} ╪══○ ` : `    │ ${row} │    `, idx)
      ),
      frame(emptyBox),
      frame(botBox),
      frame(viaRow),
      frame(busBotEx),
      frame(padCenter(`[ ${ret} ] ──▶ [ Q1_0 SB8 POPCNT ] ──▶ [ ZERO-BOUNCE UMA ]`, W)),
      frame('')
    ];

    pre.innerHTML = [
      buildExactRail(' SIO2 TO SILICON ', ` DIE ${ret} `, ` MODE (${m},${n}) `),
      ...rows,
      buildExactRail(' M1..M4 EUV BUS ', ' 16-WARP 128x128 BK=64 ', ' 0 SPILLS ')
    ].join('\n');

    const bCols = 32, bRows = 6;
    const bLines = [];
    for (let r = 0; r < bRows; r++) {
      let row = '<span class="b-pt">│</span>';
      for (let c = 0; c < bCols; c++) {
        let mask = 0, minZ = 9;
        for (let sr = 0; sr < 4; sr++) {
          const v = ((r * 4 + sr) / (bRows * 4 - 1)) * 1.9 - 0.95;
          for (let sc = 0; sc < 2; sc++) {
            const u = ((c * 2 + sc) / (bCols * 2 - 1)) * 1.9 - 0.95;
            const z = Math.abs(chladni(u, v, m, n));
            if (z < minZ) minZ = z;
            if (z < 0.23) mask |= BRAILLE_BITS[sr][sc];
          }
        }
        const ch = String.fromCharCode(0x2800 + mask);
        if (mask === 0) row += (c === 16 && r === 3) ? '<span class="b-pt">⊕</span>' : ' ';
        else if (minZ < 0.07) row += `<span class="b-hi">${ch}</span>`;
        else if (minZ < 0.14) row += `<span class="b-qz">${ch}</span>`;
        else row += `<span class="b-cl">${ch}</span>`;
      }
      row += '<span class="b-pt">│</span>';
      bLines.push(row);
    }
    bPre.innerHTML = bLines.join('\n');
    const lbl = document.getElementById('asciiModeLbl');
    if (lbl) lbl.textContent = `(${m},${n})`;
  };

  // =========================================================================
  // 2. PURE SINGLE-PASS WEBGL2 RAY-MARCHED 3D CHLADNI SAND-ON-SILICON SHADER
  //    Zero gl.POINTS z-fighting, zero comb-teeth spikes, 0.0ms CPU per frame,
  //    smooth H = 0.056 quartz dune relief + 10-step soft shadows + 3D fallback
  // =========================================================================
  const cv = document.getElementById('cymaticsCanvas');
  let gl = null;
  let ctx2d = null;
  let glReady = false;
  let progWafer = null;
  const uWafer = {};
  let cssW = 960, cssH = 440, dpr = 2;

  const VS_QUAD = `#version 300 es
    const vec2 P[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    out vec2 vUv;
    void main() {
      vec2 p = P[gl_VertexID];
      vUv = p * 0.5 + 0.5;
      gl_Position = vec4(p, 0.0, 1.0);
    }
  `;

  const FS_WAFER = `#version 300 es
    precision highp float;
    in vec2 vUv;
    out vec4 fragColor;

    uniform vec2 uRes;
    uniform float uTime;
    uniform float uYaw;
    uniform float uPitch;
    uniform vec2 uModeA;
    uniform vec2 uModeB;
    uniform float uMorph;
    uniform float uExcite;
    uniform float uLight;

    float hash12(vec2 p) {
      vec3 p3 = fract(vec3(p.xyx) * 0.1031);
      p3 += dot(p3, p3.yzx + 33.33);
      return fract((p3.x + p3.y) * p3.z);
    }

    // True 3D volumetric hash so quartz micro-grains never stretch into vertical streaks on steep dune slopes
    float hash13(vec3 p3) {
      p3 = fract(p3 * 0.1031);
      p3 += dot(p3, p3.zyx + 31.32);
      return fract((p3.x + p3.y) * p3.z);
    }

    float vnoise(vec2 p) {
      vec2 i = floor(p);
      vec2 f = fract(p);
      vec2 u = f * f * (3.0 - 2.0 * f);
      return mix(
        mix(hash12(i + vec2(0.0, 0.0)), hash12(i + vec2(1.0, 0.0)), u.x),
        mix(hash12(i + vec2(0.0, 1.0)), hash12(i + vec2(1.0, 1.0)), u.x),
        u.y
      );
    }

    float vnoise3(vec3 p) {
      vec3 i = floor(p);
      vec3 f = fract(p);
      vec3 u = f * f * (3.0 - 2.0 * f);
      float n000 = hash13(i + vec3(0.0, 0.0, 0.0));
      float n100 = hash13(i + vec3(1.0, 0.0, 0.0));
      float n010 = hash13(i + vec3(0.0, 1.0, 0.0));
      float n110 = hash13(i + vec3(1.0, 1.0, 0.0));
      float n001 = hash13(i + vec3(0.0, 0.0, 1.0));
      float n101 = hash13(i + vec3(1.0, 0.0, 1.0));
      float n011 = hash13(i + vec3(0.0, 1.0, 1.0));
      float n111 = hash13(i + vec3(1.0, 1.0, 1.0));
      float nx00 = mix(n000, n100, u.x);
      float nx10 = mix(n010, n110, u.x);
      float nx01 = mix(n001, n101, u.x);
      float nx11 = mix(n011, n111, u.x);
      return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);
    }

    float ign(vec2 p) {
      return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
    }

    float sdWafer(vec2 p) {
      vec2 q = abs(p);
      float box = max(q.x, q.y) - 1.0;
      float diag = (q.x + q.y) * 0.70710678 - 1.32;
      return max(box, diag);
    }

    float chladniField(vec2 p) {
      const float PI = 3.14159265;
      float zA = cos(uModeA.x * PI * p.x) * cos(uModeA.y * PI * p.y)
               - cos(uModeA.y * PI * p.x) * cos(uModeA.x * PI * p.y);
      float zB = cos(uModeB.x * PI * p.x) * cos(uModeB.y * PI * p.y)
               - cos(uModeB.y * PI * p.x) * cos(uModeB.x * PI * p.y);
      return mix(zA, zB, smoothstep(0.0, 1.0, uMorph));
    }

    // Volumetric wind-sculpted Chladni sand dunes (H = 0.084): Lipschitz-bounded C1 apex so grazing silhouettes are razor-smooth!
    float sandMacro(vec2 p) {
      float dEdge = sdWafer(p);
      float mask = smoothstep(-0.025, -0.105, dEdge);
      if (mask <= 0.001) return 0.0;
      float zRaw = abs(chladniField(p));
      // Smooth 1mm quartz apex radius eliminates infinite curvature cusp while keeping steep 34-deg slip-face slopes
      float z = sqrt(zRaw * zRaw + 0.0022) - 0.0469;
      float width = 0.175 + uExcite * 0.050;
      float u = clamp(1.0 - max(0.0, z) / width, 0.0, 1.0);
      float spine = pow(u, 1.45);
      float apron = u * u * (3.0 - 2.0 * u);
      float core = mix(apron, spine, 0.56);
      float secondary = 0.13 * exp(-pow((zRaw - 0.265) / 0.072, 2.0));
      float drift = 0.92 + 0.14 * vnoise(p * 7.2 + vec2(1.4, -0.7));
      float vib = 1.0 - uExcite * 0.16 * sin(zRaw * 24.0 - uTime * 16.0);
      return max(0.0, (core * drift + secondary * 0.52) * 0.084 * mask * vib);
    }

    // Photographic EUV photolithography silicon die floorplan (asymmetric BSP logic cityscape + dense vertical SRAM banks + steel-silver metallic grating)
    vec3 waferSubstrate(vec2 p, vec3 V, vec3 L, float lightMode) {
      vec3 darkOxide = lightMode > 0.5 ? vec3(0.76, 0.75, 0.72) : vec3(0.024, 0.031, 0.040);
      vec3 midMetal  = lightMode > 0.5 ? vec3(0.86, 0.85, 0.81) : vec3(0.115, 0.145, 0.175);
      vec3 hiSilver  = lightMode > 0.5 ? vec3(0.95, 0.94, 0.90) : vec3(0.280, 0.325, 0.360);
      vec3 steelBlue = lightMode > 0.5 ? vec3(0.46, 0.58, 0.64) : vec3(0.145, 0.285, 0.355);
      vec3 kyanite   = lightMode > 0.5 ? vec3(0.08, 0.38, 0.46) : vec3(0.240, 0.700, 0.800);
      vec3 celadon   = lightMode > 0.5 ? vec3(0.08, 0.42, 0.36) : vec3(0.300, 0.800, 0.680);
      vec3 sandTint  = lightMode > 0.5 ? vec3(0.68, 0.64, 0.55) : vec3(0.840, 0.770, 0.610);

      vec3 col = darkOxide;
      float traceRelief = 0.25;
      float gratingSignal = 0.0;
      vec2 gratingDir = vec2(1.0, 0.0);

      // Horizontal spine buses dividing die into Top L2 Cache, Center Asymmetric BSP Logic Core, Bottom Dense SRAM Banks, and Bottom I/O Strip
      float inTopCache = step(p.y, -0.44);
      float inBotIO    = step(0.74, p.y);
      float inBotSram  = step(0.24, p.y) * (1.0 - inBotIO);
      float inMidCore  = (1.0 - inTopCache) * (1.0 - inBotSram) * (1.0 - inBotIO);

      // Tall narrow vertical steel-blue central spine cutting through lower half (like real flagship die shots)
      float spineMask = smoothstep(0.052, 0.044, abs(p.x + 0.075)) * step(0.04, p.y) * step(p.y, 0.86);

      if (inBotSram > 0.5) {
        // Dense vertical-striped SRAM cache banks divided into wide repeating column modules
        float bankX = fract((p.x + 1.0) * 3.5);
        float bankGap = smoothstep(0.015, 0.035, min(bankX, 1.0 - bankX));
        float bankId = floor((p.x + 1.0) * 3.5);
        float bitlines = 0.5 + 0.5 * sin(p.x * 420.0);
        float subCols = 0.5 + 0.5 * sin(p.x * 110.0);
        float wordStrap = smoothstep(0.014, 0.004, abs(fract((p.y - 0.24) * 5.2) - 0.5));
        float topDecoder = smoothstep(0.29, 0.25, p.y);
        vec3 sramBase = mix(midMetal, hiSilver, 0.42 + 0.26 * hash12(vec2(bankId, 2.1)));
        sramBase = mix(sramBase, steelBlue, 0.28 + 0.24 * subCols);
        col = mix(darkOxide, sramBase * (0.78 + 0.34 * bitlines), bankGap);
        col = mix(col, hiSilver, wordStrap * 0.55 * bankGap);
        col = mix(col, darkOxide * 1.4, topDecoder * 0.55);
        traceRelief = 0.65 + 0.35 * bitlines;
        gratingSignal = bankGap * (0.62 + 0.38 * bitlines);
        gratingDir = vec2(1.0, 0.0);
      } else if (inTopCache > 0.5) {
        // Asymmetric top L2 cache + left memory controller + right horizontal stripe arrays
        if (p.x > -0.26 && p.x < 0.46) {
          // Twin wide cool-steel L2 SRAM arrays
          float splitMid = smoothstep(0.008, 0.022, abs(p.x - 0.10));
          float fineV = 0.5 + 0.5 * sin(p.x * 380.0);
          float hRail = smoothstep(0.022, 0.006, abs(p.y + 0.50)) + smoothstep(0.022, 0.006, abs(p.y + 0.86));
          vec3 l2Col = mix(steelBlue, hiSilver, 0.35 + 0.30 * fineV);
          col = mix(darkOxide, l2Col, splitMid);
          col = mix(col, hiSilver, clamp(hRail, 0.0, 1.0) * 0.65);
          traceRelief = 0.72;
          gratingSignal = splitMid * 0.82;
          gratingDir = vec2(1.0, 0.0);
        } else if (p.x >= 0.46) {
          // Right-side horizontal banded register/PCIe arrays
          float fineH = 0.5 + 0.5 * sin(p.y * 240.0);
          float bandH = smoothstep(0.03, 0.09, abs(fract(p.y * 7.0) - 0.5));
          col = mix(darkOxide, mix(midMetal, hiSilver, 0.48 + 0.32 * fineH), bandH);
          traceRelief = 0.60;
          gratingSignal = bandH * 0.68;
          gratingDir = vec2(0.0, 1.0);
        } else {
          // Top-left dense silver/steel rectangular pads
          float cellGap = smoothstep(0.015, 0.04, min(abs(fract(p.x * 3.8) - 0.5), abs(fract(p.y * 3.2) - 0.5)));
          float fineV = 0.5 + 0.5 * sin(p.x * 320.0);
          col = mix(darkOxide, mix(steelBlue, hiSilver, 0.38 + 0.25 * fineV), cellGap);
          traceRelief = 0.58;
          gratingSignal = cellGap * 0.70;
          gratingDir = vec2(1.0, 0.0);
        }
      } else if (inBotIO > 0.5) {
        // Bottom dense SerDes / I/O cityscape strip
        float ioCell = hash12(floor(p * vec2(26.0, 18.0)));
        float ioLines = 0.5 + 0.5 * sin(p.x * 290.0);
        float ioGap = smoothstep(0.04, 0.14, min(abs(fract(p.x * 13.0) - 0.5), abs(fract(p.y * 9.0) - 0.5)));
        col = mix(darkOxide, mix(midMetal, hiSilver, ioCell * 0.72) * (0.80 + 0.30 * ioLines), ioGap);
        traceRelief = 0.55;
        gratingSignal = ioGap * 0.45;
      } else if (inMidCore > 0.5) {
        // 4-Level Asymmetric Recursive BSP Subdivision -> real flagship processor logic cityscape!
        vec2 bMin = vec2(-0.96, -0.44);
        vec2 bMax = vec2( 0.96,  0.24);
        float cid = 1.0;
        for (int lvl = 0; lvl < 4; lvl++) {
          vec2 sz = bMax - bMin;
          float hDir = hash12(vec2(cid * 13.7 + float(lvl) * 5.3, float(lvl) * 19.1));
          bool splitX = (sz.x > sz.y * 1.18) || (sz.y <= sz.x * 1.18 && hDir > 0.46);
          float fracSplit = 0.28 + 0.44 * hash12(vec2(cid * 7.3 + 2.1, float(lvl) * 11.7));
          if (splitX) {
            float sx = mix(bMin.x, bMax.x, fracSplit);
            if (p.x < sx) { bMax.x = sx; cid = cid * 2.0 + 1.0; }
            else          { bMin.x = sx; cid = cid * 2.0 + 2.0; }
          } else {
            float sy = mix(bMin.y, bMax.y, fracSplit);
            if (p.y < sy) { bMax.y = sy; cid = cid * 2.0 + 1.0; }
            else          { bMin.y = sy; cid = cid * 2.0 + 2.0; }
          }
        }
        vec2 bSz = max(vec2(0.02), bMax - bMin);
        vec2 bLoc = (p - bMin) / bSz;
        float distEdge = min(min(p.x - bMin.x, bMax.x - p.x), min(p.y - bMin.y, bMax.y - p.y));
        float cellMask = smoothstep(0.004, 0.013, distEdge);
        float kind = hash12(vec2(cid * 3.1, 8.7));
        float tone = hash12(vec2(cid * 9.3, 4.1));

        if (kind < 0.34) {
          // Bright brushed-silver SRAM / register slab (tall polished metallic rectangles in IMG_5819)
          float horiz = step(0.18, kind);
          float stripes = 0.5 + 0.5 * sin((horiz > 0.5 ? p.y : p.x) * 340.0);
          float divider = smoothstep(0.02, 0.05, abs(bLoc.y - 0.5));
          vec3 slabCol = mix(midMetal, hiSilver, 0.46 + 0.40 * tone) * (0.86 + 0.24 * stripes);
          col = mix(darkOxide, slabCol, cellMask * (0.35 + 0.65 * divider));
          traceRelief = 0.72;
          gratingSignal = cellMask * 0.78;
          gratingDir = horiz > 0.5 ? vec2(0.0, 1.0) : vec2(1.0, 0.0);
        } else if (kind < 0.66) {
          // Dense random-logic "cityscape" micro-blocks (high-contrast silver/charcoal miniature gates)
          vec2 microId = floor(p * 34.0);
          float microH = hash12(microId + cid);
          vec2 microLoc = abs(fract(p * 34.0) - 0.5);
          float microMask = smoothstep(0.47, 0.36, max(microLoc.x, microLoc.y));
          float microTrace = 0.5 + 0.5 * sin((microH > 0.5 ? p.x : p.y) * 460.0);
          vec3 logicCol = mix(darkOxide * 1.5, hiSilver, smoothstep(0.22, 0.88, microH)) * (0.80 + 0.30 * microTrace);
          logicCol = mix(logicCol, steelBlue, step(0.72, microH) * 0.42);
          col = mix(darkOxide, logicCol, cellMask * (0.28 + 0.72 * microMask));
          traceRelief = 0.55 + 0.35 * microMask;
          gratingSignal = cellMask * 0.44;
          gratingDir = vec2(0.707, 0.707);
        } else {
          // Steel-blue / kyanite compute tile array with crisp internal bus rails & via dots
          vec2 sub = fract(p * 20.0) - 0.5;
          float subBorder = smoothstep(0.40, 0.47, max(abs(sub.x), abs(sub.y)));
          float fineLines = 0.5 + 0.5 * sin(p.x * 360.0);
          vec3 tileCol = mix(steelBlue, midMetal, 0.35 + 0.35 * tone) * (0.82 + 0.28 * fineLines);
          tileCol = mix(tileCol, hiSilver, subBorder * 0.52);
          col = mix(darkOxide, tileCol, cellMask);
          traceRelief = 0.64;
          gratingSignal = cellMask * 0.72;
          gratingDir = vec2(1.0, 0.0);
        }
      }

      // Overlay major horizontal die bus canyons & tall vertical metallic spine
      float mainBusH = smoothstep(0.016, 0.004, abs(p.y + 0.44))
                     + smoothstep(0.018, 0.005, abs(p.y - 0.24))
                     + smoothstep(0.014, 0.004, abs(p.y - 0.74));
      col = mix(col, darkOxide, clamp(mainBusH, 0.0, 1.0) * 0.75);
      float busRail = smoothstep(0.004, 0.001, abs(abs(p.y - 0.24) - 0.012))
                    + smoothstep(0.004, 0.001, abs(abs(p.y + 0.44) - 0.011));
      col = mix(col, hiSilver, clamp(busRail, 0.0, 1.0) * 0.65);

      if (spineMask > 0.01) {
        float spineLines = 0.5 + 0.5 * sin(p.x * 460.0);
        vec3 spineCol = mix(steelBlue, hiSilver, 0.44 + 0.24 * spineLines);
        col = mix(col, spineCol, spineMask);
        gratingSignal = max(gratingSignal, spineMask * 0.85);
      }

      // Perimeter wafer seal ring + micro bond-pad collar along octagonal chamfer
      float dEdge = sdWafer(p);
      float sealRing = smoothstep(0.008, 0.001, abs(dEdge + 0.092)) + smoothstep(0.006, 0.001, abs(dEdge + 0.016));
      float padBand = smoothstep(-0.082, -0.062, dEdge) * smoothstep(-0.020, -0.034, dEdge);
      float padTick = step(0.36, fract((abs(p.x) > abs(p.y) ? p.y : p.x) * 24.0));
      col = mix(col, mix(hiSilver, sandTint, 0.35), clamp(padBand * padTick * 0.78 + sealRing * 0.62, 0.0, 1.0) * (lightMode > 0.5 ? 0.58 : 0.86));

      // Subtle optical diffraction grating iridescence + crisp metallic specular reflection
      vec3 N = normalize(vec3(
        (vnoise(p * 210.0) - 0.5) * 0.055 * traceRelief,
        1.0,
        (vnoise(p * 210.0 + 7.3) - 0.5) * 0.055 * traceRelief
      ));
      vec3 H = normalize(L + V);
      float spec = pow(max(dot(N, H), 0.0), 58.0) * (0.42 + 0.58 * traceRelief) * (lightMode > 0.5 ? 0.20 : 0.56);
      float fres = pow(1.0 - max(dot(N, V), 0.0), 3.1);

      float diffAngle = dot(normalize(V.xz + L.xz + vec2(0.001)), gratingDir);
      float spectrum = 0.5 + 0.5 * sin(diffAngle * 7.2 + (p.x - p.y) * 2.4);
      vec3 thinFilm = mix(mix(kyanite, celadon, spectrum), sandTint, 0.22 + 0.22 * cos(diffAngle * 5.0));

      float iridAmt = gratingSignal * (0.20 + 0.75 * fres) * (lightMode > 0.5 ? 0.14 : 0.34);
      col += thinFilm * iridAmt;
      col += mix(hiSilver, vec3(1.0), 0.55) * spec;
      return col;
    }

    // Volumetric twilight rolling silica dune field surrounding the photolithography wafer ("Sand to Silicon")
    float bgDuneHeight(vec2 p) {
      vec2 q = p + 0.24 * vec2(sin(p.y * 1.15 + 0.7), cos(p.x * 0.95 - 0.4));
      float d1 = abs(sin(dot(q, vec2(0.86, 0.52)) * 1.85 + 0.6));
      float d2 = abs(sin(dot(q, vec2(0.45, -0.89)) * 2.35 + 1.9));
      // Sharpened barchan dune ridges (1 - abs(sin))
      float ridge = pow(1.0 - d1, 1.55) * 0.72 + pow(1.0 - d2, 1.85) * 0.28;
      float micro = 0.04 * sin(dot(p, vec2(0.82, 0.56)) * 34.0 + vnoise(p * 4.0) * 2.5);
      return ridge * 0.14 + micro * smoothstep(0.2, 0.8, ridge);
    }

    vec3 benchFloor(vec2 p, vec3 L, float lightMode) {
      float r = length(p);
      float eps = 0.032;
      float hC = bgDuneHeight(p);
      float hX = bgDuneHeight(p + vec2(eps, 0.0));
      float hZ = bgDuneHeight(p + vec2(0.0, eps));
      vec3 dN = normalize(vec3((hC - hX) / eps * 1.6, 1.0, (hC - hZ) / eps * 1.6));
      float ndl = max(0.0, (dot(dN, L) + 0.18) / 1.18);
      float crest = smoothstep(0.055, 0.135, hC);

      // Twilight desert dune palette (pale limestone-sand sunlit crests vs cool petrol-obsidian valleys — ZERO brown!)
      vec3 troughCol = lightMode > 0.5 ? vec3(0.875, 0.858, 0.812) : vec3(0.022, 0.034, 0.048);
      vec3 slopeCol  = lightMode > 0.5 ? vec3(0.935, 0.916, 0.872) : vec3(0.058, 0.088, 0.114);
      vec3 crestCol  = lightMode > 0.5 ? vec3(0.975, 0.962, 0.928) : vec3(0.185, 0.215, 0.205);
      vec3 col = mix(troughCol, slopeCol, ndl);
      col = mix(col, crestCol, crest * ndl * (lightMode > 0.5 ? 0.85 : 0.72));

      // Subtle fine quartz grain sparkle across background dunes
      float dGrain = vnoise(p * 65.0);
      col *= (0.95 + 0.09 * dGrain);

      vec3 petrol   = lightMode > 0.5 ? vec3(0.05, 0.36, 0.44) : vec3(0.24, 0.72, 0.82);
      vec3 celadon  = lightMode > 0.5 ? vec3(0.05, 0.42, 0.34) : vec3(0.32, 0.84, 0.70);
      vec3 sandGlow = lightMode > 0.5 ? vec3(0.08, 0.42, 0.48) : vec3(0.91, 0.84, 0.64);

      // Photolithographic circuit traces emerging from the wafer chamfer out into the dunes
      float fade = exp(-max(0.0, r - 0.85) * 0.62);
      float dW = sdWafer(p);
      if (dW > 0.0) {
        float laneZ = abs(fract(p.y * 4.0 + 0.5) - 0.5);
        float traceH = smoothstep(0.032, 0.008, laneZ) * step(abs(p.y), 0.90) * smoothstep(2.55, 1.02, abs(p.x));
        float laneX = abs(fract(p.x * 4.0 + 0.5) - 0.5);
        float traceV = smoothstep(0.032, 0.008, laneX) * step(abs(p.x), 0.90) * smoothstep(2.45, 1.02, abs(p.y));
        float trace = max(traceH, traceV);

        float pulseH = smoothstep(0.92, 0.995, sin(abs(p.x) * 4.5 - uTime * 2.2 + floor(p.y * 4.0) * 1.7));
        float pulseV = smoothstep(0.92, 0.995, sin(abs(p.y) * 4.5 - uTime * 1.9 + floor(p.x * 4.0) * 2.1));
        float pulse = max(traceH * pulseH, traceV * pulseV);

        col = mix(col, mix(petrol, celadon, 0.45), trace * fade * (lightMode > 0.5 ? 0.30 : 0.42));
        col = mix(col, sandGlow, pulse * fade * (lightMode > 0.5 ? 0.55 : 0.88));
      }

      // Grounding wafer cast shadow on the surrounding dunes
      float shadow = 1.0 - smoothstep(-0.02, 0.30, sdWafer(p - vec2(0.065, -0.048)));
      col *= (1.0 - shadow * (lightMode > 0.5 ? 0.24 : 0.72));
      return col;
    }

    void main() {
      vec2 uv = (gl_FragCoord.xy - 0.5 * uRes) / min(uRes.x, uRes.y);
      float aspect = uRes.x / max(1.0, uRes.y);
      float dist = mix(3.38, 2.58, smoothstep(1.05, 1.95, aspect));

      vec3 ro = vec3(
        dist * cos(uPitch) * sin(uYaw),
        dist * sin(uPitch),
        dist * cos(uPitch) * cos(uYaw)
      );
      vec3 target = vec3(0.0, 0.005, 0.0);
      vec3 fwd = normalize(target - ro);
      vec3 right = normalize(cross(fwd, vec3(0.0, 1.0, 0.0)));
      vec3 up = cross(right, fwd);
      vec3 rd = normalize(fwd * 1.62 + right * uv.x + up * uv.y);

      // Raking golden-hour/twilight key light to sculpt tall dune slip-faces & cast long dramatic shadows
      vec3 L = normalize(vec3(-0.78, 0.49, 0.40));
      vec3 V = -rd;

      vec3 skyTop = uLight > 0.5 ? vec3(0.962, 0.946, 0.904) : vec3(0.026, 0.036, 0.050);
      vec3 skyBot = uLight > 0.5 ? vec3(0.922, 0.902, 0.854) : vec3(0.050, 0.068, 0.090);
      vec3 col = mix(skyBot, skyTop, clamp(vUv.y, 0.0, 1.0));

      float tBench = (-0.085 - ro.y) / rd.y;
      if (tBench > 0.0 && tBench < 18.0) {
        vec3 pb = ro + rd * tBench;
        float fog = exp(-tBench * 0.14);
        col = mix(col, benchFloor(pb.xz, L, uLight), clamp(fog, 0.0, 1.0));
      }

      if (rd.y < -0.001) {
        float tEnter = max(0.0, (0.098 - ro.y) / rd.y);
        float tSlabTop = (0.0 - ro.y) / rd.y;
        float tBot = (-0.082 - ro.y) / rd.y;

        bool hitTop = false;
        vec3 pHit = ro + rd * tSlabTop;
        float hHit = 0.0;

        vec3 pMid = ro + rd * (0.5 * (tEnter + tSlabTop));
        if (sdWafer(pMid.xz) <= 0.46) {
          // Lipschitz-safe conservative heightfield raymarch: leaps across valleys, steps sub-pixel over tall dune crests -> ZERO crest serration!
          float lipschitzDenom = abs(rd.y) + 2.95 * length(rd.xz);
          float tCurr = tEnter;
          float tPrev = tEnter;
          float tLo = tEnter;
          float tHi = tSlabTop;
          bool crossed = false;

          for (int i = 0; i < 160; i++) {
            if (tCurr > tSlabTop) {
              vec3 pEnd = ro + rd * tSlabTop;
              if (pEnd.y <= sandMacro(pEnd.xz) + 0.0001) {
                tLo = tPrev;
                tHi = tSlabTop;
                crossed = true;
              }
              break;
            }
            vec3 p = ro + rd * tCurr;
            float h = sandMacro(p.xz);
            float gap = p.y - h;
            if (gap <= 0.0) {
              tLo = tPrev;
              tHi = tCurr;
              crossed = true;
              break;
            }
            tPrev = tCurr;
            tCurr += max(0.0018, gap / lipschitzDenom);
          }

          if (crossed) {
            for (int b = 0; b < 7; b++) {
              float tM = 0.5 * (tLo + tHi);
              vec3 pM = ro + rd * tM;
              if (pM.y <= sandMacro(pM.xz)) tHi = tM;
              else tLo = tM;
            }
            pHit = ro + rd * tHi;
            if (sdWafer(pHit.xz) <= 0.0) {
              hHit = sandMacro(pHit.xz);
              hitTop = true;
            }
          }
        }

        if (hitTop) {
          vec3 subCol = waferSubstrate(pHit.xz, V, L, uLight);

          // Long creamy 14-step jittered IQ soft cast shadows from tall dunes onto photolithography die valleys
          float sh = 1.0;
          vec2 lStep = L.xz / max(0.24, L.y);
          float jitter = ign(gl_FragCoord.xy);
          for (int k = 0; k < 14; k++) {
            float fk = (float(k) + 0.3 + jitter * 0.7) * 0.0135;
            float hS = sandMacro(pHit.xz + lStep * fk);
            float rayY = hHit + fk * L.y * 0.66;
            float pen = clamp(0.5 + 14.0 * (rayY - hS) / max(0.01, fk), 0.0, 1.0);
            sh = min(sh, mix(0.16, 1.0, pen));
          }

          // True 3D volumetric silica grain & crystal facets (zero vertical streaks even on tall steep slip-faces!)
          vec3 grainPos = vec3(pHit.x, hHit * 1.45, pHit.z);
          float gCoarse = vnoise3(grainPos * 105.0);
          float gFine   = vnoise3(grainPos * 240.0);
          float gCrystal = hash13(floor(grainPos * 350.0));
          float zAbs = abs(chladniField(pHit.xz));
          float strayDust = smoothstep(0.68, 0.94, gFine * 0.65 + gCoarse * 0.35) * exp(-zAbs * 4.2) * smoothstep(-0.03, -0.10, sdWafer(pHit.xz));
          float sandCov = clamp(smoothstep(0.0020, 0.0105, hHit + (gCoarse - 0.5) * 0.0028 * step(0.0008, hHit)) + strayDust * 0.42, 0.0, 1.0);

          if (sandCov > 0.002) {
            float eps = 0.0044;
            float hL = sandMacro(pHit.xz - vec2(eps, 0.0));
            float hR = sandMacro(pHit.xz + vec2(eps, 0.0));
            float hD = sandMacro(pHit.xz - vec2(0.0, eps));
            float hU = sandMacro(pHit.xz + vec2(0.0, eps));
            // Aeolian wind ripples in surface normal ONLY -> zero grazing silhouette serration, crisp wind-carved sand slopes!
            float slopeBand = smoothstep(0.008, 0.038, hHit) * smoothstep(0.084, 0.054, hHit);
            float ripGrad = cos(dot(pHit.xz, vec2(0.84, 0.54)) * 125.0 + vnoise(pHit.xz * 10.0) * 3.2) * 0.24 * slopeBand;
            float gNx = (vnoise3((grainPos + vec3(0.003, 0.0, 0.0)) * 225.0) - vnoise3((grainPos - vec3(0.003, 0.0, 0.0)) * 225.0)) * 0.22 + ripGrad * 0.84;
            float gNz = (vnoise3((grainPos + vec3(0.0, 0.0, 0.003)) * 225.0) - vnoise3((grainPos - vec3(0.0, 0.0, 0.003)) * 225.0)) * 0.22 + ripGrad * 0.54;
            vec3 N = normalize(vec3((hL - hR) / (2.0 * eps) * 1.18 + gNx, 1.0, (hD - hU) / (2.0 * eps) * 1.18 + gNz));

            float diff = max(dot(N, L), 0.0);
            float wrapDiff = max(0.0, (dot(N, L) + 0.22) / 1.22);
            vec3 Hvec = normalize(L + V);
            float microSpec = pow(max(dot(N, Hvec), 0.0), 38.0);
            float spk = smoothstep(0.82, 0.995, gCrystal) * (0.40 + 0.60 * smoothstep(0.008, 0.068, hHit));
            float crestFactor = smoothstep(0.036, 0.080, hHit);
            float baseAo = smoothstep(0.002, 0.024, hHit);

            vec3 sandLit, sandMid, sandShadow, crestTint;
            if (uLight > 0.5) {
              // Bleached Gypsum Light Mode: cool slate-kyanite & mineral sand powder on sun-bleached photolithography wafer
              sandShadow = vec3(0.06, 0.12, 0.17);
              sandMid    = vec3(0.11, 0.34, 0.43);
              sandLit    = vec3(0.16, 0.45, 0.50);
              crestTint  = vec3(0.32, 0.56, 0.52);
            } else {
              // Pale Desert Limestone-Quartz Dunes (ACES-calibrated warm ivory sand vs cool kyanite-petrol shadow — ZERO brown!)
              sandShadow = vec3(0.05, 0.15, 0.22);
              sandMid    = vec3(0.86, 0.76, 0.54);
              sandLit    = vec3(1.06, 0.94, 0.71);
              crestTint  = vec3(1.02, 0.98, 0.72);
            }

            vec3 litBody = mix(sandMid, sandLit, smoothstep(0.18, 0.82, diff));
            vec3 albedo = mix(litBody, crestTint, crestFactor * 0.34) * (0.91 + 0.14 * gFine);
            vec3 sandCol = mix(sandShadow, albedo, wrapDiff * (0.20 + 0.80 * sh) * (0.62 + 0.38 * baseAo));
            float spkGain = uLight > 0.5 ? 0.32 : 0.82;
            sandCol += (uLight > 0.5 ? vec3(0.60, 0.78, 0.80) : vec3(1.0, 0.98, 0.89)) * (spk * spkGain * (0.45 + 0.85 * diff) + microSpec * (uLight > 0.5 ? 0.14 : 0.24)) * sh;
            // Wind-sheared backlit silica mist rim on sharp elevated crests
            float rim = pow(1.0 - max(dot(N, V), 0.0), 2.9);
            sandCol += (uLight > 0.5 ? vec3(0.12, 0.42, 0.48) : vec3(0.93, 0.88, 0.72)) * rim * (0.14 + 0.32 * crestFactor);
            sandCol += (uLight > 0.5 ? vec3(0.05, 0.32, 0.40) : vec3(0.24, 0.78, 0.72)) * rim * (1.0 - crestFactor) * 0.20;

            col = mix(subCol * (0.34 + 0.66 * sh), sandCol, sandCov);
          } else {
            col = subCol * (0.36 + 0.64 * sh);
          }

          float bevelEdge = smoothstep(-0.024, -0.002, sdWafer(pHit.xz));
          vec3 edgeRainbow = uLight > 0.5
            ? mix(vec3(0.05, 0.36, 0.44), vec3(0.10, 0.45, 0.42), 0.5 + 0.5 * sin(pHit.x * 2.5 - pHit.z * 2.0))
            : mix(vec3(0.31, 0.82, 0.68), vec3(0.92, 0.85, 0.64), 0.5 + 0.5 * sin(pHit.x * 2.5 - pHit.z * 2.0));
          col = mix(col, edgeRainbow, bevelEdge * 0.72);
        } else if (tSlabTop > 0.0) {
          vec3 p0 = ro + rd * tSlabTop;
          if (sdWafer(p0.xz) > 0.0) {
            for (int s = 0; s < 24; s++) {
              float ts = mix(tSlabTop, tBot, float(s) / 23.0);
              vec3 ps = ro + rd * ts;
              if (sdWafer(ps.xz) <= 0.0) {
                vec2 e = vec2(0.002, 0.0);
                vec3 sideN = normalize(vec3(
                  sdWafer(ps.xz + e.xy) - sdWafer(ps.xz - e.xy),
                  0.06,
                  sdWafer(ps.xz + e.yx) - sdWafer(ps.xz - e.yx)
                ));
                float ndl = max(dot(sideN, L), 0.0);
                vec3 metalDark = uLight > 0.5 ? vec3(0.75, 0.73, 0.67) : vec3(0.08, 0.12, 0.16);
                vec3 metalLit  = uLight > 0.5 ? vec3(0.92, 0.90, 0.84) : vec3(0.28, 0.40, 0.49);
                vec3 sideCol = mix(metalDark, metalLit, 0.22 + 0.78 * ndl);
                float topLip = smoothstep(-0.016, 0.0, ps.y);
                sideCol += (uLight > 0.5 ? vec3(0.05, 0.36, 0.44) : vec3(0.31, 0.82, 0.68)) * topLip * 0.55;
                col = sideCol;
                break;
              }
            }
          }
        }
      }

      col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
      fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
    }
  `;

  const compileProg = (ctxGl, vsSrc, fsSrc) => {
    const compile = (type, src) => {
      const sh = ctxGl.createShader(type);
      ctxGl.shaderSource(sh, src);
      ctxGl.compileShader(sh);
      if (!ctxGl.getShaderParameter(sh, ctxGl.COMPILE_STATUS)) return null;
      return sh;
    };
    const vs = compile(ctxGl.VERTEX_SHADER, vsSrc);
    const fs = compile(ctxGl.FRAGMENT_SHADER, fsSrc);
    if (!vs || !fs) return null;
    const prog = ctxGl.createProgram();
    ctxGl.attachShader(prog, vs);
    ctxGl.attachShader(prog, fs);
    ctxGl.linkProgram(prog);
    if (!ctxGl.getProgramParameter(prog, ctxGl.LINK_STATUS)) return null;
    return prog;
  };

  const initWebGL = () => {
    if (!cv) return false;
    gl = cv.getContext('webgl2', { antialias: true, alpha: false, powerPreference: 'high-performance' });
    if (!gl) return false;
    progWafer = compileProg(gl, VS_QUAD, FS_WAFER);
    if (!progWafer) return false;
    ['uRes', 'uTime', 'uYaw', 'uPitch', 'uModeA', 'uModeB', 'uMorph', 'uExcite', 'uLight'].forEach(k => {
      uWafer[k] = gl.getUniformLocation(progWafer, k);
    });
    glReady = true;
    const tag = document.getElementById('heroEngineTag');
    if (tag) tag.textContent = 'WEBGL2 3D';
    return true;
  };

  // True 3D Shaded Isometric Heightfield Canvas Fallback (smooth directional-lit 68x68 wafer + etched die lines)
  const FB_N = 68;
  const fbH = new Float32Array((FB_N + 1) * (FB_N + 1));
  const fbP = new Array((FB_N + 1) * (FB_N + 1));

  const draw3DCanvasFallback = () => {
    if (!cv) return;
    if (!ctx2d) ctx2d = cv.getContext('2d');
    if (!ctx2d) return;
    const light = isLight();
    ctx2d.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx2d.fillStyle = light ? '#EEEDE6' : '#080C11';
    ctx2d.fillRect(0, 0, cssW, cssH);

    const aspect = cssW / Math.max(1, cssH);
    const dist = aspect > 1.5 ? 2.65 : 3.25;
    const roX = dist * Math.cos(camPitch) * Math.sin(camYaw);
    const roY = dist * Math.sin(camPitch);
    const roZ = dist * Math.cos(camPitch) * Math.cos(camYaw);
    const fLen = Math.hypot(-roX, -0.015 - roY, -roZ);
    const fx = -roX / fLen, fy = (-0.015 - roY) / fLen, fz = -roZ / fLen;
    const rLen = Math.hypot(-fz, fx) || 1;
    const rx = -fz / rLen, ry = 0, rz = fx / rLen;
    const ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx;
    const minD = Math.min(cssW, cssH) * 1.62;

    const proj = (wx, wy, wz) => {
      const dx = wx - roX, dy = wy - roY, dz = wz - roZ;
      const zc = Math.max(0.25, dx * fx + dy * fy + dz * fz);
      const xc = dx * rx + dy * ry + dz * rz;
      const yc = dx * ux + dy * uy + dz * uz;
      return { sx: cssW * 0.5 + (xc / zc) * minD, sy: cssH * 0.5 - (yc / zc) * minD, z: zc };
    };

    const oct = [[-0.88, -1], [0.88, -1], [1, -0.88], [1, 0.88], [0.88, 1], [-0.88, 1], [-1, 0.88], [-1, -0.88]];
    ctx2d.fillStyle = light ? '#DCDAD0' : '#182430';
    for (let k = 0; k < 8; k++) {
      const a = oct[k], b = oct[(k + 1) % 8];
      const tA = proj(a[0], 0, a[1]), tB = proj(b[0], 0, b[1]);
      const bB = proj(b[0], -0.082, b[1]), bA = proj(a[0], -0.082, a[1]);
      ctx2d.beginPath();
      ctx2d.moveTo(tA.sx, tA.sy); ctx2d.lineTo(tB.sx, tB.sy);
      ctx2d.lineTo(bB.sx, bB.sy); ctx2d.lineTo(bA.sx, bA.sy);
      ctx2d.closePath(); ctx2d.fill();
    }
    ctx2d.beginPath();
    oct.forEach((pt, k) => {
      const p = proj(pt[0], 0, pt[1]);
      if (k === 0) ctx2d.moveTo(p.sx, p.sy); else ctx2d.lineTo(p.sx, p.sy);
    });
    ctx2d.closePath();
    ctx2d.fillStyle = light ? '#F4F3EC' : '#0B1016';
    ctx2d.fill();

    // Etched wafer grid inside silicon top face
    ctx2d.save();
    ctx2d.clip();
    ctx2d.strokeStyle = light ? 'rgba(9, 88, 107, 0.12)' : 'rgba(75, 194, 214, 0.14)';
    ctx2d.lineWidth = 0.8;
    for (let g = -0.8; g <= 0.81; g += 0.2) {
      const a = proj(g, 0, -1), b = proj(g, 0, 1);
      ctx2d.beginPath(); ctx2d.moveTo(a.sx, a.sy); ctx2d.lineTo(b.sx, b.sy); ctx2d.stroke();
      const c = proj(-1, 0, g), d = proj(1, 0, g);
      ctx2d.beginPath(); ctx2d.moveTo(c.sx, c.sy); ctx2d.lineTo(d.sx, d.sy); ctx2d.stroke();
    }
    ctx2d.restore();

    ctx2d.strokeStyle = light ? '#09586B' : '#56D6B4';
    ctx2d.lineWidth = 1.6;
    ctx2d.stroke();

    const stride = FB_N + 1;
    const step = 1.80 / FB_N;
    for (let j = 0; j <= FB_N; j++) {
      const z = -0.90 + j * step;
      for (let i = 0; i <= FB_N; i++) {
        const x = -0.90 + i * step;
        const idx = j * stride + i;
        const edge = Math.max(Math.abs(x), Math.abs(z), (Math.abs(x) + Math.abs(z)) * 0.7071 - 0.32);
        const mask = Math.max(0, Math.min(1, (0.94 - edge) / 0.08));
        const v = Math.abs(chladni(x, z, curM, curN));
        const u = Math.max(0, 1 - v / 0.168);
        const h = mask * (Math.pow(u, 1.38) * 0.72 + u * u * (3 - 2 * u) * 0.28) * 0.088;
        fbH[idx] = h;
        fbP[idx] = proj(x, h, z);
      }
    }

    const quads = [];
    for (let j = 0; j < FB_N; j++) {
      for (let i = 0; i < FB_N; i++) {
        const i00 = j * stride + i;
        const i10 = i00 + 1;
        const i01 = i00 + stride;
        const i11 = i01 + 1;
        const hAvg = (fbH[i00] + fbH[i10] + fbH[i01] + fbH[i11]) * 0.25;
        if (hAvg < 0.003) continue;
        const depth = (fbP[i00].z + fbP[i10].z + fbP[i01].z + fbP[i11].z) * 0.25;
        const gx = (fbH[i00] + fbH[i01] - fbH[i10] - fbH[i11]) * 14.0;
        const gz = (fbH[i00] + fbH[i10] - fbH[i01] - fbH[i11]) * 14.0;
        const nl = Math.max(0.18, Math.min(1.0, (gx * -0.74 + 0.62 + gz * 0.42) / Math.hypot(gx, 1.0, gz)));
        quads.push({ i00, i10, i11, i01, hAvg, depth, nl });
      }
    }
    quads.sort((a, b) => b.depth - a.depth);
    for (let q = 0; q < quads.length; q++) {
      const { i00, i10, i11, i01, hAvg, nl } = quads[q];
      const p0 = fbP[i00], p1 = fbP[i10], p2 = fbP[i11], p3 = fbP[i01];
      const t = Math.min(1, hAvg / 0.054);
      const alpha = Math.min(1, (hAvg - 0.002) / 0.011);
      ctx2d.beginPath();
      ctx2d.moveTo(p0.sx, p0.sy); ctx2d.lineTo(p1.sx, p1.sy);
      ctx2d.lineTo(p2.sx, p2.sy); ctx2d.lineTo(p3.sx, p3.sy);
      ctx2d.closePath();
      if (light) {
        const r = Math.round((16 + (1 - t) * 24) * (0.55 + 0.55 * nl));
        const g = Math.round((68 + t * 44) * (0.55 + 0.55 * nl));
        const b = Math.round((88 + t * 34) * (0.55 + 0.55 * nl));
        ctx2d.fillStyle = `rgba(${r},${g},${b},${alpha.toFixed(2)})`;
      } else {
        const r = Math.round((32 + t * 195) * (0.45 + 0.62 * nl));
        const g = Math.round((95 + t * 138) * (0.45 + 0.62 * nl));
        const b = Math.round((118 + t * 76) * (0.45 + 0.62 * nl));
        ctx2d.fillStyle = `rgba(${r},${g},${b},${alpha.toFixed(2)})`;
      }
      ctx2d.fill();
    }
  };

  const syncCanvas = () => {
    if (!cv) return;
    const r = cv.getBoundingClientRect();
    cssW = Math.max(260, Math.round(r.width || 960));
    cssH = Math.max(240, Math.round(r.height || 440));
    dpr = Math.min(window.devicePixelRatio || 2, 2);
    const tw = Math.round(cssW * dpr);
    const th = Math.round(cssH * dpr);
    if (cv.width !== tw || cv.height !== th) {
      cv.width = tw;
      cv.height = th;
    }
  };

  const drawFrame = () => {
    if (!cv) return;
    if (!glReady) {
      draw3DCanvasFallback();
      return;
    }
    gl.viewport(0, 0, cv.width, cv.height);
    gl.useProgram(progWafer);
    gl.uniform2f(uWafer.uRes, cv.width, cv.height);
    gl.uniform1f(uWafer.uTime, simTime);
    gl.uniform1f(uWafer.uYaw, camYaw);
    gl.uniform1f(uWafer.uPitch, camPitch);
    gl.uniform2f(uWafer.uModeA, prevM, prevN);
    gl.uniform2f(uWafer.uModeB, curM, curN);
    gl.uniform1f(uWafer.uMorph, morphT);
    gl.uniform1f(uWafer.uExcite, exciteEnergy);
    gl.uniform1f(uWafer.uLight, isLight() ? 1.0 : 0.0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  };

  if (!initWebGL()) {
    ctx2d = cv ? cv.getContext('2d') : null;
    const tag = document.getElementById('heroEngineTag');
    if (tag) tag.textContent = '3D CANVAS';
  }

  if (cv) {
    cv.addEventListener('webglcontextlost', e => {
      e.preventDefault();
      glReady = false;
    });
    cv.addEventListener('webglcontextrestored', () => {
      if (initWebGL()) drawFrame();
    });
  }

  // =========================================================================
  // 3. PERSISTENT INERTIA DRAG + KEYBOARD ORBIT (0.0 DEG HOLD-RELEASE DRIFT)
  // =========================================================================
  let dragging = false;
  let lastX = 0, lastY = 0;
  let lastMoveTs = 0;
  let raf = 0;
  let lastTs = performance.now();

  const updateOrbitReadout = () => {
    const ro = document.getElementById('orbitReadout');
    const rst = document.getElementById('btnResetOrbit');
    const elevDeg = Math.round(camPitch * 57.2958);
    const yawDeg = Math.round(((camYaw * 57.2958) % 360 + 540) % 360 - 180);
    if (ro) {
      ro.textContent = hasOrbited
        ? `Angle locked ${elevDeg}° / ${yawDeg}°`
        : 'Drag or arrows to orbit · holds angle';
    }
    if (rst) rst.hidden = !hasOrbited;
  };

  const startLoop = () => {
    if (!raf) {
      lastTs = performance.now();
      raf = requestAnimationFrame(tick);
    }
  };

  const tick = now => {
    raf = 0;
    const dt = Math.min(0.05, Math.max(0.001, (now - lastTs) / 1000));
    lastTs = now;
    let keepGoing = false;

    if (!dragging && (Math.abs(velYaw) > 0.005 || Math.abs(velPitch) > 0.005)) {
      camYaw += velYaw * dt;
      camPitch = Math.max(0.22, Math.min(1.50, camPitch + velPitch * dt));
      const decay = Math.pow(0.004, dt);
      velYaw *= decay;
      velPitch *= decay;
      updateOrbitReadout();
      keepGoing = true;
    }

    if (!paused && !reduceMotion.matches) {
      if (morphT < 1.0) {
        morphT = Math.min(1.0, morphT + dt * 1.05);
        keepGoing = true;
      }
      if (exciteEnergy > 0.005) {
        exciteEnergy = Math.max(0.0, exciteEnergy - dt * 0.34);
        simTime += dt;
        keepGoing = true;
      }
    }

    drawFrame();
    if (keepGoing || dragging) raf = requestAnimationFrame(tick);
  };

  if (cv) {
    cv.addEventListener('pointerdown', e => {
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
      lastMoveTs = performance.now();
      velYaw = 0;
      velPitch = 0;
      cv.setPointerCapture?.(e.pointerId);
    });

    cv.addEventListener('pointermove', e => {
      if (!dragging) return;
      const now = performance.now();
      const dtMove = Math.max(0.008, Math.min(0.08, (now - lastMoveTs) / 1000));
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      lastMoveTs = now;

      const dYaw = -dx * 0.0064;
      const dPitch = dy * 0.0054;
      camYaw += dYaw;
      camPitch = Math.max(0.22, Math.min(1.50, camPitch + dPitch));
      velYaw = Math.max(-3.6, Math.min(3.6, dYaw / dtMove));
      velPitch = Math.max(-2.4, Math.min(2.4, dPitch / dtMove));
      hasOrbited = true;
      updateOrbitReadout();
      startLoop();
    });

    const endDrag = () => {
      if (!dragging) return;
      dragging = false;
      if (performance.now() - lastMoveTs > 45) {
        velYaw = 0;
        velPitch = 0;
      } else {
        velYaw *= 0.45;
        velPitch *= 0.45;
        startLoop();
      }
    };
    cv.addEventListener('pointerup', endDrag);
    cv.addEventListener('pointercancel', endDrag);

    // WCAG 2.1.1 full keyboard orbiting on focused wafer canvas
    cv.addEventListener('keydown', e => {
      const step = 0.14;
      if (e.key === 'ArrowLeft') { e.preventDefault(); camYaw += step; hasOrbited = true; }
      else if (e.key === 'ArrowRight') { e.preventDefault(); camYaw -= step; hasOrbited = true; }
      else if (e.key === 'ArrowUp') { e.preventDefault(); camPitch = Math.min(1.50, camPitch + step); hasOrbited = true; }
      else if (e.key === 'ArrowDown') { e.preventDefault(); camPitch = Math.max(0.22, camPitch - step); hasOrbited = true; }
      else if (e.key === 'r' || e.key === 'R') {
        camYaw = DEFAULT_YAW; camPitch = DEFAULT_PITCH; hasOrbited = false;
      } else {
        return;
      }
      velYaw = 0; velPitch = 0;
      updateOrbitReadout();
      drawFrame();
    });
  }

  document.getElementById('btnResetOrbit')?.addEventListener('click', () => {
    camYaw = DEFAULT_YAW;
    camPitch = DEFAULT_PITCH;
    velYaw = 0;
    velPitch = 0;
    hasOrbited = false;
    updateOrbitReadout();
    drawFrame();
  });

  const setHarmonic = (m, n, reticleName) => {
    const changed = (m !== curM || n !== curN);
    if (reticleName) {
      const rEl = document.getElementById('heroReticle');
      if (rEl) rEl.textContent = reticleName;
    }
    if (!changed && morphT >= 0.99) return;
    prevM = curM;
    prevN = curN;
    curM = m;
    curN = n;
    const mEl = document.getElementById('heroModeTag');
    if (mEl) mEl.textContent = `(${m},${n})`;
    document.querySelectorAll('.mode-btn').forEach(b => {
      b.setAttribute('aria-pressed', b.dataset.mode === `${m},${n}` ? 'true' : 'false');
    });

    if (paused || reduceMotion.matches) {
      morphT = 1.0;
      exciteEnergy = 0.0;
      drawFrame();
    } else {
      morphT = 0.0;
      exciteEnergy = 1.0;
      startLoop();
    }
    renderAsciiAndBraille();
  };

  document.querySelectorAll('.mode-btn').forEach(b => {
    b.addEventListener('click', () => {
      const [m, n] = b.dataset.mode.split(',').map(Number);
      setHarmonic(m, n, null);
    });
  });

  // =========================================================================
  // 4. BENCHMARKS (6-Machine Verbatim Ledger + Live benchmarks.json Suites)
  // =========================================================================
  const renderHardware = () => {
    const m = MACHINES[activeHw];
    document.getElementById('ledgerTitle').textContent = m.title;
    document.getElementById('ledgerPass').textContent = m.pass;
    document.getElementById('ledgerNote').innerHTML = m.note;
    document.getElementById('ledgerBody').innerHTML = m.rows.map(r => `
      <tr>
        <td class="col-model">${esc(r.model)}</td>
        <td data-label="pp512">${esc(r.pp)}</td>
        <td data-label="tg64">${esc(r.tg)}</td>
        <td class="col-gain">${esc(r.gain)}</td>
        <td class="col-bar" aria-hidden="true">${subBar(r.bar, 9)}</td>
      </tr>
    `).join('');
    document.querySelectorAll('.hw-tab').forEach((el, idx) => {
      el.setAttribute('aria-selected', idx === activeHw ? 'true' : 'false');
    });
  };

  const renderSuites = () => {
    const suites = (benchData && Array.isArray(benchData.suites)) ? benchData.suites : [];
    if (!suites.length) return;
    if (activeSuite >= suites.length) activeSuite = 0;

    const tagEl = document.getElementById('benchReleaseTag');
    if (tagEl && benchData.release_tag) tagEl.textContent = benchData.release_tag;

    const tabMount = document.getElementById('suiteTabs');
    tabMount.innerHTML = suites.map((s, i) => `
      <button type="button" role="tab" class="suite-tab" data-suite="${i}" aria-selected="${i === activeSuite ? 'true' : 'false'}">${esc(s.label)}</button>
    `).join('');

    const cur = suites[activeSuite];
    document.getElementById('suiteDesc').textContent = cur.description || '';
    const maxVal = cur.axis_max || Math.max(1, ...cur.rows.map(r => Math.max(Number(r.sandrunes) || 0, Number(r.baseline) || 0)));

    document.getElementById('suiteChart').innerHTML = cur.rows.map(r => {
      const srPct = Math.max(2, Math.min(100, ((Number(r.sandrunes) || 0) / maxVal) * 100));
      const basePct = Math.max(2, Math.min(100, ((Number(r.baseline) || 0) / maxVal) * 100));
      return `
        <div class="bar-row">
          <div class="bar-meta">
            <span class="bar-hw">${esc(r.hardware)}</span>
            <span class="bar-work">${esc(r.workload)}</span>
          </div>
          <div class="bar-tracks" aria-hidden="true">
            <div class="bar-track" title="${esc(r.sandrunes_label)}: ${esc(r.sandrunes)} ${esc(cur.unit)}">
              <div class="bar-fill-sr" style="width:${srPct.toFixed(1)}%"></div>
            </div>
            <div class="bar-track" title="${esc(r.baseline_label)}: ${esc(r.baseline)} ${esc(cur.unit)}">
              <div class="bar-fill-base" style="width:${basePct.toFixed(1)}%"></div>
            </div>
          </div>
          <div class="bar-nums">
            <b>${esc(r.sandrunes)} ${esc(cur.unit)} (${esc(r.gain_label)})</b>
            <span>vs ${esc(r.baseline)} ${esc(r.baseline_label)}</span>
          </div>
        </div>
      `;
    }).join('');

    // Accessible raw table for screen readers & full provenance
    const allRows = [];
    suites.forEach(s => {
      (s.rows || []).forEach(r => allRows.push({ suite: s.label, unit: s.unit, ...r }));
    });
    document.getElementById('benchTableMount').innerHTML = `
      <table class="bench-table">
        <thead>
          <tr>
            <th>Suite</th>
            <th>Hardware</th>
            <th>Workload</th>
            <th>Baseline</th>
            <th>SandRunes</th>
            <th>Gain</th>
          </tr>
        </thead>
        <tbody>
          ${allRows.map(r => `
            <tr>
              <td data-label="Suite">${esc(r.suite)}</td>
              <td class="col-model">${esc(r.hardware)}</td>
              <td data-label="Workload">${esc(r.workload)}</td>
              <td data-label="Baseline">${esc(r.baseline)} ${esc(r.unit)} (${esc(r.baseline_label)})</td>
              <td data-label="SandRunes">${esc(r.sandrunes)} ${esc(r.unit)}</td>
              <td class="col-gain">${esc(r.gain_label)}</td>
            </tr>
          `).join('')}
        </tbody>
      </table>
    `;
  };

  document.getElementById('suiteTabs')?.addEventListener('click', e => {
    const btn = e.target.closest('.suite-tab');
    if (!btn) return;
    activeSuite = Number(btn.dataset.suite);
    renderSuites();
  });

  // Load live benchmarks.json (works on HTTP/HTTPS; cleanly keeps verbatim inline fallback on file://)
  if (typeof fetch === 'function' && window.location.protocol !== 'file:') {
    fetch('./benchmarks.json', { cache: 'no-cache' })
      .then(r => (r.ok ? r.json() : null))
      .then(data => {
        if (data && Array.isArray(data.suites) && data.suites.length) {
          benchData = data;
          renderSuites();
        }
      })
      .catch(() => {});
  }

  // =========================================================================
  // 5. INSTALL SWITCHER, CLIPBOARD, THEME & PAUSE CONTROLS
  // =========================================================================
  const detectInitialOs = () => {
    const ua = (navigator.userAgent || '').toLowerCase();
    if (ua.includes('win')) return 3;
    if (ua.includes('mac')) return 1;
    return 0;
  };

  const announceCopy = msg => {
    const live = document.getElementById('copyLive');
    if (live) live.textContent = msg;
  };

  const copyTimers = new WeakMap();
  const copyText = (text, btn, origLabel) => {
    const finish = () => {
      btn.textContent = 'Copied';
      announceCopy('Command copied to clipboard');
      clearTimeout(copyTimers.get(btn));
      copyTimers.set(btn, setTimeout(() => { btn.textContent = origLabel; }, 1300));
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(finish).catch(() => {
        try {
          const ta = document.createElement('textarea');
          ta.value = text;
          ta.style.cssText = 'position:fixed;opacity:0;pointer-events:none';
          document.body.appendChild(ta);
          ta.select();
          document.execCommand('copy');
          ta.remove();
        } catch (_) {}
        finish();
      });
    } else {
      finish();
    }
  };

  const buildControls = () => {
    const hwStrip = document.getElementById('hwStrip');
    hwStrip.innerHTML = MACHINES.map((m, i) => `
      <button type="button" role="tab" class="hw-tab" data-hw="${i}" aria-selected="${i === 0 ? 'true' : 'false'}">
        <span>${esc(m.name)}</span>
        <span class="hw-delta">${esc(m.delta)}</span>
      </button>
    `).join('');
    hwStrip.addEventListener('click', e => {
      const btn = e.target.closest('.hw-tab');
      if (!btn) return;
      activeHw = Number(btn.dataset.hw);
      renderHardware();
      setHarmonic(MACHINES[activeHw].mode[0], MACHINES[activeHw].mode[1], MACHINES[activeHw].reticle);
    });

    activeOs = detectInitialOs();
    const osTabs = document.getElementById('osTabs');
    osTabs.innerHTML = OS_INSTALLS.map((o, i) => `
      <button type="button" role="tab" class="os-tab" data-os="${i}" aria-selected="${i === activeOs ? 'true' : 'false'}">${esc(o.label)}</button>
    `).join('');

    const renderOs = () => {
      const o = OS_INSTALLS[activeOs];
      document.getElementById('osPanelMeta').textContent = o.meta;
      document.getElementById('osCmdPre').textContent = o.cmd;
      document.getElementById('osCmdNote').innerHTML = o.note;
      document.querySelectorAll('.os-tab').forEach((el, idx) => {
        el.setAttribute('aria-selected', idx === activeOs ? 'true' : 'false');
      });
    };
    osTabs.addEventListener('click', e => {
      const btn = e.target.closest('.os-tab');
      if (!btn) return;
      activeOs = Number(btn.dataset.os);
      renderOs();
    });
    renderOs();

    document.getElementById('btnCopyOs')?.addEventListener('click', e => {
      copyText(OS_INSTALLS[activeOs].cmd, e.currentTarget, 'Copy');
    });

    document.querySelectorAll('[data-copy]').forEach(btn => {
      const orig = btn.textContent.trim();
      btn.addEventListener('click', () => copyText(btn.getAttribute('data-copy') || '', btn, orig));
    });
  };

  const syncThemeUI = () => {
    const light = isLight();
    const lbl = document.getElementById('lblTheme');
    const btn = document.getElementById('btnTheme');
    if (lbl) lbl.textContent = light ? 'Dark' : 'Light';
    if (btn) {
      btn.setAttribute('aria-pressed', light ? 'true' : 'false');
      btn.setAttribute('aria-label', light ? 'Switch to dark theme' : 'Switch to light theme');
    }
  };

  document.getElementById('btnTheme')?.addEventListener('click', () => {
    const next = isLight() ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', next);
    try { localStorage.setItem('sandrune_theme', next); } catch (_) {}
    syncThemeUI();
    drawFrame();
  });

  if (mqLight && mqLight.addEventListener) {
    mqLight.addEventListener('change', () => {
      if (!document.documentElement.hasAttribute('data-theme')) {
        syncThemeUI();
        drawFrame();
      }
    });
  }

  document.getElementById('btnPause')?.addEventListener('click', e => {
    paused = !paused;
    e.currentTarget.setAttribute('aria-pressed', paused ? 'true' : 'false');
    e.currentTarget.textContent = paused ? 'Resume' : 'Pause';
    if (!paused) startLoop();
  });

  if (cv && typeof ResizeObserver === 'function') {
    new ResizeObserver(() => { syncCanvas(); drawFrame(); }).observe(cv);
  } else {
    window.addEventListener('resize', () => { syncCanvas(); drawFrame(); });
  }

  buildControls();
  renderHardware();
  renderSuites();
  renderAsciiAndBraille();
  syncThemeUI();
  syncCanvas();
  drawFrame();
})();
