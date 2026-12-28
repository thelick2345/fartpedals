/* はちみー Pedal 控制面板 */
const CIRC = 2 * Math.PI * 26;
const ARC = CIRC * 0.75;          // 270° 行程

const S = {
  params: {},
  specs: [],
  groups: [],
  presets: [],
  devices: [],
  activePreset: null,
  updaters: {},
};

/* ------------------------------------------------------------ 小工具 */
const $ = (sel) => document.querySelector(sel);

async function getJSON(url) {
  const r = await fetch(url);
  return r.json();
}

async function postJSON(url, body) {
  const r = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body || {}),
  });
  return r.json();
}

const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];

function freqToNote(f) {
  if (!f || f <= 0) return '—';
  const midi = Math.round(69 + 12 * Math.log2(f / 440));
  return NOTE_NAMES[((midi % 12) + 12) % 12] + (Math.floor(midi / 12) - 1);
}

function fmt(v, spec) {
  const step = spec.step || 0.1;
  const dec = step >= 1 ? 0 : (step >= 0.1 ? 1 : 2);
  let num = Number(v).toFixed(dec);
  const signed = spec.unit === 'dB' || spec.unit === '半音';
  if (signed && Number(v) > 0) num = '+' + num;
  return spec.unit ? `${num} ${spec.unit}` : num;
}

function injectDefs() {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('width', '0');
  svg.setAttribute('height', '0');
  svg.style.position = 'absolute';
  const defs = document.createElementNS(ns, 'defs');
  const grad = document.createElementNS(ns, 'linearGradient');
  grad.setAttribute('id', 'honeyGrad');
  grad.setAttribute('x1', '0'); grad.setAttribute('y1', '0');
  grad.setAttribute('x2', '1'); grad.setAttribute('y2', '1');
  [['0%', '#ffc43c'], ['100%', '#ff8a3d']].forEach(([off, col]) => {
    const stop = document.createElementNS(ns, 'stop');
    stop.setAttribute('offset', off);
    stop.setAttribute('stop-color', col);
    grad.appendChild(stop);
  });
  defs.appendChild(grad);
  svg.appendChild(defs);
  document.body.appendChild(svg);
}

/* ------------------------------------------------------ 参数写入（节流） */
let pending = {};
let flushTimer = null;

function flushParams() {
  flushTimer = null;
  const body = { params: pending };
  pending = {};
  postJSON('/api/param', body).catch(() => {});
}

function setParam(key, value) {
  S.params[key] = value;
  if (S.updaters[key]) S.updaters[key](value);
  pending[key] = value;
  if (!flushTimer) flushTimer = setTimeout(flushParams, 40);
}

/* --------------------------------------------------------------- 控件 */
function makeKnob(spec) {
  const el = document.createElement('div');
  el.className = 'knob';
  el.innerHTML = `
    <svg viewBox="0 0 64 64">
      <circle class="dial-track" cx="32" cy="32" r="26" transform="rotate(225 32 32)"
              stroke-dasharray="${ARC.toFixed(2)} ${CIRC.toFixed(2)}"></circle>
      <circle class="dial-fill" cx="32" cy="32" r="26" transform="rotate(225 32 32)"
              stroke-dasharray="0 ${CIRC.toFixed(2)}"></circle>
      <line class="dial-pointer" x1="32" y1="32" x2="32" y2="11"></line>
    </svg>
    <div class="kname"></div>
    <div class="kval"></div>`;
  const nameEl = el.querySelector('.kname');
  const valEl = el.querySelector('.kval');
  const fill = el.querySelector('.dial-fill');
  const ptr = el.querySelector('.dial-pointer');
  nameEl.textContent = spec.label;
  if (spec.hint) el.title = spec.hint;

  const update = (v) => {
    const span = (spec.max - spec.min) || 1;
    const p = Math.max(0, Math.min(1, (Number(v) - spec.min) / span));
    fill.setAttribute('stroke-dasharray', `${(p * ARC).toFixed(2)} ${CIRC.toFixed(2)}`);
    ptr.style.transform = `rotate(${(-135 + p * 270).toFixed(1)}deg)`;
    valEl.textContent = fmt(v, spec);
  };

  el.addEventListener('pointerdown', (ev) => {
    ev.preventDefault();
    el.setPointerCapture(ev.pointerId);
    const startY = ev.clientY;
    const startV = Number(S.params[spec.key]);
    const span = spec.max - spec.min;
    const scale = ev.shiftKey ? 0.16 : 1;
    const onMove = (e) => {
      const dy = startY - e.clientY;
      let v = startV + (dy / 170) * span * scale;
      v = Math.max(spec.min, Math.min(spec.max, v));
      v = Math.round(v / spec.step) * spec.step;
      v = Number(v.toFixed(6));
      setParam(spec.key, v);
    };
    const onUp = (e) => {
      el.removeEventListener('pointermove', onMove);
      el.removeEventListener('pointerup', onUp);
      try { el.releasePointerCapture(e.pointerId); } catch (_) { /* noop */ }
    };
    el.addEventListener('pointermove', onMove);
    el.addEventListener('pointerup', onUp);
  });

  el.addEventListener('dblclick', () => setParam(spec.key, spec.default));

  S.updaters[spec.key] = update;
  update(S.params[spec.key]);
  return el;
}

function makeSwitch(spec) {
  const row = document.createElement('div');
  row.className = 'row';
  const left = document.createElement('div');
  left.innerHTML = `<div class="rlabel">${spec.label}</div>` +
    (spec.hint ? `<div class="rhint">${spec.hint}</div>` : '');
  const btn = document.createElement('button');
  btn.className = 'toggle';
  const update = (v) => btn.classList.toggle('on', !!v);
  btn.addEventListener('click', () => setParam(spec.key, !S.params[spec.key]));
  row.append(left, btn);
  S.updaters[spec.key] = update;
  update(S.params[spec.key]);
  return row;
}

function makeEnum(spec) {
  const row = document.createElement('div');
  row.className = 'row';
  const left = document.createElement('div');
  left.innerHTML = `<div class="rlabel">${spec.label}</div>` +
    (spec.hint ? `<div class="rhint">${spec.hint}</div>` : '');
  const segs = document.createElement('div');
  segs.className = 'segs';
  const btns = {};
  spec.options.forEach((opt) => {
    const b = document.createElement('button');
    b.className = 'seg';
    b.textContent = opt;
    b.addEventListener('click', () => setParam(spec.key, opt));
    btns[opt] = b;
    segs.appendChild(b);
  });
  const update = (v) => {
    Object.entries(btns).forEach(([k, b]) => b.classList.toggle('on', k === v));
  };
  row.append(left, segs);
  S.updaters[spec.key] = update;
  update(S.params[spec.key]);
  return row;
}

/* ------------------------------------------------------------ 渲染面板 */
function renderControls() {
  const host = $('#controls');
  host.innerHTML = '';
  for (const g of S.groups) {
    const specs = S.specs.filter((s) => s.group === g.key);
    if (!specs.length) continue;
    const card = document.createElement('div');
    card.className = 'card';
    const h = document.createElement('h2');
    h.textContent = g.label;
    card.appendChild(h);

    const knobs = specs.filter((s) => (s.kind || 'knob') === 'knob');
    const others = specs.filter((s) => (s.kind || 'knob') !== 'knob');

    if (knobs.length) {
      const wrap = document.createElement('div');
      wrap.className = 'knobs';
      knobs.forEach((s) => wrap.appendChild(makeKnob(s)));
      card.appendChild(wrap);
    }
    others.forEach((s) => {
      card.appendChild(s.kind === 'switch' ? makeSwitch(s) : makeEnum(s));
    });
    host.appendChild(card);
  }
}

function renderPresets() {
  const host = $('#presets');
  host.innerHTML = '';
  S.presets.forEach((p) => {
    const b = document.createElement('button');
    b.className = 'preset' + (p.name === S.activePreset ? ' active' : '');
    b.innerHTML = `<span class="p-label">${p.label}</span>` +
      `<span class="p-blurb">${p.blurb || ''}</span>`;
    b.addEventListener('click', async () => {
      const res = await postJSON('/api/preset', { name: p.name });
      if (res.ok) {
        S.activePreset = p.name;
        Object.assign(S.params, res.params);
        Object.entries(S.params).forEach(([k, v]) => S.updaters[k] && S.updaters[k](v));
        renderPresets();
      }
    });
    host.appendChild(b);
  });
}

function renderDevices() {
  const inSel = $('#dev-in');
  const outSel = $('#dev-out');
  const chSel = $('#ch-in');
  inSel.innerHTML = '';
  outSel.innerHTML = '';
  chSel.innerHTML = '';
  S.devices.forEach((d) => {
    if (d.in_ch > 0) {
      const o = document.createElement('option');
      o.value = d.index;
      o.textContent = `${d.name} (${d.in_ch} in)`;
      inSel.appendChild(o);
    }
    if (d.out_ch > 0) {
      const o = document.createElement('option');
      o.value = d.index;
      o.textContent = `${d.name} (${d.out_ch} out)`;
      outSel.appendChild(o);
    }
  });
  const rig = (S.state && S.state.rig) || {};
  if (rig.stream_in != null) inSel.value = String(rig.stream_in);
  if (rig.stream_out != null) outSel.value = String(rig.stream_out);
  for (let c = 0; c < 4; c += 1) {
    const o = document.createElement('option');
    o.value = String(c);
    o.textContent = `输入 ${c + 1}`;
    chSel.appendChild(o);
  }
  chSel.value = String(rig.input_channel ?? 0);
}

/* ------------------------------------------------------------- 遥测刷新 */
function updateTelemetry(t) {
  const st = $('#badge-status');
  const live = !!t.running;
  st.textContent = live ? '● 实时运行' : '○ 未连接';
  st.className = 'badge ' + (live ? 'live' : 'dead');
  $('#badge-sr').textContent = `${t.sr || '—'} Hz`;
  const engLat = t.latency_ms || 0;
  const ioLat = t.io_latency_ms || 0;
  $('#badge-latency').textContent =
    `延迟 引擎 ${engLat.toFixed(1)} + 声卡 ${ioLat.toFixed(0)} = ${(engLat + ioLat).toFixed(0)} ms`;
  $('#badge-cpu').textContent = `CPU ${((t.cpu || 0) * 100).toFixed(1)}%`;

  const voiced = t.f0 > 0 && (t.conf || 0) > 0.45;
  $('#note-name').textContent = voiced ? freqToNote(t.f0) : '—';
  $('#note-hz').textContent = t.f0 > 0 ? `${t.f0.toFixed(1)} Hz` : '—';
  $('#conf-fill').style.width = `${Math.round((t.conf || 0) * 100)}%`;
  $('#stat-ratio').textContent = `${(t.ratio || 0).toFixed(3)}×`;
  $('#stat-in').textContent = `${(t.in_peak || 0).toFixed(3)}`;
  $('#stat-out').textContent = `${(t.out_peak || 0).toFixed(3)}`;
  $('#stat-xruns').textContent = String(t.xruns || 0);
  $('#status-line').textContent = t.status || '';
}

async function poll() {
  try {
    const t = await getJSON('/api/telemetry');
    S.telemetry = t;
    updateTelemetry(t);
    const b = $('#btn-rec');
    if (b) {
      const on = !!t.recording;
      b.textContent = on ? '■ 停止录音' : '● 开始录音';
      b.classList.toggle('recording', on);
      if (on) $('#rec-status').textContent = `正在录 → ${t.record_path || ''}`;
    }
  } catch (_) { /* 服务器暂时不在，忽略 */ }
  setTimeout(poll, 220);
}

/* ------------------------------------------------------------------ 启动 */
async function boot() {
  injectDefs();
  const st = await getJSON('/api/state');
  S.state = st;
  S.params = st.params;
  S.specs = st.specs;
  S.groups = st.groups;
  S.presets = st.presets;
  S.devices = st.devices;
  S.activePreset = st.preset;

  renderPresets();
  renderControls();
  renderDevices();

  $('#btn-restart').addEventListener('click', async () => {
    const body = {
      in_dev: Number($('#dev-in').value),
      out_dev: Number($('#dev-out').value),
      input_channel: Number($('#ch-in').value),
    };
    $('#btn-restart').textContent = '连接中…';
    const res = await postJSON('/api/devices', body);
    $('#btn-restart').textContent = res.ok ? '已连接 ✓' : `失败: ${res.error || ''}`;
    setTimeout(() => { $('#btn-restart').textContent = '重新连接声卡'; }, 1600);
    if (res.ok) {
      S.state.rig = Object.assign(S.state.rig || {}, {
        stream_in: body.in_dev, stream_out: body.out_dev, input_channel: body.input_channel,
      });
    }
  });

  $('#btn-rec').addEventListener('click', async () => {
    const start = !(S.telemetry && S.telemetry.recording);
    const res = await postJSON('/api/record', { action: start ? 'start' : 'stop' });
    if (res.ok) {
      if (start) {
        $('#btn-rec').textContent = '■ 停止录音';
        $('#btn-rec').classList.add('recording');
        $('#rec-status').textContent = `正在录 → ${res.path}`;
      } else {
        $('#btn-rec').textContent = '● 开始录音';
        $('#btn-rec').classList.remove('recording');
        $('#rec-status').textContent =
          `已保存 ${res.path}（${(res.seconds || 0).toFixed(1)}s）`;
      }
    }
  });

  $('#btn-save').addEventListener('click', async () => {
    const name = $('#preset-name').value.trim();
    if (!name) { $('#preset-name').focus(); return; }
    const res = await postJSON('/api/preset/save', { name });
    if (res.ok) {
      $('#preset-name').value = '';
      $('#btn-save').textContent = `已保存「${res.name}」`;
      setTimeout(() => { $('#btn-save').textContent = '保存当前参数'; }, 1600);
      const fresh = await getJSON('/api/state');
      S.presets = fresh.presets;
      renderPresets();
    }
  });

  poll();
}

boot().catch((e) => {
  document.body.insertAdjacentHTML('afterbegin',
    `<pre style="color:#ff6b6b">面板启动失败: ${e}</pre>`);
});
