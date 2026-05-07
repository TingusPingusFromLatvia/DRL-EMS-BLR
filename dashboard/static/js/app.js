/* ═══════════════════════════════════════════════════════════════════════
   DRL EMS Dashboard — Frontend Logic
   ═══════════════════════════════════════════════════════════════════════ */

'use strict';

// ─────────────────────────────────────────────────────────────────────────────
// Chart.js global defaults
// ─────────────────────────────────────────────────────────────────────────────
Chart.defaults.color          = '#64748b';
Chart.defaults.borderColor    = '#1e2d45';
Chart.defaults.font.family    = "'Segoe UI', system-ui, sans-serif";
Chart.defaults.font.size      = 11;
Chart.defaults.animation      = false;
Chart.defaults.responsive     = true;
Chart.defaults.maintainAspectRatio = false;

const COLORS = {
  teal:   '#00d4aa',
  purple: '#8b7cf6',
  amber:  '#f59e0b',
  red:    '#f87171',
  gray:   '#94a3b8',
};

const lineDefaults = (color, label) => ({
  label,
  data: [],
  borderColor: color,
  backgroundColor: color + '22',
  borderWidth: 1.5,
  pointRadius: 0,
  pointHoverRadius: 3,
  tension: 0.3,
  fill: true,
});

function makeChart(id, datasets, yLabel = '', extra = {}) {
  return new Chart(document.getElementById(id).getContext('2d'), {
    type: 'line',
    data: { labels: [], datasets },
    options: {
      plugins: { legend: { display: datasets.length > 1 } },
      scales: {
        x: {
          grid: { color: '#1e2d4555' },
          ticks: { maxTicksLimit: 8 },
        },
        y: {
          grid: { color: '#1e2d4555' },
          title: { display: !!yLabel, text: yLabel },
          ...extra.y,
        },
      },
      ...extra,
    },
  });
}

// ─────────────────────────────────────────────────────────────────────────────
// Tab switching
// ─────────────────────────────────────────────────────────────────────────────
document.querySelectorAll('.tab').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(c => c.classList.add('hidden'));
    btn.classList.add('active');
    const id = 'tab-' + btn.dataset.tab;
    const pane = document.getElementById(id);
    pane.classList.remove('hidden');
    pane.classList.add('active');
    if (btn.dataset.tab === 'testing') loadCheckpoints();
  });
});

// ─────────────────────────────────────────────────────────────────────────────
// Training tab – state
// ─────────────────────────────────────────────────────────────────────────────
let trainFileKey   = null;   // filename returned by /api/upload
let selectedSessId = null;
let sseSource      = null;
let isRunning      = false;

let maxEpisodes    = 100;
const metrics      = { fuel: [], soc: [], reward: [], explore: [] };

// ── charts (training) ──────────────────────────────────────────────────────
const chFuel    = makeChart('ch-fuel',    [lineDefaults(COLORS.teal,   'L/100km')], 'L/100km');
const chSoc     = makeChart('ch-soc',     [lineDefaults(COLORS.purple, 'SOC')],     'SOC');
const chReward  = makeChart('ch-reward',  [lineDefaults(COLORS.amber,  'Reward')],  'Reward');
const chExplore = makeChart('ch-explore', [lineDefaults(COLORS.red,    'Explore')], 'Explore');

// ── upload zone (training) ─────────────────────────────────────────────────
setupUpload('train-upload-zone', 'train-file-input', 'train-file-badge',
            'train-file-name', 'train-file-clear', key => { trainFileKey = key; });

// ── start training ─────────────────────────────────────────────────────────
document.getElementById('btn-start').addEventListener('click', async () => {
  if (!trainFileKey) { flash('Upload a driving cycle CSV first.'); return; }
  const algo     = document.getElementById('train-algorithm').value;
  const episodes = parseInt(document.getElementById('train-episodes').value, 10) || 100;
  const name     = document.getElementById('train-name').value.trim() || null;

  const res  = await fetch('/api/training/start', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ algorithm: algo, data_file: trainFileKey,
                           max_episodes: episodes, name }),
  });
  const body = await res.json();
  if (!res.ok) { flash(body.error || 'Failed to start training.'); return; }

  maxEpisodes = episodes;
  resetTrainingCharts();
  setRunning(true);
  selectedSessId = body.session_id;
  connectSSE();
  await loadSessions();
});

// ── stop training ──────────────────────────────────────────────────────────
document.getElementById('btn-stop').addEventListener('click', async () => {
  await fetch('/api/training/stop', { method: 'POST' });
  setRunning(false);
  if (sseSource) { sseSource.close(); sseSource = null; }
  await loadSessions();
});

// ── SSE connection ─────────────────────────────────────────────────────────
function connectSSE() {
  if (sseSource) sseSource.close();
  sseSource = new EventSource('/api/training/stream');

  sseSource.onmessage = e => {
    const msg = JSON.parse(e.data);
    if (msg.type === 'heartbeat') return;
    if (msg.type === 'done') {
      setRunning(false);
      sseSource.close();
      sseSource = null;
      loadSessions();
      return;
    }
    if (msg.type === 'episode') handleEpisode(msg);
  };

  sseSource.onerror = () => {
    setRunning(false);
    sseSource.close();
    sseSource = null;
  };
}

function handleEpisode(msg) {
  const ep = msg.episode + 1;

  // stat cards
  qs('#stat-ep').textContent      = ep;
  qs('#stat-fuel').textContent    = msg.fuel_100km?.toFixed(3) ?? '—';
  qs('#stat-soc').textContent     = msg.soc_final?.toFixed(4)  ?? '—';
  qs('#stat-explore').textContent = msg.exploration?.toFixed(3) ?? '—';

  // best fuel
  if (msg.fuel_100km != null) {
    metrics.fuel.push(msg.fuel_100km);
    const best = Math.min(...metrics.fuel);
    qs('#stat-best').textContent = best.toFixed(3);
  }

  // progress
  const pct = Math.min(100, (ep / maxEpisodes) * 100);
  qs('#progress-fill').style.width = pct + '%';
  qs('#progress-label').textContent = `${ep} / ${maxEpisodes} episodes`;

  // charts
  appendPoint(chFuel,   ep, msg.fuel_100km);
  appendPoint(chSoc,    ep, msg.soc_final);
  appendPoint(chReward, ep, msg.mean_reward);
  appendPoint(chExplore, ep, msg.exploration);
}

function appendPoint(chart, label, value) {
  if (value == null) return;
  chart.data.labels.push(label);
  chart.data.datasets[0].data.push(value);
  // keep at most 2000 points to stay fast
  if (chart.data.labels.length > 2000) {
    chart.data.labels.shift();
    chart.data.datasets[0].data.shift();
  }
  chart.update('none');
}

function resetTrainingCharts() {
  [chFuel, chSoc, chReward, chExplore].forEach(c => {
    c.data.labels = [];
    c.data.datasets[0].data = [];
    c.update('none');
  });
  metrics.fuel = [];
  qs('#stat-ep').textContent = qs('#stat-fuel').textContent =
    qs('#stat-soc').textContent = qs('#stat-best').textContent =
    qs('#stat-explore').textContent = '—';
  qs('#progress-fill').style.width = '0%';
  qs('#progress-label').textContent = '0 / 0 episodes';
}

// ── load session into charts (click on history item) ──────────────────────
async function loadSessionIntoCharts(sessionId) {
  const res  = await fetch(`/api/sessions/${sessionId}`);
  const sess = await res.json();
  if (!sess.metrics) return;

  const m = sess.metrics;
  const labels = Array.from({ length: Math.max(
    m.fuel_100km?.length ?? 0,
    m.soc_final?.length  ?? 0,
  )}, (_, i) => i + 1);

  loadChartData(chFuel,    labels, m.fuel_100km);
  loadChartData(chSoc,     labels, m.soc_final);
  loadChartData(chReward,  labels, m.mean_reward);
  loadChartData(chExplore, labels, m.exploration);

  maxEpisodes = sess.max_episodes ?? labels.length;
  const ep = sess.episodes_completed ?? labels.length;
  const pct = Math.min(100, (ep / maxEpisodes) * 100);

  qs('#progress-fill').style.width   = pct + '%';
  qs('#progress-label').textContent  = `${ep} / ${maxEpisodes} episodes`;
  qs('#stat-ep').textContent         = ep;

  if (m.fuel_100km?.length) {
    qs('#stat-fuel').textContent = m.fuel_100km.at(-1)?.toFixed(3) ?? '—';
    qs('#stat-best').textContent = Math.min(...m.fuel_100km).toFixed(3);
  }
  if (m.soc_final?.length)
    qs('#stat-soc').textContent = m.soc_final.at(-1)?.toFixed(4) ?? '—';
  if (m.exploration?.length)
    qs('#stat-explore').textContent = m.exploration.at(-1)?.toFixed(3) ?? '—';
}

function loadChartData(chart, labels, data) {
  if (!data) return;
  chart.data.labels = [...labels];
  chart.data.datasets[0].data = [...data];
  chart.update('none');
}

// ─────────────────────────────────────────────────────────────────────────────
// Session list
// ─────────────────────────────────────────────────────────────────────────────
async function loadSessions() {
  const res  = await fetch('/api/sessions');
  const body = await res.json();
  renderSessions(body.sessions || []);
}

function renderSessions(sessions) {
  const list  = qs('#session-list');
  const empty = qs('#session-empty');
  const badge = qs('#session-count');

  badge.textContent = sessions.length;

  // Remove only session items — preserve the #session-empty placeholder
  list.querySelectorAll('.session-item').forEach(el => el.remove());

  if (!sessions.length) {
    if (empty) empty.style.display = '';
    return;
  }
  if (empty) empty.style.display = 'none';

  sessions.forEach(s => {
    const item = document.createElement('div');
    item.className = 'session-item' + (s.id === selectedSessId ? ' selected' : '');
    item.dataset.id = s.id;

    const statusChip = s.status === 'running'
      ? '<span class="chip chip-status-run">● running</span>'
      : s.status === 'stopped'
        ? '<span class="chip chip-status-stop">■ stopped</span>'
        : '<span class="chip chip-status-done">✓ done</span>';

    const fuelChip = s.best_fuel_100km != null
      ? `<span class="chip chip-fuel">${s.best_fuel_100km.toFixed(3)} L/100km</span>`
      : '';

    item.innerHTML = `
      <button class="session-del" title="Delete">×</button>
      <div class="session-body">
        <div class="session-name">${escHtml(s.name)}</div>
        <div class="session-meta">
          <span class="chip chip-algo">${escHtml(s.algorithm)}</span>
          <span class="chip chip-ep">${s.episodes_completed ?? 0}/${s.max_episodes ?? '?'} ep</span>
          ${fuelChip}
          ${statusChip}
        </div>
      </div>`;

    item.querySelector('.session-del').addEventListener('click', async e => {
      e.stopPropagation();
      await fetch(`/api/sessions/${s.id}`, { method: 'DELETE' });
      if (selectedSessId === s.id) selectedSessId = null;
      loadSessions();
    });

    item.addEventListener('click', () => {
      selectedSessId = s.id;
      document.querySelectorAll('.session-item').forEach(el =>
        el.classList.toggle('selected', el.dataset.id === s.id));
      loadSessionIntoCharts(s.id);
    });

    list.appendChild(item);
  });
}

// ─────────────────────────────────────────────────────────────────────────────
// Testing tab
// ─────────────────────────────────────────────────────────────────────────────
let testFileKey = null;

setupUpload('test-upload-zone', 'test-file-input', 'test-file-badge',
            'test-file-name', 'test-file-clear', key => { testFileKey = key; });

document.getElementById('test-algorithm').addEventListener('change', () => {
  const algo = document.getElementById('test-algorithm').value;
  qs('#test-ckpt-row').style.display = algo === 'rule_based' ? 'none' : '';
  loadCheckpoints();
});

async function loadCheckpoints() {
  const algo = document.getElementById('test-algorithm').value;
  if (algo === 'rule_based') return;
  const res  = await fetch(`/api/checkpoints?algorithm=${algo}`);
  const body = await res.json();
  const sel  = qs('#test-checkpoint');
  sel.innerHTML = '<option value="">Latest</option>';
  (body.checkpoints || []).forEach(c => {
    const opt = document.createElement('option');
    opt.value = c;
    opt.textContent = c.split('/').pop();
    sel.appendChild(opt);
  });
}

// ── test charts ────────────────────────────────────────────────────────────
let testCharts = {};

function initTestCharts() {
  Object.values(testCharts).forEach(c => c.destroy());
  testCharts = {};

  testCharts.soc = makeChart('ch-test-soc', [
    { ...lineDefaults(COLORS.teal,  'DRL Agent'), fill: true },
    { ...lineDefaults(COLORS.gray,  'Rule-based'), fill: false,
      borderDash: [4, 3], borderWidth: 1.2 },
  ], 'SOC', { y: { min: 0.4, max: 1.0 } });

  testCharts.spd = makeChart('ch-test-spd', [
    lineDefaults(COLORS.amber, 'Speed (km/h)'),
  ], 'km/h');

  testCharts.pwr = new Chart(qs('#ch-test-pwr').getContext('2d'), {
    type: 'line',
    data: {
      labels: [],
      datasets: [
        { ...lineDefaults(COLORS.amber,  'Engine'),  fill: false },
        { ...lineDefaults(COLORS.teal,   'Motor'),   fill: false },
        { ...lineDefaults(COLORS.purple, 'Battery'), fill: false },
      ],
    },
    options: {
      plugins: { legend: { display: true, position: 'top',
        labels: { boxWidth: 10, padding: 8 } } },
      scales: { x: { grid: { color: '#1e2d4555' }, ticks: { maxTicksLimit: 8 } },
                y: { grid: { color: '#1e2d4555' }, title: { display: true, text: 'kW' } } },
    },
  });

  testCharts.bar = new Chart(qs('#ch-test-bar').getContext('2d'), {
    type: 'bar',
    data: {
      labels: ['DRL Agent', 'Rule-based'],
      datasets: [{
        data: [0, 0],
        backgroundColor: [COLORS.teal + 'aa', COLORS.gray + '88'],
        borderColor: [COLORS.teal, COLORS.gray],
        borderWidth: 1.5,
        borderRadius: 4,
      }],
    },
    options: {
      plugins: { legend: { display: false } },
      scales: {
        x: { grid: { display: false } },
        y: { grid: { color: '#1e2d4555' }, title: { display: true, text: 'L/100km' } },
      },
    },
  });

  testCharts.rbPwr = new Chart(qs('#ch-test-rb-pwr').getContext('2d'), {
    type: 'line',
    data: {
      labels: [],
      datasets: [
        { ...lineDefaults(COLORS.amber, 'Engine'),  fill: false },
        { ...lineDefaults(COLORS.teal,  'Motor'),   fill: false },
        { ...lineDefaults(COLORS.gray,  'Battery'), fill: false },
      ],
    },
    options: {
      plugins: { legend: { display: true, position: 'top',
        labels: { boxWidth: 10, padding: 8 } } },
      scales: { x: { grid: { color: '#1e2d4555' }, ticks: { maxTicksLimit: 8 } },
                y: { grid: { color: '#1e2d4555' }, title: { display: true, text: 'kW' } } },
    },
  });
}

// ── run test ───────────────────────────────────────────────────────────────
document.getElementById('btn-test-run').addEventListener('click', async () => {
  if (!testFileKey) { flash('Upload a driving cycle CSV first.'); return; }

  const algo  = qs('#test-algorithm').value;
  const ckpt  = qs('#test-checkpoint').value;
  const btn   = qs('#btn-test-run');
  const spin  = qs('#test-spinner');

  btn.disabled = true;
  spin.classList.remove('hidden');

  const res  = await fetch('/api/testing/run', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ algorithm: algo, data_file: testFileKey,
                           checkpoint: ckpt }),
  });
  const body = await res.json();

  btn.disabled = false;
  spin.classList.add('hidden');

  if (!res.ok) { flash(body.error || 'Test failed.'); return; }

  renderTestResults(body);
});

function renderTestResults(r) {
  // show panels
  qs('#test-placeholder').style.display = 'none';
  qs('#test-charts').classList.remove('hidden');
  qs('#test-summary-panel').style.display = '';

  // summary
  const improvement = r.rule_based_fuel_100km != null && r.fuel_100km != null
    ? ((r.rule_based_fuel_100km - r.fuel_100km) / r.rule_based_fuel_100km * 100).toFixed(1) + '%'
    : '—';

  qs('#res-algo').textContent    = r.algorithm ?? '—';
  qs('#res-fuel').textContent    = r.fuel_100km?.toFixed(4) + ' L/100km' ?? '—';
  qs('#res-rb-fuel').textContent = r.rule_based_fuel_100km?.toFixed(4) + ' L/100km' ?? '—';
  qs('#res-improve').textContent = improvement;
  qs('#res-soc').textContent     = r.soc_final?.toFixed(4) ?? '—';
  qs('#res-dist').textContent    = r.distance_km?.toFixed(2) + ' km' ?? '—';
  qs('#res-viol').textContent    = r.violations ?? '—';
  qs('#res-trained').textContent = r.trained ? 'Yes' : 'No (random)';
  qs('#leg-algo-name').textContent = r.algorithm ?? 'DRL Agent';

  initTestCharts();

  const T = r.soc_trajectory?.length ?? 0;
  const labels = Array.from({ length: T }, (_, i) => i);

  // SOC
  setTestChart(testCharts.soc, labels, [
    r.soc_trajectory ?? [],
    r.rule_based_soc_trajectory ?? [],
  ]);

  // speed
  const spd = r.speed_profile ?? r.rule_based_batt_power?.map(() => 0) ?? [];
  setTestChart(testCharts.spd, Array.from({ length: spd.length }, (_, i) => i), [spd]);

  // power splits
  const pwrL = Math.max(
    r.eng_power?.length ?? 0,
    r.mot_power?.length ?? 0,
    r.batt_power?.length ?? 0);
  const pwrLabels = Array.from({ length: pwrL }, (_, i) => i);

  testCharts.pwr.data.labels = pwrLabels;
  testCharts.pwr.data.datasets[0].data = r.eng_power  ?? [];
  testCharts.pwr.data.datasets[1].data = r.mot_power  ?? [];
  testCharts.pwr.data.datasets[2].data = r.batt_power ?? [];
  testCharts.pwr.update('none');

  const rbPwrL = Math.max(
    r.rule_based_eng_power?.length ?? 0,
    r.rule_based_mot_power?.length ?? 0);
  const rbPwrLabels = Array.from({ length: rbPwrL }, (_, i) => i);
  testCharts.rbPwr.data.labels = rbPwrLabels;
  testCharts.rbPwr.data.datasets[0].data = r.rule_based_eng_power  ?? [];
  testCharts.rbPwr.data.datasets[1].data = r.rule_based_mot_power  ?? [];
  testCharts.rbPwr.data.datasets[2].data = r.rule_based_batt_power ?? [];
  testCharts.rbPwr.update('none');

  // bar
  testCharts.bar.data.datasets[0].data = [r.fuel_100km ?? 0, r.rule_based_fuel_100km ?? 0];
  testCharts.bar.update('none');
}

function setTestChart(chart, labels, datasets) {
  chart.data.labels = labels;
  datasets.forEach((data, i) => { chart.data.datasets[i].data = data; });
  chart.update('none');
}

// ─────────────────────────────────────────────────────────────────────────────
// Generic upload zone helper
// ─────────────────────────────────────────────────────────────────────────────
function setupUpload(zoneId, inputId, badgeId, nameId, clearId, onSuccess) {
  const zone  = qs('#' + zoneId);
  const input = qs('#' + inputId);
  const badge = qs('#' + badgeId);
  const name  = qs('#' + nameId);
  const clear = qs('#' + clearId);

  zone.addEventListener('click', () => input.click());

  zone.addEventListener('dragover', e => {
    e.preventDefault();
    zone.classList.add('drag-over');
  });
  zone.addEventListener('dragleave', () => zone.classList.remove('drag-over'));
  zone.addEventListener('drop', e => {
    e.preventDefault();
    zone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file) uploadFile(file, zone, badge, name, onSuccess);
  });

  input.addEventListener('change', () => {
    const file = input.files[0];
    if (file) uploadFile(file, zone, badge, name, onSuccess);
    input.value = '';
  });

  clear.addEventListener('click', e => {
    e.stopPropagation();
    onSuccess(null);
    badge.classList.add('hidden');
    zone.style.display = '';
  });
}

async function uploadFile(file, zone, badge, nameEl, onSuccess) {
  const fd = new FormData();
  fd.append('file', file);
  const res  = await fetch('/api/upload', { method: 'POST', body: fd });
  const body = await res.json();
  if (!res.ok) { flash(body.error || 'Upload failed.'); return; }
  onSuccess(body.filename);
  nameEl.textContent = file.name;
  badge.classList.remove('hidden');
  zone.style.display = 'none';
}

// ─────────────────────────────────────────────────────────────────────────────
// Status pill management
// ─────────────────────────────────────────────────────────────────────────────
function setRunning(running) {
  isRunning = running;
  const pill  = qs('#status-pill');
  const label = pill.querySelector('.status-label');
  pill.classList.toggle('running', running);
  label.textContent = running ? 'TRAINING' : 'IDLE';
  qs('#btn-start').disabled = running;
  qs('#btn-stop').disabled  = !running;
}

// ─────────────────────────────────────────────────────────────────────────────
// Utilities
// ─────────────────────────────────────────────────────────────────────────────
function qs(sel) { return document.querySelector(sel); }

function escHtml(s) {
  return String(s)
    .replace(/&/g,'&amp;').replace(/</g,'&lt;')
    .replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

function flash(msg) {
  // simple top-right toast
  const t = document.createElement('div');
  t.style.cssText = `
    position:fixed;top:68px;right:16px;z-index:9999;
    background:#121d2f;border:1px solid #f87171;color:#f87171;
    padding:10px 16px;border-radius:6px;font-size:12px;
    box-shadow:0 4px 20px rgba(0,0,0,.6);max-width:300px;`;
  t.textContent = msg;
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 4000);
}

// ─────────────────────────────────────────────────────────────────────────────
// Init
// ─────────────────────────────────────────────────────────────────────────────
(async () => {
  await loadSessions();

  // sync status in case server already has a running training
  const st = await fetch('/api/training/status').then(r => r.json());
  if (st.running) {
    setRunning(true);
    selectedSessId = st.session_id;
    maxEpisodes = (() => {
      const db = document.querySelectorAll('.session-item');
      // we'll get max_episodes from the session
      return 100;
    })();
    connectSSE();
    if (st.session_id) loadSessionIntoCharts(st.session_id);
  }
})();
