'use strict';
const $ = id => document.getElementById(id);
const SETTINGS_KEY = 'eleos-web-settings-v1';
const SETTING_IDS = ['project-dir', 'kit-path', 'target', 'workload', 'objective', 'mode', 'model', 'effort', 'resume', 'api-base', 'api-key', 'constraints', 'build-commands', 'test-commands', 'run-command', 'artifacts', 'build-inputs', 'reset-paths', 'initial-context', 'benchmark-runs', 'trial-timeout', 'min-improvement'];
let snapshot = null, importedPath = '', settings = {}, sessionSelection = '', booted = false;
let importing = false, launching = false, observerBusy = false, modelsRequest = 0;
const logWindows = new WeakMap();
let lastRounds = '', noticeTimer, saveTimer;

function mountRunWorkspace() {
  const tree = $('exploration-tree').closest('section');
  const history = $('round-history').closest('details');
  const events = $('events');
  const heading = events.previousElementSibling;
  heading.textContent = '最新日志';
  const columns = document.createElement('div');
  columns.className = 'run-columns';
  const activity = document.createElement('section');
  activity.className = 'activity-column';
  activity.setAttribute('aria-label', '运行动态');
  const current = document.createElement('section');
  current.className = 'current-round';
  current.innerHTML = '<h3 id="current-round-title">当前轮次</h3><div id="current-round"></div>';
  tree.before(columns);
  columns.append(tree, activity);
  activity.append(current, history, heading, events);

  const archive = $('archive-info');
  const details = document.createElement('details');
  const summary = document.createElement('summary');
  summary.append('会话归档 ', $('archive-status'));
  archive.querySelector('.archive-title').replaceWith(summary);
  details.append(...archive.children);
  archive.append(details);
}

function mountObserver() {
  const panel = document.querySelector('.observer');
  const dialog = document.createElement('dialog');
  dialog.id = 'observer-dialog';
  dialog.setAttribute('aria-labelledby', 'observer-title');
  panel.querySelector('h2').id = 'observer-title';
  const close = document.createElement('button');
  close.textContent = '关闭';
  close.onclick = () => dialog.close();
  panel.querySelector('.panel-title').append(close);
  panel.replaceWith(dialog);
  dialog.append(panel);
  const open = $('view-observer');
  $('settings-open').before(open);
  open.textContent = '询问 Observer';
  open.setAttribute('aria-haspopup', 'dialog');
  open.setAttribute('aria-controls', dialog.id);
  open.onclick = () => {
    dialog.showModal();
    $('observer-message').focus();
    drawLogs($('observer-events'), (snapshot?.logs || []).filter(r => r.role.startsWith('observer')), true);
  };
}

mountRunWorkspace();
mountObserver();

function notice(message, error = false) {
  clearTimeout(noticeTimer);
  $('notice').textContent = message;
  $('notice').className = error ? 'error' : '';
  $('notice').hidden = false;
  noticeTimer = setTimeout(() => { $('notice').hidden = true; }, error ? 15000 : 5000);
}
async function request(path, body) {
  const response = await fetch(path, body === undefined ? {} : {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || data.message || `请求失败 (${response.status})`);
  return data;
}
function loadSettings() {
  try { settings = JSON.parse(localStorage.getItem(SETTINGS_KEY) || '{}'); } catch { settings = {}; }
  if (!settings || typeof settings !== 'object' || Array.isArray(settings)) settings = {};
  for (const id of SETTING_IDS) if (typeof settings[id] === 'string' && id !== 'resume') $(id).value = settings[id];
  sessionSelection = settings.resume || '';
}
function saveSettings() {
  for (const id of SETTING_IDS) settings[id] = $(id).value;
  settings.resume = sessionSelection;
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
    $('save-status').textContent = '已保存到当前浏览器（包括 API key）。';
    return true;
  } catch {
    $('save-status').textContent = '浏览器拒绝保存，请检查存储权限。';
    notice('无法保存设置：浏览器本地存储不可用。', true);
    return false;
  }
}
function active() { return ['starting', 'running', 'stopping'].includes(snapshot?.status); }
function updateReadiness() {
  const missing = [];
  if (!$('project-dir').value.trim()) missing.push('填写项目目录');
  if (!$('resume').value) {
    if ($('kit-path').value.trim()) {
      if (importedPath !== $('kit-path').value.trim()) missing.push('读取优化包');
    } else if (!$('objective').value.trim()) missing.push('填写任务目标，或导入优化包');
  }
  if (!$('api-base').value.trim()) missing.push('配置 API 地址');
  if (!$('model').value.trim()) missing.push('选择或填写模型');
  $('model-summary').textContent = $('model').value.trim() || '尚未选择模型';
  $('readiness').textContent = active() ? '任务已启动，请在运行区查看进展。' : missing.length ? `还需要：${missing.join('；')}。` : '可以开始了。Eleos 将自动检查执行条件并运行预检。';
  $('start').disabled = !booted || active() || importing || launching || missing.length > 0;
  $('start').textContent = launching ? '正在启动…' : $('resume').value ? '继续会话 →' : '开始任务 →';
  $('task-fields').disabled = active() || launching;
}
async function importKit(adoptProject = true) {
  const path = $('kit-path').value.trim();
  if (!path) { importedPath = ''; updateReadiness(); return; }
  importing = true; importedPath = ''; $('import-kit').disabled = true;
  $('kit-status').textContent = '正在读取优化包…'; updateReadiness();
  try {
    const kit = await request('/api/kit', {path});
    if ($('kit-path').value.trim() !== path) return;
    importedPath = path;
    if (adoptProject && kit.project_dir) { $('project-dir').value = kit.project_dir; sessionSelection = ''; await loadSessions(); }
    const goal = kit.goal ? ` · 目标：${kit.goal}` : '';
    const readiness = kit.status ? ` · 包内状态：${kit.status}` : '';
    $('kit-status').textContent = `已读取 ${kit.path}${goal}${readiness}。启动后由 Init 验证完整性、命令和基线。`;
    if (kit.limitations) $('kit-status').textContent += ` 待处理：${kit.limitations}`;
    saveSettings();
  } catch (error) { $('kit-status').textContent = error.message; notice(error.message, true); }
  finally { importing = false; $('import-kit').disabled = false; updateReadiness(); }
}
async function pickFolder(kind) {
  const button = $(kind === 'project' ? 'choose-project' : 'choose-kit');
  button.disabled = true;
  try {
    const result = await request('/api/pick-folder', {kind});
    if (!result.path) return;
    if (kind === 'project') {
      $('project-dir').value = result.path;
      sessionSelection = '';
      saveSettings();
      await loadSessions();
    } else {
      $('kit-path').value = result.path;
      importedPath = '';
      saveSettings();
      await importKit();
    }
  } catch (error) {
    notice(error.message, true);
  } finally {
    button.disabled = false;
    updateReadiness();
  }
}
async function refreshModels() {
  const sequence = ++modelsRequest;
  const api_base = $('api-base').value.trim(), api_key = $('api-key').value;
  saveSettings(); $('refresh-models').disabled = true; $('models-status').textContent = '正在获取可用模型…';
  try {
    const data = await request('/api/models', {api_base, api_key});
    if (sequence !== modelsRequest || api_base !== $('api-base').value.trim() || api_key !== $('api-key').value) return;
    $('models').replaceChildren();
    for (const id of data.models) {
      const option = document.createElement('option');
      // The explicit provider prefix routes arbitrary compatible model IDs via LiteLLM.
      option.value = id.startsWith('openai/') ? id : `openai/${id}`;
      option.label = id;
      $('models').append(option);
    }
    $('models-status').textContent = data.models.length ? `已获取 ${data.models.length} 个模型。点击模型输入框选择；刷新不会更改当前选择。` : '服务返回空列表，可以手动填写模型名。';
    $('model').focus();
  } catch (error) { $('models-status').textContent = error.message; }
  finally { $('refresh-models').disabled = false; updateReadiness(); }
}
let sessionsRequest = 0;
async function loadSessions() {
  const path = $('project-dir').value.trim();
  if (!path) return;
  const sequence = ++sessionsRequest;
  try {
    const data = await request(`/api/sessions?project_dir=${encodeURIComponent(path)}`);
    if (sequence !== sessionsRequest) return;
    $('resume').replaceChildren(new Option('新建会话', ''));
    const archive = $('exploration-archive'), selected = archive.value;
    archive.replaceChildren(new Option('当前任务', ''));
    for (const s of data.sessions) {
      archive.append(new Option(s.title + ' · ' + s.session_id, s.session_id));
      const option = new Option(`${s.title} · ${s.status}${s.resumable ? '' : '（仅查看）'}`, s.resumable ? s.session_id : '');
      option.disabled = !s.resumable;
      $('resume').append(option);
    }
    archive.value = selected;
    refreshExploration();
    $('resume').value = sessionSelection;
    if (!$('resume').value) sessionSelection = '';
  } catch (error) { notice(error.message, true); }
  updateReadiness();
}
function drawLogs(container, rows, observer = false) {
  const previous = logWindows.get(container);
  logWindows.set(container, rows);
  if (!rows.length) {
    if (previous?.length === 0) return;
    const empty = document.createElement('p');
    empty.className = 'empty-history';
    empty.textContent = observer ? '尚无提问。' : '等待运行日志。';
    container.replaceChildren(empty);
    return;
  }
  // Snapshots carry a rolling window. Reuse the surviving nodes, including the one being read.
  const matches = (a, b) => a.time === b.time && a.role === b.role && a.text === b.text;
  const start = previous?.findIndex(row => matches(row, rows[0])) ?? -1;
  const shared = start < 0 ? 0 : previous.length - start;
  const reuse = shared > 0 && shared <= rows.length &&
    previous.slice(start).every((row, index) => matches(row, rows[index]));
  if (reuse && !start && shared === rows.length) return;
  const follow = !reuse || container.scrollHeight - container.scrollTop - container.clientHeight < 4;
  let top = container.scrollTop;
  if (!reuse) container.replaceChildren();
  else if (start) {
    top -= container.children[start].getBoundingClientRect().top - container.firstElementChild.getBoundingClientRect().top;
    for (let i = 0; i < start; i++) container.firstElementChild.remove();
  }
  const fragment = document.createDocumentFragment();
  const roles = {system: '系统', agent: 'Agent', user: '你', error: '错误', observer: 'Observer', observer_user: '你 → Observer', observer_error: 'Observer 错误'};
  for (const row of rows.slice(reuse ? shared : 0)) {
    const article = document.createElement('article'); article.className = `event ${row.role}`;
    const head = document.createElement('div'); head.className = 'event-head';
    const label = document.createElement('span'); label.textContent = roles[row.role] || row.role;
    const time = document.createElement('time'); time.textContent = new Date(row.time * 1000).toLocaleTimeString();
    head.append(label, time);
    const body = document.createElement('div'); body.className = 'event-text'; body.textContent = row.text;
    article.append(head, body); fragment.append(article);
  }
  container.append(fragment);
  container.scrollTop = follow ? container.scrollHeight : top;
}
let treeRequestKey = '', treeSource = '', treeFetch = 0;
const treeLabels = {open:'待探索',resolved:'已探索',blocked:'受阻',running:'进行中',verified:'候选通过',
  falsified:'已证伪',diagnosed:'已诊断',inconclusive:'未定论',committed:'已合入',rolled_back:'已回滚',
  accepted:'已接受',stopped_by_user:'已停止',rejected_by_user:'已放弃',superseded:'修复已验证'};
function drawExploration(data, source) {
  const host = $('exploration-tree'), same = treeSource === source;
  const prev = new Map(Array.from(host.querySelectorAll('details'), d => [d.dataset.key, d.open]));
  treeSource = source;
  const fragment = document.createDocumentFragment();
  function node(parent, key, label, initial = false) {
    const d = document.createElement('details'), title = document.createElement('summary');
    d.dataset.key = key; d.open = same && prev.has(key) ? prev.get(key) : initial;
    title.textContent = label; d.append(title); parent.append(d); return d;
  }
  function line(parent, value) {
    if (!value) return;
    const p = document.createElement('p'); p.textContent = value; parent.append(p);
  }
  function experiment(parent, e) {
    const d = node(parent, 'h'+e.sequence, '#'+e.sequence+' · '+e.variant+' · '+(treeLabels[e.status] || e.status));
    if (e.reason) line(d, '选择原因　'+e.reason);
    if (e.control) line(d, '对照（v'+e.baseline_version+'） '+e.control);
    if (e.check) line(d, '判据　'+e.check);
    line(d, e.outcome);
    if (e.time_s != null) line(d, e.time_s+' s');
    if (e.integration) line(d, treeLabels[e.integration] || e.integration);
  }
  if (data.checkpoints?.length) {
    const box = node(fragment, 'checkpoints', '已验证检查点 · '+data.checkpoints.length, true);
    for (const cp of data.checkpoints) {
      const sp = cp.speedup != null ? ' ('+cp.speedup+'x)' : '';
      const tm = cp.time_s != null ? cp.time_s+' s'+sp : (cp.summary || 'accepted');
      const item = node(box, 'cp-v'+cp.version, 'v'+cp.version+' · '+tm);
      if (cp.files?.length) line(item, '文件　'+cp.files.join(', '));
      if (cp.summary) line(item, cp.summary);
    }
  }
  if (data.rejected?.length) {
    const box = node(fragment, 'rejected', '未采纳 / 已回退尝试 · '+data.rejected.length);
    for (let i = 0; i < data.rejected.length; i++) {
      const r = data.rejected[i];
      const tm = r.time_s != null ? r.time_s+' s · ' : '';
      const label = 'after v'+(r.after_v ?? '?')+' · '+tm+(r.reverted ? '已回退' : (r.kind || 'rejected'));
      const item = node(box, 'rej-'+i, label);
      if (r.files?.length) line(item, '文件　'+r.files.join(', '));
      if (r.reason) line(item, r.reason);
    }
  }
  const tree = data.tree;
  if (tree?.code_map.length) {
    const map = node(fragment, 'map', '代码结构 · '+tree.code_map.length+' 个定位点');
    line(map, tree.overview);
    for (const entry of tree.code_map) {
      const item = node(map, JSON.stringify([entry.path,entry.symbol]), entry.symbol+' · '+entry.path);
      line(item, entry.role); line(item, entry.flow);
    }
  }
  const focus = tree?.schema === 1 ? tree.directions.find(v => v.status === 'open')?.id : tree?.active_direction_id;
  for (const direction of tree?.directions || []) {
    const selected = direction.id === focus && direction.status === 'open';
    const parked = direction.status === 'open' && direction.sessions.some(m => m.status === 'open');
    const d = node(fragment, direction.id, direction.id+' · '+direction.title+' · '+
      (selected ? '当前方向' : parked ? '待继续' : treeLabels[direction.status]), selected);
    line(d, direction.question);
    if (direction.prediction) line(d, '预期现象　'+direction.prediction);
    for (const [sequence, implication] of Object.entries(direction.findings || {})) {
      const row = document.createElement('p');
      const link = document.createElement('button');
      link.textContent = '#'+sequence;
      link.onclick = () => {
        const trial = host.querySelector(`details[data-key="h${sequence}"]`);
        if (!trial) return;
        for (let ancestor = trial; ancestor; ancestor = ancestor.parentElement.closest('details')) ancestor.open = true;
        trial.querySelector('summary').focus();
      };
      row.append(link, ' '+implication);
      d.append(row);
    }
    for (const method of direction.sessions) {
      const m = node(d, method.id, method.id+' · '+method.title+' · '+
        (method.status === 'open' ? (selected ? '进行中' : '待继续') : treeLabels[method.status]), selected && method.status === 'open');
      for (const e of method.experiments) experiment(m, e);
      for (const v of method.remaining_variants || []) line(m, '待探索　'+v);
      for (const r of method.ruled_out || []) line(m, '已排除　'+r.variant+' · #'+r.evidence+' '+r.reason);
      line(m, method.conclusion); if (method.evidence.length) line(m, '依据　#'+method.evidence.join('、#'));
    }
    line(d, direction.conclusion); if (direction.evidence.length) line(d,'依据　#'+direction.evidence.join('、#'));
  }
  if (data.legacy?.length) {
    const legacy = node(fragment, 'legacy', '早期未分组实验 · '+data.legacy.length);
    for (const e of data.legacy) experiment(legacy,e);
  }
  if (!fragment.childNodes.length) line(fragment, '暂无探索树。');
  host.replaceChildren(fragment);
}
async function refreshExploration() {
  const chosen = $('exploration-archive').value, id = chosen || snapshot?.session_id;
  const path = chosen ? $('project-dir').value.trim() : snapshot?.project_dir;
  const source = JSON.stringify([path,id]);
  const version = id === snapshot?.session_id ? snapshot?.exploration_version : '';
  const key = JSON.stringify([source, version]);
  if (key === treeRequestKey) return;
  treeRequestKey = key;
  const token = ++treeFetch;
  if (!id) { drawExploration({}, source); return; }
  try {
    const data = await request('/api/exploration?'+new URLSearchParams({project_dir:path,session_id:id}));
    if (token === treeFetch) drawExploration(data, source);
  } catch (error) {
    if (token === treeFetch) { treeRequestKey = ''; $('exploration-tree').textContent = error.message; }
  }
}
$('exploration-archive').onchange = refreshExploration;
function drawRounds(rows) {
  const list = $('round-history');
  const signature = JSON.stringify([rows, active()]);
  if (signature === lastRounds) return;
  lastRounds = signature;
  const latest = rows.at(-1);
  const current = $('current-round');
  const history = list.closest('details');
  history.hidden = rows.length < 2;
  history.querySelector('summary').textContent = `历史轮次（${Math.max(0, rows.length - 1)}）`;
  $('current-round-title').textContent = latest && !(latest.status === 'running' && active()) ? '最近一轮' : '当前轮次';
  if (!latest) {
    current.textContent = '暂无轮次记录。';
    list.replaceChildren();
    return;
  }
  const purposeLabels = {optimize: '优化', repair: '修复', diagnose: '诊断'};
  const statusLabels = {
    running: '进行中', accepted: '已接受', falsified: '已证伪', diagnosed: '已诊断',
    blocked: '受阻', inconclusive: '未定论', rejected_by_user: '已放弃',
    stopped_by_user: '已停止', failed: '失败',
  };
  const fragment = document.createDocumentFragment();
  for (const row of [...rows].reverse()) {
    const status = String(row.status || 'running');
    const card = document.createElement('article');
    card.className = `round-card ${status.replace(/[^a-z0-9_-]/gi, '')}`;
    const head = document.createElement('div'); head.className = 'round-card-head';
    const title = document.createElement('strong'); title.textContent = `#${row.round} ${purposeLabels[row.purpose] || row.purpose || '工作轮次'}`;
    const badge = document.createElement('span'); badge.className = 'round-status'; badge.textContent = statusLabels[status] || status;
    head.append(title, badge);
    const direction = document.createElement('div'); direction.className = 'round-direction';
    direction.textContent = row.direction || '未提供方向说明';
    const conclusion = document.createElement('div'); conclusion.className = 'round-conclusion';
    conclusion.textContent = row.result || row.description || '';
    const label = document.createElement('span'); label.className = 'round-conclusion-label'; label.textContent = '结论';
    conclusion.prepend(label);
    const metric = document.createElement('div'); metric.className = 'round-metric';
    const candidate = Number(row.time_s), baseline = Number(row.baseline_time_s);
    if (Number.isFinite(candidate) && candidate > 0 && Number.isFinite(baseline) && baseline > 0) {
      const change = (baseline - candidate) / baseline * 100;
      const sign = change >= 0 ? '+' : '';
      metric.textContent = `基线 ${baseline.toFixed(2)}s → 本轮 ${candidate.toFixed(2)}s · 性能变化 ${sign}${change.toFixed(1)}%`;
      metric.classList.toggle('improved', change > 0);
      metric.classList.toggle('regressed', change < 0);
    }
    card.append(head, direction);
    if (row.result || row.description) card.append(conclusion);
    if (metric.textContent) card.append(metric);
    if (row === latest) current.replaceChildren(card);
    else fragment.append(card);
  }
  list.replaceChildren(fragment);
}
function render(data) {
  const previous = snapshot?.status; snapshot = data;
  const labels = {idle:'未开始',starting:'启动中',running:'运行中',stopping:'正在停止',stopped:'已停止',completed:'已完成',failed:'失败',blocked:'受阻'};
  $('status').textContent = labels[data.status] || data.status;
  $('status').className = `status ${data.status}`;
  const phaseLabels = {idle:'等待启动',starting:'准备启动',init:'检查项目 / 构建契约',awaiting_input:'等待补充信息',preflight:'自动预检',running:'Agent 工作中',finished:'会话结束',failed:'发生错误'};
  $('phase').textContent = data.setup_recovery && !data.observer_available && data.phase === 'init'
    ? 'Init 恢复中（尚未进入 Agent）'
    : phaseLabels[data.phase] || data.phase;
  $('accepted').textContent = data.state?.accepted_changes || 0;
  const seconds = Math.floor(data.elapsed_s || 0);
  $('elapsed').textContent = `${Math.floor(seconds / 3600).toString().padStart(2,'0')}:${Math.floor(seconds / 60 % 60).toString().padStart(2,'0')}:${(seconds % 60).toString().padStart(2,'0')}`;
  const hints = {idle:'启动后，Init 会先验证任务是否具备执行条件。',init:'Init 正在读取项目证据，构建可执行契约。',awaiting_input:'请查看最新回复，在下方补充信息；补充后会自动继续。',preflight:'正在验证命令和基线。预检通过后自动进入 Agent。',running:'Agent 正在探索与验证改进。',finished:'会话已结束。可以新建任务或继续已有会话。',failed:'请查看错误信息，修正连接或输入后重新启动。'};
  if (data.setup_recovery && !data.observer_available && data.phase === 'init') {
    hints.init = data.last_preflight_failure
      ? `上一次预检失败，工作负载尚未开始。Init 正在修正契约：${data.last_preflight_failure}`
      : '预检未通过，工作负载尚未开始。Init 正在修正契约；如环境或构建目录有问题，请停止会话后先修复环境。';
  }
  const latestRows = data.logs || [];
  const latestText = latestRows.length ? latestRows[latestRows.length - 1].text || '' : '';
  let workflowText = data.error || hints[data.phase] || '正在准备会话…';
  if (latestText.includes('must be nested under measurement')) {
    workflowText = 'Init 契约结构错误：evidence 必须放在 measurement.evidence。请在下方补充这一点，Eleos 会重新提交契约。';
  }
  $('workflow').textContent = workflowText;
  document.body.classList.toggle('session-present', data.status !== 'idle');
  drawRounds(data.rounds || []);
  refreshExploration();
  const archive = $('archive-info');
  if (data.archive_dir && data.session_id) {
    archive.hidden = false;
    $('archive-path').textContent = data.archive_dir;
    $('archive-status').textContent = data.archive_status || '';
    const query = `session_id=${encodeURIComponent(data.session_id)}`;
    $('open-transcript').href = `/api/artifact?name=transcript.jsonl&${query}`;
    $('open-conversation').href = `/api/artifact?name=conversation.md&${query}`;
  } else {
    archive.hidden = true;
  }
  const rows = data.logs || [];
  drawLogs($('events'), rows.filter(r => !r.role.startsWith('observer')));
  if ($('observer-dialog').open) drawLogs($('observer-events'), rows.filter(r => r.role.startsWith('observer')), true);
  $('send').disabled = !active() || data.status === 'stopping';
  $('ask').disabled = !data.observer_available || observerBusy || data.status === 'stopping';
  for (const id of ['reject', 'finish']) $(id).disabled = !active() || !data.observer_available || data.status === 'stopping';
  $('retry').disabled = !active() || data.status === 'stopping';
  $('stop').disabled = !['running', 'starting'].includes(data.status);
  $('new-session').disabled = active() || data.status === 'idle';
  if (previous && previous !== data.status && !active()) loadSessions();
  updateReadiness();
}
async function refresh() {
  try { render(await request('/api/state')); $('connection-status').textContent = '本地服务已连接'; }
  catch { $('connection-status').textContent = '连接中断，正在重试'; }
}
function payload() {
  const lines = id => $(id).value.split('\n').map(s=>s.trim()).filter(Boolean);
  return {
    project_dir:$('project-dir').value.trim(), kit_path:$('kit-path').value.trim(),
    objective:$('objective').value, target:$('target').value, workload:$('workload').value,
    mode:$('mode').value, model:$('model').value, reasoning_effort:$('effort').value,
    api_base:$('api-base').value.trim(), api_key:$('api-key').value, resume:$('resume').value,
    constraints:lines('constraints'), initial_context:$('initial-context').value,
    build_commands:lines('build-commands'), test_commands:lines('test-commands'), run_command:$('run-command').value,
    artifacts:lines('artifacts'), build_inputs:lines('build-inputs'), reset_paths:lines('reset-paths'),
    benchmark_runs:Number($('benchmark-runs').value || 0), trial_timeout_s:Number($('trial-timeout').value || 0), minimum_improvement_percent:Number($('min-improvement').value || 0),
  };
}
$('start-form').onsubmit = async event => {
  event.preventDefault(); if ($('start').disabled) return;
  launching = true; saveSettings(); updateReadiness();
  try { await request('/api/start', payload()); await refresh(); }
  catch (error) { notice(error.message, true); }
  finally { launching = false; updateReadiness(); }
};
for (const id of ['settings-open', 'setup-connection']) $(id).onclick = () => $('settings-dialog').showModal();
$('settings-close').onclick = () => { saveSettings(); $('settings-dialog').close(); };
$('save-settings').onclick = () => { if (saveSettings()) { updateReadiness(); $('settings-dialog').close(); } };
$('settings-dialog').addEventListener('close', saveSettings);
$('import-kit').onclick = () => importKit();
$('choose-project').onclick = () => pickFolder('project');
$('choose-kit').onclick = () => pickFolder('kit');
$('refresh-models').onclick = refreshModels;
$('refresh-sessions').onclick = loadSessions;
$('project-dir').addEventListener('change', () => { sessionSelection = ''; loadSessions(); });
$('resume').addEventListener('change', () => { sessionSelection = $('resume').value; saveSettings(); updateReadiness(); });
$('kit-path').addEventListener('input', () => { importedPath = ''; $('kit-status').textContent = '路径已修改，请点击「读取」。'; });
for (const id of SETTING_IDS) {
  $(id).addEventListener('input', () => { clearTimeout(saveTimer); saveTimer = setTimeout(saveSettings, 200); updateReadiness(); });
  $(id).addEventListener('change', saveSettings);
}
window.addEventListener('pagehide', saveSettings);
async function control(path, text = '') {
  try { await request(path, {text}); await refresh(); }
  catch (error) { notice(error.message, true); }
}
$('retry').onclick = () => control('/api/continue');
$('reject').onclick = () => control('/api/reject');
$('finish').onclick = () => control('/api/finish');
$('stop').onclick = () => control('/api/stop');
$('new-session').onclick = async () => {
  try { await request('/api/reset', {}); location.reload(); } catch(error) { notice(error.message, true); }
};
$('copy-archive-path').onclick = async () => {
  const value = $('archive-path').textContent;
  if (!value) return;
  try {
    await navigator.clipboard.writeText(value);
    notice('Session 目录路径已复制。');
  } catch {
    notice('无法访问剪贴板，请手动复制目录路径。', true);
  }
};
$('copy-diagnostics').onclick = async () => {
  if (!snapshot) return;
  const rows = (snapshot.logs || []).slice(-30).map(row =>
    `[${new Date(row.time * 1000).toISOString()}] ${row.role}: ${row.text}`
  ).join('\n');
  const rounds = (snapshot.rounds || []).map(row => {
    const result = row.result || row.description || (row.status === 'running' ? 'running' : '');
    return `#${row.round} ${row.purpose || 'work'} [${row.status || 'running'}] ${row.direction || ''} :: ${result}`;
  }).join('\n');
  const value = [
    `project_dir: ${snapshot.project_dir || ''}`,
    `session_id: ${snapshot.session_id || ''}`,
    `archive_dir: ${snapshot.archive_dir || ''}`,
    `status: ${snapshot.status || ''}`,
    `phase: ${snapshot.phase || ''}`,
    `error: ${snapshot.error || ''}`,
    '',
    'rounds:',
    rounds,
    '',
    rows,
  ].join('\n');
  try {
    await navigator.clipboard.writeText(value);
    notice('诊断摘要已复制，可以直接发给我分析。');
  } catch {
    notice('无法访问剪贴板，请打开 transcript.jsonl 后复制内容。', true);
  }
};
$('context-form').onsubmit = async event => {
  event.preventDefault(); const text = $('message').value.trim(); if (!text || $('send').disabled) return;
  try { await request('/api/input', {text}); $('message').value = ''; await refresh(); }
  catch(error) { notice(error.message, true); }
};
$('observer-form').onsubmit = async event => {
  event.preventDefault(); const text = $('observer-message').value.trim(); if (!text || $('ask').disabled) return;
  observerBusy = true; $('ask').disabled = true;
  try { await request('/api/observer', {text}); $('observer-message').value = ''; await refresh(); }
  catch(error) { notice(error.message, true); }
  finally { observerBusy = false; $('ask').disabled = !snapshot?.observer_available; }
};
async function initialize() {
  loadSettings();
  try {
    const config = await request('/api/config');
    if (!$('project-dir').value) $('project-dir').value = config.project_dir;
    if (!$('api-base').value) $('api-base').value = config.api_base;
    const mapping = {model:'model',reasoning_effort:'effort',target:'target',workload:'workload',mode:'mode'};
    for (const [key,id] of Object.entries(mapping)) if (!(id in settings) && config.defaults[key]) $(id).value = config.defaults[key];
    if (config.has_environment_key) $('api-key').placeholder = '已配置环境 key；留空沿用，或在此覆盖';
    await loadSessions(); await refresh(); booted = true; updateReadiness();
    if ($('kit-path').value.trim()) await importKit(false);
  } catch(error) { notice(error.message, true); }
  const source = new EventSource('/api/events');
  source.onmessage = event => { try { const message = JSON.parse(event.data); if (message.event === 'snapshot') render(message.data); } catch {} };
  source.onopen = () => { $('connection-status').textContent = '本地服务已连接'; };
  source.onerror = () => { $('connection-status').textContent = '连接中断，正在重试'; };
  setInterval(refresh, 5000);
}
initialize();
