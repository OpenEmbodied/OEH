(() => {
  'use strict';
  const {catalog, baseline} = window.OEH;
  const live = /^https?:$/.test(location.protocol) && Boolean(window.OEH.csrf);
  const state = {snapshot: window.OEH.snapshot, view: 'monitor', selected: new Set(), gpus: new Set(),
    experiment: window.OEH.snapshot.selected_experiment || '', filter: 'all', search: '', catalogSearch: '',
    name: '', seed: 0, layout: 0, wam: null, plan: null};
  const $ = id => document.getElementById(id);
  const paths = {
    grid: '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
    plus: '<path d="M12 5v14M5 12h14"/>', chip: '<rect x="5" y="5" width="14" height="14" rx="3"/><rect x="9" y="9" width="6" height="6" rx="1"/><path d="M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3"/>',
    list: '<path d="M9 6h12M9 12h12M9 18h12M3 6h.01M3 12h.01M3 18h.01"/>',
    layers: '<path d="m12 3 10 5-10 5L2 8l10-5Zm-10 9 10 5 10-5M2 16l10 5 10-5"/>',
    shield: '<path d="m12 3 8 3v6c0 5-8 9-8 9S4 17 4 12V6l8-3Z"/><path d="m8 12 3 3 5-6"/>',
    refresh: '<path d="M20 7v5h-5M4 17v-5h5"/><path d="M6 7a7 7 0 0 1 12-2l2 3M4 16l2 3a7 7 0 0 0 12-2"/>',
    download: '<path d="M12 3v12m-4-4 4 4 4-4M4 16v4h16v-4"/>',
    clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    search: '<circle cx="10" cy="10" r="6"/><path d="m15 15 5 5"/>',
    check: '<path d="m5 12 4 4L19 6"/>', lock: '<rect x="5" y="10" width="14" height="11" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0v3"/>',
    play: '<path d="m9 5 10 7-10 7V5Z"/>', route: '<circle cx="6" cy="5" r="2"/><circle cx="18" cy="19" r="2"/><path d="M6 7v7a5 5 0 0 0 5 5h5M6 11h7a5 5 0 0 0 5-5V3"/>',
    bolt: '<path d="m13 2-9 12h7l-1 8 10-13h-7l0-7Z"/>', token: '<circle cx="12" cy="12" r="9"/><path d="M9 7h6m-3 0v10m-3 0h6"/>',
  };
  const icon = name => `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true">${paths[name] || paths.grid}</svg>`;
  const h = x => String(x ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
  const n = x => Number.isFinite(x) ? x.toLocaleString('en-US') : '—';
  const compact = x => !Number.isFinite(x) ? '—' : x >= 1e6 ? (x / 1e6).toFixed(2) + 'M' : x >= 1e3 ? (x / 1e3).toFixed(1) + 'K' : n(x);
  const time = x => x ? new Date(x).toLocaleString('zh-CN', {hour12: false}) : '尚无快照';
  const age = x => { const seconds = x ? (Date.now() - Date.parse(x)) / 1000 : Infinity; return Number.isFinite(seconds) && seconds >= -30 ? Math.max(0, seconds) : Infinity; };
  const statusNames = {running: '运行中', success: '成功', failure: '失败', aborted: '中止', interrupted: '中断',
    queued: '排队中', prepared: '待启动预检', cancelled: '已取消', warming: '准备中', native_complete_archive_pending: '待归档', operator_attention: '需检查'};
  const categoryNames = {'generalization': 'Generalization · 泛化', memory: 'Memory · 记忆', precision: 'Precision · 精细操作',
    'long-horizon': 'Long Horizon · 长程任务', open: 'Open · 开放任务'};
  const colors = ['#69a7db', '#9e91cd', '#62b3a0', '#cfab6e', '#c38fa5'];
  function icons(root = document) { root.querySelectorAll('[data-icon]').forEach(el => { el.innerHTML = icon(el.dataset.icon); }); }
  let toastTimeout;
  function toast(text) { $('toast').textContent = text; $('toast').hidden = false; clearTimeout(toastTimeout); toastTimeout = setTimeout(() => $('toast').hidden = true, 5000); }
  function rows() { return state.snapshot.tasks.filter(t => !state.experiment || t.experiment_id === state.experiment); }
  function sums(tasks, key) { const values = tasks.map(t => t[key]).filter(Number.isFinite); return values.length ? values.reduce((a, b) => a + b, 0) : null; }
  function experiments() { return new Map(state.snapshot.experiments.map(e => [e.id, e])); }

  function gpuCard(card) {
    const stale = !!state.snapshot.resource_error || age(state.snapshot.gpu_captured_utc) > 90;
    const enabled = card.selectable && !stale && card.index !== state.wam;
    const selected = state.gpus.has(card.index);
    const percent = Math.min(100, card.used_mib / card.total_mib * 100);
    const roles = [...card.occupants];
    for (const task of card.running_tasks || []) {
      if (!roles.some(r => r.kind === 'simulation' && r.task === task.task)) roles.push({kind: 'reserved', label: task.task + ' · 调度占用'});
    }
    return `<button class="gpu-card ${enabled ? '' : 'blocked'} ${selected ? 'selected' : ''}" data-gpu="${card.index}" aria-pressed="${selected}" aria-label="GPU ${card.index}，${enabled ? '选择或取消仿真资源' : h(card.blocked_reason || '状态不可用')}" title="${h(card.uuid)}${enabled ? '' : ' · ' + h(card.blocked_reason || '状态过期')}">
      <div><div class="gpu-top"><span class="gpu-identity">${icon('chip')}GPU ${card.index}</span><span class="gpu-check">${selected ? icon('check') : !enabled ? icon('lock') : ''}</span></div><div class="gpu-type">${h(card.name.replace('NVIDIA ', '').replace('GeForce ', ''))}</div></div>
      <div><div class="gpu-usage"><strong>${(card.used_mib / 1024).toFixed(1)}<small>/ ${(card.total_mib / 1024).toFixed(1)} GB</small></strong><span>${n(card.utilization)}% UTIL</span></div><div class="memory-bar"><span style="width:${percent.toFixed(2)}%"></span></div></div>
      <div class="occupants">${roles.map(r => `<div class="occupant ${h(r.kind)}" title="${r.pid ? 'PID ' + r.pid + ' · ' : ''}${h(r.label)}"><i></i><span>${h(r.label)}${r.memory_mib && r.kind !== 'idle' ? ` <small>· ${r.memory_mib < 1024 ? n(r.memory_mib) + 'M' : (r.memory_mib / 1024).toFixed(1) + 'G'}</small>` : ''}</span></div>`).join('')}</div>
      <div class="gpu-bottom"><span>${n(card.temperature_c)}°C</span><b>${stale ? '状态过期' : card.queue_slots ? `${card.free_slots_now} 空位 / ${card.queue_slots} 仿真槽` : h(card.blocked_reason || '专用资源')}</b></div></button>`;
  }

  function renderResources() {
    const html = state.snapshot.gpus.map(gpuCard).join('') || '<div class="empty-state">正在读取 GPU…</div>';
    $('gpu-grid').innerHTML = html;
    $('builder-gpus').innerHTML = html;
    $('gpu-count').textContent = state.snapshot.gpus.length + ' CARDS';
    $('server-card-count').textContent = state.snapshot.gpus.length + ' GPU';
    $('gpu-time').textContent = 'GPU 快照 ' + time(state.snapshot.gpu_captured_utc);
  }

  function renderMetrics() {
    const tasks = rows(), done = tasks.filter(t => ['success', 'failure'].includes(t.status)).length;
    const running = tasks.filter(t => t.status === 'running').length, aborted = tasks.filter(t => ['aborted', 'interrupted'].includes(t.status)).length;
    const resourceStale = state.snapshot.resource_error || age(state.snapshot.gpu_captured_utc) > 90;
    const free = resourceStale ? '—' : state.snapshot.gpus.filter(c => c.free_slots_now > 0).length;
    const totals = sums(tasks, 'total_tokens'), cached = sums(tasks, 'cached_input_tokens'), resets = sums(tasks, 'confirmed_resets');
    const cacheIncomplete = tasks.some(t => t.cached_usage_complete_for_known_calls === false);
    const cacheRatio = !cacheIncomplete && sums(tasks, 'input_tokens') ? Math.round(cached / sums(tasks, 'input_tokens') * 100) : null;
    const metrics = [
      ['可用 GPU', `${free}<small>/ ${state.snapshot.gpus.length} 卡</small>`, 'chip', `<span class="positive">${resourceStale ? '当前空槽未知' : state.snapshot.gpus.reduce((a, c) => a + (c.free_slots_now || 0), 0) + ' 个当前空槽'}</span> · 保留显存余量`],
      ['任务进度', `${done}<small>/ ${tasks.length} 完成判定</small>`, 'bolt', `${running} 项运行中 · ${aborted} 项中止`],
      ['已知 Token 消耗', `${compact(totals)}`, 'token', `${cacheRatio === null ? '缓存未知' : cacheRatio + '% 输入命中缓存'} · ${n(sums(tasks, 'output_calls'))} 次返回`],
      ['上下文重置', `${n(resets)}<small>次确认</small>`, 'refresh', '仅统计 reset_confirmed · 保留交付边界'],
    ];
    $('metrics').innerHTML = metrics.map(([label, value, name, sub]) => `<div class="metric"><div class="metric-label">${label}</div><div class="metric-icon">${icon(name)}</div><div class="metric-value">${value}</div><div class="metric-sub">${sub}</div></div>`).join('');
  }

  function renderTable() {
    const tasks = rows();
    const filters = [['all', '全部'], ['running', '运行中'], ['success', '成功'], ['failure', '失败'], ['aborted', '中止']];
    $('status-filters').innerHTML = filters.map(([id, label]) => `<button class="filter-pill ${state.filter === id ? 'active' : ''}" data-filter="${id}">${label}${id === 'all' ? ` ${tasks.length}` : ''}</button>`).join('');
    const shown = tasks.filter(t => (state.filter === 'all' || t.status === state.filter) && t.task.toLowerCase().includes(state.search.toLowerCase()));
    const names = experiments();
    $('task-rows').innerHTML = shown.map(t => {
      const progress = Number.isFinite(t.steps) && t.cap ? Math.max(0, Math.min(100, t.steps / t.cap * 100)) : 0;
      const completeUsage = t.usage_complete_at_cutoff === true;
      return `<tr><td><span class="task-name" title="${h(t.task)}">${h(t.task)}</span><span class="task-experiment" title="${h(names.get(t.experiment_id)?.name || t.experiment_id)}">${h(names.get(t.experiment_id)?.name || t.experiment_id)}</span></td>
        <td><span class="status-badge ${h(t.status)}"><i></i>${h(statusNames[t.status] || t.status)}</span>${Number.isFinite(t.score) ? `<span class="number-sub">score ${t.score.toFixed(2)}</span>` : ''}</td>
        <td><span class="gpu-tag">SIM ${n(t.gpu)}</span><span class="slot-label">S${n(t.slot)}</span><span class="number-sub">WAM ${n(t.wam_gpu ?? state.snapshot.wam_gpu ?? 7)}</span></td>
        <td><div class="step-count">${n(t.steps)} <span>/ ${n(t.cap)}</span></div><div class="step-progress ${h(t.status)}"><span style="width:${progress.toFixed(2)}%"></span></div></td>
        <td>${n(t.input_tokens)}<span class="number-sub">cached ${t.cached_usage_complete_for_known_calls === false ? '已知部分 ' : ''}${n(t.cached_input_tokens)}</span></td><td>${n(t.output_tokens)}</td>
        <td><span class="${Number.isFinite(t.total_tokens) ? 'token-number' : 'token-unknown'}">${n(t.total_tokens)}</span><span class="number-sub">${Number.isFinite(t.total_tokens) ? completeUsage ? '已完整返回' : '已知部分 · 在途/未知未计' : '尚无已返回用量'}</span></td>
        <td>${n(t.output_calls)}<span class="reset-count">↻ ${n(t.confirmed_resets)}</span></td>
        <td>${t.media ? `<button class="video-link" data-video="${h(t.experiment_id)}|${h(t.task)}">${icon('play')}查看视频</button>${t.media.partial ? '<div class="video-partial">部分轨迹</div>' : ''}` : '<span class="token-unknown">尚无本地视频</span>'}</td></tr>`;
    }).join('') || '<tr><td colspan="9" class="empty-state">没有符合条件的任务</td></tr>';
    $('task-count').textContent = tasks.length + ' TASKS';
    $('table-summary').textContent = `显示 ${shown.length} / ${tasks.length} 项 · 已知 token ${n(sums(tasks, 'total_tokens'))}`;
    $('nav-count').textContent = tasks.length;
  }

  function renderCategories() {
    $('catalog').innerHTML = catalog.categories.map((category, index) => {
      const tasks = catalog.tasks.filter(t => t.category === category.id && t.id.toLowerCase().includes(state.catalogSearch.toLowerCase()));
      if (!tasks.length) return '';
      const selected = catalog.tasks.filter(t => t.category === category.id && state.selected.has(t.id)).length;
      return `<section class="category" style="--category-color:${colors[index % colors.length]}"><div class="category-heading"><div class="category-title"><i></i>${h(categoryNames[category.id] || category.name)}<small>${category.count} TASKS</small></div><div class="category-actions"><small>已选 ${selected}</small><button data-category="${h(category.id)}">${selected === category.count ? '取消全选' : '选择本类'}</button></div></div><div class="task-grid">${tasks.map(t => `<button class="task-option ${state.selected.has(t.id) ? 'selected' : ''}" data-task="${h(t.id)}" aria-pressed="${state.selected.has(t.id)}"><span class="task-option-check">${state.selected.has(t.id) ? icon('check') : ''}</span><span class="task-option-name">${h(t.id)}</span><span class="task-option-cap"><span>${n(t.max_step)} STEPS</span><span>${state.selected.has(t.id) ? '已加入' : '+'}</span></span></button>`).join('')}</div></section>`;
    }).join('') || '<div class="empty-state">没有匹配的任务</div>';
  }

  function renderSelection() {
    const total = catalog.tasks.filter(t => state.selected.has(t.id)).reduce((a, t) => a + t.max_step, 0);
    $('selection-count').textContent = state.selected.size ? `${state.selected.size} 个任务已选择` : '尚未选择任务';
    $('selection-detail').textContent = `${state.gpus.size} 张仿真卡 · 原生预算 ${n(total)} steps · 不增加 episode 上限`;
    $('selected-gpu-count').textContent = state.gpus.size + ' 张卡';
    $('plan-button').disabled = !live || !state.selected.size || !state.gpus.size || !!state.snapshot.resource_error || !!state.snapshot.errors?.length || age(state.snapshot.gpu_captured_utc) > 90;
  }

  function renderHeader() {
    const s = state.snapshot;
    const stale = !live || !!s.resource_error || !!s.errors?.length || age(s.gpu_captured_utc) > 90;
    $('live-label').classList.toggle('stale', stale);
    $('live-label').innerHTML = `<span class="dot ${stale ? '' : 'green'}"></span>${!live ? '离线快照' : stale ? '状态待刷新' : '实时监测中'}`;
    $('server-label').textContent = s.server_name || 'Project 5090';
    $('update-time').textContent = '本机更新时间 ' + time(s.captured_utc);
    const messages = [...(s.errors || [])];
    if (age(s.gpu_captured_utc) > 90) messages.unshift('GPU 快照已过期；当前可用性未经确认，实验规划暂不可用。');
    if (!live) messages.unshift('这是保存在本机的独立 HTML 快照。视频可直接打开；实时刷新与实验创建请访问本机控制台。');
    $('notice').hidden = !messages.length;
    $('notice').textContent = messages.join(' ');
    $('refresh').disabled = !live;
    $('export-link').hidden = !live;
    $('export-link').href = '/export/' + encodeURIComponent(state.experiment || 'all') + '.html';
  }

  function render() {
    renderHeader(); renderMetrics(); renderTable();
    const select = $('experiment-filter');
    select.innerHTML = '<option value="">所有实验</option>' + state.snapshot.experiments.map(e => `<option value="${h(e.id)}">${h(e.name)}${e.state === 'prepared' ? ' · 待预检' : ''}</option>`).join('');
    select.value = state.experiment;
    $('baseline-label').textContent = 'BASELINE ' + baseline.runtime_source_pin.slice(0, 8);
    $('catalog-count').textContent = catalog.tasks.length + ' TASKS';
    const wamCards = state.snapshot.gpus.filter(c => !c.occupants.some(r => !['idle', 'wam'].includes(r.kind)));
    if (state.wam === null) state.wam = wamCards.find(c => c.occupants.some(r => r.kind === 'wam'))?.index ?? wamCards.find(c => c.index === 7)?.index ?? wamCards[0]?.index ?? null;
    $('wam-gpu').innerHTML = wamCards.map(c => `<option value="${c.index}">GPU ${c.index} · ${c.occupants.some(r => r.kind === 'wam') ? '复用 OpenWAM' : '待部署'}</option>`).join('');
    $('wam-gpu').value = state.wam;
    renderResources(); renderSelection(); icons();
  }

  function changeView(view) {
    state.view = view;
    $('monitor-view').hidden = view !== 'monitor'; $('create-view').hidden = view !== 'create';
    $('breadcrumb-current').textContent = view === 'monitor' ? '实验监测' : '创建实验';
    $('page-title').innerHTML = view === 'monitor' ? '让每张卡，都有迹可循<span class="title-dot">.</span>' : '为下一轮探索，排好队<span class="title-dot">.</span>';
    $('page-subtitle').textContent = view === 'monitor' ? 'GPU 资源、任务进度与执行记录，集中在一处。' : '选择任务，分配资源，确认可复现的实验方案。';
    $('new-experiment').hidden = view === 'create';
    document.querySelectorAll('.nav-item').forEach(el => el.classList.toggle('active', el.dataset.view === view));
    renderCategories(); renderSelection(); icons();
    window.scrollTo({top: 0, behavior: 'instant'});
  }

  async function api(path, body) {
    const response = await fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json', 'X-OEH-Token': window.OEH.csrf}, body: JSON.stringify(body)});
    const value = await response.json(); if (!response.ok) throw Error(value.error || '请求失败'); return value;
  }
  async function poll() {
    if (!live) return;
    try {
      const response = await fetch('/api/snapshot', {cache: 'no-store'}); if (!response.ok) throw Error();
      const data = await response.json();
      state.snapshot = data;
      if (state.experiment && !data.experiments.some(e => e.id === state.experiment)) state.experiment = '';
      render();
    } catch { $('live-label').classList.add('stale'); $('live-label').textContent = '本机服务未连接'; }
  }

  function renderPlan(plan) {
    $('plan-content').innerHTML = `<div class="plan-summary"><div><strong>${plan.tasks.length}</strong><small>任务 CASES</small></div><div><strong>${Object.keys(plan.selected_gpu_uuids).length - 1}</strong><small>仿真 GPU</small></div><div><strong>${n(plan.total_steps)}</strong><small>原生 STEP 总预算</small></div><div><strong>GPU ${plan.wam_gpu}</strong><small>${plan.reuse_wam ? '复用 OPENWAM' : '需要部署 OPENWAM'}</small></div></div><div class="plan-meta"><strong>${h(plan.name)}</strong> · 基线 ${h(plan.baseline.runtime_source_pin.slice(0, 8))} · Seed ${plan.tasks[0].seed} / Layout ${plan.tasks[0].layout}<br>长任务优先放入当前负载最小的 GPU / slot；保持每条队列顺序。下方 step 数是负载代理，不是预计秒数。</div><div class="lanes">${plan.lanes.map(l => `<div class="lane"><div class="lane-label">GPU ${l.gpu} · S${l.slot}<small>${n(l.load)} step units</small></div><div class="lane-items">${l.waiting_for ? `<span class="lane-wait">等待 ${h(l.waiting_for)}</span><span class="lane-arrow">→</span>` : ''}${l.tasks.length ? l.tasks.map((name, i) => `<span class="lane-task">${i + 1}. ${h(name)}<small>${n(plan.tasks.find(t => t.task === name).max_step)} steps</small></span>${i < l.tasks.length - 1 ? '<span class="lane-arrow">→</span>' : ''}`).join('') : '<span class="plan-empty">未分配新任务</span>'}</div></div>`).join('')}</div><div class="plan-warning">保存 manifest、queue.csv 和独立实验网页。启动前仍须验证当前资源、原生 layout、模型、账号及 policy / matrix 锁；本次确认不会中断现有任务。</div>`;
  }

  document.addEventListener('click', async event => {
    const el = event.target.closest('button'); if (!el) return;
    if (el.dataset.view) return changeView(el.dataset.view);
    if (el.dataset.close) { $(el.dataset.close).close(); if (el.dataset.close === 'video-dialog') $('video-player').pause(); return; }
    if (el.dataset.gpu !== undefined) {
      const gpu = Number(el.dataset.gpu), card = state.snapshot.gpus.find(c => c.index === gpu);
      if (state.gpus.has(gpu)) { state.gpus.delete(gpu); renderResources(); renderSelection(); return; }
      if (!card?.selectable || gpu === state.wam || state.snapshot.resource_error || age(state.snapshot.gpu_captured_utc) > 90) return toast(card?.blocked_reason || '该卡状态不可用或已保留给 OpenWAM');
      state.gpus.has(gpu) ? state.gpus.delete(gpu) : state.gpus.add(gpu); renderResources(); renderSelection(); return;
    }
    if (el.dataset.task) { const name = el.dataset.task; state.selected.has(name) ? state.selected.delete(name) : state.selected.add(name); renderCategories(); renderSelection(); return; }
    if (el.dataset.category) { const tasks = catalog.tasks.filter(t => t.category === el.dataset.category); const remove = tasks.every(t => state.selected.has(t.id)); tasks.forEach(t => remove ? state.selected.delete(t.id) : state.selected.add(t.id)); renderCategories(); renderSelection(); return; }
    if (el.dataset.filter) { state.filter = el.dataset.filter; renderTable(); return; }
    if (el.dataset.video) {
      const [experiment, task] = el.dataset.video.split('|'); const row = state.snapshot.tasks.find(t => t.experiment_id === experiment && t.task === task);
      $('video-title').textContent = task + (row.media.partial ? ' · 部分轨迹' : '');
      $('video-player').src = live ? row.media.url : row.media.local_uri;
      $('video-dialog').showModal(); return;
    }
    if (el.id === 'clear-selection') { state.selected.clear(); state.gpus.clear(); renderCategories(); renderResources(); renderSelection(); return; }
    if (el.id === 'refresh') {
      try { await api('/api/refresh', {}); toast('正在采集远端状态…'); setTimeout(poll, 2000); } catch (error) { toast(error.message); } return;
    }
    if (el.id === 'plan-button') {
      if (!live) return toast('请在本机实时控制台生成实验方案');
      el.disabled = true;
      try {
        state.plan = await api('/api/plan', {name: state.name, tasks: [...state.selected], gpus: [...state.gpus], wam_gpu: state.wam, seed: state.seed, layout: state.layout});
        renderPlan(state.plan); $('plan-dialog').showModal();
      } catch (error) { toast(error.message); } finally { renderSelection(); } return;
    }
    if (el.id === 'confirm-create') {
      el.disabled = true;
      try {
        const created = await api('/api/experiments', {plan_id: state.plan.plan_id});
        $('plan-dialog').close(); state.selected.clear(); state.gpus.clear(); state.experiment = created.id;
        await poll(); changeView('monitor'); toast('已创建实验并保存排队方案 · 待启动预检');
      } catch (error) { toast(error.message); } finally { el.disabled = false; }
    }
  });
  $('task-search').addEventListener('input', e => { state.search = e.target.value; renderTable(); });
  $('catalog-search').addEventListener('input', e => { state.catalogSearch = e.target.value; renderCategories(); });
  $('experiment-filter').addEventListener('change', e => { state.experiment = e.target.value; render(); });
  $('experiment-name').addEventListener('input', e => state.name = e.target.value);
  $('experiment-seed').addEventListener('input', e => state.seed = Number(e.target.value));
  $('experiment-layout').addEventListener('input', e => state.layout = Number(e.target.value));
  $('wam-gpu').addEventListener('change', e => { state.wam = Number(e.target.value); state.gpus.delete(state.wam); renderResources(); renderSelection(); });
  $('video-dialog').addEventListener('close', () => $('video-player').pause());
  render(); renderCategories();
  if (live) setInterval(poll, 5000);
})();
