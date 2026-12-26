'use strict';

/* ================= 基础工具 ================= */
const PALETTE = [
  '#E4572E', '#6C4AB6', '#2E86AB', '#C98A1B',
  '#2A9D8F', '#6B7C8C', '#C2185B', '#4C6B22',
];
const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

const S = {
  classes: [], stats: {}, page: 1, size: 60, cls: '', flag: '', q: '',
  cid: null,            // 按类筛选：类别 id（null = 全部）
  split: '',            // 按划分筛选：train / val / test
  format: '', formatLabel: '', writable: true,
  total: 0, items: [], root: '', defaultExport: '', splits: {}, ops: [],
  hoverId: 0,           // 网格里鼠标悬停的图片 id（按 X 排除的目标）
  infer: null,          // 模型推理的轻量状态（权重名 / 设备 / 是否已加载）
  modelEval: null,      // 模型体检摘要（scripts/eval_model.py 产出）
  showModelPred: true,  // 检视器里叠加"体检时的模型预测框"（虚线）
};
const V = {
  item: null,
  sel: -1,             // 锚点框索引（手柄、标签、微调基准）
  selSet: new Set(),   // 多选集：框索引集合
  scale: 1, tx: 0, ty: 0, img: null,
  mode: 'select',      // select | draw
  drawClass: null,      // 画框时使用的类别（首次进入按目录主类初始化）
  op: null,            // 当前拖拽操作
  moved: 0,
  commitTimer: null,
  pred: null,          // 模型预测预览：{boxes:[{cid,pid,cx,cy,bw,bh,conf}], ms, ...}
  predBusy: false,     // 推理进行中（防连按）
};
const cards = new Map();

function htmlText(value) {
  const span = document.createElement('span');
  span.textContent = value;
  return span.innerHTML.replaceAll('"', '&quot;');
}
function colorOf(cid) { return PALETTE[((cid % PALETTE.length) + PALETTE.length) % PALETTE.length]; }
/** 当前数据集是否允许改标签（VOC / COCO / YOLO 划分等只读格式返回 false） */
function canEdit() { return !!S.writable && !S.readonly; }
function nameOf(cid) {
  const c = S.classes.find((x) => x.id === cid);
  return c ? c.name : `class_${cid}`;
}
function hexA(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}

async function api(path, body) {
  const opt = body === undefined ? {} : {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ...body, dataset_root: S.root }),
  };
  const r = await fetch(path, opt);
  let j;
  try { j = await r.json(); } catch { throw new Error(`服务无响应 (${r.status})`); }
  if (!r.ok || j.ok === false) throw new Error(j.error || `请求失败 ${r.status}`);
  return j;
}

let toastTimer = null;
function toast(msg, type = '') {
  const t = $('#toast');
  t.textContent = msg;
  t.className = 'toast ' + type;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.className = 'toast hidden'; }, 2600);
}

/* ================= 状态与侧栏 ================= */
function applyState(st) {
  S.classes = st.classes || [];
  S.stats = st.stats || {};
  S.root = st.root || '';
  S.defaultExport = st.default_export || '';
  S.splits = st.splits || {};
  S.ops = st.ops || [];
  S.readonly = !!st.readonly;
  S.format = st.format || '';
  S.formatLabel = st.format_label || '';
  S.writable = st.writable !== false;
  S.readonlyReason = st.readonly_reason || '';
  S.infer = st.infer || null;

  $('#dsName').textContent = S.root.split(/[\\/]/).filter(Boolean).pop() || '未加载';
  $('#dsPath').textContent = S.root;
  $('#dsPath').title = S.root;
  const meta = $('#dsMeta');
  meta.innerHTML = '';
  if (S.formatLabel) meta.append(tagChip(S.formatLabel));
  if (!S.stats.excluded_images) S.flag = '';
  $('#excludedCount').textContent = S.stats.excluded_images || 0;
  if (S.stats.images) {
    meta.append(tagChip(`${S.stats.images} 张`), tagChip(`${S.stats.boxes} 框`));
    if (st.label_dir && S.format === 'classdir') meta.append(tagChip(st.label_dir));
    if (S.stats.polygon_boxes) meta.append(tagChip(`多边形 ${S.stats.polygon_boxes}→框`));
  }
  if (S.readonly) meta.append(tagChip('只读模式'));
  else if (S.writable) meta.append(tagChip('可编辑'));
  else meta.append(tagChip('只读格式'));

  // 只读原因（多边形标注、未开放编辑、VOC/COCO 不支持回写）直接说明，避免找不到入口
  let note = $('#dsNote');
  if (!note) {
    note = document.createElement('div');
    note.id = 'dsNote';
    note.className = 'ds-note';
    meta.after(note);
  }
  note.textContent = (!S.writable && !S.readonly) ? S.readonlyReason : '';
  note.classList.toggle('hidden', !note.textContent);

  // 不可写时禁用改类相关入口；排除/撤销/导出仍可用
  ['#btnRemap'].forEach((sel) => {
    const b = $(sel);
    if (!b) return;
    b.disabled = S.readonly || !S.writable;
    b.title = b.disabled ? '该数据集为只读格式，不支持修改标签' : '';
  });
  ['#btnUndo', '#btnExport', '#btnRescan'].forEach((sel) => {
    const b = $(sel);
    if (!b) return;
    b.disabled = S.readonly;
    if (S.readonly) b.title = '只读模式下不可用';
  });

  syncFilters();
  renderLegend();
  renderOps();
  renderKeyHelp();
  syncKeyLabels();
}

/* ---- 数据集切换 ---- */
async function openDataset() {
  const root = $('#fsPath').value.trim();
  if (!root || FS.busy) return;
  FS.busy = true;
  FS.request++;
  const tip = $('#fsTip');
  tip.classList.remove('bad');
  tip.textContent = '正在识别类别、读取标注并建立索引，大型数据集可能需要一些时间…';
  $('#fsModal .modal-body').inert = true;
  $('#fsOpen').disabled = $('#fsCancel').disabled = $('#fsClose').disabled = true;
  try {
    await api('/api/datasets/open', { root });
    Object.assign(S, { cid: null, split: '', flag: '', q: '', page: 1, cls: '', hoverId: 0, modelEval: null });
    Object.assign(V, { item: null, drawClass: null, pred: null });
    $('#searchInput').value = '';
    applyState(await api('/api/state'));
    await loadList(true);
    $('#app').classList.remove('hidden');
    $('#fsModal').classList.add('hidden');
    if (S.stats.model_images) loadModelEval();
    toast(`已载入 ${S.stats.images} 张图片 · ${S.classes.length} 个类别`, 'ok');
  } catch (e) {
    tip.classList.add('bad');
    tip.textContent = e.message;
  } finally {
    FS.busy = false;
    $('#fsModal .modal-body').inert = false;
    $('#fsOpen').disabled = $('#fsCancel').disabled = $('#fsClose').disabled = false;
  }
}

function tagChip(text) {
  const s = document.createElement('span');
  s.className = 'count-pill';
  s.textContent = text;
  return s;
}

function renderClasses() {
  const box = $('#classList');
  box.innerHTML = '';
  const per = S.stats.per_class || [];
  const nOf = (cid) => {
    const row = per.find((p) => p.cid === cid);
    return row ? row.n_images : 0;
  };
  const all = document.createElement('div');
  all.className = 'cls-item' + (S.cid === null ? ' active' : '');
  all.innerHTML = `<span class="cls-dot" style="background:#C3CAD4"></span>
    <span class="cls-name">全部类别</span>
    <span class="cls-num">${S.stats.images || 0}</span>`;
  all.onclick = () => { S.cid = null; S.cls = ''; S.page = 1; syncFilters(); loadList(); };
  box.append(all);

  S.classes.forEach((c) => {
    const n = nOf(c.id);
    const d = document.createElement('div');
    d.className = 'cls-item' + (S.cid === c.id ? ' active' : '');
    d.title = `id=${c.id}　${n} 张图含该类`;
    d.innerHTML = `<span class="cls-dot" style="background:${colorOf(c.id)}"></span>
      <span class="cls-name">${htmlText(c.name)}</span>
      <span class="cls-num">${n}</span>`;
    d.onclick = () => {
      S.cid = c.id;
      // 只有「一类一个目录」的格式才用目录过滤（批量改类的范围）
      S.cls = S.format === 'classdir' ? (c.dir || '') : '';
      S.page = 1;
      syncFilters();
      loadList();
    };
    box.append(d);
  });
}

function renderSplits() {
  const box = $('#splitList');
  const sec = $('#splitSec');
  if (!box || !sec) return;
  const rows = (S.stats.per_split || []).filter((r) => r.split);
  sec.classList.toggle('hidden', rows.length < 2);
  box.innerHTML = '';
  if (rows.length < 2) return;
  const total = rows.reduce((a, r) => a + r.n_images, 0);
  [['', '全部划分', total]].concat(rows.map((r) => [r.split, r.split, r.n_images]))
    .forEach(([k, label, n]) => {
      const d = document.createElement('div');
      d.className = 'flag-item' + (S.split === k ? ' active' : '');
      d.innerHTML = `<span class="cls-dot" style="background:${k ? '#2E86AB' : '#C3CAD4'}"></span>
        <span class="cls-name">${htmlText(label)}</span><span class="cls-num">${n}</span>`;
      d.onclick = () => { S.split = k; S.page = 1; syncFilters(); loadList(); };
      box.append(d);
    });
}

function sameRoot(a, b) {
  const f = (s) => String(s || '').replace(/\\/g, '/').replace(/\/+$/, '').toLowerCase();
  return !!a && f(a) === f(b);
}

function renderLegend() {
  const lg = $('#legend');
  lg.innerHTML = '';
  S.classes.forEach((c) => {
    const d = document.createElement('span');
    d.className = 'lg';
    d.title = `类别 id = ${c.id}`;
    d.innerHTML = `<i style="background:${colorOf(c.id)}"></i>${c.id} ${htmlText(c.name)}`;
    lg.append(d);
  });
}

function renderOps() {
  const box = $('#opList');
  box.innerHTML = '';
  if (!S.ops.length) {
    box.innerHTML = '<div class="muted">暂无操作</div>';
    return;
  }
  S.ops.slice(0, 6).forEach((o) => {
    const d = document.createElement('div');
    d.className = 'op-item';
    d.innerHTML = `<span class="op-ts">${o.ts}</span>${o.summary}`;
    box.append(d);
  });
}

function syncFilters() {
  const excluded = S.flag === 'excluded';
  $('#showExcluded').classList.toggle('active', excluded);
  $('#showExcluded').setAttribute('aria-pressed', String(excluded));
  $('#btnRestoreAll').classList.toggle('hidden', !excluded || S.readonly || !S.stats.excluded_images);
  renderClasses();
  renderSplits();
  const cls = S.classes.find((c) => c.id === S.cid);
  const title = [cls ? cls.name : '全部图片'];
  if (S.split) title.push(S.split);
  if (S.flag === 'excluded') title.push('已排除');
  $('#viewTitle').textContent = title.join(' · ');
}

/* ================= 列表与网格 ================= */
async function loadList(throwOnError = false) {
  const qs = new URLSearchParams({
    page: String(S.page), size: String(S.size), cls: S.cls, flag: S.flag, q: S.q,
    cid: S.cid === null ? '' : String(S.cid), split: S.split,
  });
  let r;
  try { r = await api('/api/images?' + qs.toString()); }
  catch (e) { if (throwOnError === true) throw e; return toast(e.message, 'err'); }
  S.items = r.items;
  S.total = r.total;
  renderGrid();
  const pages = Math.max(1, Math.ceil(r.total / S.size));
  S.page = Math.min(S.page, pages);
  $('#pageInfo').textContent = `${S.page} / ${pages}`;
  $('#countPill').textContent = `${r.total} 张`;
  $('#empty').classList.toggle('hidden', r.items.length > 0);
}

function renderGrid() {
  const grid = $('#grid');
  grid.innerHTML = '';
  cards.clear();
  S.hoverId = 0;
  const frag = document.createDocumentFragment();
  S.items.forEach((it) => {
    const card = buildCard(it);
    cards.set(it.id, card);
    frag.append(card);
  });
  grid.append(frag);
}

/* ---- 悬停跟踪：网格里按 X 时作用于鼠标下这张图 ---- */
function setHover(id) {
  id = id || 0;
  if (S.hoverId === id) return;
  const prev = cards.get(S.hoverId);
  if (prev) prev.classList.remove('kbd-hover');
  S.hoverId = id;
  const cur = cards.get(id);
  if (cur) cur.classList.add('kbd-hover');
  const hint = $('#gridHint');
  if (hint) hint.classList.toggle('on', !!id);
}

function bindGridHover() {
  const grid = $('#grid');
  if (!grid) return;
  grid.addEventListener('pointerover', (e) => {
    const card = e.target.closest ? e.target.closest('.card') : null;
    setHover(card ? Number(card.dataset.id) || 0 : 0);
  });
  grid.addEventListener('pointerleave', () => setHover(0));
  window.addEventListener('blur', () => setHover(0));
}

function buildCard(it) {
  const card = document.createElement('div');
  card.className = 'card' + (it.excluded ? ' excluded' : '');
  card.dataset.id = it.id;

  const wrap = document.createElement('div');
  wrap.className = 'card-img';
  wrap.style.aspectRatio = `${it.w || 1} / ${it.h || 1}`;

  const img = document.createElement('img');
  img.loading = 'lazy';
  img.decoding = 'async';
  img.src = `/img/${it.id}`;
  wrap.append(img);

  (it.boxes || []).forEach((b) => {
    const d = document.createElement('div');
    d.className = 'box';
    const col = colorOf(b.cid);
    d.style.borderColor = col;
    d.style.background = hexA(col, 0.1);
    d.style.left = `${(b.cx - b.bw / 2) * 100}%`;
    d.style.top = `${(b.cy - b.bh / 2) * 100}%`;
    d.style.width = `${b.bw * 100}%`;
    d.style.height = `${b.bh * 100}%`;
    wrap.append(d);
  });

  // 排除标记按钮（只改索引，不删原图）
  const xb = document.createElement('button');
  xb.className = 'card-xbtn';
  xb.textContent = it.excluded ? '↺' : '⊘';
  xb.title = it.excluded
    ? '恢复：重新加入导出（悬停时按 X）'
    : '标记排除：导出时跳过，原图不删（悬停时按 X）';
  xb.onclick = (ev) => {
    ev.stopPropagation();
    toggleExcludeImage(it.id, !it.excluded);
  };
  wrap.append(xb);

  if (it.excluded) {
    const tag = document.createElement('div');
    tag.className = 'card-exc';
    tag.textContent = '已排除 · 不导出';
    wrap.append(tag);
  }

  if (it.cross_boxes > 0) {
    const w = document.createElement('div');
    w.className = 'card-warn';
    w.textContent = `跨类 ${it.cross_boxes}`;
    wrap.append(w);
  } else if (it.bad_lines > 0) {
    const w = document.createElement('div');
    w.className = 'card-warn sm';
    w.textContent = `畸形 ${it.bad_lines}`;
    wrap.append(w);
  }

  // 模型体检标记（只有 eval_model.py 跑过的图才有）
  if (it.model_tag) {
    const m = document.createElement('div');
    m.className = 'card-model lv' + (it.model_level || 1);
    m.textContent = `模型 ${it.model_note || ''}`.trim();
    m.title = `模型体检：${it.model_note || ''}\n该图目标类标注 ${it.model_gt || 0} 框 / 预测 ${it.model_pred || 0} 框`
      + `\n漏检 ${it.model_miss || 0} · 混淆 ${it.model_confuse || 0} · 定位偏差 ${it.model_loc || 0}`
      + ` · 误检 ${it.model_fp || 0} · 低置信 ${it.model_conf || 0}`;
    wrap.append(m);
  }

  const foot = document.createElement('div');
  foot.className = 'card-foot';
  foot.innerHTML = `<span class="card-name" title="${htmlText(it.stem)}">${htmlText(it.stem)}</span>
    ${it.split ? `<span class="card-split">${htmlText(it.split)}</span>` : ''}
    <span class="card-n">${it.n_boxes}</span>`;

  card.append(wrap, foot);
  card.onclick = () => openViewer(it.id);
  return card;
}

function refreshCard(item) {
  const old = cards.get(item.id);
  const it = S.items.find((x) => x.id === item.id);
  if (!old || !it) return;
  it.n_boxes = item.boxes.length;
  it.boxes = item.boxes.map((b) => ({ cid: b.cid, cx: b.cx, cy: b.cy, bw: b.bw, bh: b.bh }));
  it.ids = [...new Set(item.boxes.map((b) => b.cid))];
  it.excluded = item.excluded ? 1 : 0;
  it.split = item.split || it.split;
  it.n_polygon = item.n_polygon || 0;
  it.expect_id = item.expect_id;
  it.cross_boxes = item.expect_id >= 0
    ? item.boxes.filter((b) => b.cid !== item.expect_id).length : 0;
  // 模型体检标记随单图详情一起带回，刷新卡片时保留
  ['model_tag', 'model_tags', 'model_note', 'model_level', 'model_gt', 'model_pred',
    'model_miss', 'model_fp', 'model_conf', 'model_confuse', 'model_weak', 'model_loc',
    'model_pbox']
    .forEach((k) => { if (item[k] !== undefined) it[k] = item[k]; });
  it._predsReady = false;
  const fresh = buildCard(it);
  old.replaceWith(fresh);
  cards.set(it.id, fresh);
  if (S.hoverId === it.id) fresh.classList.add('kbd-hover');
}

/* ================= 排除标记（软删除，不删原图） ================= */
async function refreshStats() {
  try { applyState(await api('/api/state')); } catch { /* ignore */ }
}

function repaintCard(id) {
  const it = S.items.find((x) => x.id === id);
  const old = cards.get(id);
  if (!it || !old) return;
  const fresh = buildCard(it);
  old.replaceWith(fresh);
  cards.set(id, fresh);
  if (S.hoverId === id) fresh.classList.add('kbd-hover');
}

function syncExcludeUI() {
  const on = !!(V.item && V.item.excluded);
  const b = $('#vExclude');
  const k = keyLabel(KM.map.exclude || 'x');
  if (b) {
    b.classList.toggle('exc-on', on);
    b.innerHTML = on ? `已排除 <kbd>${k}</kbd>` : `排除 <kbd>${k}</kbd>`;
    b.title = on
      ? `取消排除：重新加入导出 (${k})`
      : `标记排除：导出时跳过，原图不删 (${k})`;
  }
  const t = $('#vExcTag');
  if (t) t.classList.toggle('hidden', !on);
}

/** 给单张图打 / 取消排除标记。source: 'viewer' | 'grid' */
async function setExcluded(id, on, { advance = false } = {}) {
  if (S.readonly) return toast('只读模式下不可操作', 'err');
  const it = S.items.find((x) => x.id === id);
  const stem = it ? it.stem : '';
  try {
    const r = await api('/api/exclude', { image_id: id, on });
    if (r.image) {
      if (V.item && V.item.id === id) V.item = r.image;
      if (it) it.excluded = r.excluded ? 1 : 0;
    }
    if (V.item && V.item.id === id) syncExcludeUI();
    repaintCard(id);
    if (S.flag === 'excluded' && !on) await refreshAfterWrite();
    else await refreshStats();
    toast(on ? `已排除：${stem}（导出时跳过，原图未删）` : `已恢复：${stem}`, on ? '' : 'ok');
    if (advance && on) stepImage(1);
    return r;
  } catch (e) { toast(e.message, 'err'); }
}

function toggleExcludeImage(id, on) {
  return setExcluded(id, on);
}

function toggleExclude(force) {
  if (!V.item) return;
  const on = force === undefined ? !V.item.excluded : !!force;
  // 自动跳到下一张，只在「标记为排除」时做，方便连续筛图
  return setExcluded(V.item.id, on, { advance: S.flag !== 'excluded' });
}

/** 网格里悬停的那张图按 X 切换排除（不跳转，保持正在看的位置） */
function toggleExcludeCard(it) {
  return setExcluded(it.id, !it.excluded);
}

async function restoreAllExcluded() {
  if (S.readonly) return;
  const n = (S.stats && S.stats.excluded_images) || 0;
  if (!n) return toast('当前没有排除标记');
  try {
    const r = await api('/api/exclude/bulk', {
      on: false,
      scope: { cls: S.cls, flag: S.flag, q: S.q, cid: S.cid, split: S.split },
    });
    toast(`已恢复 ${r.changed} 张图片`, 'ok');
    if (V.item) syncExcludeUI();
    await refreshAfterWrite();
  } catch (e) { toast(e.message, 'err'); }
}

/* ================= 多选 ================= */
/** 选择集里仍然有效的索引（升序） */
function selList() {
  if (!V.item) return [];
  const n = (V.item.boxes || []).length;
  return Array.from(V.selSet).filter((i) => i >= 0 && i < n).sort((a, b) => a - b);
}

function setSelection(idxs, anchor) {
  V.selSet = new Set(idxs);
  const list = selList();
  V.sel = anchor !== undefined && V.selSet.has(anchor)
    ? anchor
    : (list.length ? list[list.length - 1] : -1);
  syncSelHud();
  highlightSelected();
}

function clearSelection() {
  V.selSet.clear();
  V.sel = -1;
  syncSelHud();
  highlightSelected();
}

function toggleSelection(i) {
  if (V.selSet.has(i)) V.selSet.delete(i);
  else V.selSet.add(i);
  const list = selList();
  V.sel = V.selSet.has(i) ? i : (list.length ? list[list.length - 1] : -1);
  syncSelHud();
  highlightSelected();
}

function selectAllBoxes() {
  if (!V.item || !V.item.boxes.length) return toast('该图没有检测框', 'err');
  setSelection(V.item.boxes.map((_, i) => i));
  draw();
  highlightSelected();
  toast(`已全选 ${V.selSet.size} 个框`);
}

/** 选中本图所有同类框；seed 缺省用锚点框 */
function selectSameClass(seed) {
  if (!V.item) return;
  const i = seed === undefined ? V.sel : seed;
  if (i < 0 || !V.item.boxes[i]) return toast('先点选一个检测框', 'err');
  const cid = V.item.boxes[i].cid;
  const idxs = [];
  V.item.boxes.forEach((b, k) => { if (b.cid === cid) idxs.push(k); });
  setSelection(idxs, i);
  draw();
  highlightSelected();
  toast(`已选中 ${idxs.length} 个「${nameOf(cid)}」框`);
}

function syncSelHud() {
  const el = $('#selHud');
  if (!el) return;
  const list = selList();
  if (list.length < 2) { el.classList.add('hidden'); return; }
  const cids = new Set(list.map((i) => V.item.boxes[i].cid));
  el.classList.remove('hidden');
  el.classList.toggle('mix', cids.size > 1);
  el.textContent = `已选 ${list.length} 个框 · ${cids.size} 类`;
}

/** 组边界，用于整组移动/微调时保持相对位置 */
function groupBounds(list) {
  let l = Infinity, t = Infinity, r = -Infinity, b = -Infinity;
  list.forEach((i) => {
    const o = V.item.boxes[i];
    if (!o) return;
    l = Math.min(l, o.cx - o.bw / 2); r = Math.max(r, o.cx + o.bw / 2);
    t = Math.min(t, o.cy - o.bh / 2); b = Math.max(b, o.cy + o.bh / 2);
  });
  return { l, t, r, b };
}

/* ================= 单图检视 ================= */
async function openViewer(id) {
  let r;
  try { r = await api(`/api/items/${id}`); }
  catch (e) { return toast(e.message, 'err'); }
  V.item = r.item;
  clearSelection();
  V.op = null;
  V.pred = null;      // 换图后旧预测失效，避免张冠李戴
  syncPredBar();
  setHover(0);   // 打开检视器后 X 只作用于当前这张，清掉网格悬停态
  if (V.drawClass == null) {
    V.drawClass = V.item.expect_id >= 0 ? V.item.expect_id : (S.classes[0] ? S.classes[0].id : 0);
  }
  $('#vName').textContent = V.item.cls
    ? `${V.item.cls} / ${V.item.stem}`
    : `${V.item.split ? V.item.split + ' / ' : ''}${V.item.stem}`;
  $('#vTag').textContent = `id ${V.item.id}　${V.item.w}×${V.item.h}`
    + (V.item.n_polygon ? `　多边形 ${V.item.n_polygon}` : '');
  $('#viewer').classList.remove('hidden');
  $('#viewer').classList.toggle('ro', !S.writable || S.readonly);
  // 只读格式隐藏改类入口，只保留浏览 / 排除
  const wcg = $('#wholeClassGrid');
  if (wcg) {
    const sec = wcg.closest('.ins-sec');
    if (sec) sec.classList.toggle('hidden', !S.writable || S.readonly);
  }
  ['#vDraw'].forEach((sel) => {
    const b = $(sel);
    if (b) b.classList.toggle('hidden', !S.writable || S.readonly);
  });

  const img = new Image();
  img.onload = () => {
    V.img = img;
    fitView();
    draw();
  };
  img.src = `/img/${id}`;

  renderInspector();
  syncMode();
  syncExcludeUI();
  syncInferUI();
  highlightSelected();
}

function closeViewer() {
  $('#viewer').classList.add('hidden');
  V.item = null; V.img = null; V.op = null;
  clearSelection();
}

function fitView() {
  const wrap = $('#canvasWrap');
  const cw = wrap.clientWidth, ch = wrap.clientHeight;
  const dpr = window.devicePixelRatio || 1;
  const cv = $('#canvas');
  cv.width = Math.round(cw * dpr);
  cv.height = Math.round(ch * dpr);
  cv.style.width = cw + 'px';
  cv.style.height = ch + 'px';
  if (!V.img) return;
  const s = Math.min(cw / V.img.naturalWidth, ch / V.img.naturalHeight) * 0.96;
  V.scale = s;
  V.tx = (cw - V.img.naturalWidth * s) / 2;
  V.ty = (ch - V.img.naturalHeight * s) / 2;
  $('#zoomHud').textContent = Math.round(s * 100) + '%';
}

function draw() {
  const cv = $('#canvas');
  const ctx = cv.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.fillStyle = '#171C24';
  ctx.fillRect(0, 0, cv.width, cv.height);
  if (!V.img || !V.item) return;
  ensureModelPreds(V.item);

  const iw = V.img.naturalWidth, ih = V.img.naturalHeight;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(V.img, V.tx, V.ty, iw * V.scale, ih * V.scale);

  const boxes = V.item.boxes || [];
  const marquee = V.op && V.op.kind === 'marquee' ? V.op.rect : null;
  // 框选过程中用预览集合高亮，松手才真正写进选择集
  const active = (V.op && V.op.kind === 'marquee' && V.op.preview) ? V.op.preview : V.selSet;
  const multi = active.size > 1;
  const ord = new Map();
  if (multi) Array.from(active).sort((a, b) => a - b).forEach((i, n) => ord.set(i, n + 1));
  const lw = clamp(1.6 / V.scale, 0.6, 12);
  boxes.forEach((b, i) => {
    const x = V.tx + (b.cx - b.bw / 2) * iw * V.scale;
    const y = V.ty + (b.cy - b.bh / 2) * ih * V.scale;
    const w = b.bw * iw * V.scale;
    const h = b.bh * ih * V.scale;
    const sel = active.has(i);
    const anchor = sel && i === V.sel && !marquee;
    const col = colorOf(b.cid);
    ctx.lineWidth = sel ? lw * 2 : lw;
    ctx.strokeStyle = sel ? (marquee ? 'rgba(255,255,255,.85)' : '#FFFFFF') : col;
    if (anchor) { ctx.shadowColor = col; ctx.shadowBlur = 8; }
    ctx.strokeRect(x, y, w, h);
    ctx.shadowBlur = 0;
    ctx.fillStyle = hexA(col, sel ? 0.22 : 0.08);
    ctx.fillRect(x, y, w, h);

    // 多选时给每个选中框打序号徽标
    if (multi && sel) {
      const fs2 = clamp(15 / V.scale, 10, 24);
      const bx = x + fs2 * 0.72, by = y + fs2 * 0.72;
      ctx.beginPath();
      ctx.arc(bx, by, fs2 * 0.62, 0, Math.PI * 2);
      ctx.fillStyle = '#FFFFFF';
      ctx.fill();
      ctx.font = `600 ${fs2}px "Segoe UI", sans-serif`;
      ctx.fillStyle = '#161B22';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(String(ord.get(i)), bx, by + 0.5);
      ctx.textAlign = 'left';
      ctx.textBaseline = 'alphabetic';
    }

    if (anchor || (sel && !multi)) {
      const label = `${nameOf(b.cid)} #${i}`;
      ctx.font = `${clamp(13 / V.scale, 10, 22)}px "Segoe UI", sans-serif`;
      const tw = ctx.measureText(label).width;
      const fs = clamp(16 / V.scale, 11, 26);
      const ly = y - fs > 0 ? y - fs : y;
      ctx.fillStyle = col;
      ctx.fillRect(x, ly, tw + 10, fs);
      ctx.fillStyle = '#fff';
      ctx.fillText(label, x + 5, ly + fs * 0.76);
    }
  });

  // 已保存的模型预测（体检报告里的虚线框），用来和人工标注对照
  if (S.showModelPred && V.item.model_preds && V.item.model_preds.length) {
    ctx.save();
    // 裁剪到图片范围：即便坐标异常也不会画到图外
    ctx.beginPath();
    ctx.rect(V.tx, V.ty, iw * V.scale, ih * V.scale);
    ctx.clip();
    ctx.setLineDash([4 / V.scale * 1.4, 4 / V.scale * 1.4]);
    V.item.model_preds.forEach((p) => {
      const x = V.tx + p.x1 * iw * V.scale;
      const y = V.ty + p.y1 * ih * V.scale;
      const w = p.bw * iw * V.scale;
      const h = p.bh * ih * V.scale;
      ctx.lineWidth = lw * 1.4;
      ctx.strokeStyle = 'rgba(242,169,59,.95)';
      ctx.strokeRect(x, y, w, h);
      ctx.setLineDash([]);
      const fs = clamp(13 / V.scale, 9, 20);
      const label = `${nameOf(p.cid)} ${(p.conf * 100).toFixed(0)}%`;
      ctx.font = `600 ${clamp(11 / V.scale, 8, 18)}px "Segoe UI", sans-serif`;
      const tw = ctx.measureText(label).width;
      // 标签优先放框内底部，框太扁就放到框上方（不越出图片）
      const ly = Math.min(Math.max(y + h - fs, y), Math.max(V.ty, V.ty + ih * V.scale - fs));
      ctx.fillStyle = 'rgba(242,169,59,.92)';
      ctx.fillRect(x, ly, tw + 8, fs);
      ctx.fillStyle = '#171C24';
      ctx.fillText(label, x + 4, ly + fs * 0.76);
      ctx.setLineDash([4 / V.scale * 1.4, 4 / V.scale * 1.4]);
    });
    ctx.restore();
  }

  // 模型预测预览：虚线 + 置信度，刻意与人工标注的实线区分开
  if (V.pred && V.pred.boxes && V.pred.boxes.length) {
    ctx.save();
    ctx.setLineDash([5 / V.scale * 1.4, 3 / V.scale * 1.4]);
    V.pred.boxes.forEach((p) => {
      const x = V.tx + (p.cx - p.bw / 2) * iw * V.scale;
      const y = V.ty + (p.cy - p.bh / 2) * ih * V.scale;
      const w = p.bw * iw * V.scale;
      const h = p.bh * ih * V.scale;
      const col = colorOf(p.cid);
      ctx.lineWidth = lw * 1.6;
      ctx.strokeStyle = col;
      ctx.strokeRect(x, y, w, h);
      ctx.fillStyle = hexA(col, 0.1);
      ctx.fillRect(x, y, w, h);
      const fs = clamp(15 / V.scale, 10, 24);
      const label = `${nameOf(p.cid)} ${(p.conf * 100).toFixed(0)}%`;
      ctx.font = `600 ${clamp(12 / V.scale, 9, 20)}px "Segoe UI", sans-serif`;
      const tw = ctx.measureText(label).width;
      const ly = y - fs > 0 ? y - fs : y + fs;
      ctx.setLineDash([]);
      ctx.fillStyle = hexA(col, 0.92);
      ctx.fillRect(x, ly, tw + 10, fs);
      ctx.fillStyle = '#fff';
      ctx.fillText(label, x + 5, ly + fs * 0.76);
      ctx.setLineDash([5 / V.scale * 1.4, 3 / V.scale * 1.4]);
    });
    ctx.restore();
  }

  // 8 个缩放手柄只在单选时出现，多选不暗示整组变形
  if (!multi && V.sel >= 0 && boxes[V.sel]) drawHandles(ctx, boxScreen(boxes[V.sel]));

  // 框选虚线矩形
  if (marquee) {
    const s = rectScreen(marquee);
    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1;
    ctx.strokeStyle = 'rgba(255,255,255,.9)';
    ctx.fillStyle = 'rgba(255,255,255,.06)';
    ctx.fillRect(s.x, s.y, s.w, s.h);
    ctx.strokeRect(s.x, s.y, s.w, s.h);
    ctx.restore();
  }

  // 正在拖出的新框
  const r = V.op && V.op.kind === 'new' ? V.op.rect : null;
  if (r) {
    const s = rectScreen(r);
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 1.6;
    ctx.strokeStyle = colorOf(V.op.cls);
    ctx.strokeRect(s.x, s.y, s.w, s.h);
    ctx.fillStyle = hexA(colorOf(V.op.cls), 0.18);
    ctx.fillRect(s.x, s.y, s.w, s.h);
    ctx.restore();
  }
}

/* ---------- 坐标换算 ---------- */
function imgSize() {
  return { iw: V.img ? V.img.naturalWidth : 1, ih: V.img ? V.img.naturalHeight : 1 };
}
function pxToImg(px, py) {
  const { iw, ih } = imgSize();
  return { x: (px - V.tx) / (iw * V.scale), y: (py - V.ty) / (ih * V.scale) };
}
function boxScreen(b) {
  const { iw, ih } = imgSize();
  return {
    x: V.tx + (b.cx - b.bw / 2) * iw * V.scale,
    y: V.ty + (b.cy - b.bh / 2) * ih * V.scale,
    w: b.bw * iw * V.scale,
    h: b.bh * ih * V.scale,
  };
}
function rectScreen(r) {
  const { iw, ih } = imgSize();
  return { x: V.tx + r.x * iw * V.scale, y: V.ty + r.y * ih * V.scale,
           w: r.w * iw * V.scale, h: r.h * ih * V.scale };
}

const HANDLES = [
  ['nw', 0, 0], ['n', .5, 0], ['ne', 1, 0], ['e', 1, .5],
  ['se', 1, 1], ['s', .5, 1], ['sw', 0, 1], ['w', 0, .5],
];
const HANDLE_CURSOR = {
  nw: 'nwse-resize', se: 'nwse-resize', ne: 'nesw-resize', sw: 'nesw-resize',
  n: 'ns-resize', s: 'ns-resize', e: 'ew-resize', w: 'ew-resize',
};

function drawHandles(ctx, s) {
  const hs = 7;
  ctx.save();
  HANDLES.forEach(([, fx, fy]) => {
    const x = s.x + s.w * fx, y = s.y + s.h * fy;
    ctx.fillStyle = '#FFFFFF';
    ctx.strokeStyle = 'rgba(0,0,0,.65)';
    ctx.lineWidth = 1;
    ctx.fillRect(x - hs / 2, y - hs / 2, hs, hs);
    ctx.strokeRect(x - hs / 2, y - hs / 2, hs, hs);
  });
  ctx.restore();
}

function hitTestHandle(px, py) {
  if (V.selSet.size > 1) return null;   // 多选不出手柄，避免误触整组变形
  if (V.sel < 0 || !V.item || !V.item.boxes[V.sel]) return null;
  const s = boxScreen(V.item.boxes[V.sel]);
  const tol = 8;
  for (const [name, fx, fy] of HANDLES) {
    const x = s.x + s.w * fx, y = s.y + s.h * fy;
    if (Math.abs(px - x) <= tol && Math.abs(py - y) <= tol) return name;
  }
  return null;
}

/* 由对边固定、拖动手柄所在边，算出新矩形（归一化，自动纠正反向拖动） */
function resizeRect(orig, handle, nx, ny) {
  let x0 = orig.cx - orig.bw / 2, x1 = orig.cx + orig.bw / 2;
  let y0 = orig.cy - orig.bh / 2, y1 = orig.cy + orig.bh / 2;
  if (handle.includes('w')) x0 = nx;
  if (handle.includes('e')) x1 = nx;
  if (handle.includes('n')) y0 = ny;
  if (handle.includes('s')) y1 = ny;
  const l = clamp(Math.min(x0, x1), 0, 1), r = clamp(Math.max(x0, x1), 0, 1);
  const t = clamp(Math.min(y0, y1), 0, 1), b = clamp(Math.max(y0, y1), 0, 1);
  return { x: l, y: t, w: r - l, h: b - t };
}

function hitTest(px, py) {
  if (!V.item || !V.img) return -1;
  const p = pxToImg(px, py);
  const boxes = V.item.boxes || [];
  for (let i = boxes.length - 1; i >= 0; i--) {
    const b = boxes[i];
    if (p.x >= b.cx - b.bw / 2 && p.x <= b.cx + b.bw / 2 &&
        p.y >= b.cy - b.bh / 2 && p.y <= b.cy + b.bh / 2) return i;
  }
  return -1;
}

function highlightSelected() {
  $$('#boxList .bl-item').forEach((n) => {
    const i = Number(n.dataset.idx);
    n.classList.toggle('sel', V.selSet.has(i));
    n.classList.toggle('anchor', i === V.sel && V.selSet.has(i));
  });
  if (V.sel >= 0) {
    const node = $(`#boxList .bl-item[data-idx="${V.sel}"]`);
    if (node && node.scrollIntoView) node.scrollIntoView({ block: 'nearest' });
  }
}

function renderInspector() {
  if (!V.item) return;
  const boxes = V.item.boxes || [];
  const ro = !S.writable || S.readonly;
  $('#boxCount').textContent = boxes.length;

  const whole = $('#wholeClassGrid');
  whole.innerHTML = '';
  S.classes.forEach((c, i) => {
    const b = document.createElement('button');
    b.className = 'cg-btn';
    const shortcut = i < 9 ? KM.map['cls' + (i + 1)] : '';
    b.title = shortcut ? `${c.name} · Shift+${shortcut}` : c.name;
    b.disabled = ro;
    b.innerHTML = `<i style="background:${colorOf(c.id)}"></i><span>${htmlText(c.name)}</span><em>${htmlText(shortcut || '')}</em>`;
    b.onclick = () => setWholeClass(c.id);
    whole.append(b);
  });

  const list = $('#boxList');
  list.innerHTML = '';
  if (!boxes.length) {
    list.innerHTML = ro
      ? '<div class="muted" style="color:#7B8694">这张图没有检测框（负样本）</div>'
      : '<div class="muted" style="color:#7B8694">还没有检测框，按 <kbd>N</kbd> 进入画框模式</div>';
  }
  boxes.forEach((b, i) => {
    const row = document.createElement('div');
    row.className = 'bl-item';
    row.dataset.idx = String(i);
    let sel;
    if (ro) {
      sel = document.createElement('span');
      sel.className = 'bl-cls';
      sel.textContent = nameOf(b.cid);
    } else {
      sel = document.createElement('select');
      S.classes.forEach((c) => {
        const o = document.createElement('option');
        o.value = String(c.id);
        o.textContent = c.name;
        if (c.id === b.cid) o.selected = true;
        sel.append(o);
      });
      if (!S.classes.some((c) => c.id === b.cid)) {
        const o = document.createElement('option');
        o.value = String(b.cid); o.textContent = `class_${b.cid}`; o.selected = true;
        sel.append(o);
      }
      sel.onchange = () => setBoxClass(i, Number(sel.value));
      sel.onclick = (e) => e.stopPropagation();
    }

    const dot = document.createElement('span');
    dot.className = 'bl-dot';
    dot.style.background = colorOf(b.cid);

    const idx = document.createElement('span');
    idx.className = 'bl-idx';
    idx.textContent = i;

    const size = document.createElement('span');
    size.className = 'bl-size';
    size.textContent = `${Math.round(b.bw * (V.item.w || 1))}×${Math.round(b.bh * (V.item.h || 1))}`;

    row.append(idx, dot, sel, size);
    if (!ro) {
      const del = document.createElement('button');
      del.className = 'bl-del';
      del.textContent = '✕';
      del.title = '删除该框（Delete）';
      del.onclick = (ev) => {
        ev.stopPropagation();
        deleteBoxes([i]);
      };
      row.append(del);
    }
    row.onclick = (ev) => {
      if (ev.shiftKey && V.sel >= 0 && V.sel !== i) {
        // 范围连选：从锚点到该行
        const a = Math.min(V.sel, i), b2 = Math.max(V.sel, i);
        const idxs = [];
        for (let k = a; k <= b2; k += 1) idxs.push(k);
        setSelection(idxs, i);
      } else if (ev.ctrlKey || ev.metaKey) {
        toggleSelection(i);
      } else {
        setSelection([i], i);
      }
      draw();
      highlightSelected();
    };
    list.append(row);
  });

  renderModelIssue();

  const issue = $('#issueBox');
  issue.innerHTML = '';
  if (V.item.bad_lines > 0) {
    const n = V.item.cross_boxes || 0;
    const d = document.createElement('div');
    d.className = 'issue-card';
    d.innerHTML = ro
      ? `<b>检测到 ${V.item.bad_lines} 行异常标注</b>
         <div style="margin-top:4px">该数据集为只读格式，此处仅作提示，不会改写源文件。</div>`
      : `<b>检测到 ${V.item.bad_lines} 行畸形标注</b>
         <div style="margin-top:4px">保存该图时会按索引重写标签，畸形行将被丢弃（原文件已备份）。</div>
         ${n ? `<div style="margin-top:4px">另有 ${n} 个框与所在目录类别不符。</div>` : ''}`;
    issue.append(d);
  }
}

/** 解析体检报告里的归一化预测框（只解析一次）
 *  存储格式：[cid, x1, y1, bw, bh, conf] —— 左上角 + 宽高（不是中心点）*/
function ensureModelPreds(it) {
  if (!it || it._predsReady) return;
  it._predsReady = true;
  it.model_preds = [];
  if (!it.model_pbox) return;
  try {
    const arr = JSON.parse(it.model_pbox);
    it.model_preds = Array.isArray(arr) ? arr.map((a) => {
      const x1 = Number(a[1]) || 0, y1 = Number(a[2]) || 0;
      const bw = Number(a[3]) || 0, bh = Number(a[4]) || 0;
      return {
        cid: a[0], x1, y1, bw, bh, conf: Number(a[5]) || 0,
        cx: x1 + bw / 2, cy: y1 + bh / 2,   // 兼容按中心点取值的旧写法
      };
    }) : [];
  } catch { it.model_preds = []; }
}

/** 检视器右侧的「模型体检」卡片：把这张图被判定的问题逐条列出来 */
function renderModelIssue() {
  const sec = $('#modelSec');
  const body = $('#modelBody');
  if (!sec || !body) return;
  const it = V.item;
  body.innerHTML = '';
  if (!it || !it.model_tag) {
    sec.classList.add('hidden');
    return;
  }
  sec.classList.remove('hidden');
  ensureModelPreds(it);
  const lv = it.model_level || 1;
  const badge = $('#modelLevel');
  badge.textContent = lv >= 3 ? '严重' : lv === 2 ? '明显' : '轻微';
  badge.className = 'badge lv' + lv;

  let detail = {};
  try { detail = JSON.parse(it.model_detail || '{}'); } catch { detail = {}; }

  const counts = [
    ['漏检', it.model_miss, '#D64545'],
    ['类别混淆', it.model_confuse, '#C2185B'],
    ['定位偏差', it.model_loc, '#8A6BBF'],
    ['误检', it.model_fp, '#C98A1B'],
    ['低置信', it.model_conf, '#2E86AB'],
  ].filter(([, n]) => n > 0);
  const head = document.createElement('div');
  head.className = 'model-head';
  head.innerHTML = counts.map(([t, n, c]) => `<span style="border-color:${c}33;background:${c}14;color:${c}">${t} ${n}</span>`).join('')
    || '<span>检出正常</span>';
  body.append(head);

  const sub = document.createElement('div');
  sub.className = 'ins-tip';
  sub.textContent = `该图目标类标注 ${it.model_gt || 0} 框 / 模型检出 ${it.model_pred || 0} 框`
    + `（conf≥${(S.modelEval && S.modelEval.conf) || 0.25}）`;
  body.append(sub);

  if (it.model_preds.length) {
    const lab = document.createElement('label');
    lab.className = 'check model-toggle';
    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.checked = !!S.showModelPred;
    cb.onchange = () => { S.showModelPred = cb.checked; draw(); };
    lab.append(cb, document.createTextNode(' 叠加模型预测框（黄色虚线）'));
    body.append(lab);
  }

  const issues = (detail.issues || []).slice(0, 10);
  if (issues.length) {
    const ul = document.createElement('ul');
    ul.className = 'model-list';
    issues.forEach((x) => {
      const li = document.createElement('li');
      li.className = 'mi-' + x.type;
      li.textContent = x.text || '';
      ul.append(li);
    });
    body.append(ul);
  }
  const all = document.createElement('div');
  all.className = 'ins-tip';
  all.style.marginTop = '6px';
  all.textContent = '用 ←/→ 逐张查看；侧栏「模型识别差」可按漏检 / 混淆 / 误检 / 低置信筛选';
  body.append(all);
}

/* ================= 改类 ================= */
async function setBoxClass(idx, cid) {
  return setBoxesClass([idx], cid);
}

/** 批量改类：一次请求写多个 idx，索引不变，选择集保留 */
async function setBoxesClass(idxs, cid) {
  if (!V.item) return;
  if (!canEdit()) return toast('该数据集为只读格式，不支持修改标签', 'err');
  const updates = idxs
    .filter((i) => V.item.boxes[i] && V.item.boxes[i].cid !== cid)
    .map((i) => ({ idx: i, cid }));
  if (!updates.length) return toast('选中的框已经是这个类别');
  try {
    const r = await api('/api/boxes', { image_id: V.item.id, updates });
    if (r.image) V.item = r.image;
    draw();
    renderInspector();
    refreshCard(V.item);
    highlightSelected();
    syncSelHud();
    let msg = updates.length > 1
      ? `已把 ${updates.length} 个框改为 ${nameOf(cid)}`
      : `框 #${updates[0].idx} → ${nameOf(cid)}`;
    if (r.dropped_bad_lines) msg += `（同时清理 ${r.dropped_bad_lines} 行畸形标注）`;
    toast(msg);
  } catch (e) { toast(e.message, 'err'); }
}

async function setWholeClass(cid) {
  if (!V.item) return;
  if (!canEdit()) return toast('该数据集为只读格式，不支持修改标签', 'err');
  if (!V.item.boxes.length) return toast('该图没有检测框', 'err');
  try {
    const r = await api('/api/image-class', { image_id: V.item.id, cid });
    if (r.changed === 0) return toast(r.message || '无变化');
    V.item = r.image;
    draw();
    renderInspector();
    refreshCard(V.item);
    toast(`整图 ${r.changed} 个框 → ${nameOf(cid)}`);
  } catch (e) { toast(e.message, 'err'); }
}

/* ================= 批量改类 ================= */
function openRemap() {
  const scope = $('#rScope');
  scope.innerHTML = '';
  if (S.format === 'yolo' || S.format === 'voc' || S.format === 'coco') {
    // 这些格式没有「类别目录」概念，作用域跟随当前筛选（类别 / 划分）
    const o = document.createElement('option');
    o.value = '';
    const bits = [];
    if (S.cid !== null && S.cid !== undefined) bits.push(nameOf(S.cid));
    bits.push(S.split || '全部划分');
    o.textContent = '当前筛选范围（' + bits.join(' · ') + '）';
    scope.append(o);
    scope.disabled = true;
  } else {
    scope.disabled = false;
    scope.innerHTML = '<option value="">全部类别目录</option>';
    S.classes.forEach((c) => {
      const o = document.createElement('option');
      o.value = c.dir; o.textContent = c.name;
      scope.append(o);
    });
    scope.value = S.cls || '';
  }
  $('#rFlag').value = '';

  const from = $('#rFrom');
  from.innerHTML = '';
  S.classes.forEach((c) => {
    const d = document.createElement('div');
    d.className = 'chip';
    d.dataset.cid = String(c.id);
    d.innerHTML = `<i style="background:${colorOf(c.id)}"></i>${htmlText(c.name)} <span style="color:#8C95A3">(${c.id})</span>`;
    d.onclick = () => d.classList.toggle('on');
    from.append(d);
  });

  const to = $('#rTo');
  to.innerHTML = '';
  S.classes.forEach((c) => {
    const o = document.createElement('option');
    o.value = String(c.id);
    o.textContent = `${c.name} (${c.id})`;
    to.append(o);
  });
  if (S.cls) {
    const c = S.classes.find((x) => x.dir === S.cls);
    if (c) to.value = String(c.id);
  }

  $('#rPreview').innerHTML = '<div class="muted">选择条件后点击「预览影响范围」</div>';
  $('#rApply').disabled = true;
  $('#remapModal').classList.remove('hidden');
}

function remapPayload(apply) {
  const fromIds = $$('#rFrom .chip.on').map((d) => Number(d.dataset.cid));
  return {
    cls: $('#rScope').value,
    flag: $('#rFlag').value,
    from_ids: fromIds,
    to_id: Number($('#rTo').value),
    q: S.q,
    cid: S.cid,
    split: S.split,
    apply,
  };
}

async function previewRemap() {
  const p = remapPayload(false);
  if (!p.from_ids.length) return toast('请至少选择一个要改的类别', 'err');
  if (p.from_ids.includes(p.to_id) && p.from_ids.length === 1) {
    return toast('源类别与目标类别相同', 'err');
  }
  try {
    const r = await api('/api/remap', p);
    const box = $('#rPreview');
    if (!r.boxes) {
      box.innerHTML = '<div class="muted">当前条件下没有匹配的检测框</div>';
      $('#rApply').disabled = true;
      return;
    }
    box.innerHTML = `
      <div class="rowline">
        <div><div class="big">${r.boxes}</div><div class="muted">个框</div></div>
        <div><div class="big">${r.images_affected}</div><div class="muted">张图</div></div>
        <div><div class="big">${r.from_ids && r.from_ids.length ? r.from_ids.join(',') : '—'} → ${r.to_id}</div><div class="muted">类别 id</div></div>
      </div>
      <div class="warnline">执行前会自动备份 ${r.images_affected} 个标签文件，可 Ctrl+Z 撤销。</div>
      <div class="mini-list">${r.sample.slice(0, 12).map((s) =>
        `<div class="mini"><span>${s.cls || s.split || '—'}</span><span>${s.stem}</span><span>${s.n} 框</span></div>`).join('')}</div>`;
    $('#rApply').disabled = false;
  } catch (e) { toast(e.message, 'err'); }
}

async function applyRemap() {
  const p = remapPayload(true);
  const btn = $('#rApply');
  btn.disabled = true;
  btn.textContent = '执行中…';
  try {
    const r = await api('/api/remap', p);
    toast(`已改 ${r.boxes} 个框 / ${r.images_affected} 张图`, 'ok');
    $('#remapModal').classList.add('hidden');
    await refreshAfterWrite();
    if (V.item) openViewer(V.item.id);
  } catch (e) {
    toast(e.message, 'err');
  } finally {
    btn.disabled = false;
    btn.textContent = '确认执行';
  }
}

async function refreshAfterWrite() {
  try {
    const st = await api('/api/state');
    applyState(st);
  } catch { /* ignore */ }
  await loadList();
}

/* ================= 撤销 ================= */
async function doUndo() {
  try {
    const r = await api('/api/undo', {});
    if (!r.ok) return toast(r.message || '没有可撤销的操作', 'err');
    toast(`已撤销：${r.summary}`, 'ok');
    await refreshAfterWrite();
    if (V.item) {
      const still = S.items.find((x) => x.id === V.item.id);
      if (still) openViewer(V.item.id);
    }
  } catch (e) { toast(e.message, 'err'); }
}

/* ================= 扫描与导出 ================= */
async function doScan() {
  const btn = $('#btnRescan');
  btn.disabled = true;
  btn.textContent = '扫描中…';
  try {
    const r = await api('/api/scan', {});
    toast(`扫描完成：${r.total_images} 张图 / ${r.stats.boxes} 个框`, 'ok');
    const st = await api('/api/state');
    applyState(st);
    S.page = 1;
    await loadList();
  } catch (e) {
    toast(e.message, 'err');
  } finally {
    btn.disabled = false;
    btn.textContent = '重新扫描';
  }
}

function openExport() {
  $('#eOut').value = S.defaultExport;
  $('#eTrain').value = (S.splits && S.splits.train) || 0.8;
  $('#eVal').value = (S.splits && S.splits.val) || 0.1;
  $('#eTest').value = (S.splits && S.splits.test) || 0.1;
  $('#eResult').innerHTML = '<div class="muted">导出会按索引重建标签，畸形行自动清理。</div>';
  const exN = (S.stats && S.stats.excluded_images) || 0;
  const exB = (S.stats && S.stats.excluded_boxes) || 0;
  $('#eExcludeTip').textContent = exN
    ? `已标记排除 ${exN} 张图（${exB} 个框），本次导出会跳过它们；原图仍保留在原目录。`
    : '没有排除标记。预览里按 X 或点卡片左上角 ⊘ 可标记排除（不删原图）。';
  $('#exportModal').classList.remove('hidden');
}

async function doExport() {
  const btn = $('#eStart');
  btn.disabled = true;
  btn.textContent = '导出中…';
  try {
    const r = await api('/api/export', {
      out_dir: $('#eOut').value,
      include_empty: $('#eEmpty').checked,
      ratio: {
        train: Number($('#eTrain').value),
        val: Number($('#eVal').value),
        test: Number($('#eTest').value),
        seed: (S.splits && S.splits.seed) || 42,
      },
    });
    const sp = r.splits;
    $('#eResult').innerHTML = `
      <div class="rowline">
        <div><div class="big">${r.total_images}</div><div class="muted">张图</div></div>
        <div><div class="big">${r.total_boxes}</div><div class="muted">个框</div></div>
        <div><div class="big">${Object.keys(r.classes).length}</div><div class="muted">类</div></div>
      </div>
      <div class="mini">
        <span>train ${sp.train.images}</span><span>val ${sp.val.images}</span><span>test ${sp.test.images}</span>
      </div>
      ${r.excluded_images ? `<div class="mini" style="margin-top:6px;color:#B54747">
        已跳过 ${r.excluded_images} 张已排除的图（${r.excluded_boxes} 个框）</div>` : ''}
      <div class="mini" style="margin-top:6px;word-break:break-all">${r.data_yaml}</div>`;
    toast('导出完成', 'ok');
  } catch (e) {
    toast(e.message, 'err');
    $('#eResult').innerHTML = `<div class="warnline">导出失败：${e.message}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = '开始导出';
  }
}

/* ================= 交互绑定 ================= */
function bindViewer() {
  const wrap = $('#canvasWrap');
  const cv = $('#canvas');

  wrap.addEventListener('wheel', (e) => {
    if (!V.img) return;
    e.preventDefault();
    const r = wrap.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    const k = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    const ns = clamp(V.scale * k, 0.05, 24);
    V.tx = mx - (mx - V.tx) * (ns / V.scale);
    V.ty = my - (my - V.ty) * (ns / V.scale);
    V.scale = ns;
    $('#zoomHud').textContent = Math.round(ns * 100) + '%';
    draw();
  }, { passive: false });

  // 中键仅用于平移，不参与选择
  wrap.addEventListener('auxclick', (e) => { if (e.button === 1) e.preventDefault(); });

  wrap.addEventListener('pointerdown', (e) => {
    if (!V.img || !V.item) return;
    const rect = wrap.getBoundingClientRect();
    const px = e.clientX - rect.left, py = e.clientY - rect.top;
    const p = pxToImg(px, py);

    // 中键：平移画布
    if (e.button === 1) {
      e.preventDefault();
      V.moved = 0;
      wrap.setPointerCapture(e.pointerId);
      V.op = { kind: 'pan', sx: px, sy: py, tx: V.tx, ty: V.ty };
      wrap.classList.add('dragging');
      wrap.style.cursor = 'grabbing';
      return;
    }
    if (e.button !== 0) return;

    V.moved = 0;
    wrap.setPointerCapture(e.pointerId);
    const ro = !canEdit();

    // 画框模式：拖出矩形（只读格式不允许）
    if (V.mode === 'draw' && !ro) {
      V.op = { kind: 'new', cls: V.drawClass, sx: px, sy: py, x0: p.x, y0: p.y,
               rect: { x: p.x, y: p.y, w: 0, h: 0 } };
      return;
    }

    // 先判手柄（仅单选时存在），再判框，空白处拉框选
    const handle = ro ? null : hitTestHandle(px, py);
    if (handle) {
      V.op = { kind: 'resize', i: V.sel, handle, sx: px, sy: py,
               orig: { ...V.item.boxes[V.sel] } };
      return;
    }

    const hit = hitTest(px, py);
    if (hit >= 0) {
      if (e.shiftKey) {
        // Shift 点选 = 加选 / 减选，不启动拖动
        toggleSelection(hit);
        draw();
        highlightSelected();
        return;
      }
      if (!V.selSet.has(hit)) setSelection([hit], hit);
      else V.sel = hit;   // 已选中：保持整组，改锚点
      if (ro) { draw(); highlightSelected(); return; }
      const items = selList().map((i) => ({ i, orig: { ...V.item.boxes[i] } }));
      V.op = { kind: 'move', items, sx: px, sy: py, start: p };
      draw();
      highlightSelected();
      return;
    }

    // 空白处：框选
    V.op = { kind: 'marquee', sx: px, sy: py, x0: p.x, y0: p.y,
             add: e.shiftKey, base: e.shiftKey ? selList() : [],
             rect: { x: p.x, y: p.y, w: 0, h: 0 }, preview: null };
  });

  wrap.addEventListener('pointermove', (e) => {
    if (!V.img) return;
    const rect = wrap.getBoundingClientRect();
    const px = e.clientX - rect.left, py = e.clientY - rect.top;

    if (!V.op) { updateCursor(px, py); return; }

    V.moved = Math.max(V.moved, Math.abs(px - V.op.sx) + Math.abs(py - V.op.sy));

    if (V.op.kind === 'pan') {
      V.tx = V.op.tx + (px - V.op.sx);
      V.ty = V.op.ty + (py - V.op.sy);
    } else if (V.op.kind === 'move') {
      const p = pxToImg(px, py);
      const bd = groupBounds(V.op.items.map((it) => it.i));
      const loX = -bd.l, hiX = 1 - bd.r, loY = -bd.t, hiY = 1 - bd.b;
      const dx = hiX < loX ? 0 : clamp(p.x - V.op.start.x, loX, hiX);
      const dy = hiY < loY ? 0 : clamp(p.y - V.op.start.y, loY, hiY);
      V.op.items.forEach((it) => {
        const b = V.item.boxes[it.i];
        if (!b) return;
        b.cx = it.orig.cx + dx;
        b.cy = it.orig.cy + dy;
      });
    } else if (V.op.kind === 'resize') {
      const p = pxToImg(px, py);
      const r = resizeRect(V.op.orig, V.op.handle, p.x, p.y);
      const b = V.item.boxes[V.op.i];
      b.cx = r.x + r.w / 2;
      b.cy = r.y + r.h / 2;
      b.bw = r.w;
      b.bh = r.h;
    } else if (V.op.kind === 'new') {
      const p = pxToImg(px, py);
      const x0 = clamp(V.op.x0, 0, 1), y0 = clamp(V.op.y0, 0, 1);
      const x1 = clamp(p.x, 0, 1), y1 = clamp(p.y, 0, 1);
      V.op.rect = {
        x: Math.min(x0, x1), y: Math.min(y0, y1),
        w: Math.abs(x1 - x0), h: Math.abs(y1 - y0),
      };
    } else if (V.op.kind === 'marquee') {
      const p = pxToImg(px, py);
      const x0 = clamp(V.op.x0, 0, 1), y0 = clamp(V.op.y0, 0, 1);
      const x1 = clamp(p.x, 0, 1), y1 = clamp(p.y, 0, 1);
      const r = {
        x: Math.min(x0, x1), y: Math.min(y0, y1),
        w: Math.abs(x1 - x0), h: Math.abs(y1 - y0),
      };
      V.op.rect = r;
      // 框中心点落在选框内即命中，避免擦边的大框被误选
      const hits = [];
      V.item.boxes.forEach((b, i) => {
        if (b.cx >= r.x && b.cx <= r.x + r.w && b.cy >= r.y && b.cy <= r.y + r.h) hits.push(i);
      });
      V.op.preview = new Set(V.op.add ? V.op.base.concat(hits) : hits);
    }
    draw();
  });

  wrap.addEventListener('pointerup', (e) => {
    if (!V.op) return;
    const rect = wrap.getBoundingClientRect();
    const px = e.clientX - rect.left, py = e.clientY - rect.top;
    const op = V.op;
    V.op = null;
    wrap.classList.remove('dragging');

    if (op.kind === 'pan') {
      updateCursor(px, py);
      return;
    }

    if (op.kind === 'new') {
      const r = op.rect;
      if (r && r.w > 0.004 && r.h > 0.004) {
        V.item.boxes.push({
          cid: op.cls, cx: r.x + r.w / 2, cy: r.y + r.h / 2, bw: r.w, bh: r.h,
        });
        setSelection([V.item.boxes.length - 1]);
        renderInspector();
        commitBoxes('已新增 1 个框');
      } else {
        draw();
      }
      return;
    }

    if (op.kind === 'marquee') {
      const tiny = Math.abs(px - op.sx) < 4 && Math.abs(py - op.sy) < 4;
      const r = op.rect;
      if (tiny || !r) {
        // 点空白 = 清空选择（Shift 时保留）
        if (!op.add) setSelection([]);
        draw();
        highlightSelected();
        return;
      }
      const hits = [];
      V.item.boxes.forEach((b, i) => {
        if (b.cx >= r.x && b.cx <= r.x + r.w && b.cy >= r.y && b.cy <= r.y + r.h) hits.push(i);
      });
      const next = op.add ? Array.from(new Set(op.base.concat(hits))) : hits;
      setSelection(next, hits.length ? hits[hits.length - 1] : undefined);
      draw();
      highlightSelected();
      if (!next.length) toast('框选范围内没有检测框');
      return;
    }

    // 移动 / 缩放：位移过小视为误触，回滚
    if (V.moved <= 3) {
      if (op.kind === 'move') {
        op.items.forEach((it) => {
          const b = V.item.boxes[it.i];
          if (b) Object.assign(b, it.orig);
        });
      } else {
        Object.assign(V.item.boxes[op.i], op.orig);
      }
      draw();
      updateCursor(px, py);
      return;
    }
    if (op.kind === 'move') {
      commitBoxes(op.items.length > 1 ? `已移动 ${op.items.length} 个框` : '已移动框');
    } else {
      commitBoxes('已调整框大小');
    }
    updateCursor(px, py);
  });

  wrap.addEventListener('pointerleave', () => {
    if (!V.op) wrap.style.cursor = V.mode === 'draw' ? 'crosshair' : 'default';
  });

  wrap.addEventListener('dblclick', (e) => {
    const rect = wrap.getBoundingClientRect();
    const px = e.clientX - rect.left, py = e.clientY - rect.top;
    if (V.mode === 'select') {
      const hit = hitTest(px, py);
      if (hit >= 0) { selectSameClass(hit); return; }
    }
    fitView();
    draw();
  });
  window.addEventListener('resize', () => {
    if (!$('#viewer').classList.contains('hidden') && V.img) { fitView(); draw(); }
  });
}

function updateCursor(px, py) {
  const wrap = $('#canvasWrap');
  if (V.mode === 'draw') { wrap.style.cursor = 'crosshair'; return; }
  if (canEdit()) {
    const h = hitTestHandle(px, py);
    if (h) { wrap.style.cursor = HANDLE_CURSOR[h]; return; }
  }
  wrap.style.cursor = (canEdit() && hitTest(px, py) >= 0) ? 'move' : 'default';
}

/* ---------- 编辑提交 ---------- */
async function commitBoxes(msg) {
  if (!V.item) return;
  if (!canEdit()) return toast('该数据集为只读格式，不支持修改标签', 'err');
  const payload = V.item.boxes.map((b) => ({
    cid: b.cid, cx: b.cx, cy: b.cy, bw: b.bw, bh: b.bh,
  }));
  try {
    const r = await api('/api/boxes/set', { image_id: V.item.id, boxes: payload });
    if (r.image) {
      V.item = r.image;
      const n = V.item.boxes.length;
      V.selSet = new Set(Array.from(V.selSet).filter((i) => i < n));
      if (V.sel >= n) V.sel = n - 1;
      if (V.sel < 0) {
        const list = selList();
        V.sel = list.length ? list[list.length - 1] : -1;
      }
      syncSelHud();
    }
    renderInspector();
    draw();
    refreshCard(V.item);
    highlightSelected();
    if (msg && r.changed) toast(msg);
  } catch (e) {
    toast(e.message, 'err');
    openViewer(V.item.id);
  }
}

async function deleteSelected() {
  if (!V.item) return;
  const idxs = selList();
  if (!idxs.length) return toast('先点选一个检测框', 'err');
  return deleteBoxes(idxs);
}

/** 批量删除：按索引降序 splice，避免位移；一次提交，一条 op 可整批撤销 */
async function deleteBoxes(idxs) {
  if (!V.item || !idxs.length) return;
  if (!canEdit()) return toast('该数据集为只读格式，不支持删除框', 'err');
  idxs.slice().sort((a, b) => b - a).forEach((i) => {
    if (i >= 0 && i < V.item.boxes.length) V.item.boxes.splice(i, 1);
  });
  clearSelection();
  renderInspector();
  draw();
  await commitBoxes(idxs.length > 1 ? `已删除 ${idxs.length} 个框` : '已删除 1 个框');
}

function nudge(dx, dy, big) {
  if (!V.item) return;
  if (!canEdit()) return;
  const list = selList();
  if (!list.length) return toast('先点选一个检测框再微调', 'err');
  const step = (big ? 0.01 : 0.001);
  const bd = groupBounds(list);
  const loX = -bd.l, hiX = 1 - bd.r, loY = -bd.t, hiY = 1 - bd.b;
  const ddx = hiX < loX ? 0 : clamp(dx * step, loX, hiX);
  const ddy = hiY < loY ? 0 : clamp(dy * step, loY, hiY);
  if (!ddx && !ddy) return;
  list.forEach((i) => {
    const b = V.item.boxes[i];
    if (!b) return;
    b.cx += ddx;
    b.cy += ddy;
  });
  draw();
  clearTimeout(V.commitTimer);
  V.commitTimer = setTimeout(() => commitBoxes(''), 350);
}

function toggleDraw(force) {
  if (!canEdit() && force !== false && V.mode !== 'draw') {
    return toast('该数据集为只读格式，不支持画框', 'err');
  }
  if (force === undefined) {
    V.mode = V.mode === 'select' ? 'draw' : 'select';
  } else {
    V.mode = force ? 'draw' : 'select';
  }
  syncMode();
}

function syncMode() {
  const drawing = V.mode === 'draw';
  const el = $('#vDraw');
  const elSel = $('#vSelect');
  if (el) el.classList.toggle('on', drawing);
  if (elSel) elSel.classList.toggle('on', !drawing);
  $('#canvasWrap').style.cursor = drawing ? 'crosshair' : 'default';
  const hint = $('#vDrawClass');
  if (hint) {
    hint.classList.toggle('hidden', !drawing);
    if (drawing) {
      hint.innerHTML = `<i style="background:${colorOf(V.drawClass)}"></i>
        新框类别 ${htmlText(nameOf(V.drawClass))} <em>按数字键切换</em>`;
    }
  }
}

function setDrawClass(cid) {
  V.drawClass = cid;
  syncMode();
}

/* ================= 自定义快捷键 ================= */
const KM_STORE = 'boxstudio.keys.v1';

// 固定动作（类别键在 kmActions() 里按实际类别动态生成）
const KM_FIXED = [
  { id: 'draw',    group: '框编辑', label: '画框模式',        def: 'n' },
  { id: 'del',     group: '框编辑', label: '删除选中框',      def: 'Delete' },
  { id: 'exclude', group: '框编辑', label: '排除 / 恢复图片', def: 'x' },
  { id: 'selall',  group: '选择',   label: '全选本图所有框',  def: 'a', ctrl: true },
  { id: 'samecls', group: '选择',   label: '选中本图同类框',  def: 's' },
  { id: 'prev',    group: '浏览',   label: '上一张',          def: 'ArrowLeft' },
  { id: 'next',    group: '浏览',   label: '下一张',          def: 'ArrowRight' },
  { id: 'close',   group: '浏览',   label: '退出画框 / 关闭检视器', def: 'Escape' },
  { id: 'infer',   group: '模型推理', label: '对当前图推理一次', def: 'i' },
  { id: 'adopt',   group: '模型推理', label: '采纳预测为标注（替换整图）', def: 'Enter' },
  { id: 'predclear', group: '模型推理', label: '清除预测预览', def: 'c' },
  { id: 'undo',    group: '其它',   label: '撤销（自动带 Ctrl）', def: 'z', ctrl: true },
];

const KM = { map: {}, byKey: {}, draft: {}, capturing: null };

const KEY_LABEL = {
  ArrowLeft: '←', ArrowRight: '→', ArrowUp: '↑', ArrowDown: '↓',
  Escape: 'Esc', Delete: 'Del', Backspace: '⌫', Space: 'Space',
  Enter: 'Enter', Tab: 'Tab', Insert: 'Ins', Home: 'Home', End: 'End',
  PageUp: 'PgUp', PageDown: 'PgDn',
};

function keyLabel(k) {
  if (!k) return '—';
  if (KEY_LABEL[k]) return KEY_LABEL[k];
  return k.length === 1 ? k.toUpperCase() : k;
}

function normKeyStr(k) {
  if (!k) return '';
  const alias = { esc: 'Escape', escape: 'Escape', space: 'Space', del: 'Delete',
    delete: 'Delete', left: 'ArrowLeft', right: 'ArrowRight',
    up: 'ArrowUp', down: 'ArrowDown' };
  if (k.length === 1) return k.toLowerCase();
  return alias[k.toLowerCase()] || k;
}

function normEventKey(e) {
  const k = e.key;
  if (k === ' ' || k === 'Spacebar') return 'Space';
  return k.length === 1 ? k.toLowerCase() : k;
}

function kmActions() {
  const cls = [];
  for (let n = 1; n <= 9; n += 1) {
    const c = S.classes[n - 1];
    cls.push({
      id: 'cls' + n, group: '改类', clsIndex: n - 1,
      label: `改为「${c ? c.name : '类别 ' + n}」`,
      def: String(n),
    });
  }
  return KM_FIXED.concat(cls);
}

function kmDefaults() {
  const m = {};
  kmActions().forEach((a) => { m[a.id] = a.def; });
  return m;
}

function kmRebuildIndex(map) {
  KM.map = { ...map };
  KM.byKey = {};
  Object.keys(KM.map).forEach((id) => {
    const k = KM.map[id];
    if (k) KM.byKey[k] = id;
  });
}

function kmLoad() {
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem(KM_STORE) || '{}') || {}; } catch { saved = {}; }
  const m = kmDefaults();
  kmActions().forEach((a) => {
    const k = saved[a.id];
    if (typeof k === 'string' && k) m[a.id] = normKeyStr(k);
  });
  kmRebuildIndex(m);
}

function kmPersist(map) {
  try { localStorage.setItem(KM_STORE, JSON.stringify(map)); } catch { /* 隐私模式下忽略 */ }
  kmRebuildIndex(map);
  syncKeyLabels();
  renderKeyHelp();
}

/** 找出本按键对应的动作；Ctrl 是「撤销」的固定语义，不参与自定义 */
function kmActionOf(e) {
  const id = KM.byKey[normEventKey(e)];
  if (!id) return null;
  const a = kmActions().find((x) => x.id === id);
  if (!a) return null;
  const ctrl = e.ctrlKey || e.metaKey;
  if (!!a.ctrl !== ctrl) return null;
  return a;
}

/** 把当前键位同步到按钮、提示条和检视器帮助面板 */
function syncKeyLabels() {
  const k = (id) => keyLabel(KM.map[id]);
  const dr = $('#vDraw');
  if (dr) {
    dr.innerHTML = `画框 <kbd>${k('draw')}</kbd>`;
    dr.title = `画新框 (${k('draw')})`;
  }
  const vi = $('#vInfer');
  if (vi) {
    const kk = vi.querySelector('kbd');
    if (kk) kk.textContent = k('infer');
    vi.title = `用当前权重对这张图推理一次 (${k('infer')})`;
  }
  [['#pbApply', 'adopt'], ['#pbClear', 'predclear']].forEach(([sel, id]) => {
    const b = $(sel);
    if (!b) return;
    const kk = b.querySelector('kbd');
    if (kk) kk.textContent = k(id);
  });
  syncExcludeUI();
  const gh = $('#gridHint');
  if (gh) {
    gh.innerHTML = `悬停图片按 <kbd>${k('exclude')}</kbd> 排除`
      + `　<kbd>${k('prev')}</kbd><kbd>${k('next')}</kbd> 翻页`;
  }
  const pv = $('#prevPage');
  if (pv) {
    pv.innerHTML = `上一页 <kbd>${k('prev')}</kbd>`;
    pv.title = `上一页 (${k('prev')})`;
  }
  const nx = $('#nextPage');
  if (nx) {
    nx.innerHTML = `下一页 <kbd>${k('next')}</kbd>`;
    nx.title = `下一页 (${k('next')})`;
  }
  renderKeyHelp();
}

function kmKeyHtml(id) {
  const a = kmActions().find((x) => x.id === id);
  return a && a.ctrl ? `<kbd>Ctrl</kbd>+<kbd>${keyLabel(KM.map[id])}</kbd>` : `<kbd>${keyLabel(KM.map[id])}</kbd>`;
}

function renderKeyHelp() {
  const box = $('#keysHelp');
  if (!box) return;
  const k = (id) => `<kbd>${keyLabel(KM.map[id])}</kbd>`;
  const clsKeys = S.classes.slice(0, 9).map((_, i) => i + 1).map((n) => KM.map['cls' + n]).filter(Boolean);
  const consecutive = clsKeys.length > 1 && clsKeys.every((v, i) => {
    if (i === 0) return true;
    const a = clsKeys[i - 1], b = v;
    return a.length === 1 && b.length === 1 && b.charCodeAt(0) === a.charCodeAt(0) + 1;
  });
  const clsLine = consecutive
    ? `${k('cls1')}–<kbd>${keyLabel(clsKeys[clsKeys.length - 1])}</kbd>`
    : clsKeys.map((v) => `<kbd>${keyLabel(v)}</kbd>`).join(' ');
  box.innerHTML = `
    <div>${k('draw')} 画框模式　${k('close')} 退出</div>
    <div><kbd>拖动空白</kbd> 框选　<kbd>Shift</kbd>+<kbd>点击/拖拽</kbd> 加选</div>
    <div><kbd>拖动框内</kbd> 移动（多选整组）　<kbd>中键拖动</kbd> 平移</div>
    <div>${k('selall')} 全选　${k('samecls')} / <kbd>双击框</kbd> 选同类</div>
    <div>${k('del')} 删除选中框　${k('exclude')} 排除 / 恢复</div>
    <div><kbd>Alt</kbd>+<kbd>方向键</kbd> 微调（+<kbd>Shift</kbd> 加速）</div>
    <div>${clsLine} 改选中框　<kbd>Shift</kbd>+类别 整图改类</div>
    <div>${k('prev')} ${k('next')} 上/下一张　${kmKeyHtml('undo')} 撤销</div>
    <div>${k('infer')} 模型推理　${k('adopt')} 采纳预测　${k('predclear')} 清除预测</div>
    <div><kbd>滚轮</kbd> 缩放　<kbd>双击空白</kbd> 复位</div>`;
}

function kmConflicts(map) {
  const seen = {};
  const dups = [];
  Object.keys(map).forEach((id) => {
    const k = map[id];
    if (!k) return;
    if (seen[k]) dups.push([seen[k], id, k]);
    else seen[k] = id;
  });
  return dups;
}

function kmLabelOf(id) {
  const a = kmActions().find((x) => x.id === id);
  return a ? a.label : id;
}

function openKeys() {
  if (!KM.map.draw) kmLoad();
  KM.draft = { ...KM.map };
  KM.capturing = null;
  $('#kmErr').classList.add('hidden');
  renderKeyRows();
  $('#keysModal').classList.remove('hidden');
}

function closeKeys() {
  KM.capturing = null;
  $('#keysModal').classList.add('hidden');
}

function renderKeyRows() {
  const box = $('#kmList');
  if (!box) return;
  box.innerHTML = '';
  const groups = new Map();
  kmActions().forEach((a) => {
    if (!groups.has(a.group)) groups.set(a.group, []);
    groups.get(a.group).push(a);
  });
  groups.forEach((list, name) => {
    const h = document.createElement('div');
    h.className = 'km-group';
    h.textContent = name;
    box.append(h);
    list.forEach((a) => {
      const row = document.createElement('div');
      row.className = 'km-row';
      const nm = document.createElement('span');
      nm.className = 'km-name';
      nm.textContent = a.label;
      const btn = document.createElement('button');
      btn.className = 'km-key' + (KM.capturing === a.id ? ' capturing' : '');
      btn.dataset.id = a.id;
      btn.textContent = KM.capturing === a.id ? '按下新键…' : keyLabel(KM.draft[a.id]);
      btn.onclick = () => { KM.capturing = a.id; renderKeyRows(); };
      row.append(nm, btn);
      box.append(row);
    });
  });
}

function saveKeys() {
  const dups = kmConflicts(KM.draft);
  const err = $('#kmErr');
  if (dups.length) {
    err.textContent = '按键冲突：' + dups
      .map(([a, b, k]) => `${keyLabel(k)} 同时给了「${kmLabelOf(a)}」和「${kmLabelOf(b)}」`)
      .join('；');
    err.classList.remove('hidden');
    return false;
  }
  kmPersist(KM.draft);
  closeKeys();
  toast('快捷键已保存', 'ok');
  return true;
}

function resetKeys() {
  KM.draft = kmDefaults();
  KM.capturing = null;
  $('#kmErr').classList.add('hidden');
  renderKeyRows();
}

function bindKeys() {
  window.addEventListener('keydown', (e) => {
    if (FS.folders && !$('#fsModal').classList.contains('hidden')) {
      if (e.key === 'Escape') closeFs();
      return;
    }
    // 录制中：吃掉所有按键，只认 Esc 取消
    if (KM.capturing) {
      if (e.key === 'Escape') {
        e.preventDefault();
        KM.capturing = null;
        renderKeyRows();
        return;
      }
      if (['Control', 'Shift', 'Alt', 'Meta'].includes(e.key)) return;
      e.preventDefault();
      KM.draft[KM.capturing] = normEventKey(e);
      KM.capturing = null;
      $('#kmErr').classList.add('hidden');
      renderKeyRows();
      return;
    }

    const tag = (e.target.tagName || '').toLowerCase();
    const typing = tag === 'input' || tag === 'select' || tag === 'textarea';
    const keysOpen = !$('#keysModal').classList.contains('hidden');
    const viewerOpen = !$('#viewer').classList.contains('hidden');
    const anyModalOpen = ['#keysModal', '#remapModal', '#exportModal', '#inferModal', '#fsModal']
      .some((s) => !$(s).classList.contains('hidden'));

    // Esc 关弹窗是固定行为，避免把「关闭」改到别的键后弹窗关不掉
    if (e.key === 'Escape') {
      if (keysOpen) { closeKeys(); return; }
      // 先关最上层的弹窗：文件浏览 → 模型设置 → 其余
      if (!$('#fsModal').classList.contains('hidden')) {
        $('#fsModal').classList.add('hidden');
        return;
      }
      if (!$('#inferModal').classList.contains('hidden')) {
        $('#inferModal').classList.add('hidden');
        return;
      }
      $('#remapModal').classList.add('hidden');
      $('#exportModal').classList.add('hidden');
      if (viewerOpen) {
        // 分层：先清选择集 → 退出画框 → 关窗
        if (V.selSet.size) {
          clearSelection();
          V.op = null;
          draw();
          highlightSelected();
          return;
        }
        if (V.mode === 'draw') { toggleDraw(false); return; }
        closeViewer();
      }
      return;
    }
    if (keysOpen || typing || anyModalOpen) return;

    // Alt+方向键：微调（固定组合，优先于方向键绑定）
    if (e.altKey && e.key.startsWith('Arrow')) {
      const dirs = { ArrowLeft: [-1, 0], ArrowRight: [1, 0],
                     ArrowUp: [0, -1], ArrowDown: [0, 1] };
      const d = dirs[e.key];
      if (!d) return;
      if (!viewerOpen) return;
      e.preventDefault();
      if (V.selSet.size) nudge(d[0], d[1], e.shiftKey);
      else toast('先点选一个检测框再微调', 'err');
      return;
    }

    const act = kmActionOf(e);
    if (!act) return;

    if (act.id === 'close') {
      if (!viewerOpen) return;
      e.preventDefault();
      if (V.mode === 'draw') return toggleDraw(false);
      return closeViewer();
    }

    if (act.id === 'undo') {
      e.preventDefault();
      return doUndo();
    }

    // 排除：网格里看悬停，检视器里看当前图
    if (act.id === 'exclude') {
      if (viewerOpen) {
        e.preventDefault();
        return toggleExclude();
      }
      const it = S.items.find((x) => x.id === S.hoverId);
      if (!it) return;
      e.preventDefault();
      return toggleExcludeCard(it);
    }

    // 翻页 / 翻图共用同一组键：检视器里翻图片，网格里翻页
    if (act.id === 'prev' || act.id === 'next') {
      const dir = act.id === 'next' ? 1 : -1;
      if (viewerOpen) {
        e.preventDefault();
        return stepImage(dir);
      }
      // 弹窗开着时不翻页，避免键位被后台吞掉
      const modalOpen = !$('#remapModal').classList.contains('hidden') ||
                        !$('#exportModal').classList.contains('hidden');
      if (modalOpen) return;
      e.preventDefault();
      return stepPage(dir);
    }

    if (!viewerOpen) return;
    e.preventDefault();

    if (act.id === 'draw') return toggleDraw();
    if (act.id === 'infer') return runInfer();
    if (act.id === 'adopt') return applyPred();
    if (act.id === 'predclear') return clearPred();
    if (act.id === 'del') return deleteSelected();
    if (act.id === 'selall') return selectAllBoxes();
    if (act.id === 'samecls') return selectSameClass();

    if (act.id.startsWith('cls')) {
      const c = S.classes[Number(act.id.slice(3)) - 1];
      if (!c) return;
      if (V.mode === 'draw') setDrawClass(c.id);
      else if (e.shiftKey) setWholeClass(c.id);
      else if (V.selSet.size) setBoxesClass(selList(), c.id);
      else toast('先用鼠标点选一个检测框', 'err');
    }
  });
}


/** 网格翻页：与「上一张 / 下一张图片」共用同一组键*/
async function stepPage(dir) {
  const pages = Math.max(1, Math.ceil(S.total / S.size));
  const np = clamp(S.page + dir, 1, pages);
  if (np === S.page) return;
  S.page = np;
  await loadList();
  const wrap = $('.grid-wrap');
  if (wrap) wrap.scrollTop = 0;
}

async function stepImage(dir) {
  if (!V.item) return;
  const i = S.items.findIndex((x) => x.id === V.item.id);
  if (i < 0) return;
  const next = i + dir;
  if (next >= 0 && next < S.items.length) return openViewer(S.items[next].id);
  // 翻页
  const pages = Math.max(1, Math.ceil(S.total / S.size));
  const np = S.page + dir;
  if (np < 1 || np > pages) return;
  S.page = np;
  await loadList();
  const target = dir > 0 ? S.items[0] : S.items[S.items.length - 1];
  if (target) openViewer(target.id);
}

function bindUI() {
  $('#btnRescan').onclick = doScan;
  $('#btnDatasets').onclick = () => openFs('', true);
  $('#fsOpen').onclick = openDataset;
  $('#btnUndo').onclick = doUndo;
  $('#btnRemap').onclick = openRemap;
  $('#btnExport').onclick = openExport;
  bindGridHover();

  // 快捷键设置
  $('#btnKeys').onclick = openKeys;
  $('#kClose').onclick = closeKeys;
  $('#kCancel').onclick = closeKeys;
  $('#kSave').onclick = saveKeys;
  $('#kmReset').onclick = resetKeys;

  $('#prevPage').onclick = () => stepPage(-1);
  $('#nextPage').onclick = () => stepPage(1);

  let qTimer = null;
  $('#searchInput').oninput = (e) => {
    clearTimeout(qTimer);
    qTimer = setTimeout(() => {
      S.q = e.target.value.trim();
      S.page = 1;
      loadList();
    }, 260);
  };

  $('#vClose').onclick = closeViewer;
  $('#vPrev').onclick = () => stepImage(-1);
  $('#vNext').onclick = () => stepImage(1);
  $('#vSelect').onclick = () => toggleDraw(false);
  $('#vDraw').onclick = () => toggleDraw();
  $('#vExclude').onclick = () => toggleExclude();
  $('#showExcluded').onclick = () => {
    S.flag = S.flag === 'excluded' ? '' : 'excluded';
    S.page = 1;
    syncFilters();
    loadList();
  };
  $('#btnRestoreAll').onclick = restoreAllExcluded;

  $('#rClose').onclick = $('#rCancel').onclick = () => $('#remapModal').classList.add('hidden');
  $('#rPreviewBtn').onclick = previewRemap;
  $('#rApply').onclick = applyRemap;

  $('#eClose').onclick = $('#eCancel').onclick = () => $('#exportModal').classList.add('hidden');
  $('#eStart').onclick = doExport;

  // 模型推理
  $('#vInfer').onclick = () => runInfer();
  $('#pbApply').onclick = () => applyPred();
  $('#pbClear').onclick = () => clearPred();
  $('#btnInferSet').onclick = openInferSet;
  $('#iClose').onclick = $('#iCancel').onclick = () => $('#inferModal').classList.add('hidden');
  $('#iSave').onclick = () => saveInferSet(true);
  $('#iTest').onclick = testInfer;
  $('#iBrowse').onclick = () => openFs($('#iWeights').value.trim());
  $('#iConf').oninput = () => { $('#iConfV').textContent = (+$('#iConf').value).toFixed(2); };
  $('#iIou').oninput = () => { $('#iIouV').textContent = (+$('#iIou').value).toFixed(2); };
  $('#fsClose').onclick = $('#fsCancel').onclick = closeFs;
  $('#fsUp').onclick = () => { if (FS.parent) loadFs(FS.parent); };
  $('#fsGo').onclick = () => loadFs($('#fsPath').value.trim());
  $('#fsPath').onkeydown = (e) => {
    if (e.key === 'Enter') { e.preventDefault(); loadFs(e.target.value.trim()); }
  };

  [['#remapModal'], ['#exportModal'], ['#keysModal', closeKeys],
   ['#inferModal'], ['#fsModal', closeFs]].forEach(([sel, onClose]) => {
    $(sel).addEventListener('mousedown', (e) => {
      if (e.target === $(sel)) {
        if (onClose) onClose();
        else $(sel).classList.add('hidden');
      }
    });
  });
}

/* ================= 模型推理 ================= */
const FS = { path: '', parent: '', folders: false, busy: false, request: 0 };

function fmtSize(n) {
  if (!n) return '?';
  if (n >= 1024 * 1024 * 1024) return (n / 1024 / 1024 / 1024).toFixed(2) + ' GB';
  if (n >= 1024 * 1024) return (n / 1024 / 1024).toFixed(1) + ' MB';
  return Math.max(1, Math.round(n / 1024)) + ' KB';
}

function fmtWhen(ts) {
  if (!ts) return '';
  const d = new Date(ts * 1000);
  const p = (v) => String(v).padStart(2, '0');
  return `${d.getMonth() + 1}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}

/** 推理按钮 / 预测条的可点击状态，跟权重是否就绪、数据集是否可写有关 */
function syncInferUI() {
  const inf = S.infer || {};
  const b = $('#vInfer');
  if (b) {
    const k = keyLabel(KM.map.infer || 'i');
    b.classList.toggle('no-weights', !inf.weights_exists);
    b.title = inf.weights_exists
      ? `用 ${inf.weights_name || '当前权重'} 对这张图推理一次 (${k})`
      : '还没有可用权重，点右上角芯片图标去设置';
  }
  syncPredBar();
}

function syncPredBar() {
  const bar = $('#predBar');
  if (!bar) return;
  const p = V.pred;
  const has = !!(p && p.boxes);
  bar.classList.toggle('hidden', !has);
  if (!has) return;
  const n = p.boxes.length;
  $('#pbText').textContent = `${n} 个框 · ${Math.round(p.ms || 0)} ms`
    + ` · ${p.weights_name || ''} · conf ${(+p.conf).toFixed(2)}`
    + (p.device ? ` · ${p.device === 'cpu' ? 'CPU' : 'GPU ' + p.device}` : '');
  const msgs = [];
  if (p.unmapped_boxes) msgs.push(`${p.unmapped_boxes} 个框的类别不在当前数据集，已略过`);
  if (p.mapping && p.mapping.by_id) msgs.push(`${p.mapping.by_id} 个类按序号匹配（名字不一致）`);
  if (!canEdit()) msgs.push('只读格式，仅可预览');
  const w = $('#pbWarn');
  w.textContent = msgs.join(' · ');
  w.classList.toggle('hidden', !msgs.length);

  const apply = $('#pbApply');
  if (apply) {
    apply.disabled = !canEdit() || !n;
    apply.title = !canEdit() ? '只读格式不支持写入标签'
      : (!n ? '预测框为空' : '用预测框替换这张图的全部框（可撤销）');
  }
}

async function runInfer() {
  if (!V.item) return toast('先打开一张图', 'err');
  if (V.predBusy) return;
  const inf = S.infer || {};
  if (!inf.weights_exists) {
    toast('还没有可用权重，先选一个 .pt', 'err');
    return openInferSet();
  }
  const btn = $('#vInfer');
  const btnHtml = btn ? btn.innerHTML : '';
  V.predBusy = true;
  if (btn) {
    btn.disabled = true;
    btn.classList.add('busy');
    btn.innerHTML = '推理中…';
  }
  if (!inf.loaded) toast('正在加载模型，首次约需 5~10 秒…');
  const t0 = performance.now();
  try {
    const r = await api('/api/infer/run', { image_id: V.item.id });
    V.pred = r;
    S.infer = { ...(S.infer || {}), loaded: true, device: r.device,
      weights: r.weights, weights_name: r.weights_name, weights_exists: true };
    syncPredBar();
    draw();
    if (!r.boxes.length) {
      toast(`模型未检出目标（${Math.round(performance.now() - t0)} ms，可降低 conf 再试）`, 'err');
    } else {
      toast(`推理完成：${r.boxes.length} 个框 · ${Math.round(r.ms)} ms`);
    }
  } catch (e) {
    toast('推理失败：' + e.message, 'err');
  } finally {
    V.predBusy = false;
    if (btn) {
      btn.disabled = false;
      btn.classList.remove('busy');
      btn.innerHTML = btnHtml;
    }
  }
}

function clearPred() {
  if (!V.pred) return;
  V.pred = null;
  syncPredBar();
  draw();
}

async function applyPred() {
  if (!V.pred) return toast('先按推理生成预测结果', 'err');
  if (!canEdit()) return toast('当前数据集为只读格式，不能写入标签', 'err');
  const n = V.pred.boxes.length;
  if (!n) return toast('预测结果为空，没有可写入的框', 'err');
  const cur = (V.item.boxes || []).length;
  const ok = window.confirm(
    `用模型的 ${n} 个预测框替换这张图现有的 ${cur} 个框？\n\n`
    + `权重：${V.pred.weights_name}\nconf ${(+V.pred.conf).toFixed(2)}`
    + `　写入后可用 Ctrl+Z 撤销。`);
  if (!ok) return;
  try {
    const r = await api('/api/infer/apply', {
      image_id: V.item.id,
      boxes: V.pred.boxes.map((b) => ({
        cid: b.cid, cx: b.cx, cy: b.cy, bw: b.bw, bh: b.bh,
      })),
      meta: { weights_name: V.pred.weights_name, conf: +(+V.pred.conf).toFixed(2) },
    });
    if (r.image) V.item = r.image;
    V.pred = null;
    V.sel = -1;
    V.selSet = new Set();
    syncPredBar();
    renderInspector();
    draw();
    refreshCard(V.item);
    highlightSelected();
    syncSelHud();
    api('/api/ops').then((o) => { S.ops = o.ops || []; renderOps(); }).catch(() => {});
    toast(`已采纳 ${n} 个预测框（原 ${cur} 个已替换，可撤销）`, 'ok');
  } catch (e) {
    toast('采纳失败：' + e.message, 'err');
  }
}

/* ---- 模型设置弹窗 ---- */
async function openInferSet() {
  $('#inferModal').classList.remove('hidden');
  $('#iStatus').innerHTML = '<div class="muted">正在探测推理环境（首次会慢几秒）…</div>';
  try {
    const r = await api('/api/infer');
    fillInferForm(r);
  } catch (e) {
    $('#iStatus').innerHTML = `<div class="irow bad">读取失败：${e.message}</div>`;
  }
}

function pySummary(py) {
  if (!py || !py.path) return '<span class="bad">未找到可用的 Python</span>';
  const bits = [];
  if (py.version) bits.push(`py ${py.version}`);
  if (py.torch) bits.push(`torch ${py.torch}`);
  if (py.cuda) bits.push('CUDA 可用');
  if (py.ultralytics) bits.push(`ultralytics ${py.ultralytics}`);
  const cls = py.ok ? '' : ' class="bad"';
  return `<span${cls}><code>${py.path}</code>${bits.length ? ' · ' + bits.join(' · ') : ''}`
    + `${py.ok ? '' : '（不可用）'}</span>`;
}

function fillInferForm(r) {
  const s = r.settings || {};
  $('#iWeights').value = s.weights || '';
  $('#iDevice').value = s.device || 'auto';
  $('#iConf').value = s.conf;
  $('#iConfV').textContent = (+s.conf).toFixed(2);
  $('#iIou').value = s.iou;
  $('#iIouV').textContent = (+s.iou).toFixed(2);
  $('#iImgsz').value = s.imgsz;

  const sel = $('#iPython');
  sel.innerHTML = '';
  const auto = document.createElement('option');
  auto.value = '';
  auto.textContent = '自动探测（推荐）';
  sel.append(auto);
  const cands = (r.python && r.python.candidates) || [];
  cands.forEach((c) => {
    const o = document.createElement('option');
    o.value = c.path;
    o.textContent = `${c.ok ? '✓' : '✕'} ${c.path}`
      + (c.torch ? ` · torch ${c.torch}${c.cuda ? ' +CUDA' : ''}` : '');
    sel.append(o);
  });
  sel.value = s.python || '';
  if (sel.value !== (s.python || '')) sel.value = '';

  $('#iPyTip').innerHTML = pySummary(r.python)
    + (r.python && !r.python.ok && r.python.error
      ? `<div class="bad" style="margin-top:4px;white-space:pre-wrap">${r.python.error}</div>`
      : '');
  renderInferStatus(r);
  renderInferHistory(s.history || []);
}

function renderInferStatus(r) {
  const box = $('#iStatus');
  const s = r.settings || {};
  const rows = [];
  const wOk = r.weights_exists;
  rows.push(['权重', `${s.weights ? s.weights.split(/[\\/]/).pop() : '未设置'}`
    + `${wOk ? ` · ${fmtSize(r.weights_size)}` : ' · <span class="bad">文件不存在</span>'}`]);
  const names = Object.values(r.names || {});
  rows.push(['模型', r.loaded
    ? `已加载 · ${r.device === 'cpu' ? 'CPU' : 'GPU ' + r.device} · ${names.length} 类`
      + ` · 加载 ${Math.round(r.load_ms || 0)} ms`
    : '未加载（第一次推理时自动加载）']);
  if (r.last_error) rows.push(['上次错误', `<span class="bad">${r.last_error}</span>`]);
  if (r.worker_error) rows.push(['进程输出', `<span class="bad">${r.worker_error}</span>`]);
  if (names.length) {
    rows.push(['类别', names.join('、')]);
  }
  box.innerHTML = rows.map(([k, v]) => `<div class="irow"><b>${k}</b><span>${v}</span></div>`).join('');
}

function renderInferHistory(hist) {
  const box = $('#iHistory');
  box.innerHTML = '';
  if (!hist.length) {
    box.innerHTML = '<div class="muted">还没有用过权重</div>';
    return;
  }
  hist.forEach((h) => {
    const row = document.createElement('div');
    row.className = 'hist-item';
    const cur = (($('#iWeights').value || '').toLowerCase() === String(h.path).toLowerCase());
    if (cur) row.classList.add('active');
    row.innerHTML = `<span class="h-name">${h.name || h.path}</span>
      <span class="h-meta">${h.parent ? h.parent + ' · ' : ''}${h.size ? fmtSize(h.size) : ''}`
      + `${h.names ? ` · ${h.names} 类` : ''}${h.used_at ? ' · ' + fmtWhen(h.used_at) : ''}</span>`;
    row.title = h.path;
    row.onclick = () => {
      $('#iWeights').value = h.path;
      renderInferHistory(hist);
      $('#iWeightsTip').textContent = '点「保存并加载」生效，或先「测试推理」验证';
    };
    box.append(row);
  });
}

function inferPatch() {
  return {
    weights: $('#iWeights').value.trim(),
    device: $('#iDevice').value,
    conf: Number($('#iConf').value),
    iou: Number($('#iIou').value),
    imgsz: Number($('#iImgsz').value),
    python: $('#iPython').value,
  };
}

async function saveInferSet(close = true) {
  try {
    const r = await api('/api/infer/settings', inferPatch());
    S.infer = r.status;
    syncInferUI();
    $('#iWeightsTip').textContent = '已保存';
    if (close) {
      $('#inferModal').classList.add('hidden');
      toast('模型设置已保存', 'ok');
    }
    return true;
  } catch (e) {
    toast('保存失败：' + e.message, 'err');
    return false;
  }
}

async function testInfer() {
  if (!await saveInferSet(false)) return;
  const target = V.item || S.items[0];
  const box = $('#iStatus');
  if (!target) {
    box.innerHTML = '<div class="irow bad">当前没有可测试的图片，先打开一张</div>';
    return;
  }
  box.innerHTML = `<div class="muted">正在推理「${target.stem || target.id}」…（首次要加载模型）</div>`;
  try {
    const r = await api('/api/infer/run', { image_id: target.id });
    const top = r.boxes.slice(0, 5)
      .map((b) => `${nameOf(b.cid)} ${(b.conf * 100).toFixed(0)}%`).join('、');
    box.innerHTML = `<div class="irow"><b>结果</b><span>${r.boxes.length} 个框 · `
      + `${Math.round(r.ms)} ms · ${r.w}×${r.h} · ${r.device}</span></div>`
      + (top ? `<div class="irow"><b>示例</b><span>${top}</span></div>` : '')
      + (r.unmapped_boxes ? `<div class="irow"><b>略过</b><span class="bad">`
        + `${r.unmapped_boxes} 个框的类别不在数据集</span></div>` : '');
    const full = await api('/api/infer');
    S.infer = { ...(S.infer || {}), weights: full.weights, weights_name: full.weights.split(/[\\/]/).pop(),
      weights_exists: full.weights_exists, device: full.device, loaded: full.loaded };
    S.inferFull = full;
    renderInferHistory((full.settings || {}).history || []);
    syncInferUI();
  } catch (e) {
    box.innerHTML = `<div class="irow bad">推理失败：${e.message}</div>`;
  }
}

/* ---- 数据集目录与权重文件浏览器 ---- */
function closeFs() {
  if (FS.busy || $('#app').classList.contains('hidden')) return;
  FS.request++;
  $('#fsModal').classList.add('hidden');
}

async function openFs(path, folders = false) {
  FS.folders = folders;
  const startup = $('#app').classList.contains('hidden');
  const modal = $('#fsModal');
  modal.classList.toggle('startup', startup);
  modal.classList.toggle('folder-mode', folders);
  modal.classList.remove('hidden');
  $('#fsClose').classList.toggle('hidden', startup);
  $('#fsCancel').classList.toggle('hidden', startup);
  $('#fsOpen').classList.toggle('hidden', !folders);
  $('#fsTitle').textContent = folders ? '选择数据集根目录' : '选择权重文件';
  $('#fsTip').classList.remove('bad');
  $('#fsTip').textContent = folders
    ? '进入目标文件夹后点击“打开数据集”，自动识别 YOLO、类别目录、VOC 或 COCO。'
    : '只显示目录和 .pt / .pth / .onnx / .engine 文件';
  await loadFs(folders ? path : path || $('#iWeights').value.trim());
}

async function loadFs(path) {
  if (FS.busy) return;
  const request = ++FS.request;
  const list = $('#fsList');
  list.textContent = '读取中…';
  $('#fsPath').value = path;
  $('#fsOpen').disabled = true;
  try {
    const r = await api((FS.folders ? '/api/datasets/browse' : '/api/infer/browse')
      + (path ? '?path=' + encodeURIComponent(path) : ''));
    if (request !== FS.request) return;
    if (FS.folders && $('#fsTip').classList.contains('bad')) {
      $('#fsTip').classList.remove('bad');
      $('#fsTip').textContent = '请选择包含图片和标注的数据集根目录。';
    }
    $('#fsOpen').disabled = false;
    FS.path = r.path;
    FS.parent = r.parent;
    $('#fsPath').value = r.path;
    list.innerHTML = '';

    if ((r.drives || []).length > 1) {
      const dr = document.createElement('div');
      dr.className = 'fs-drives';
      r.drives.forEach((d) => {
        const b = document.createElement('button');
        b.className = 'btn tiny';
        b.textContent = d;
        b.onclick = () => loadFs(d);
        dr.append(b);
      });
      list.append(dr);
    }
    if (r.parent) {
      const up = document.createElement('div');
      up.className = 'fs-row fs-dir';
      up.innerHTML = '<span class="fs-ico">↰</span><span class="fs-name">上一级</span>';
      up.onclick = () => loadFs(r.parent);
      list.append(up);
    }
    r.dirs.forEach((d) => {
      const row = document.createElement('div');
      row.className = 'fs-row fs-dir';
      row.innerHTML = '<span class="fs-ico">▸</span><span class="fs-name"></span>';
      row.querySelector('.fs-name').textContent = d.name;
      row.tabIndex = 0;
      row.onkeydown = (e) => { if (e.key === 'Enter') row.click(); };
      row.onclick = () => loadFs(d.path);
      list.append(row);
    });
    r.files.forEach((f) => {
      const row = document.createElement('div');
      row.className = 'fs-row fs-file';
      row.innerHTML = `<span class="fs-ico">◈</span><span class="fs-name">${f.name}</span>`
        + `<span class="fs-meta">${fmtSize(f.size)} · ${fmtWhen(f.mtime)}</span>`;
      row.title = f.path;
      row.onclick = () => {
        $('#iWeights').value = f.path;
        $('#iWeightsTip').textContent = f.path;
        $('#fsModal').classList.add('hidden');
        renderInferHistory(((S.inferFull || {}).settings || {}).history || []);
      };
      list.append(row);
    });
    if (!r.dirs.length && !r.files.length) {
      list.append(FS.folders ? '当前目录没有子文件夹' : '这个目录里没有子目录，也没有 .pt 权重');
    }
  } catch (e) {
    if (request !== FS.request) return;
    $('#fsOpen').disabled = false;
    list.textContent = '读取失败：' + e.message;
  }
}

/* ================= 启动 ================= */
async function loadModelEval() {
  try {
    const r = await fetch('/static/model_eval.json', { cache: 'no-store' });
    if (!r.ok) return;
    const report = await r.json();
    if (sameRoot(report.dataset, S.root)) S.modelEval = report;
  } catch { /* 没有体检报告时静默 */ }
}

// 调试/测试挂钩（只读引用，不影响正常使用）
window.__studio = { V, S, KM, resizeRect, boxScreen, pxToImg, toggleDraw, commitBoxes,
                    toggleExclude, toggleExcludeCard, setExcluded, setHover,
                    openKeys, closeKeys, saveKeys, resetKeys, kmActions, keyLabel,
                    selList, setSelection, clearSelection, toggleSelection, selectAllBoxes,
                    selectSameClass, groupBounds, nudge, deleteBoxes, setBoxesClass, syncSelHud };

(async function boot() {
  kmLoad();
  bindUI();
  bindViewer();
  bindKeys();
  renderKeyHelp();
  syncKeyLabels();
  await openFs('', true);
})();
