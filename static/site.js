const get = id => document.getElementById(id);
const groupNames = {course: '课程样例', custom: '新增照片'};
let records = [];
let ready = false;
let busy = false;
let mode = 'text';
let previewUrl = null;

function node(tag, content, className) {
  const element = document.createElement(tag);
  if (content !== undefined) element.textContent = content;
  if (className) element.className = className;
  return element;
}

async function api(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) {
    const detail = typeof data.detail === 'string' ? data.detail : '提交信息不完整，请检查后重试。';
    throw new Error(detail);
  }
  return data;
}

function switchMode(next) {
  mode = next;
  get('textTab').setAttribute('aria-selected', String(next === 'text'));
  get('imageTab').setAttribute('aria-selected', String(next === 'image'));
  get('textQuery').hidden = next !== 'text';
  get('imageQuery').hidden = next !== 'image';
  get('error').hidden = true;
}
get('textTab').onclick = () => switchMode('text');
get('imageTab').onclick = () => switchMode('image');
for (const id of ['textTab', 'imageTab']) {
  get(id).onkeydown = event => {
    if (['ArrowLeft', 'ArrowRight'].includes(event.key)) {
      event.preventDefault();
      switchMode(mode === 'text' ? 'image' : 'text');
      get(mode === 'text' ? 'textTab' : 'imageTab').focus();
    }
  };
}
for (const button of document.querySelectorAll('[data-query]')) {
  button.onclick = () => { get('query').value = button.dataset.query; get('query').focus(); };
}

get('queryImage').onchange = () => {
  const file = get('queryImage').files[0];
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  get('preview').hidden = !file;
  get('fileLabel').textContent = file ? file.name : '点击选择 JPG、PNG 或 WebP';
  if (file) {
    previewUrl = URL.createObjectURL(file);
    get('preview').src = previewUrl;
  }
};

function card(record, rank) {
  const article = node('article', undefined, 'card');
  const link = node('a');
  link.href = record.image; link.target = '_blank'; link.rel = 'noopener';
  const image = node('img'); image.src = record.image; image.alt = record.title;
  link.append(image);
  const body = node('div', undefined, 'card-body');
  const meta = node('div', undefined, 'rank');
  meta.append(node('strong', rank ? '#' + rank + ' · ' + record.score.toFixed(4) : '行 ' + String(record.row).padStart(2, '0')));
  meta.append(node('span', groupNames[record.group]));
  const full = node('details');
  full.append(node('summary', '完整描述'));
  full.append(node('div', record.text));
  body.append(meta, node('h3', record.title), node('p', record.text), full);
  const source = node('div', undefined, 'source');
  if (record.source.startsWith('https://')) {
    const a = node('a', '原始资料 ↗');
    a.href = record.source; a.target = '_blank'; a.rel = 'noopener';
    source.append(a);
  } else {
    source.textContent = record.source;
  }
  body.append(source); article.append(link, body);
  return article;
}

// 翻页只改变可见的卡片。检索请求仍以整个选中分组为候选集。
const pageSize = 5;
let galleryPage = 1;

function renderPager(id, totalPages) {
  const nav = get(id);
  nav.replaceChildren();
  nav.hidden = totalPages < 2;
  if (nav.hidden) return;
  function addButton(label, target, current = false) {
    const button = node('button', label);
    button.type = 'button';
    button.disabled = target < 1 || target > totalPages;
    if (current) button.setAttribute('aria-current', 'page');
    button.onclick = () => {
      if (current) return;
      previewGallery(target);
      get('resultTitle').focus({preventScroll: true});
      get('resultTitle').scrollIntoView({block: 'start'});
    };
    nav.append(button);
  }
  addButton('上一页', galleryPage - 1);
  for (let n = 1; n <= totalPages; n++) {
    addButton(String(n), n, n === galleryPage);
  }
  addButton('下一页', galleryPage + 1);
}

function previewGallery(page = 1) {
  const scope = get('scope').value;
  const selected = records.filter(row => scope === 'all' || row.group === scope);
  const pages = Math.ceil(selected.length / pageSize);
  galleryPage = Math.max(1, Math.min(page, pages));
  const start = (galleryPage - 1) * pageSize;
  const preview = selected.slice(start, start + pageSize);
  get('resultTitle').textContent = '浏览图库';
  get('summary').textContent = pages
    ? '第 ' + galleryPage + ' / ' + pages + ' 页 · 共 ' + selected.length + ' 条'
    : '共 0 条';
  get('searchStatus').textContent = '';
  get('error').hidden = true;
  get('chartPanel').hidden = true;
  get('backGallery').hidden = true;
  for (const id of ['pager', 'pagerBottom']) renderPager(id, pages);
  get('cards').classList.add('browse');
  get('cards').replaceChildren(...preview.map(record => card(record)));
  if (!preview.length) get('cards').append(node('p', '这里还没有照片，可以先在「管理图库」中添加。', 'muted'));
}
get('scope').onchange = () => previewGallery(1);
get('backGallery').onclick = () => previewGallery(galleryPage);

// 结果按相似度排序，图表保留原始行号，便于跨查询比较。
function showResults(data, queryLabel) {
  get('cards').classList.remove('browse');
  get('pager').hidden = get('pagerBottom').hidden = true;
  get('backGallery').hidden = false;
  get('resultTitle').textContent = data.direction === 'text' ? '图片结果' : '文字匹配结果';
  get('summary').textContent = data.count + ' 个候选 · ' + data.elapsed.toFixed(2) + ' 秒';
  get('cards').replaceChildren(...data.results.map((record, index) => card(record, index + 1)));
  get('chart').src = data.chart;
  get('downloadChart').href = data.chart;
  get('chartPanel').hidden = false;
  get('scoreRows').replaceChildren(...data.scores.map(score => {
    const row = node('tr');
    row.append(node('td', String(score.row).padStart(2, '0')), node('td', score.id), node('td', score.score.toFixed(6)));
    return row;
  }));
  get('searchStatus').textContent = '已完成检索 · ' + queryLabel;
}

get('searchForm').onsubmit = async event => {
  event.preventDefault();
  if (!ready || busy) return;
  get('error').hidden = true;
  const form = new FormData();
  form.set('top_k', get('topK').value);
  form.set('group', get('scope').value);
  const direction = mode;
  let label;
  if (direction === 'text') {
    label = get('query').value.trim();
    if (!label) { get('error').textContent = '请先填写英文描述。'; get('error').hidden = false; return; }
    form.set('text', label);
  } else {
    const file = get('queryImage').files[0];
    if (!file || file.size > 15 * 1024 * 1024) {
      get('error').textContent = '请选择 15 MB 以内的照片。'; get('error').hidden = false; return;
    }
    label = file.name; form.set('image', file);
  }
  busy = true; get('scope').disabled = true; get('openGallery').disabled = true; get('searchButton').disabled = true; get('searchButton').textContent = '正在检索…';
  get('searchStatus').textContent = '正在计算特征与匹配分数…';
  try {
    const data = await api('/api/search/' + direction, {method: 'POST', body: form});
    showResults(data, label);
  } catch (error) {
    get('error').textContent = error.message; get('error').hidden = false;
    get('searchStatus').textContent = '';
  } finally {
    busy = false; get('scope').disabled = false; get('openGallery').disabled = false; get('searchButton').disabled = !ready; get('searchButton').textContent = '开始检索';
  }
};

function galleryRows() {
  get('galleryRows').replaceChildren(...records.map(record => {
    const row = node('div', undefined, 'gallery-row');
    const img = node('img'); img.src = record.image; img.alt = record.title; img.loading = 'lazy';
    const body = node('div');
    body.append(node('small', '行 ' + String(record.row).padStart(2, '0') + ' · ' + groupNames[record.group]), node('strong', record.title), node('p', record.text));
    row.append(img, body); return row;
  }));
}
get('openGallery').onclick = () => { galleryRows(); get('galleryDialog').showModal(); };
get('closeGallery').onclick = () => get('galleryDialog').close();
get('galleryDialog').addEventListener('click', event => {
  if (event.target === get('galleryDialog')) {
    const box = event.target.getBoundingClientRect();
    if (event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom) event.target.close();
  }
});

async function refreshGallery() {
  records = (await api('/api/gallery')).records;
  get('status').textContent = '模型就绪 · ' + records.length + ' 条图文';
}

get('addForm').onsubmit = async event => {
  event.preventDefault();
  get('addButton').disabled = true;
  get('addStatus').textContent = '正在保存照片并计算两组特征…';
  try {
    const data = new FormData(get('addForm'));
    const file = get('newImage').files[0];
    if (!file || file.size > 15 * 1024 * 1024) throw new Error('请选择 15 MB 以内的照片。');
    const added = await api('/api/gallery', {method: 'POST', body: data});
    get('addForm').reset();
    await refreshGallery();
    galleryRows(); previewGallery();
    get('addStatus').textContent = '已保存「' + added.title + '」，可在新增照片图库中检索。';
  } catch (error) { get('addStatus').textContent = error.message; }
  finally { get('addButton').disabled = false; }
};

async function initialize() {
  try {
    const status = await api('/api/status');
    if (status.error) {
      get('status').textContent = '模型加载失败';
      get('error').textContent = '请确认完整 openclip.npz 已放在项目目录，并查看启动窗口。';
      get('error').hidden = false; return;
    }
    if (!status.ready) { setTimeout(initialize, 1300); return; }
    await refreshGallery();
    ready = true; get('searchButton').disabled = false; get('openGallery').disabled = false;
    previewGallery();
  } catch (error) {
    get('status').textContent = '连接中断，正在重试…';
    setTimeout(initialize, 2500);
  }
}
initialize();
