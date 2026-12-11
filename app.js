const labels = ['Normal', 'Damaged', 'Bumpy', 'Wet'];
const get = (id) => document.getElementById(id);
const integer = new Intl.NumberFormat('id-ID');
const metric = new Intl.NumberFormat('id-ID', { minimumFractionDigits: 3, maximumFractionDigits: 3 });
const percentage = new Intl.NumberFormat('id-ID', { style: 'percent', maximumFractionDigits: 1 });
const mimeTypes = ['image/jpeg', 'image/png', 'image/webp'];

function element(tag, content, className) {
  const node = document.createElement(tag);
  if (content !== undefined) node.textContent = content;
  if (className) node.className = className;
  return node;
}

async function readJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`Gagal memuat ${path}`);
  return response.json();
}

function navigate() {
  if (location.hash === '#konten') return;
  const showDemo = location.hash === '#coba';
  get('hasil').hidden = showDemo;
  get('coba').hidden = !showDemo;
  get('nav-hasil').toggleAttribute('aria-current', !showDemo);
  get('nav-coba').toggleAttribute('aria-current', showDemo);
  get(showDemo ? 'nav-coba' : 'nav-hasil').setAttribute('aria-current', 'page');
}

function bar(value, description) {
  const meter = element('meter');
  meter.value = value;
  meter.min = 0;
  meter.max = 1;
  meter.setAttribute('aria-label', description);
  meter.setAttribute('aria-valuetext', metric.format(value));
  return meter;
}

function renderModelScores(models) {
  const ordered = Array.from(models).sort((left, right) => right.oof - left.oof);
  const best = ordered[0];
  if (best) {
    get('selected-model').hidden = false;
    get('selected-name').textContent = modelName(best);
    get('selected-oof').textContent = metric.format(best.oof);
    get('selected-test').textContent = metric.format(best.test);
  }
  for (const model of ordered) {
    const row = element('tr');
    const name = element('th', modelName(model));
    name.scope = 'row';
    row.append(name);
    for (const [key, description] of [['oof', 'Macro F1 OOF'], ['test', 'Macro F1 test']]) {
      const cell = element('td', undefined, 'meter-cell');
      const value = model[key];
      const group = element('div', undefined, 'meter-wrap');
      group.append(bar(value, description), element('span', metric.format(value)));
      cell.append(group);
      row.append(cell);
    }
    row.append(element('td', typeof model.exact === 'number' ? percentage.format(model.exact) : model.exact ?? '–'));
    row.append(element('td', model.phone ?? '–'));
    get('model-rows').append(row);
  }
  if (ordered.length === 0) {
    const row = element('tr');
    const cell = element('td', 'Belum ada hasil model yang dipublikasikan.');
    cell.colSpan = 5;
    row.append(cell);
    get('model-rows').append(row);
  }
}

function modelName(model) {
  const hasTta = model.tta === true || ['ya', 'true'].includes(String(model.tta).toLowerCase());
  return hasTta && !model.name.includes('TTA') ? `${model.name} + TTA` : model.name;
}

function addLabels(container, value) {
  const list = Array.isArray(value) ? value : String(value ?? '').split(/\s*[, +]\s*/).filter(Boolean);
  for (const label of list) {
    const className = labels.includes(label) ? `pill ${label.toLowerCase()}` : 'pill';
    container.append(element('span', label, className));
  }
  if (list.length === 0) container.append(element('span', 'Belum tersedia', 'pill'));
}

function addScores(container, scores) {
  for (const [index, label] of labels.entries()) {
    const value = Array.isArray(scores) ? scores[index] : scores?.[label];
    if (!Number.isFinite(value)) continue;
    const row = element('div', undefined, 'score');
    row.append(element('span', label), bar(value, `Skor ${label}`), element('span', metric.format(value)));
    container.append(row);
  }
}

function renderCases(cases) {
  const container = get('case-cards');
  if (cases.length === 0) {
    container.append(element('p', 'Belum ada contoh prediksi yang dipublikasikan.', 'notice'));
    return;
  }
  for (const example of cases) {
    const card = element('article', undefined, 'case-card');
    if (example.image) {
      const image = element('img');
      image.src = example.image;
      image.alt = `Foto jalan untuk contoh ${example.title}`;
      image.loading = 'lazy';
      card.append(image);
    }
    card.append(element('h3', example.title));
    if (example.description) card.append(element('p', example.description));
    const comparisons = element('dl');
    for (const [caption, value] of [['Label acuan', example.actual], ['Prediksi', example.predicted]]) {
      const chips = element('dd', undefined, 'pills');
      addLabels(chips, value);
      comparisons.append(element('dt', caption), chips);
    }
    card.append(comparisons);
    if (example.scores) {
      const scores = element('div', undefined, 'scores');
      addScores(scores, example.scores);
      card.append(scores);
    }
    container.append(card);
  }
}

async function loadDashboard() {
  try {
    const results = await readJson('./hasil.json');
    for (const [id, count] of [['jumlah-foto', results.totalPhotos], ['jumlah-cv', results.cvPhotos], ['jumlah-test', results.testPhotos], ['jumlah-hp', results.phonePhotos]]) {
      if (Number.isFinite(count)) get(id).textContent = integer.format(count);
    }
    renderModelScores(results.models);
    renderCases(results.cases ?? []);
    get('dashboard-status').hidden = true;
    get('dashboard-data').hidden = false;
  } catch {
    get('dashboard-status').textContent = 'Hasil eksperimen gagal dimuat. Coba muat ulang halaman.';
  }
}

let modelAvailable = false;
let running = false;
let currentFile;
let previewUrl;

function updateButton() {
  get('predict-button').disabled = !modelAvailable || !currentFile || running;
}

async function loadModelStatus() {
  try {
    const model = await readJson('./model.json');
    modelAvailable = model.available === true;
    get('model-status').textContent = modelAvailable
      ? `Model demo: ${model.name}. Pilih foto untuk mulai.`
      : 'Prediksi foto baru belum aktif karena file model belum tersedia. Pratinjau foto sudah bisa dipakai.';
  } catch {
    get('model-status').textContent = 'Konfigurasi model gagal dimuat. Coba muat ulang halaman.';
  }
  updateButton();
}

function selectPhoto(file) {
  if (!file) return;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  currentFile = undefined;
  get('preview').removeAttribute('src');
  get('preview-frame').hidden = true;
  get('prediction-result').hidden = true;
  get('photo-status').textContent = '';
  const supportedExtension = /\.(jpe?g|png|webp)$/i.test(file.name);
  if (!mimeTypes.includes(file.type) && (file.type || !supportedExtension)) {
    get('photo-status').textContent = 'Pilih foto dalam format JPG, PNG, atau WebP.';
    get('photo-input').value = '';
  } else {
    currentFile = file;
    previewUrl = URL.createObjectURL(file);
    get('preview').src = previewUrl;
    get('photo-name').textContent = file.name;
    get('preview-frame').hidden = false;
  }
  updateButton();
}

async function predictPhoto() {
  const requestFile = currentFile;
  if (!modelAvailable || !requestFile || running) return;
  running = true;
  updateButton();
  get('prediction-result').hidden = true;
  get('photo-status').textContent = 'Menganalisis foto…';
  try {
    const { predict } = await import('./inference.js');
    const result = await predict(requestFile);
    if (currentFile !== requestFile) return;
    get('predicted-labels').replaceChildren();
    get('predicted-scores').replaceChildren();
    addLabels(get('predicted-labels'), result.labels);
    addScores(get('predicted-scores'), result.scores);
    get('prediction-result').hidden = false;
    get('photo-status').textContent = 'Analisis selesai.';
  } catch {
    if (currentFile === requestFile) get('photo-status').textContent = 'Prediksi gagal. Pastikan foto bisa dibuka, lalu coba lagi.';
  } finally {
    running = false;
    updateButton();
  }
}

get('photo-input').addEventListener('change', (event) => selectPhoto(event.target.files[0]));
get('preview').addEventListener('error', () => {
  if (!currentFile) return;
  currentFile = undefined;
  get('preview-frame').hidden = true;
  get('photo-input').value = '';
  get('photo-status').textContent = 'Foto tidak bisa dibuka. Pilih file foto lain.';
  updateButton();
});
const zone = get('drop-zone');
zone.addEventListener('dragover', (event) => {
  event.preventDefault();
  zone.classList.add('dragging');
});
zone.addEventListener('dragleave', () => zone.classList.remove('dragging'));
zone.addEventListener('drop', (event) => {
  event.preventDefault();
  zone.classList.remove('dragging');
  selectPhoto(event.dataTransfer.files[0]);
});
get('predict-button').addEventListener('click', predictPhoto);
window.addEventListener('hashchange', navigate);
navigate();
loadDashboard();
loadModelStatus();
