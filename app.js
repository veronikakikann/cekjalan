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
  const showGallery = location.hash === '#galeri';
  get('hasil').hidden = showDemo;
  get('coba').hidden = !showDemo;
  for (const [id, active] of [['nav-hasil', !showDemo && !showGallery], ['nav-galeri', showGallery], ['nav-coba', showDemo]]) {
    if (active) get(id).setAttribute('aria-current', id === 'nav-galeri' ? 'location' : 'page');
    else get(id).removeAttribute('aria-current');
  }
  if (showGallery && !get('dashboard-data').hidden) get('galeri').scrollIntoView();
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

function renderModelScores(models, selected) {
  const ordered = Array.from(models).sort((left, right) => right.oof - left.oof);
  const best = ordered.find(model => model.name === selected.name && model.tta === selected.tta);
  if (best) {
    get('selected-model').hidden = false;
    get('selected-name').textContent = selectedName(best);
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

function selectedName(model) {
  return model.tta ? modelName(model) : `${model.name} tanpa TTA`;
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

function modelSummary(selected) {
  const name = selectedName(selected);
  get('gallery-model').textContent = name;
  const input = selected.tta ? 'foto asli, versi cermin, dan dua versi yang digeser' : 'satu versi foto yang sudah disiapkan';
  get('method-model').textContent = `${name} menilai ${input} dan merata-ratakan skor dari ${selected.folds} model hasil pelatihan pada fold berbeda. Setiap label punya skor sigmoid sendiri.`;
  for (const [label, value] of Object.entries(selected.thresholds)) {
    get('thresholds').append(element('li', `${label} ${value.toLocaleString('id-ID', { minimumFractionDigits: 2 })}`, `pill ${label.toLowerCase()}`));
  }
}

function renderEvaluation(evaluation, selected) {
  const { test, phone, confusion } = evaluation;
  const errors = test.total - test.correct;
  get('error-summary').textContent = `${selectedName(selected)} menebak semua label dengan tepat pada ${integer.format(test.correct)} dari ${integer.format(test.total)} foto test dan ${phone.correct} dari ${phone.total} foto HP. Pada ${integer.format(errors)} foto test, ada minimal satu label yang terlewat atau ditambahkan keliru.`;
  for (const label of labels) {
    const table = element('table', undefined, 'matrix');
    table.append(element('caption', label));
    const header = table.createTHead().insertRow();
    header.append(element('td'));
    for (const caption of ['Prediksi tidak', 'Prediksi ya']) {
      const cell = element('th', caption);
      cell.scope = 'col';
      header.append(cell);
    }
    const body = table.createTBody();
    for (const [caption, keys] of [['Acuan tidak', ['tn', 'fp']], ['Acuan ya', ['fn', 'tp']]]) {
      const row = body.insertRow();
      const cell = element('th', caption);
      cell.scope = 'row';
      row.append(cell);
      for (const key of keys) {
        const count = element('td', undefined, key === 'tn' || key === 'tp' ? 'matrix-correct' : 'matrix-error');
        count.append(element('small', key.toUpperCase()), element('strong', integer.format(confusion[label][key])));
        row.append(count);
      }
    }
    get('confusion-matrices').append(table);
  }
}

function caseCard(example) {
  const card = element('article', undefined, 'case-card');
  const image = element('img');
  image.src = example.image;
  image.alt = `Kondisi jalan pada foto ${example.id}`;
  image.loading = 'lazy';
  image.decoding = 'async';
  image.width = image.height = 224;
  card.append(image);

  const header = element('div', undefined, 'case-heading');
  const match = example.actual.length === example.predicted.length && example.actual.every(label => example.predicted.includes(label));
  header.append(element('h3', `Foto ${example.id}`), element('span', match ? 'Semua label cocok' : 'Ada label berbeda', `case-match${match ? ' exact' : ''}`));
  card.append(header, element('p', example.split === 'phone' ? 'Foto HP' : 'Data test', 'case-source'));

  const comparisons = element('dl');
  for (const [caption, value] of [['Label acuan', example.actual], ['Prediksi', example.predicted]]) {
    const chips = element('dd', undefined, 'pills');
    addLabels(chips, value);
    comparisons.append(element('dt', caption), chips);
  }
  const details = element('details', undefined, 'case-details');
  const scores = element('div', undefined, 'scores');
  addScores(scores, example.scores);
  details.append(element('summary', 'Skor tiap label'), scores);
  card.append(comparisons, details);
  return card;
}

function setupGallery(cases) {
  const pageSize = 9;
  const container = get('case-cards');
  const more = get('gallery-more');
  const source = get('filter-source');
  const label = get('filter-label');
  const count = get('filter-count');
  let matches = [];
  let shown = 0;

  function showPage(moveFocus = false) {
    const cards = matches.slice(shown, shown + pageSize).map(caseCard);
    container.append(...cards);
    shown += cards.length;
    more.hidden = shown >= matches.length;
    get('gallery-status').textContent = shown
      ? `Menampilkan ${integer.format(shown)} dari ${integer.format(matches.length)} foto`
      : 'Belum ada foto yang cocok dengan filter ini.';
    if (moveFocus) cards[0]?.querySelector('summary').focus();
  }

  function applyFilters() {
    matches = cases.filter(example => (!source.value || example.split === source.value)
      && (!label.value || example.actual.includes(label.value))
      && (!count.value || (count.value === 'multi') === (example.actual.length > 1)));
    shown = 0;
    container.replaceChildren();
    showPage();
  }

  get('gallery-filters').addEventListener('change', applyFilters);
  more.addEventListener('click', () => showPage(true));
  applyFilters();
}

async function loadDashboard() {
  try {
    const results = await readJson('./hasil.json?v=5-dua');
    for (const [id, count] of [['jumlah-foto', results.totalPhotos], ['jumlah-cv', results.cvPhotos], ['jumlah-test', results.testPhotos], ['jumlah-hp', results.phonePhotos]]) {
      if (Number.isFinite(count)) get(id).textContent = integer.format(count);
    }
    renderModelScores(results.models, results.selected);
    modelSummary(results.selected);
    renderEvaluation(results.evaluation, results.selected);
    setupGallery(results.cases ?? []);
    get('dashboard-status').hidden = true;
    get('dashboard-data').hidden = false;
    if (location.hash === '#galeri') get('galeri').scrollIntoView();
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
    const model = await readJson('./model.json?v=5-dua-onnx');
    modelAvailable = model.available === true;
    get('model-status').textContent = modelAvailable
      ? `${model.name}. Foto diproses di perangkatmu. Saat pertama kali dipakai, browser mengunduh model sekitar ${integer.format(model.downloadMb)} MB.`
      : 'Prediksi foto baru menunggu ekspor model V5 Dua ke ONNX. Kamu bisa melihat contoh prediksi di galeri.';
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
    const { predict } = await import('./inference.js?v=5-dua-onnx');
    const result = await predict(requestFile, (fold, total) => {
      if (currentFile === requestFile) get('photo-status').textContent = `Memproses model ${fold} dari ${total}…`;
    });
    if (currentFile !== requestFile) return;
    get('predicted-labels').replaceChildren();
    get('predicted-scores').replaceChildren();
    addLabels(get('predicted-labels'), result.labels);
    addScores(get('predicted-scores'), result.scores);
    get('prediction-result').hidden = false;
    get('photo-status').textContent = 'Analisis selesai.';
  } catch {
    if (currentFile === requestFile) get('photo-status').textContent = 'Prediksi gagal. Periksa koneksi dan coba lagi.';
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
