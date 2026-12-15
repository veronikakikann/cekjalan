const configUrl = new URL('./model.json?v=5-dua-mobile', import.meta.url);
const runtimeBase = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
let runtimePromise;

async function loadModel() {
  const response = await fetch(configUrl);
  if (!response.ok) throw new Error('Konfigurasi model gagal dimuat.');
  const config = await response.json();
  if (!config.available) throw new Error('Model untuk foto baru belum tersedia.');
  const ort = await import(`${runtimeBase}ort.wasm.min.mjs`);
  ort.env.wasm.wasmPaths = runtimeBase;
  ort.env.wasm.numThreads = 1;
  if (!Array.isArray(config.files) || config.files.length !== 5) {
    throw new Error('Konfigurasi model harus memuat kelima fold.');
  }
  return { config, ort };
}

async function readModel(url) {
  const cache = await globalThis.caches?.open('cekjalan-v5-dua-mobile').catch(() => null);
  const cached = await cache?.match(url).catch(() => undefined);
  const response = cached ?? await fetch(url);
  if (!response.ok) throw new Error('Model jalan gagal dimuat.');
  const saved = cache && !cached ? cache.put(url, response.clone()).catch(() => {}) : undefined;
  const stream = response.body.pipeThrough(new DecompressionStream('gzip'));
  const data = new Uint8Array(await new Response(stream).arrayBuffer());
  await saved;
  return data;
}

async function loadFold(path, base) {
  const data = await readModel(new URL(path, import.meta.url).href);
  if (data.length !== base.length) throw new Error('Ukuran data fold tidak sesuai.');
  for (let i = 0; i < data.length; i++) data[i] += base[i];
  return data;
}

export function decideLabels(scores, thresholds) {
  const labels = ['Normal', 'Damaged', 'Bumpy', 'Wet'];
  const predicted = labels.filter(label => scores[label] >= thresholds[label]);
  if (predicted.length === 0) {
    return [labels.reduce((best, label) => scores[label] > scores[best] ? label : best)];
  }
  const hasSurfaceDamage = predicted.includes('Damaged') || predicted.includes('Bumpy');
  return hasSurfaceDamage ? predicted.filter(label => label !== 'Normal') : predicted;
}

export async function predict(file) {
  runtimePromise ??= loadModel().catch(error => {
    runtimePromise = undefined;
    throw error;
  });
  const { config, ort } = await runtimePromise;
  const size = config.inputSize;
  const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  try {
    context.drawImage(bitmap, 0, 0, size, size);
  } finally {
    bitmap.close();
  }
  const pixels = context.getImageData(0, 0, size, size).data;
  const area = size * size;
  const input = new Float32Array(3 * area);
  for (let channel = 0; channel < 3; channel++) {
    for (let i = 0; i < area; i++) {
      input[channel * area + i] = (pixels[4 * i + channel] / 255 - config.mean[channel]) / config.std[channel];
    }
  }
  const tensor = new ort.Tensor('float32', input, [1, 3, size, size]);
  const probabilities = Array(config.labels.length).fill(0);
  const [first, ...deltas] = config.files;
  const base = await readModel(new URL(first, import.meta.url).href);
  for (const delta of [null, ...deltas]) {
    const model = delta ? await loadFold(delta, base) : base.slice();
    const session = await ort.InferenceSession.create(model, { executionProviders: ['wasm'] });
    try {
      const output = await session.run({ [session.inputNames[0]]: tensor });
      const values = output[session.outputNames[0]].data;
      if (values.length !== config.labels.length || values.some(value => !Number.isFinite(value) || value < 0 || value > 1)) {
        throw new Error('Skor keluaran model tidak cocok dengan konfigurasi label.');
      }
      for (const [label, value] of values.entries()) probabilities[label] += value / config.files.length;
    } finally {
      await session.release();
    }
  }
  const scores = Object.fromEntries(config.labels.map((label, index) => [label, probabilities[index]]));
  return { scores, labels: decideLabels(scores, config.thresholds) };
}
