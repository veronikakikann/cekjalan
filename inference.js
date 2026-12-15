const configUrl = new URL('./model.json', import.meta.url);
const runtimeBase = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
let sessionPromise;

async function loadModel() {
  const response = await fetch(configUrl);
  if (!response.ok) throw new Error('Konfigurasi model gagal dimuat.');
  const config = await response.json();
  if (!config.available) throw new Error('Model untuk foto baru belum tersedia.');
  const ort = await import(`${runtimeBase}ort.wasm.min.mjs`);
  ort.env.wasm.wasmPaths = runtimeBase;
  ort.env.wasm.numThreads = 1;
  const modelUrl = new URL(config.file, import.meta.url).href;
  const session = await ort.InferenceSession.create(modelUrl, { executionProviders: ['wasm'] });
  return { config, ort, session };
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
  sessionPromise ??= loadModel().catch(error => {
    sessionPromise = undefined;
    throw error;
  });
  const { config, ort, session } = await sessionPromise;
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
  const output = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', input, [1, 3, size, size]) });
  const values = Array.from(output[session.outputNames[0]].data);
  if (values.length !== config.labels.length || !values.every(Number.isFinite)) {
    throw new Error('Output model tidak cocok dengan konfigurasi label.');
  }
  const probabilities = config.output === 'probabilities' ? values : values.map(logit => 1 / (1 + Math.exp(-logit)));
  if (probabilities.some(value => value < 0 || value > 1)) throw new Error('Skor model di luar rentang 0–1.');
  const scores = Object.fromEntries(config.labels.map((label, index) => [label, probabilities[index]]));
  return { scores, labels: decideLabels(scores, config.thresholds) };
}
