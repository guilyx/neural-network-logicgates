import './style.css';
import { contour } from './contour';
import { accuracy, INPUTS, linearlySeparable, targets, TRUTH_TABLES } from './gates';
import { NeuralNetwork, Perceptron, type Matrix, type Model } from './network';
import { fromHash, LR_RANGE, toHash, type Settings } from './state';

const $ = <T extends HTMLElement = HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`#${id} missing`);
  return el as T;
};

const SPEEDS = [1, 5, 20, 100, 500] as const;
const MAX_EPOCHS = 30_000;
const DOMAIN: [number, number] = [-0.25, 1.25];
const GRID = 64;

// ---------------------------------------------------------------- state

let settings: Settings = fromHash(location.hash);
let model: Model = build(settings);
let epoch = 0;
let speedIndex = 2;
let running = false;

function build(s: Settings): Model {
  return s.mode === 'perceptron'
    ? Perceptron.create(s.activation, s.seed, s.learningRate)
    : NeuralNetwork.create(s.activation, s.hidden, s.seed, s.learningRate);
}

function reset(): void {
  model = build(settings);
  epoch = 0;
  history.replaceState(null, '', toHash(settings));
  render();
}

function trainEpochs(n: number): void {
  const y = targets(settings.gate);
  for (let i = 0; i < n && epoch < MAX_EPOCHS; i++) {
    model.step(INPUTS, y);
    epoch++;
  }
}

// ---------------------------------------------------------------- controls

const lrToSlider = (lr: number): number =>
  Math.round((1000 * Math.log(lr / LR_RANGE[0])) / Math.log(LR_RANGE[1] / LR_RANGE[0]));
const sliderToLr = (v: number): number =>
  Number((LR_RANGE[0] * (LR_RANGE[1] / LR_RANGE[0]) ** (v / 1000)).toPrecision(2));

function syncControls(): void {
  for (const name of ['gate', 'mode', 'activation'] as const) {
    document
      .querySelectorAll<HTMLInputElement>(`input[name="${name}"]`)
      .forEach((input) => (input.checked = input.value === settings[name]));
  }
  const hidden = $<HTMLInputElement>('hidden');
  hidden.value = String(settings.hidden);
  hidden.disabled = settings.mode === 'perceptron';
  $('hidden-out').textContent = settings.mode === 'perceptron' ? 'none' : String(settings.hidden);
  $<HTMLInputElement>('lr').value = String(lrToSlider(settings.learningRate));
  $('lr-out').textContent = String(settings.learningRate);
  $<HTMLInputElement>('seed').value = String(settings.seed);
  $<HTMLInputElement>('speed').value = String(speedIndex);
  $('speed-out').textContent = String(SPEEDS[speedIndex]);
}

function update(patch: Partial<Settings>): void {
  const activationChanged = patch.activation && patch.activation !== settings.activation;
  settings = { ...settings, ...patch };
  // Each activation has its own sensible default step size.
  if (activationChanged && !('learningRate' in patch)) {
    settings.learningRate = settings.activation === 'tanh' ? 0.1 : 0.5;
  }
  syncControls();
  reset();
}

for (const name of ['gate', 'mode', 'activation'] as const) {
  document
    .querySelectorAll<HTMLInputElement>(`input[name="${name}"]`)
    .forEach((input) =>
      input.addEventListener('change', () => update({ [name]: input.value } as Partial<Settings>)),
    );
}
$<HTMLInputElement>('hidden').addEventListener('input', (e) =>
  update({ hidden: Number((e.target as HTMLInputElement).value) }),
);
$<HTMLInputElement>('lr').addEventListener('input', (e) => {
  // Changing the step size mid-run is allowed: it's a good way to feel what it does.
  settings.learningRate = sliderToLr(Number((e.target as HTMLInputElement).value));
  model.learningRate = settings.learningRate;
  $('lr-out').textContent = String(settings.learningRate);
  history.replaceState(null, '', toHash(settings));
});
$<HTMLInputElement>('seed').addEventListener('change', (e) => {
  const v = Math.abs(Math.trunc(Number((e.target as HTMLInputElement).value)));
  update({ seed: Number.isFinite(v) ? v % 2 ** 32 : 1 });
});
$('reseed').addEventListener('click', () => update({ seed: Math.floor(Math.random() * 100_000) }));
$<HTMLInputElement>('speed').addEventListener('input', (e) => {
  speedIndex = Number((e.target as HTMLInputElement).value);
  $('speed-out').textContent = String(SPEEDS[speedIndex]);
});

function setRunning(on: boolean): void {
  running = on && epoch < MAX_EPOCHS;
  $('play').textContent = running ? 'Pause' : 'Train';
  if (running) requestAnimationFrame(tick);
}
$('play').addEventListener('click', () => setRunning(!running));
$('step').addEventListener('click', () => {
  setRunning(false);
  trainEpochs(1);
  render();
});
$('reset').addEventListener('click', () => {
  setRunning(false);
  reset();
});
document.addEventListener('keydown', (e) => {
  const target = e.target as HTMLElement;
  if (
    e.metaKey ||
    e.ctrlKey ||
    e.altKey ||
    target.matches('input[type="number"], input[type="text"]')
  )
    return;
  if (e.key === ' ' && !target.matches('button, a')) {
    e.preventDefault();
    setRunning(!running);
  } else if (e.key === 's' || e.key === 'S') {
    $('step').click();
  } else if (e.key === 'r' || e.key === 'R') {
    $('reset').click();
  }
});
window.addEventListener('hashchange', () => {
  settings = fromHash(location.hash);
  syncControls();
  reset();
});

function tick(): void {
  if (!running) return;
  trainEpochs(SPEEDS[speedIndex] ?? 20);
  render();
  if (epoch >= MAX_EPOCHS) setRunning(false);
  else requestAnimationFrame(tick);
}

// ---------------------------------------------------------------- drawing

function css(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}
function rgb(hex: string): [number, number, number] {
  const h = hex.replace('#', '');
  const n = parseInt(h.length === 3 ? [...h].map((c) => c + c).join('') : h, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/** Size a canvas's backing store to its CSS box times the pixel ratio. */
function fit(canvas: HTMLCanvasElement): CanvasRenderingContext2D {
  const dpr = window.devicePixelRatio || 1;
  const { width, height } = canvas.getBoundingClientRect();
  const w = Math.max(1, Math.round(width * dpr));
  const h = Math.max(1, Math.round(height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext('2d')!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

const heat = document.createElement('canvas');
heat.width = heat.height = GRID + 1;

function drawBoundary(): void {
  const canvas = $<HTMLCanvasElement>('boundary');
  const ctx = fit(canvas);
  const { width: size } = canvas.getBoundingClientRect();
  const [lo, hi] = DOMAIN;
  const toPx = (v: number): number => ((v - lo) / (hi - lo)) * size;
  const toPy = (v: number): number => ((hi - v) / (hi - lo)) * size;

  // Sample the model on a (GRID+1)^2 lattice, row 0 at the top (y = hi).
  const points: Matrix = [];
  for (let j = 0; j <= GRID; j++) {
    for (let i = 0; i <= GRID; i++) {
      points.push([lo + ((hi - lo) * i) / GRID, hi - ((hi - lo) * j) / GRID]);
    }
  }
  const out = model.predict(points);
  const field: number[][] = [];
  for (let j = 0; j <= GRID; j++)
    field.push(out.slice(j * (GRID + 1), (j + 1) * (GRID + 1)).map((r) => r[0]!));

  const low = rgb(css('--color-bg-inset'));
  const high = rgb(css('--color-accent'));
  const hctx = heat.getContext('2d')!;
  const img = hctx.createImageData(GRID + 1, GRID + 1);
  field.flat().forEach((v, k) => {
    const t = Math.min(1, Math.max(0, v));
    for (let c = 0; c < 3; c++) img.data[k * 4 + c] = low[c]! + (high[c]! - low[c]!) * t;
    img.data[k * 4 + 3] = 255;
  });
  hctx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(heat, 0, 0, size, size);

  // Decision boundary: where the output crosses 0.5.
  const heading = css('--color-heading');
  ctx.strokeStyle = heading;
  ctx.lineWidth = 2;
  ctx.beginPath();
  const scale = size / GRID;
  for (const [[x1, y1], [x2, y2]] of contour(field, 0.5)) {
    ctx.moveTo(x1 * scale, y1 * scale);
    ctx.lineTo(x2 * scale, y2 * scale);
  }
  ctx.stroke();

  // Axis ticks at 0 and 1.
  ctx.fillStyle = css('--color-muted');
  ctx.font = `12px ${css('--font-mono')}`;
  ctx.textAlign = 'center';
  for (const v of [0, 1]) {
    ctx.fillText(String(v), toPx(v), size - 8);
    ctx.fillText(String(v), 12, toPy(v) + 4);
  }

  // The four truth-table points: filled = 1, hollow = 0.
  const want = TRUTH_TABLES[settings.gate];
  const r = Math.max(7, size / 40);
  INPUTS.forEach(([a, b], k) => {
    ctx.beginPath();
    ctx.arc(toPx(a!), toPy(b!), r, 0, Math.PI * 2);
    ctx.fillStyle = want[k] ? heading : css('--color-bg');
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = heading;
    ctx.stroke();
  });
}

function drawLoss(): void {
  const canvas = $<HTMLCanvasElement>('loss');
  const ctx = fit(canvas);
  const { width: w, height: h } = canvas.getBoundingClientRect();
  ctx.clearRect(0, 0, w, h);
  const losses = model.losses;
  const [minLog, maxLog] = [-5, 0];
  const pad = { l: 34, r: 6, t: 6, b: 18 };
  const x = (e: number): number =>
    pad.l + ((w - pad.l - pad.r) * e) / Math.max(1, losses.length - 1);
  const y = (loss: number): number => {
    const l = Math.min(maxLog, Math.max(minLog, Math.log10(Math.max(loss, 1e-12))));
    return pad.t + ((h - pad.t - pad.b) * (maxLog - l)) / (maxLog - minLog);
  };
  ctx.font = `11px ${css('--font-mono')}`;
  ctx.fillStyle = css('--color-muted');
  ctx.strokeStyle = css('--color-line');
  ctx.lineWidth = 1;
  ctx.textAlign = 'right';
  for (let p = minLog; p <= maxLog; p++) {
    const yy = Math.round(y(10 ** p)) + 0.5;
    ctx.beginPath();
    ctx.moveTo(pad.l, yy);
    ctx.lineTo(w - pad.r, yy);
    ctx.stroke();
    ctx.fillText(p === 0 ? '1' : `1e${p}`, pad.l - 4, yy + 4);
  }
  ctx.textAlign = 'left';
  ctx.fillText('epoch 0', pad.l, h - 4);
  ctx.textAlign = 'right';
  ctx.fillText(String(losses.length), w - pad.r, h - 4);
  if (losses.length === 0) return;
  ctx.strokeStyle = css('--color-accent');
  ctx.lineWidth = 2;
  ctx.beginPath();
  // At most one point per pixel column.
  const stride = Math.max(1, Math.floor(losses.length / (w - pad.l - pad.r)));
  for (let e = 0; e < losses.length; e += stride) {
    if (e === 0) ctx.moveTo(x(e), y(losses[e]!));
    else ctx.lineTo(x(e), y(losses[e]!));
  }
  ctx.lineTo(x(losses.length - 1), y(losses[losses.length - 1]!));
  ctx.stroke();
}

function drawTable(outputs: Matrix): void {
  const want = TRUTH_TABLES[settings.gate];
  $('rows').replaceChildren(
    ...INPUTS.map(([a, b], k) => {
      const v = outputs[k]![0]!;
      const ok = v >= 0.5 === (want[k] === 1);
      const tr = document.createElement('tr');
      tr.innerHTML = `<td>${a} ${b}</td><td>${want[k]}</td><td>${v.toFixed(3)}</td>
        <td class="bar-cell"><div class="bar"><span style="width:${(Math.min(1, Math.max(0, v)) * 100).toFixed(1)}%"></span></div></td>
        <td class="${ok ? 'ok' : 'bad'}" aria-label="${ok ? 'right' : 'wrong'}">${ok ? '✓' : '✗'}</td>`;
      return tr;
    }),
  );
}

const SVG = 'http://www.w3.org/2000/svg';
function drawNet(): void {
  const svg = $('net');
  const good = css('--color-good');
  const neg = css('--color-neg');
  const nodes: { x: number; y: number; label: string }[][] = [];
  const column = (x: number, labels: string[]): { x: number; y: number; label: string }[] =>
    labels.map((label, i) => ({
      x,
      y: 90 + (i - (labels.length - 1) / 2) * Math.min(40, 160 / labels.length),
      label,
    }));
  const layers: Matrix[] = [];
  if (model instanceof NeuralNetwork) {
    nodes.push(
      column(30, ['x1', 'x2']),
      column(
        150,
        Array.from({ length: model.hidden }, (_, i) => `h${i + 1}`),
      ),
      column(270, ['y']),
    );
    layers.push(model.params.w1, model.params.w2);
  } else if (model instanceof Perceptron) {
    nodes.push(column(60, ['x1', 'x2']), column(240, ['y']));
    layers.push(model.params.weights);
  }
  const children: SVGElement[] = [];
  layers.forEach((w, l) =>
    w.forEach((row, i) =>
      row.forEach((weight, j) => {
        const a = nodes[l]![i]!;
        const b = nodes[l + 1]![j]!;
        const line = document.createElementNS(SVG, 'line');
        line.setAttribute('x1', String(a.x));
        line.setAttribute('y1', String(a.y));
        line.setAttribute('x2', String(b.x));
        line.setAttribute('y2', String(b.y));
        line.setAttribute('stroke', weight >= 0 ? good : neg);
        line.setAttribute('stroke-width', (0.6 + Math.min(6, Math.abs(weight) * 1.2)).toFixed(2));
        line.setAttribute('stroke-opacity', '0.8');
        const title = document.createElementNS(SVG, 'title');
        title.textContent = `${a.label} → ${b.label}: ${weight.toFixed(3)}`;
        line.append(title);
        children.push(line);
      }),
    ),
  );
  for (const n of nodes.flat()) {
    const g = document.createElementNS(SVG, 'g');
    const c = document.createElementNS(SVG, 'circle');
    c.setAttribute('cx', String(n.x));
    c.setAttribute('cy', String(n.y));
    c.setAttribute('r', '12');
    c.setAttribute('fill', css('--color-bg-raised'));
    c.setAttribute('stroke', css('--color-faint'));
    const t = document.createElementNS(SVG, 'text');
    t.setAttribute('x', String(n.x));
    t.setAttribute('y', String(n.y + 4));
    t.setAttribute('text-anchor', 'middle');
    t.setAttribute('font-size', '10');
    t.setAttribute('font-family', css('--font-mono'));
    t.setAttribute('fill', css('--color-heading'));
    t.textContent = n.label;
    g.append(c, t);
    children.push(g);
  }
  svg.replaceChildren(...children);
}

function callout(acc: number, loss: number): void {
  const el = $('callout');
  let text = '';
  let good = false;
  if (settings.mode === 'perceptron' && !linearlySeparable(settings.gate)) {
    text =
      "A single neuron draws one straight line, and no line splits XOR's corners. It can get 3 of 4 at best; with this loss it usually gives up and outputs 0.5 everywhere. Switch the model to network.";
  } else if (acc === 1 && loss < 0.01) {
    good = true;
    text = `Learned: every row on the right side of 0.5 after ${epoch.toLocaleString('en')} epochs.`;
  } else if (settings.mode === 'network' && settings.hidden <= 2 && epoch >= 8000 && acc < 1) {
    text =
      'Stuck? With 2 hidden neurons some starting weights lead into a local minimum. Try another seed, or more neurons.';
  } else if (epoch >= MAX_EPOCHS && acc < 1) {
    text = `Stopped at ${MAX_EPOCHS.toLocaleString('en')} epochs. Try a bigger learning rate or another seed.`;
  }
  el.hidden = text === '';
  el.textContent = text;
  el.classList.toggle('good', good);
}

function render(): void {
  const outputs = model.predict(INPUTS);
  const acc = accuracy(outputs, settings.gate);
  const last = model.losses.at(-1);
  $('epoch').textContent = epoch.toLocaleString('en');
  $('loss-value').textContent = last === undefined ? '–' : last.toExponential(2);
  $('accuracy').textContent = `${Math.round(acc * 100)}%`;
  drawBoundary();
  drawLoss();
  drawTable(outputs);
  drawNet();
  callout(acc, last ?? 1);
}

// ---------------------------------------------------------------- theme

function currentTheme(): 'light' | 'dark' {
  const set = document.documentElement.dataset.theme;
  if (set === 'light' || set === 'dark') return set;
  return matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
}
function labelTheme(): void {
  $('theme').setAttribute(
    'aria-label',
    currentTheme() === 'dark' ? 'Switch to light theme' : 'Switch to dark theme',
  );
}
$('theme').addEventListener('click', () => {
  const next = currentTheme() === 'dark' ? 'light' : 'dark';
  document.documentElement.dataset.theme = next;
  try {
    localStorage.setItem('logicgates-theme', next);
  } catch {
    /* storage may be blocked; the toggle still works for this visit */
  }
  labelTheme();
  render();
});
matchMedia('(prefers-color-scheme: light)').addEventListener('change', () => {
  labelTheme();
  render();
});

new ResizeObserver(() => render()).observe($('boundary'));

// ---------------------------------------------------------------- start

labelTheme();
syncControls();
reset();
if (
  !matchMedia('(prefers-reduced-motion: reduce)').matches &&
  !location.search.includes('paused')
) {
  setRunning(true);
}
