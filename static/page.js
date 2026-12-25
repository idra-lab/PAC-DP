const rows = [
  ["PushT", [[.481,.044],[.495,.037],[.549,.021]], [[.532,.027],[.552,.074],[.608,.014]], [[.705,.024],[.734,.029],[.805,.025]], [[.901,.033],[.926,.017],[.956,.016]]],
  ["Lift", [[.972,.002],[.990,.005],[.996,.004]], [[.991,.002],[.994,.006],[.997,.004]], [[.998,.002],[.998,.002],[.998,.002]], [[.999,.001],[.999,.002],[.999,.001]]],
  ["Can", [[.781,.017],[.865,.036],[.906,.022]], [[.923,.044],[.925,.023],[.964,.041]], [[.984,.003],[.986,.007],[.990,.005]], [[.992,.005],[.993,.002],[.995,.003]]],
  ["Square", [[.470,.026],[.474,.032],[.500,.011]], [[.701,.064],[.700,.021],[.686,.023]], [[.882,.041],[.851,.043],[.877,.019]], [[.931,.003],[.923,.006],[.945,.004]]],
  ["Transport", null, null, null, [[.795,.054],[.786,.026],[.806,.019]]],
  ["ToolHang", null, null, null, [[.643,.041],[.720,.022],[.858,.025]]]
];

const choices = [...document.querySelectorAll('.choices button')];
function compare(index) {
  choices.forEach((choice, i) => choice.setAttribute('aria-pressed', i === index));
  const table = document.createElement('table');
  table.setAttribute('aria-label', 'Success rates with ' + choices[index].textContent + ' demonstrations');
  const head = table.createTHead().insertRow();
  for (const label of ['Task', 'DP', 'BDP', 'PAC-DP']) {
    const th = document.createElement('th');
    th.scope = 'col';
    th.textContent = label;
    head.append(th);
  }
  const body = table.createTBody();
  for (const [task, ...groups] of rows) {
    if (!groups[index]) continue;
    const tr = body.insertRow();
    const th = document.createElement('th');
    th.scope = 'row';
    th.textContent = task;
    tr.append(th);
    for (const [mean, std] of groups[index]) {
      const rate = (100 * mean).toFixed(1) + '%';
      const cell = tr.insertCell();
      cell.append(rate, ' ');
      const sd = document.createElement('small');
      sd.textContent = '± ' + (100 * std).toFixed(1) + '%';
      const bar = document.createElement('div');
      bar.className = 'bar';
      bar.style.setProperty('--rate', rate);
      cell.append(sd, bar);
    }
  }
  document.querySelector('#comparison').replaceChildren(table);
}
choices.forEach((choice, i) => choice.addEventListener('click', () => compare(i)));
compare(3);

for (const svg of document.querySelectorAll('.density')) {
  for (let i = 0; i < 22; i++) {
    const curve = document.createElementNS(svg.namespaceURI, 'path');
    curve.setAttribute('d', 'M-10 ' + (256 - i * 5) + ' C 78 ' + (256 - i * 5) +
      ' ' + (65 + i * 3) + ' ' + (38 + i * 7) + ' ' + (123 + i * 3) + ' ' + (38 + i * 7) +
      ' S 202 ' + (256 - i * 5) + ' 416 ' + (256 - i * 5));
    curve.setAttribute('opacity', 0.35 - i * 0.009);
    svg.append(curve);
  }
}

const dialog = document.querySelector('dialog');
const film = document.querySelector('#film');
const preview = document.querySelector('.reel video');
const compact = matchMedia('(max-width: 690px)');
const motion = document.querySelector('#motion');
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
let paused = reduced.matches || Boolean(navigator.connection?.saveData);
let visible = false;

function syncPreviews() {
  motion.querySelector('span').textContent = paused ? 'Play previews' : 'Pause previews';
  motion.querySelector('use').setAttribute('href', paused ? '#play' : '#pause');
  if (paused || !visible || document.hidden || dialog.open) {
    preview.pause();
    return;
  }
  preview.muted = true;
  preview.play().catch(error => {
    if (error.name === 'NotAllowedError') {
      paused = true;
      syncPreviews();
    }
  });
}

function selectPreview() {
  const time = preview.currentTime;
  const path = compact.matches ? 'static/video/tasks-mobile' : 'static/video/tasks-wide';
  preview.poster = path + '.jpg';
  preview.src = path + '.mp4';
  if (time) preview.currentTime = time;
  syncPreviews();
}

selectPreview();
compact.addEventListener('change', selectPreview);
motion.hidden = false;
motion.onclick = () => { paused = !paused; syncPreviews(); };
document.addEventListener('visibilitychange', syncPreviews);
new IntersectionObserver(([entry]) => {
  visible = entry.isIntersecting;
  syncPreviews();
}).observe(document.querySelector('.reel'));

const rollouts = document.querySelector('#rollouts');
if (!reduced.matches && !navigator.connection?.saveData) {
  const startOnView = new IntersectionObserver(([entry]) => {
    if (entry.intersectionRatio < 0.5) return;
    startOnView.disconnect();
    if (rollouts.currentTime === 0) rollouts.play().catch(() => {});
  }, { threshold: 0.5 });
  startOnView.observe(rollouts);
}

for (const link of document.querySelectorAll('[data-video]')) {
  link.onclick = event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    dialog.showModal();
    syncPreviews();
    film.currentTime = Number(link.dataset.video);
    film.play().catch(() => { film.focus(); });
  };
}
dialog.addEventListener('close', () => {
  film.pause();
  syncPreviews();
});
dialog.addEventListener('click', event => {
  if (event.target === dialog) dialog.close();
});

const copy = document.querySelector('#copy');
copy.hidden = false;
copy.onclick = async () => {
  const bib = document.querySelector('#bib');
  try {
    await navigator.clipboard.writeText(bib.textContent);
    copy.textContent = 'Copied';
  } catch {
    const range = document.createRange();
    range.selectNodeContents(bib);
    const selection = getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    copy.textContent = 'Selected for copying';
  }
  setTimeout(() => { copy.textContent = 'Copy BibTeX'; }, 2600);
};
