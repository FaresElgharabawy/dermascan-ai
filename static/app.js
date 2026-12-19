const input    = document.getElementById('file');
const dropzone = document.getElementById('dropzone');
const analyse  = document.getElementById('analyse');
const reset    = document.getElementById('reset');
const statusEl = document.getElementById('status');
const filename = document.getElementById('filename');
const resultEl = document.getElementById('result');
const dzTitle  = dropzone.querySelector('.dz-title');
const dzHint   = dropzone.querySelector('.dz-hint');
const DZ_TITLE = dzTitle.textContent;
const DZ_HINT  = dzHint.textContent;

let chosen = null;

function say(message, kind) {
  statusEl.textContent = message || '';
  statusEl.className = 'status' + (kind ? ' ' + kind : '');
}

function choose(file) {
  if (!file) return;
  if (!file.type.startsWith('image/')) {
    say('That is not an image file. Choose a JPG, PNG or WebP.', 'error');
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    say('That image is larger than 10 MB. Try a smaller one.', 'error');
    return;
  }
  chosen = file;
  filename.textContent = file.name;
  document.getElementById('original').src = URL.createObjectURL(file);
  analyse.disabled = false;
  resultEl.hidden = true;
  dropzone.classList.add('has-file');
  dzTitle.textContent = 'Photo ready to analyse';
  dzHint.textContent = 'Click to choose a different photo';
  say('');
}

input.addEventListener('change', () => choose(input.files[0]));

['dragenter', 'dragover'].forEach((event) =>
  dropzone.addEventListener(event, (e) => {
    e.preventDefault();
    dropzone.classList.add('over');
  })
);

['dragleave', 'drop'].forEach((event) =>
  dropzone.addEventListener(event, (e) => {
    e.preventDefault();
    dropzone.classList.remove('over');
  })
);

dropzone.addEventListener('drop', (e) => {
  if (e.dataTransfer.files && e.dataTransfer.files.length) choose(e.dataTransfer.files[0]);
});

window.addEventListener('paste', (e) => {
  const items = (e.clipboardData || {}).items || [];
  for (const item of items) {
    if (item.type && item.type.startsWith('image/')) {
      choose(item.getAsFile());
      break;
    }
  }
});

analyse.addEventListener('click', async () => {
  if (!chosen) return;
  analyse.disabled = true;
  analyse.classList.add('loading');
  reset.hidden = true;
  say('Reading the image...');

  try {
    const body = new FormData();
    body.append('file', chosen);
    const response = await fetch('/predict', { method: 'POST', body });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || ('Request failed: HTTP ' + response.status));

    const percent = Math.round(data.probability_cancer * 100);
    const badge = document.getElementById('badge');
    badge.textContent = data.is_cancer ? 'cancer' : 'not cancer';
    badge.className = 'badge ' + (data.is_cancer ? 'cancer' : 'benign');

    document.getElementById('score-value').textContent = percent + '%';
    const fill = document.getElementById('bar-fill');
    fill.style.width = Math.max(2, percent) + '%';
    fill.className = data.is_cancer ? 'fill cancer' : 'fill benign';

    document.getElementById('stat-threshold').textContent = data.threshold.toFixed(2);
    document.getElementById('stat-confidence').textContent = (data.confidence * 100).toFixed(0) + '%';
    document.getElementById('stat-model').textContent = data.model.arch + ' · ' + data.model.img_size + 'px';

    document.getElementById('sentence').textContent = data.explanation.sentence;
    const attention = data.explanation.attention;
    document.getElementById('attention').textContent =
      'Region: ' + attention.region +
      (attention.share_in_top_region != null
        ? ' · ' + Math.round(attention.share_in_top_region * 100) + '% of the heat in that area'
        : '');

    if (data.heatmap_png_base64) {
      document.getElementById('heatmap').src = 'data:image/png;base64,' + data.heatmap_png_base64;
    }

    resultEl.hidden = false;
    say('');
    resultEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
  } catch (error) {
    say(error.message, 'error');
  } finally {
    analyse.disabled = false;
    analyse.classList.remove('loading');
    reset.hidden = false;
  }
});

reset.addEventListener('click', () => {
  chosen = null;
  input.value = '';
  filename.textContent = '';
  analyse.disabled = true;
  reset.hidden = true;
  resultEl.hidden = true;
  dropzone.classList.remove('has-file');
  dzTitle.textContent = DZ_TITLE;
  dzHint.textContent = DZ_HINT;
  say('');
  input.click();
});
