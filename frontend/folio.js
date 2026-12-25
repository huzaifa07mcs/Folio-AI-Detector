'use strict';

const $ = (id) => document.getElementById(id);
const area = $('text');
const run = $('analyze');
let selected = null,
  busy = false,
  ready = false,
  stats;
let minimum = 32, languages = {};
const percent = (p) => (100 * p).toFixed(1) + '%';
const score = (p) => (p > 0.999 ? '>99.9%' : p < 0.001 ? '<0.1%' : percent(p));
document.querySelector('.skip').onclick = (event) => {
  event.preventDefault();
  $('main').focus();
};

// Original example, analyzed by the same endpoint as user input.
const sample = `At eight on Saturday morning, somebody left a blue bicycle outside the library with a cardboard sign tied to the handlebars. The sign said, “Take me for a ride, but bring me back before lunch.” By nine the bike was gone.

I was working the front desk that day. Three people came in to ask about the bicycle, including a woman who wanted to know whether she could reserve it for next week. I told her I had no idea who owned it. She left her phone number anyway.

A few minutes before noon, a boy in a yellow raincoat wheeled the bike back to the steps. He had fixed the bell and put a small bunch of daffodils in the basket. When I locked up that evening, the flowers were still there.`;

function setTheme(dark) {
  document.documentElement.classList.toggle('dark', dark);
  $('theme').setAttribute('aria-pressed', String(dark));
  $('theme').title = dark ? 'Use light mode' : 'Use dark mode';
  try {
    localStorage.theme = dark ? 'dark' : '';
  } catch {
    /* Storage can be blocked. */
  }
}
try {
  setTheme(localStorage.theme === 'dark');
} catch {
  setTheme(false);
}
$('theme').onclick = () => setTheme(!document.documentElement.classList.contains('dark'));

function expand(on) {
  document.body.classList.toggle('expanded', on);
  const button = $('expand');
  button.setAttribute('aria-pressed', String(on));
  button.title = on ? 'Exit expanded view (Esc)' : 'Expand workspace';
  button.setAttribute('aria-label', button.title);
  button.querySelector('use').setAttribute('href', on ? '#i-collapse' : '#i-expand');
  window.scrollTo(0, 0);
}
$('expand').onclick = () => expand(!document.body.classList.contains('expanded'));
$('explain').onclick = () => $('help').showModal();
$('help').querySelector('a').onclick = () => $('help').close();
document.addEventListener('keydown', (event) => {
  if ($('help').open || $('detector-view').hidden) return;
  if (event.key === 'Escape' && document.body.classList.contains('expanded')) expand(false);
  if (event.key === 'Enter' && (event.ctrlKey || event.metaKey) && !event.isComposing) {
    event.preventDefault();
    run.click();
  }
});

function reset() {
  $('detected').textContent = 'English';
  $('answer').hidden = true;
  $('answer').replaceChildren();
  $('empty').hidden = false;
  $('error').textContent = '';
  $('hint').textContent = '';
}

function updateEditor() {
  const text = area.value.trim();
  const required = minimum;
  const words = text ? text.split(/\s+/).length : 0;
  area.hidden = Boolean(selected);
  $('attached').hidden = !selected;
  $('actions').hidden = Boolean(selected || area.value);
  $('clear').disabled = busy || !(selected || area.value);
  $('words').textContent = selected
    ? 'File selected'
    : words.toLocaleString() + (words === 1 ? ' word' : ' words');
  $('chars').textContent = selected
    ? $('filesize').textContent
    : area.value.length.toLocaleString() + (area.value.length === 1 ? ' character' : ' characters');
  $('hint').textContent =
    !selected && words && words < required
      ? 'Add ' +
        (required - words) +
        (words + 1 === required ? ' more word' : ' more words') +
        ' for a full analysis.'
      : '';
  run.disabled = busy || !ready;
  $('empty').classList.toggle('scanning', busy);
  $('empty-title').textContent = busy ? 'Checking your writing…' : 'Your score will appear here';
  $('empty-message').textContent = busy ? 'Analyzing patterns on your device.' :
    'Use at least 32 words of English prose.';
}

function choose(file) {
  if (busy) return;
  selected = file;
  $('filename').textContent = file ? file.name : '';
  $('filesize').textContent = file ? Math.ceil(file.size / 1024).toLocaleString() + ' KB' : '';
  $('file').value = '';
  reset();
  updateEditor();
}
$('clear').onclick = () => {
  area.value = '';
  choose(null);
  area.focus();
};
$('remove').onclick = () => {
  choose(null);
  area.focus();
};
$('sample').onclick = () => {
  area.value = sample;
  choose(null);
  area.scrollTop = 0;
  area.focus();
};
$('paste').onclick = async () => {
  try {
    const text = await navigator.clipboard.readText();
    if (busy || selected || area.value) return;
    if (text.length > area.maxLength) throw new Error('long');
    if (!text.trim()) throw new Error('empty');
    area.value = text;
    choose(null);
    area.scrollTop = 0;
  } catch (err) {
    $('error').textContent =
      err.message === 'long'
        ? 'Use up to 50,000 characters.'
        : err.message === 'empty'
          ? 'Your clipboard contains no text.'
          : 'Paste directly into the editor using Ctrl+V or Command+V.';
  }
  area.focus();
};
area.oninput = () => {
  reset();
  updateEditor();
};
area.onpaste = (event) => {
  const length =
    event.clipboardData.getData('text').length +
    area.value.length -
    (area.selectionEnd - area.selectionStart);
  if (length > area.maxLength) {
    event.preventDefault();
    $('error').textContent = 'Use up to 50,000 characters.';
  }
};

function acceptFiles(files) {
  if (busy || !files.length) return;
  const file = files[0];
  if (
    files.length !== 1 ||
    !/\.(txt|docx|pdf)$/i.test(file.name) ||
    file.size > 2097152 ||
    !file.size
  ) {
    $('error').textContent = 'Choose one nonempty TXT, PDF or DOCX file up to 2 MiB.';
    return;
  }
  choose(file);
}
$('upload').onclick = () => $('file').click();
$('file').onchange = () => acceptFiles($('file').files);
for (const eventName of ['dragover', 'drop']) {
  document.addEventListener(eventName, (event) => {
    if (!event.dataTransfer.types.includes('Files')) return;
    event.preventDefault();
    const over = !busy && $('entry').contains(event.target);
    $('drop').hidden = !over || eventName === 'drop';
    if (over && eventName === 'drop') acceptFiles(event.dataTransfer.files);
  });
}
$('entry').ondragleave = (event) => {
  if (!$('entry').contains(event.relatedTarget)) $('drop').hidden = true;
};

async function api(path, options = {}) {
  const response = await fetch('/api/v1/' + path, options);
  const data = await response.json();
  if (!response.ok) throw Error(data.detail || 'Request failed.');
  return data;
}
const json = (body) => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
});

// Keep all dynamic strings, including API messages, out of HTML markup.
function node(tag, value, parent, cls) {
  const n = document.createElement(tag);
  n.textContent = value;
  if (cls) n.className = cls;
  parent.append(n);
  return n;
}
function display(r) {
  $('detected').textContent = languages[r.language] || 'English';
  const out = $('answer');
  out.replaceChildren();
  out.hidden = false;
  $('empty').hidden = true;
  if (!Number.isFinite(r.ai_likelihood)) {
    node('h2', 'Unable to score', out);
    node('p', r.warnings[0], out);
  } else {
    const value = r.ai_likelihood;
    const dial = node('div', '', out, 'dial');
    const ns = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('viewBox', '0 0 200 200');
    svg.setAttribute('aria-hidden', 'true');
    for (const stroke of ['track', 'fill']) {
      const circle = document.createElementNS(ns, 'circle');
      for (const [k,v] of Object.entries({cx:100,cy:100,r:89,pathLength:100,class:stroke}))
        circle.setAttribute(k,v);
      if (stroke === 'fill') circle.setAttribute('stroke-dasharray', (value*100)+' 100');
      svg.append(circle);
    }
    dial.append(svg);
    node('strong', score(value), dial, 'reading');
    node('h2', 'AI writing score', out);
    node('small', r.words.toLocaleString() + (r.language === 'zh' ? ' units checked' : ' words checked'), out);
    node('p', !selected && area.value === sample
      ? 'This sample was written by AI. Even a low score can miss AI writing.'
      : r.warnings[0] || 'This score cannot prove authorship. Folio can miss AI writing, especially in research papers.', out);
  }
  if (innerWidth <= 820 && !$('detector-view').hidden) {
    out.focus({preventScroll:true});
    $('result').scrollIntoView({block:'nearest'});
  }
}

run.onclick = async () => {
  if (run.disabled) return;
  if (!selected && !area.value.trim()) {
    $('error').textContent = 'Paste some text, upload a file or try the sample first.';
    area.focus();
    return;
  }
  const controls = ['paste', 'upload', 'text', 'remove', 'sample', 'file'].map($);
  busy = true;
  reset();
  updateEditor();
  controls.forEach((control) => (control.disabled = true));
  run.querySelector('span').textContent = 'Analyzing…';
  run.setAttribute('aria-busy', 'true');
  try {
    if (selected) {
      const form = new FormData();
      form.append('file', selected);
      display(await api('analyze-file', { method: 'POST', body: form }));
    } else display(await api('analyze', json({ text: area.value })));
  } catch (err) {
    $('error').textContent =
      err.message === 'Failed to fetch'
        ? 'Local service unavailable. Restart START.bat.'
        : err.message;
  } finally {
    busy = false;
    run.querySelector('span').textContent = 'Check for AI';
    run.removeAttribute('aria-busy');
    controls.forEach((control) => (control.disabled = false));
    updateEditor();
  }
};

const pages = {
  method: '<h1>How it works</h1><p>The public beta accepts English prose. Paste at least 32 words or upload a text-based PDF, DOCX or UTF-8 TXT file up to 2 MiB. PDFs can have up to 40 pages. The text limit is 50,000 characters.</p><h2>One score for the document</h2><p>Folio detects the language automatically. For English, it combines word pairs and punctuation patterns across subjects. All subjects use the same scoring rule. This is a similarity estimate. It cannot locate individual edits or verify who wrote the document.</p>',
  privacy: '<h1>Privacy</h1><p>Folio processes your writing on this computer through a local service. It does not save text history, send files to a cloud model or use your submissions for training.</p><p>Clear removes the current input and result. The browser stores your theme preference locally.</p>',
  faq: '<h1>Frequently asked questions</h1><h2>Can a score prove AI use?</h2><p>No. Human writing can be flagged and AI writing can be missed. Avoid using one score to make decisions about a person.</p><h2>Can I check a research paper?</h2><p>Yes. Use continuous prose. Equations, lists, source code and highly specialized language can make the estimate less reliable.</p><h2>Why is there no score?</h2><p>Short, highly repetitive or unsupported-language passages are outside the supported range. Scanned files need text extraction first.</p><h2>What shortcuts are available?</h2><p>Use Ctrl + Enter to check your text and Escape to exit the expanded editor.</p>',
  performance: '<h1>Accuracy and limits</h1><p>Folio uses a 90% cutoff for this benchmark. A flag means the score reached that cutoff. The test uses English human passages and AI texts generated from summaries of human writing. The app may perform differently on other sources.</p>',
};

async function route() {
  if ($('help').open) $('help').close();
  if (document.body.classList.contains('expanded')) expand(false);
  const key = location.hash.slice(1);
  const page = $('page');
  const show = Object.hasOwn(pages,key);
  $('detector-view').hidden = show;
  page.hidden = !show;
  document.querySelectorAll('nav a').forEach(a => {
    const active = a.hash === '#' + (show ? key : 'detector');
    a.classList.toggle('current',active);
    if (active) a.setAttribute('aria-current','page');
    else a.removeAttribute('aria-current');
  });
  window.scrollTo(0,0);
  if (!show) return;
  page.innerHTML = pages[key];
  if (key === 'performance') {
    try {
      stats = stats || (await api('model-metrics'));
      if (location.hash !== '#performance' || page.querySelector('table')) return;
      const table = node('table','',node('div','',page,'scroll'));
      const head = node('tr','',table);
      for (const title of ['Source','AI flagged','Human flagged']) node('th',title,head);
      for (const [source,r] of Object.entries(stats.test)) {
        const row = node('tr','',table);
        for (const value of [source,r.detected+' / '+r.pairs,r.false_flags+' / '+r.pairs]) node('td',value,row);
      }
      node('p','The benchmark supplies English directly and skips the app’s language and repetition checks. Never use the score alone to judge a writer.',page);
    } catch { node('p','Test results unavailable.',page); }
  }
  const back = node('a','Back to detector',page,'primary');
  back.href = '#detector';
}
window.onhashchange = route;
route();
updateEditor();
api('model-info').then(info => {
  ready = true;
  minimum = info.minimum;
  languages = info.languages;
  $('health').textContent = 'On device';
  $('health').className = 'ready';
  $('version').textContent = 'v'+info.version;
  updateEditor();
}).catch(() => {
  $('health').textContent = 'Unavailable';
  $('error').textContent = 'Model unavailable. Check the local files and restart Folio.';
});
