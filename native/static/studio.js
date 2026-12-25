'use strict';
const $ = id => document.getElementById(id);
const editor = $('editor'), canvas = $('canvas'), overlay = $('overlay');
const ctx = canvas.getContext('2d', {willReadFrequently: true});
const ink = overlay.getContext('2d');
const viewport = $('viewport'), stage = $('stage');
const local = location.protocol === 'file:';
const app = {file: null, url: null, results: [], index: 0, run: null, ready: false};
const edit = {tool: 'crop', zoom: 1, selection: null, gesture: null, undo: [], redo: [], original: null, token: 0};
const MAX_PIXELS = 12000000;

function notice(message = '', error = false) {
  $('notice').textContent = message;
  $('notice').classList.toggle('error', error);
  $('notice').hidden = !message;
}
function step(n) {
  [1, 2, 3].forEach(i => $('step' + i).classList.toggle('active', i <= n));
}
function theme(dark) {
  document.documentElement.classList.toggle('dark', dark);
  try { localStorage.setItem('molparser-theme', dark ? 'dark' : 'light'); } catch {}
}
let savedTheme;
try { savedTheme = localStorage.getItem('molparser-theme'); } catch {}
theme(savedTheme === 'dark');
$('theme').onclick = () => theme(!document.documentElement.classList.contains('dark'));

let pageZoom = 110;
try {
  const z = parseInt(localStorage.getItem('molparser-page-zoom'), 10);
  if (z >= 70 && z <= 150) pageZoom = z;
} catch {}
function applyPageZoom(z) {
  pageZoom = Math.min(150, Math.max(70, z));
  document.documentElement.style.zoom = (pageZoom / 100).toString();
  if ($('pageZoomVal')) $('pageZoomVal').textContent = pageZoom + '%';
  if ($('pageZoomOut')) $('pageZoomOut').disabled = pageZoom <= 70;
  if ($('pageZoomIn')) $('pageZoomIn').disabled = pageZoom >= 150;
  try { localStorage.setItem('molparser-page-zoom', String(pageZoom)); } catch {}
}
if ($('pageZoomOut')) $('pageZoomOut').onclick = () => applyPageZoom(pageZoom - 10);
if ($('pageZoomIn')) $('pageZoomIn').onclick = () => applyPageZoom(pageZoom + 10);
applyPageZoom(pageZoom);

async function health() {
  if (local) {
    $('service').textContent = 'Local preview';
    $('runHint').textContent = 'Open the running MolParser app to recognize images.';
    return;
  }
  try {
    const r = await fetch('/api/health', {cache: 'no-store', signal: AbortSignal.timeout(5000)});
    if (!r.ok) throw new Error();
    const h = await r.json();
    app.ready = h.status === 'ready';
    app.capabilities = h.capabilities || null;
    if (app.capabilities) {
      const chemistry = app.capabilities.chemistry !== false;
      $('split').disabled = app.capabilities.split === false;
      $('split').checked = $('split').disabled ? false : $('split').checked;
      $('copyChem').hidden = $('copySvg').hidden = !chemistry;
      const formats = app.capabilities.formats;
      if (Array.isArray(formats)) {
        for (const option of $('format').options) option.hidden = option.disabled = !formats.includes(option.value);
        if (!formats.includes($('format').value)) $('format').value = formats[0];
      }
    }
    $('service').classList.toggle('ready', app.ready);
    $('service').replaceChildren(Object.assign(document.createElement('i'), {}), document.createTextNode(app.ready ? 'Model ready · ' + (h.device || 'CPU').toUpperCase() : 'Model unavailable'));
  } catch {
    app.ready = false;
    $('service').classList.remove('ready');
    $('service').replaceChildren(Object.assign(document.createElement('i'), {}), document.createTextNode('Backend offline'));
  }
  updateRun();
  setTimeout(health, 10000);
}
function updateRun() {
  $('convert').disabled = !app.file || !!app.run || !app.ready;
  $('cancelRun').hidden = !app.run;
  $('convert').textContent = app.run ? 'Recognizing…' : 'Recognize structure';
  $('runHint').textContent = app.run ? 'Recognition is running. You can cancel the request.' :
    !app.file ? 'Add an image to begin.' : !app.ready ? 'Start the model to recognize this image.' : 'Ready to recognize the prepared image.';
}
function clearResults() {
  app.results = []; app.index = 0;
  $('resultContent').hidden = true;
  $('resultEmpty').hidden = false;
  $('resultEdit').hidden = true;
  $('resultBadge').textContent = 'Waiting';
  $('resultBadge').classList.remove('valid', 'invalid');
  $('validity').classList.remove('valid', 'invalid');
  $('render').removeAttribute('src');
  $('resultEmpty').querySelector('strong').textContent = 'Your result will appear here';
  $('resultEmpty').querySelector('p').textContent = 'Recognize an image to review the predicted SMILES and 2D structure.';
  step(1);
}
function stopRun() {
  if (app.run) { app.run.abort(); app.run = null; }
  updateRun();
}
$('cancelRun').onclick = () => {
  stopRun(); clearResults(); $('resultBadge').textContent = 'Cancelled'; step(1);
  notice('Request cancelled. The model may finish its current computation in the background.');
};

// Image editor
function snapshot() { return ctx.getImageData(0, 0, canvas.width, canvas.height); }
function restore(data) {
  canvas.width = overlay.width = data.width;
  canvas.height = overlay.height = data.height;
  ctx.putImageData(data, 0, 0);
  edit.selection = null;
  sizeStage(); drawSelection(); historyButtons();
}
function record() {
  edit.undo.push(snapshot());
  // Limit history memory for large images.
  const limit = Math.max(2, Math.min(12, Math.floor(96000000 / (canvas.width * canvas.height * 4))));
  while (edit.undo.length > limit) edit.undo.shift();
  edit.redo = [];
  historyButtons();
}
function historyButtons() {
  $('undo').disabled = edit.undo.length < 2;
  $('redo').disabled = !edit.redo.length;
  $('reset').disabled = !edit.original;
  $('editorInfo').textContent = canvas.width + ' × ' + canvas.height + ' px' + (edit.resized ? ' · Large image resized for editing' : '');
}
function sizeStage() {
  stage.style.width = canvas.width * edit.zoom + 'px';
  stage.style.height = canvas.height * edit.zoom + 'px';
  $('zoomValue').textContent = Math.round(edit.zoom * 100) + '%';
  if (typeof updateBrushPreview === 'function') updateBrushPreview();
}
function fit() {
  edit.zoom = Math.min(2, Math.max(.02, Math.min((viewport.clientWidth - 24) / canvas.width, (viewport.clientHeight - 24) / canvas.height)));
  sizeStage(); viewport.scrollLeft = 0; viewport.scrollTop = 0; drawSelection();
}
function zoomTo(value, clientX, clientY) {
  const before = stage.getBoundingClientRect();
  const vr = viewport.getBoundingClientRect();
  const x = clientX ?? vr.left + vr.width / 2, y = clientY ?? vr.top + vr.height / 2;
  const px = (x - before.left) / edit.zoom, py = (y - before.top) / edit.zoom;
  edit.zoom = Math.min(16, Math.max(.02, value));
  sizeStage();
  const after = stage.getBoundingClientRect();
  viewport.scrollLeft += after.left + px * edit.zoom - x;
  viewport.scrollTop += after.top + py * edit.zoom - y;
  drawSelection();
}
viewport.addEventListener('wheel', e => {
  if (!e.ctrlKey && !e.metaKey) return;
  e.preventDefault();
  const delta = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? viewport.clientHeight : 1);
  zoomTo(edit.zoom * Math.exp(-Math.max(-120, Math.min(120, delta)) * .0025), e.clientX, e.clientY);
}, {passive: false});
$('zoomIn').onclick = () => zoomTo(edit.zoom * 1.25);
$('zoomOut').onclick = () => zoomTo(edit.zoom / 1.25);
$('fit').onclick = fit;

function tool(name) {
  // A crop selection becomes the actual image before painting begins.
  if (name === 'paint' && edit.selection) applyCrop();
  edit.tool = name;
  pickingColor(false);
  $('brushCursor').hidden = true;
  ['crop', 'paint', 'pan'].forEach(t => {
    const b = $('tool' + t[0].toUpperCase() + t.slice(1));
    b.classList.toggle('selected', name === t);
    b.setAttribute('aria-pressed', String(name === t));
  });
  $('paintOptions').hidden = name !== 'paint';
  $('cropOptions').hidden = name !== 'crop';
  overlay.classList.toggle('painting', name === 'paint');
  overlay.style.cursor = name === 'pan' ? 'grab' : 'crosshair';
  drawSelection();
}
['Crop', 'Paint', 'Pan'].forEach(t => $('tool' + t).onclick = () => tool(t.toLowerCase()));
function brushDiameterPx() {
  return Math.max(4, Number($('size').value) * edit.zoom);
}
function updateBrushPreview() {
  const size = Number($('size').value);
  const color = $('color').value;
  const diameter = brushDiameterPx();
  $('sizeValue').textContent = size + ' px';
  const dot = $('sizeDot');
  if (dot) {
    dot.style.width = dot.style.height = diameter + 'px';
    dot.style.background = color;
    dot.style.borderColor = '#000000';
  }
  const cursor = $('brushCursor');
  cursor.style.setProperty('--brush-fill', color);
  cursor.style.background = color;
  cursor.style.width = cursor.style.height = diameter + 'px';
}
function brushColor(color) {
  $('color').value = color;
  $('hexColor').value = color.toUpperCase();
  $('hexColor').setCustomValidity('');
  $('eraser').setAttribute('aria-pressed', String(color.toLowerCase() === '#ffffff'));
  $('eraser').classList.toggle('selected', color.toLowerCase() === '#ffffff');
  updateBrushPreview();
}
$('black').onclick = () => brushColor('#000000');
$('white').onclick = $('eraser').onclick = () => brushColor('#ffffff');
$('color').oninput = () => brushColor($('color').value);
$('hexColor').oninput = () => {
  const value = $('hexColor').value;
  if (/^#[0-9a-f]{6}$/i.test(value)) brushColor(value);
  else $('hexColor').setCustomValidity('Enter a six-digit hex color, such as #336699.');
};
$('hexColor').onblur = () => { if (!$('hexColor').checkValidity()) brushColor($('color').value); };
function pickingColor(active) {
  edit.picking = active;
  $('pickColor').setAttribute('aria-pressed', String(active));
  $('pickColor').classList.toggle('selected', active);
  overlay.classList.toggle('painting', edit.tool === 'paint' && !active);
  if (active) $('brushCursor').hidden = true;
}
$('pickColor').onclick = () => pickingColor(!edit.picking);
$('size').oninput = updateBrushPreview;
function brushCursor(e) {
  const cursor = $('brushCursor');
  if (edit.tool !== 'paint' || edit.picking || spaceDown || edit.gesture?.mode === 'pan') {
    cursor.hidden = true; return;
  }
  const r = overlay.getBoundingClientRect();
  if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) {
    cursor.hidden = true; return;
  }
  const p = point(e);
  const diameter = brushDiameterPx();
  cursor.style.setProperty('--brush-fill', $('color').value);
  cursor.style.background = $('color').value;
  cursor.style.width = cursor.style.height = diameter + 'px';
  cursor.style.left = (p.x * edit.zoom) + 'px';
  cursor.style.top = (p.y * edit.zoom) + 'px';
  cursor.hidden = false;
}
overlay.addEventListener('pointerenter', brushCursor);
overlay.addEventListener('pointerleave', () => $('brushCursor').hidden = true);
overlay.addEventListener('pointermove', brushCursor);
overlay.addEventListener('pointerdown', brushCursor);
updateBrushPreview();
function drawSelection() {
  ink.clearRect(0, 0, overlay.width, overlay.height);
  const s = edit.selection;
  $('applyCrop').disabled = $('clearCrop').disabled = !s || s.w < 1 || s.h < 1;
  if (!s || edit.tool !== 'crop') return;
  ink.fillStyle = 'rgba(15, 26, 40, .48)';
  ink.fillRect(0, 0, canvas.width, s.y);
  ink.fillRect(0, s.y + s.h, canvas.width, canvas.height - s.y - s.h);
  ink.fillRect(0, s.y, s.x, s.h);
  ink.fillRect(s.x + s.w, s.y, canvas.width - s.x - s.w, s.h);
  ink.strokeStyle = '#21a69f'; ink.lineWidth = 2 / edit.zoom;
  ink.strokeRect(s.x, s.y, s.w, s.h);
  const r = 7 / edit.zoom;
  ink.fillStyle = '#fff';
  for (const [x, y] of corners(s)) {
    ink.fillRect(x-r/2, y-r/2, r, r);
    ink.strokeRect(x-r/2, y-r/2, r, r);
  }
}
function corners(s) { return [[s.x,s.y], [s.x+s.w,s.y], [s.x,s.y+s.h], [s.x+s.w,s.y+s.h]]; }
function point(e) {
  const r = overlay.getBoundingClientRect();
  return {x: Math.max(0, Math.min(canvas.width, (e.clientX-r.left)*canvas.width/r.width)),
    y: Math.max(0, Math.min(canvas.height, (e.clientY-r.top)*canvas.height/r.height))};
}
function rectBetween(a, b) {
  return {x: Math.min(a.x,b.x), y: Math.min(a.y,b.y), w: Math.abs(a.x-b.x), h: Math.abs(a.y-b.y)};
}
let spaceDown = false;
overlay.onpointerdown = e => {
  if (edit.gesture || (e.button !== 0 && e.button !== 1)) return;
  if (edit.tool === 'paint' && edit.picking && e.button === 0) {
    const p = point(e);
    const rgb = ctx.getImageData(Math.min(canvas.width-1, Math.floor(p.x)),
      Math.min(canvas.height-1, Math.floor(p.y)), 1, 1).data;
    brushColor('#' + Array.from(rgb.slice(0, 3), n => n.toString(16).padStart(2, '0')).join(''));
    pickingColor(false); brushCursor(e); return;
  }
  e.preventDefault(); overlay.setPointerCapture(e.pointerId);
  const p = point(e);
  const mode = spaceDown || e.button === 1 ? 'pan' : edit.tool;
  const g = edit.gesture = {id: e.pointerId, mode, p, last: p, cx: e.clientX, cy: e.clientY,
    sx: viewport.scrollLeft, sy: viewport.scrollTop};
  if (mode === 'pan') { overlay.style.cursor = 'grabbing'; return; }
  if (mode === 'paint') {
    ctx.strokeStyle = ctx.fillStyle = $('color').value;
    ctx.lineWidth = Number($('size').value); ctx.lineCap = ctx.lineJoin = 'round';
    ctx.beginPath(); ctx.arc(p.x, p.y, ctx.lineWidth/2, 0, Math.PI*2); ctx.fill();
    return;
  }
  const s = edit.selection;
  if (s) {
    const cs = corners(s);
    const hit = cs.findIndex(([x,y]) => Math.hypot(x-p.x,y-p.y) < 12/edit.zoom);
    if (hit >= 0) { g.anchor = {x: cs[3-hit][0], y: cs[3-hit][1]}; return; }
    if (p.x >= s.x && p.x <= s.x+s.w && p.y >= s.y && p.y <= s.y+s.h) {
      g.move = {...s}; return;
    }
  }
  g.anchor = p; edit.selection = rectBetween(p,p); drawSelection();
};
overlay.onpointermove = e => {
  const g = edit.gesture;
  if (!g || g.id !== e.pointerId) return;
  if (g.mode === 'pan') {
    viewport.scrollLeft = g.sx - (e.clientX-g.cx);
    viewport.scrollTop = g.sy - (e.clientY-g.cy); return;
  }
  const p = point(e);
  if (g.mode === 'paint') {
    ctx.beginPath(); ctx.moveTo(g.last.x,g.last.y); ctx.lineTo(p.x,p.y); ctx.stroke(); g.last = p; return;
  }
  if (g.move) {
    edit.selection = {...g.move, x: Math.max(0,Math.min(canvas.width-g.move.w,g.move.x+p.x-g.p.x)),
      y: Math.max(0,Math.min(canvas.height-g.move.h,g.move.y+p.y-g.p.y))};
  } else edit.selection = rectBetween(g.anchor,p);
  drawSelection();
};
function endGesture(e) {
  const g = edit.gesture;
  if (!g || g.id !== e.pointerId) return;
  edit.gesture = null;
  if (g.mode === 'paint') record();
  if (g.mode === 'crop' && edit.selection && (edit.selection.w < 1 || edit.selection.h < 1)) edit.selection = null;
  overlay.style.cursor = edit.tool === 'pan' ? 'grab' : 'crosshair';
  drawSelection();
}
overlay.onpointerup = endGesture;
overlay.onpointercancel = endGesture;
overlay.onlostpointercapture = endGesture;
function applyCrop() {
  const s = edit.selection;
  if (!s || s.w < 1 || s.h < 1) return;
  const x = Math.floor(s.x), y = Math.floor(s.y);
  const w = Math.max(1, Math.min(canvas.width-x, Math.round(s.w)));
  const h = Math.max(1, Math.min(canvas.height-y, Math.round(s.h)));
  const temp = document.createElement('canvas'); temp.width = w; temp.height = h;
  temp.getContext('2d').drawImage(canvas, x,y,w,h,0,0,w,h);
  canvas.width = overlay.width = w; canvas.height = overlay.height = h;
  ctx.drawImage(temp,0,0); edit.selection = null; record(); fit();
}
$('applyCrop').onclick = applyCrop;
$('clearCrop').onclick = () => { edit.selection = null; drawSelection(); };
$('undo').onclick = () => {
  if (edit.undo.length < 2) return;
  edit.redo.push(edit.undo.pop()); restore(edit.undo[edit.undo.length-1]);
};
$('redo').onclick = () => {
  if (!edit.redo.length) return;
  const data = edit.redo.pop(); edit.undo.push(data); restore(data);
};
$('reset').onclick = () => {
  if (!edit.original) return;
  restore(edit.original); record(); fit();
};
document.addEventListener('keydown', e => {
  if (!editor.open) return;
  if (e.code === 'Space' && !/INPUT|BUTTON|SELECT|TEXTAREA/.test(e.target.tagName)) {
    e.preventDefault(); spaceDown = true;
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
    e.preventDefault(); (e.shiftKey ? $('redo') : $('undo')).click();
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') { e.preventDefault(); $('redo').click(); }
});
document.addEventListener('keyup', e => { if (e.code === 'Space') spaceDown = false; });
window.addEventListener('blur', () => { spaceDown = false; });

async function openEditor(file) {
  if (!file || !file.type.startsWith('image/')) { notice('Choose a supported image file.', true); return; }
  const token = ++edit.token;
  const url = URL.createObjectURL(file);
  try {
    const image = new Image(); image.src = url; await image.decode();
    if (token !== edit.token) return;
    const scale = Math.min(1, Math.sqrt(MAX_PIXELS / (image.naturalWidth * image.naturalHeight)),
      8192 / Math.max(image.naturalWidth, image.naturalHeight));
    edit.resized = scale < 1;
    canvas.width = overlay.width = Math.max(1, Math.round(image.naturalWidth * scale));
    canvas.height = overlay.height = Math.max(1, Math.round(image.naturalHeight * scale));
    ctx.fillStyle = '#fff'; ctx.fillRect(0,0,canvas.width,canvas.height);
    ctx.drawImage(image,0,0,canvas.width,canvas.height);
    edit.original = snapshot(); edit.undo = [edit.original]; edit.redo = [];
    edit.selection = null; edit.gesture = null; spaceDown = false;
    tool('crop'); historyButtons();
    if (!editor.open) editor.showModal();
    requestAnimationFrame(fit);
    notice();
  } catch { if (token === edit.token) notice('The image could not be read. Try a PNG or JPG.', true); }
  finally { URL.revokeObjectURL(url); }
}
function closeEditor() { ++edit.token; editor.close(); edit.gesture = null; spaceDown = false; }
$('cancelEdit').onclick = $('closeEditor').onclick = closeEditor;
editor.addEventListener('cancel', () => { ++edit.token; spaceDown = false; });
$('saveEdit').onclick = async () => {
  if (edit.selection) applyCrop();
  $('saveEdit').disabled = true;
  try {
    const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'));
    if (!blob) throw new Error('Could not save the image.');
    if (blob.size > 10 * 1024 * 1024) throw new Error('The prepared PNG exceeds the 10 MB upload limit. Crop it or reduce its size.');
    stopRun();
    if (app.url) URL.revokeObjectURL(app.url);
    app.file = new File([blob], 'prepared-image.png', {type: 'image/png'});
    app.url = URL.createObjectURL(blob);
    $('preview').src = app.url; $('preview').hidden = false; $('dropEmpty').hidden = true;
    if ($('imageBadge')) $('imageBadge').textContent = 'Prepared';
    $('imageInfo').textContent = canvas.width + ' × ' + canvas.height + ' px · ' + (blob.size/1024).toFixed(0) + ' KB';
    $('imageInfo').hidden = false;
    $('editImage').disabled = false; $('replace').hidden = false;
    clearResults(); updateRun(); closeEditor(); notice('Image saved. Ready to recognize.');
  } catch (e) {
    $('editorInfo').textContent = e.message;
  } finally { $('saveEdit').disabled = false; }
};
$('editImage').onclick = $('editResult').onclick = () => { if (app.file) openEditor(app.file); };
if ($('pasteImage')) {
  $('pasteImage').onclick = async () => {
    try {
      if (!navigator.clipboard?.read) {
        notice('Click the page and press Ctrl + V to paste an image.', true);
        return;
      }
      const items = await navigator.clipboard.read();
      for (const item of items) {
        const type = item.types.find(t => t.startsWith('image/'));
        if (type) {
          const blob = await item.getType(type);
          openEditor(new File([blob], 'pasted-image.' + (type.split('/')[1] || 'png'), {type}));
          return;
        }
      }
      notice('No image found in clipboard. Copy an image first.', true);
    } catch {
      notice('Clipboard read was blocked. Press Ctrl + V to paste an image.', true);
    }
  };
}
$('drop').onclick = () => $('file').click();
$('drop').onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $('file').click(); } };
$('replace').onclick = () => $('file').click();
$('file').onchange = e => { const f = e.target.files[0]; e.target.value = ''; if (f) openEditor(f); };
window.addEventListener('paste', e => {
  if (editor.open) return;
  const f = [...(e.clipboardData?.files || [])].find(f => f.type.startsWith('image/'));
  if (f) { e.preventDefault(); openEditor(f); }
});
window.addEventListener('dragover', e => {
  if (e.dataTransfer?.types.includes('Files')) { e.preventDefault(); if (!editor.open) $('drop').classList.add('dragging'); }
});
window.addEventListener('dragleave', e => { if (!e.relatedTarget) $('drop').classList.remove('dragging'); });
window.addEventListener('drop', e => {
  if (!e.dataTransfer?.types.includes('Files')) return;
  e.preventDefault(); $('drop').classList.remove('dragging');
  if (!editor.open) openEditor(e.dataTransfer.files[0]);
});
document.querySelectorAll('[data-sample]').forEach(b => b.onclick = async () => {
  try {
    const name = b.dataset.sample;
    if (local && typeof localSamples !== 'undefined' && localSamples[name]) {
      const bytes = Uint8Array.from(atob(localSamples[name]), c => c.charCodeAt(0));
      await openEditor(new File([bytes], name + '.png', {type: 'image/png'}));
      return;
    }
    const r = await fetch(name + '.png');
    if (!r.ok) throw new Error();
    await openEditor(new File([await r.blob()], name + '.png', {type: 'image/png'}));
  } catch { notice('Could not load the sample image.', true); }
});

function current() { return app.results[app.index]; }
function displayResult() {
  const r = current();
  if (!r) return;
  const smiles = r.smiles || '';
  $('smiles').value = smiles || 'No structure recognized. Edit the image and try again.';
  $('rawDetails').hidden = !r.extension;
  $('rawOutput').value = r.raw_output || (r.extension ? smiles + '<sep>' + r.extension : smiles);
  $('formula').textContent = r.formula || '—';
  $('confidence').textContent = typeof r.confidence === 'number' ? (r.confidence * 100).toFixed(1) + '%' : '—';
  $('weight').textContent = typeof r.molecular_weight === 'number' ? r.molecular_weight.toFixed(2) + ' g/mol' : '—';
  const unvalidated = r.validation === 'unavailable';
  const vEl = $('validity');
  vEl.textContent = unvalidated ? 'Unvalidated' : r.valid ? 'Valid' : 'Needs review';
  vEl.classList.toggle('valid', !unvalidated && !!r.valid);
  vEl.classList.toggle('invalid', !unvalidated && !r.valid);
  const rb = $('resultBadge');
  rb.textContent = r.complete === false ? 'Incomplete' : unvalidated ? 'Recognized' : r.valid ? 'Complete' : 'Review needed';
  rb.classList.toggle('valid', r.complete !== false && !unvalidated && !!r.valid);
  rb.classList.toggle('invalid', r.complete === false || (!unvalidated && !r.valid));
  ['copy', 'copyChem', 'copySvg', 'download'].forEach(id => $(id).disabled = !smiles);
  const img = $('render'), msg = $('renderMessage');
  img.hidden = true; msg.hidden = false; msg.textContent = smiles ? 'Loading structure preview…' : 'No structure to render';
  img.onload = () => { img.hidden = false; msg.hidden = true; };
  img.onerror = () => { img.hidden = true; msg.hidden = false; msg.textContent = 'Preview unavailable. Review the SMILES or edit the image.'; };
  if (app.capabilities?.chemistry === false) {
    img.removeAttribute('src'); msg.textContent = '2D rendering is unavailable in the native core.';
  } else if (smiles) img.src = '/api/render/structure.svg?smiles=' + encodeURIComponent(smiles);
  else img.removeAttribute('src');
}
$('partSelect').onchange = e => { app.index = Number(e.target.value); displayResult(); };
$('convert').onclick = async () => {
  if (!app.file || !app.ready || app.run) return;
  const controller = new AbortController();
  app.run = controller;
  clearResults(); step(2); updateRun();
  $('resultBadge').textContent = 'Recognizing';
  $('resultEmpty').querySelector('strong').textContent = 'Recognizing structure';
  $('resultEmpty').querySelector('p').textContent = 'The model is processing your image.';
  notice();
  const start = performance.now();
  try {
    const form = new FormData(); form.append('file', app.file);
    const response = await fetch('/api/predict?fast=1&clean=' + $('clean').checked + '&split=' + $('split').checked,
      {method: 'POST', body: form, signal: controller.signal});
    const data = await response.json();
    if (!response.ok || data.error) throw new Error(data.error || 'Recognition failed (' + response.status + ').');
    if (app.run !== controller) return;
    app.results = Array.isArray(data.results) && data.results.length ? data.results : [data];
    app.index = 0;
    $('partSelect').replaceChildren(...app.results.map((_, i) => {
      const o = document.createElement('option'); o.value = i; o.textContent = 'Structure ' + (i+1); return o;
    }));
    $('partWrap').hidden = app.results.length < 2;
    $('resultEmpty').hidden = true; $('resultContent').hidden = false; $('resultEdit').hidden = false;
    const elapsed = ((performance.now() - start) / 1000).toFixed(1);
    $('timing').textContent = 'Completed in ' + elapsed + ' s' +
      (app.results.length > 1 ? ' · ' + app.results.length + ' structures' : '') +
      (data.errors?.length ? ' · ' + data.errors.length + ' part(s) failed' : '');
    step(3); displayResult();
  } catch (e) {
    if (app.run !== controller) return;
    $('resultBadge').textContent = 'Failed';
    $('resultEdit').hidden = false;
    notice(e.name === 'AbortError' ? 'Request cancelled.' : 'Recognition failed. ' + e.message + ' You can edit the image or retry.', true);
  } finally {
    if (app.run === controller) {
      app.run = null; updateRun();
      $('resultEmpty').querySelector('strong').textContent = 'Your result will appear here';
      $('resultEmpty').querySelector('p').textContent = 'Recognize an image to review the predicted SMILES and 2D structure.';
    }
  }
};
function fallbackCopyText(value) {
  const ta = document.createElement('textarea');
  ta.value = value;
  ta.setAttribute('readonly', '');
  ta.style.cssText = 'position:fixed;left:-9999px;top:0;opacity:0';
  document.body.append(ta);
  ta.select();
  ta.setSelectionRange(0, value.length);
  let ok = false;
  try { ok = document.execCommand('copy'); } catch {}
  ta.remove();
  return ok;
}
async function copyText(value, label) {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(value);
      notice(label + ' copied.');
      return;
    }
  } catch {}
  if (fallbackCopyText(value)) {
    notice(label + ' copied.');
    return;
  }
  try {
    const r = await fetch('/api/clipboard', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text: value})});
    const data = await r.json();
    if (r.ok && data.ok) { notice(label + ' copied.'); return; }
  } catch {}
  notice('Clipboard access is unavailable in this browser.', true);
}
$('copy').onclick = () => { if (current()?.smiles) copyText(current().smiles, 'SMILES'); };
$('copyChem').onclick = async () => {
  if (!current()?.smiles) return;
  try {
    const r = await fetch('/api/clipboard', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({smiles: current().smiles, name: current().formula || ''})});
    const data = await r.json();
    if (!r.ok || !data.ok) throw new Error(data.error || data.detail || 'Clipboard request failed.');
    notice('Structure copied. Paste it into ChemDraw.');
  } catch (e) { notice('Could not copy structure. ' + e.message, true); }
};
$('copySvg').onclick = async () => {
  if (!current()?.smiles) return;
  let svgText = '';
  try {
    const r = await fetch('/api/render/structure.svg?smiles=' + encodeURIComponent(current().smiles));
    if (!r.ok) throw new Error();
    svgText = await r.text();
  } catch { notice('Could not retrieve the SVG preview.', true); return; }
  await copyText(svgText, 'SVG');
};
$('download').onclick = async () => {
  if (!current()?.smiles) return;
  const format = $('format').value;
  $('download').disabled = true;
  try {
    const r = await fetch('/api/export?smiles=' + encodeURIComponent(current().smiles) + '&format=' + encodeURIComponent(format));
    if (!r.ok) {
      const message = await r.text();
      let detail = message;
      try { detail = JSON.parse(message).error || message; } catch {}
      throw new Error(detail || 'Export failed.');
    }
    const url = URL.createObjectURL(await r.blob());
    const a = document.createElement('a');
    a.href = url; a.download = 'molecule.' + ({smiles: 'smi', inchikey: 'txt'}[format] || format);
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  } catch (e) { notice('Download failed. ' + e.message, true); }
  finally { $('download').disabled = false; }
};
health();
