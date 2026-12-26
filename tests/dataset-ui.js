const assert = require('node:assert/strict');
const { JSDOM } = require('jsdom');
const fs = require('node:fs');
const path = require('node:path');
const base = 'http://127.0.0.1:' + process.argv[2];
const read = name => fs.readFileSync(path.join(__dirname, '../web', name), 'utf8');
const dom = new JSDOM(read('index.html'), { url: base, runScripts: 'outside-only', pretendToBeVisual: true });
const w = dom.window;
const style = w.document.createElement('style');
style.textContent = read('style.css');
w.document.head.append(style);
const $ = s => w.document.querySelector(s);
w.fetch = (url, opt) => fetch(new URL(url, base), opt);
w.HTMLCanvasElement.prototype.getContext = () => ({});
w.eval(read('app.js'));
async function waitFor(test) {
  for (let i = 0; i < 1200; ++i) {
    if (test()) return;
    if ($('#fsList').textContent.startsWith('读取失败')) throw Error($('#fsList').textContent);
    await new Promise(r => setTimeout(r, 100));
  }
  throw Error($('#fsTip').textContent);
}
(async () => {
  await waitFor(() => $('#fsList .fs-dir'));
  assert($('#app').classList.contains('hidden'));
  assert(!$('#fsModal').classList.contains('hidden'));
  assert(w.getComputedStyle($('#app')).display === 'none');
  const roots = process.argv.slice(3);
  for (const root of roots) {
    if (w.__studio.S.root) $('#btnDatasets').click();
    await waitFor(() => !$('#fsOpen').disabled);
    const folder = Array.from(w.document.querySelectorAll('#fsList .fs-name')).find(n => n.textContent === path.basename(root));
    if (folder) {
      folder.click();
      await waitFor(() => !$('#fsOpen').disabled);
    } else $('#fsPath').value = path.resolve(root);
    $('#fsOpen').click();
    await waitFor(() => !$('#fsOpen').disabled);
    assert($('#fsModal').classList.contains('hidden'), $('#fsTip').textContent);
    const s = w.__studio.S;
    assert.equal(s.root, path.resolve(root));
    assert.equal(w.document.querySelectorAll('#classList .cls-item').length, s.classes.length + 1);
    assert($('#grid .card'));
    assert(!$('#flagList'));
    assert(!$('.sidebar').textContent.includes('数据质量'));
    assert($('#opList'));
    assert.equal(Number($('#excludedCount').textContent), s.stats.excluded_images);
    assert($('.sidebar #showExcluded'));
    assert.equal(w.getComputedStyle($('#app')).display, 'flex');
    assert.equal(w.getComputedStyle($('#fsModal')).display, 'none');
    console.log(s.format, s.classes.length, s.total, s.classes[0]?.name);
  }
  $('#btnDatasets').click();
  await waitFor(() => !$('#fsOpen').disabled);
  $('#fsPath').value = path.join(__dirname, 'missing-dataset');
  $('#fsOpen').click();
  await waitFor(() => $('#fsTip').classList.contains('bad'));
  $('#fsCancel').click();
  assert.equal((await (await fetch(base+'/api/state')).json()).root, w.__studio.S.root);
  console.log('PASS');
})().catch(e => { console.error(e); process.exitCode = 1; }).finally(() => w.close());
