// SPDX-License-Identifier: GPL-3.0-or-later
// node --test scripts/tests/test_webui_presets.cjs
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../../ps5/webui/src/js/14b-make-preset.js'), 'utf8');
const parts = [
  { part: 'text encoder', path: 'text_encoders/Qwen3-8B-Q8_0.gguf' },
  { part: 'text encoder', path: 'text_encoders/Qwen3.5-9B-Q4_K_M.gguf' },
  { part: 'tokenizer', path: 'tokenizers/qwen3.5-tokenizer.json' },
  { part: 'VAE', path: 'vae/flux2-vae.safetensors' }
];

function draft(file, installed = [], files = parts) {
  let result;
  const context = {
    APP: '/app', st: { mdl: { models: installed } },
    baseName: name => path.basename(name), trim: x => x.trim(), titleOf: m => m.id,
    req(method, url, body, done) {
      assert.equal(method, 'GET');
      if (url === '/app/models/files') return done(200, { files });
      const src = installed.find(m => url === '/app/presets/' + m.id);
      assert.ok(src);
      done(200, { text: src.text });
    }
  };
  vm.runInNewContext(source, context);
  context.openNew = (model, value) => { result = value; };
  context.makePreset({ kind: 'file', part: 'diffusion model', family: 'MOSS-Image', ...file });
  return result;
}

const fast = { kind: 'preset', family: 'MOSS-Image', id: 'fast', model_path: 'fast.gguf',
  text: '# defaults: steps=4 cfg=1 width=1024 height=1024\n--diffusion-model\nfast.gguf\n--llm\ncustom.gguf\n' };

test('a full MOSS file cannot inherit a different four-step preset', () => {
  for (const stored_type of ['BF16', 'F16']) {
    const { text, notes } = draft({ id: 'portrait.safetensors', stored_type }, [fast]);
    assert.match(text, /steps=20 cfg=3 width=512 height=512/);
    assert.ok(text.includes('--llm\n' + parts[1].path + '\n--tokenizer\n' + parts[2].path + '\n--vae\n' + parts[3].path));
    assert.match(text, /--params-backend\ndisk\n/);
    assert.doesNotMatch(text, /--type|custom\.gguf|Qwen3-8B/);
    assert.ok(notes.some(n => /memory/i.test(n.text)));
  }
});

test('the MOSS draft preserves distillation and reports a missing tokenizer', () => {
  const { text, notes } = draft({ id: 'moss-4step.gguf', stored_type: 'Q4_0' }, [], parts.filter(p => p.part !== 'tokenizer'));
  assert.match(text, /steps=4 cfg=1 width=1024 height=1024/);
  assert.doesNotMatch(text, /--params-backend/);
  assert.ok(notes.some(n => n.bad && /tokenizer/.test(n.text)));
});

test('the same MOSS file may reuse its own settings, other families keep their usual drafts', () => {
  const id = 'portrait.safetensors';
  const exact = { ...fast, id: 'own', model_path: id, text: '# defaults: steps=25 cfg=2.5 width=416 height=608\n--diffusion-model\n' + id + '\n--params-backend\ndisk\n' };
  const { text } = draft({ id, stored_type: 'BF16' }, [fast, exact]);
  assert.match(text, /steps=25 cfg=2.5 width=416 height=608/);
  assert.equal((text.match(/--params-backend/g) || []).length, 1);
  const family = 'FLUX.2 Klein 9B';
  const klein = draft({ id: 'klein.safetensors', family, stored_type: 'BF16' }, [{ ...fast, family }]);
  assert.match(klein.text, /--llm\ncustom\.gguf/);
  assert.doesNotMatch(klein.text, /--params-backend/);
});

test('show complete, partial and legacy package status for each preset', () => {
  const ui = {}, defaults = { steps: 4 };
  const models = path.join(__dirname, '../../ps5/webui/src/js/13-models.js');
  vm.runInNewContext(fs.readFileSync(models, 'utf8'), ui);
  assert.equal(ui.packageLabel({ packaged: true, all_packaged: true }), 'PKG');
  assert.equal(ui.packageLabel({ packaged: true, all_packaged: false }), 'Partial PKG');
  assert.equal(ui.packageLabel({ packaged: false, all_packaged: false }), '');
  assert.equal(ui.packageLabel({ packaged: true }), 'PKG');
  assert.equal(ui.packageLabel({}), '');
  assert.equal(ui.presetMeta({ packaged: true, all_packaged: false, defaults }), 'Partial PKG · 4 steps');
  assert.equal(ui.presetMeta({ packaged: false, defaults }), '4 steps');
  assert.equal(ui.presetMeta({}), 'No settings of its own');
});
