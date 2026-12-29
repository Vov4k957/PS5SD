// SPDX-License-Identifier: GPL-3.0-or-later
// node --test scripts/tests/test_webui_fit.cjs
// Run the actual UI fragment with a manual clock and out-of-order replies.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function page() {
  const hint = {};
  const st = { mdl: { loaded: 'klein' }, mode: 'image', refPreset: 'flux2' };
  const encodes = [];
  const pending = [], timers = new Map();
  let next = 0;
  const context = {
    st,
    $: id => id === 'fit-hint' ? hint : { checked: id === 'init-ref' && st.reference !== false,
      addEventListener() {}, appendChild() {} },
    document: {
      addEventListener() {},
      createElement(tag) {
        if (tag !== 'canvas') return {};
        return {
          getContext() { return { drawImage() {} }; },
          toDataURL() {
            encodes.push([this.width, this.height]);
            return this.width + 'x' + this.height;
          }
        };
      }
    },
    show: (id, visible) => { assert.equal(id, 'fit-hint'); hint.visible = visible; },
    text: (el, msg) => { el.message = msg; },
    getForm: () => ({ w: 512, h: 512, hr: { on: false } }),
    loraBody: () => [],
    req: (method, url, body, callback) => {
      assert.equal(method, 'POST');
      assert.equal(url, '/ps5sd/v1/app/fit');
      pending.push({ body: JSON.parse(JSON.stringify(body)), reply: callback });
    },
    setTimeout: fn => { timers.set(++next, fn); return next; },
    clearTimeout: id => timers.delete(id)
  };
  const source = path.join(__dirname, '../../ps5/webui/src/js');
  for (const file of ['09c-memory-fit.js', '19-image-to-image-and-inpainting.js'])
    vm.runInNewContext(fs.readFileSync(path.join(source, file), 'utf8'), context);
  function flush() {
    assert.equal(timers.size, 1);
    const [fn] = timers.values();
    timers.clear();
    fn();
  }
  return { st, pending, hint, schedule: context.scheduleFit, flush, encodes, context };
}

test('debounce sends dimensions and reference counts without images', () => {
  const { st, pending, schedule, flush } = page();
  schedule();
  st.mode = 'edit';
  st.init = { canvas: { width: 320, height: 192 } };
  st.init2 = { canvas: { width: 256, height: 256 } };
  schedule();
  flush();
  assert.equal(pending.length, 1);
  assert.deepEqual(pending[0].body,
    { width: 512, height: 512, reference_count: 2, reference_pixels: 192 * 192 + 256 * 256 });
});

test('Klein estimates cropped and scaled references without encoding an unused init PNG', () => {
  const { st, context, encodes } = page();
  st.mode = 'edit';
  st.init = { canvas: { width: 1600, height: 1000 } };
  st.init2 = { canvas: { width: 300, height: 1200 } };
  const fit = context.fitBody();
  assert.equal(fit.reference_pixels, 768 * 768 + 192 * 768);
  assert.equal(encodes.length, 0);
  const req = context.initRequest(context.getForm());
  assert.equal(req.refArgs, 'resize_before_vae=false');
  assert.equal(req.box.x, 300);
  assert.deepEqual(Array.from(req.refs), ['768x768', '192x768']);
  assert.deepEqual(encodes, [[768, 768], [192, 768]]);
  assert.equal(req.init, null);
});

test('one small Klein reference stays small, even for a larger output', () => {
  const { st, context, encodes } = page();
  st.mode = 'edit';
  st.init = { canvas: { width: 300, height: 200 } };
  const req = context.initRequest(context.getForm());
  assert.deepEqual(encodes, [[200, 200]]);
  assert.equal(req.w, 512);
  assert.equal(req.h, 512);
  assert.equal(context.fitBody().reference_pixels, 200 * 200);
});

test('ordinary references and img2img keep their existing dimensions', () => {
  const { st, context, encodes } = page();
  st.mode = 'edit';
  st.refPreset = 'qwen';
  st.init = { canvas: { width: 300, height: 200 } };
  st.init2 = { canvas: { width: 300, height: 1200 } };
  const req = context.initRequest(context.getForm());
  assert.equal(req.refArgs, '');
  assert.deepEqual(Array.from(req.refs), ['512x512', '256x1024']);
  assert.equal(context.fitBody().reference_pixels, 512 * 512 + 256 * 1024);
  st.reference = false;
  const ordinary = context.initRequest(context.getForm());
  assert.equal(ordinary.init, '512x512');
  assert.equal(ordinary.refs, null);
  assert.equal(context.fitBody().init_image, true);
  assert.deepEqual(encodes, [[512, 512], [256, 1024], [512, 512]]);
});

test('late photo estimate cannot overwrite a newer text verdict', () => {
  const { st, pending, schedule, flush, hint } = page();
  st.mode = 'edit';
  st.init = { canvas: { width: 320, height: 192 } };
  schedule();
  flush();
  st.mode = 'image';
  schedule();
  flush();
  pending[1].reply(200, { verdict: 'tight', message: 'text' });
  assert.equal(hint.message, 'text');
  pending[0].reply(200, { verdict: 'tight', message: 'stale photo' });
  assert.equal(hint.message, 'text');
});

test('a change invalidates pending checks before the debounce timer fires', () => {
  const { st, pending, schedule, flush, hint } = page();
  schedule();
  flush();
  st.mdl.standby = true;
  schedule();
  pending[0].reply(200, { verdict: 'tight', message: 'old model' });
  assert.ok(!hint.visible);
  flush();
  assert.equal(pending.length, 1);
  assert.equal(hint.visible, false);
});
