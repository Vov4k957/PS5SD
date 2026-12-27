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
  const st = { mdl: { loaded: 'klein' }, mode: 'image' };
  const pending = [], timers = new Map();
  let next = 0;
  const context = {
    st,
    $: id => id === 'fit-hint' ? hint : { addEventListener() {} },
    show: (id, visible) => { assert.equal(id, 'fit-hint'); hint.visible = visible; },
    text: (el, msg) => { el.message = msg; },
    getForm: () => ({ w: 512, h: 512, hr: { on: false } }),
    loraBody: () => [],
    refEdit: () => true,
    req: (method, url, body, callback) => {
      assert.equal(method, 'POST');
      assert.equal(url, '/ps5sd/v1/app/fit');
      pending.push({ body: JSON.parse(JSON.stringify(body)), reply: callback });
    },
    setTimeout: fn => { timers.set(++next, fn); return next; },
    clearTimeout: id => timers.delete(id)
  };
  const source = path.join(__dirname, '../../ps5/webui/src/js/09c-memory-fit.js');
  vm.runInNewContext(fs.readFileSync(source, 'utf8'), context);
  function flush() {
    assert.equal(timers.size, 1);
    const [fn] = timers.values();
    timers.clear();
    fn();
  }
  return { st, pending, hint, schedule: context.scheduleFit, flush };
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
    { width: 512, height: 512, reference_count: 2, reference_pixels: 126976 });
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
