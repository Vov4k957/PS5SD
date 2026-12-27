// SPDX-License-Identifier: GPL-3.0-or-later
// node --test scripts/tests/test_webui_jobs.cjs
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function page() {
  const st = { job: 'one', useJobs: true, busy: true, token: 1, gone: {}, seed: 33 };
  const events = [];
  let respond;
  const context = {
    st,
    status: message => events.push(message),
    succeed: (images, seed) => events.push([images[0], seed]),
    succeedVideo: (video, mime, seed) => events.push([video, mime, seed]),
    fail: reason => events.push('fail ' + reason),
    errMessage: data => data.error?.message,
    $: () => ({}), text() {}, refreshGallery() {}, setTimeout() {},
    end() { st.busy = false; st.token++; st.job = st.run = null; },
    req(method, url, data, reply) {
      assert.equal(method, 'POST');
      assert.equal(url, '/sdcpp/v1/jobs/one/cancel');
      respond = reply;
    }
  };
  const source = path.join(__dirname, '../../ps5/webui/src/js/09-generation.js');
  vm.runInNewContext(fs.readFileSync(source, 'utf8'), context);
  return { st, events, cancel: context.cancel, reply: (code, data) => respond(code, data) };
}

test('acknowledged cancellation and a pending stop are distinct', () => {
  const cancelled = page();
  cancelled.cancel();
  cancelled.reply(200, { status: 'cancelled' });
  assert.equal(cancelled.events.at(-1), 'Cancelled.');
  const stopping = page();
  stopping.cancel();
  stopping.reply(202, { status: 'generating' });
  assert.match(stopping.events.at(-1), /current step/);
});

test('a late cancellation keeps the completed result or the actual failure', () => {
  for (const [result, expected] of [
    [{ images: [{ b64_json: 'frame' }] }, ['frame', 33]],
    [{ b64_json: 'movie', mime_type: 'video/webm' }, ['movie', 'video/webm', 33]]
  ]) {
    const p = page();
    p.cancel();
    p.reply(200, { status: 'completed', result });
    assert.deepEqual(p.events.at(-1), expected);
  }
  const p = page();
  p.cancel();
  p.reply(200, { status: 'failed', error: { message: 'out of memory' } });
  assert.equal(p.events.at(-1), 'fail out of memory');
});

test('a late reply cannot change the status of the next generation', () => {
  for (const server of [true, false]) {
    const p = page();
    if (server) p.st.run = { server: true };
    p.cancel();
    Object.assign(p.st, { token: p.st.token + 1, busy: true, job: 'two', run: { server, cancelling: true } });
    p.events.length = 0;
    p.reply(server ? 500 : 200, { status: 'cancelled' });
    assert.deepEqual(p.events, []);
    assert.equal(p.st.run.cancelling, true);
  }
});
