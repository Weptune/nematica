const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const createPlayback = require('../web/assets/playback.js');
const { bodyAt, extent } = require('../web/assets/swarm-geometry.js');

function harness(duration = 10) {
  let id = 0;
  const frames = new Map(), seen = [];
  const clock = createPlayback({ duration, render: t => seen.push(t),
    request: callback => { frames.set(++id, callback); return id; }, cancel: id => frames.delete(id) });
  const step = now => { const jobs = [...frames.values()]; frames.clear(); jobs.forEach(f => f(now)); };
  return { clock, frames, step, seen };
}
test('repeated play and rapid pause/play keep only one animation loop', () => {
  const { clock, frames, step } = harness();
  clock.play(); clock.play(); clock.play(false); clock.play();
  assert.equal(frames.size, 1);
  step(0); step(100); assert.equal(clock.time, .1);
  clock.play(false); assert.equal(frames.size, 0);
  step(200); assert.equal(clock.time, .1);
});
test('visibility preserves user pause and prevents a background time jump', () => {
  const { clock, frames, step } = harness();
  clock.play(); step(0); step(100);
  clock.setVisible(false); assert.equal(frames.size, 0);
  clock.setVisible(true); step(100000); assert.equal(clock.time, .1);
  clock.play(false); clock.setVisible(false); clock.setVisible(true); assert.equal(frames.size, 0);
});
test('seek, speed, endpoint and replay use the last available sample', () => {
  const { clock, frames, step } = harness(1);
  clock.seek(100); assert.equal(clock.time, 1);
  clock.play(); assert.equal(clock.time, 0);
  clock.setSpeed(4); step(0); step(250);
  assert.equal(clock.time, 1); assert.equal(clock.playing, false); assert.equal(frames.size, 0);
  clock.seek(-1); assert.equal(clock.time, 0);
});
test('posture interpolation takes the short path across ±pi and preserves length', () => {
  const d = { frames: 2, dt: 1, points: 1, length_mm: 1 };
  const w = { head: [0,0,2,0], angles: [Math.PI - .1, -Math.PI + .1] };
  const pts = bodyAt(d, w, .5);
  assert.deepEqual(pts[0], [1,0]);
  assert.ok(Math.abs(pts[1][0]) < 1e-10);
  assert.ok(Math.abs(Math.hypot(pts[1][0] - 1, pts[1][1]) - 1) < 1e-10);
  assert.deepEqual(bodyAt(d, w, 100), bodyAt(d, w, 1));
});
const swarmPath = path.join(__dirname, '../web/data/sim/swarm.js');
test('all exported swarm frames fit in the camera, including bodies beyond copper',
  { skip: fs.existsSync(swarmPath) ? false : 'Export local swarm data to run this test' }, () => {
  const sandbox = { window: {} };
  vm.runInNewContext(fs.readFileSync(swarmPath, 'utf8'), sandbox);
  const d = sandbox.window.NEMATICA_SIM.swarm, limit = extent(d);
  let beyond = false;
  for (const w of d.worms) for (let f = 0; f < d.frames; f++) {
    const pts = bodyAt(d, w, f * d.dt);
    beyond ||= Math.hypot(...pts[0]) > d.radius_mm;
    for (const p of pts) assert.ok(p.every(x => Number.isFinite(x) && Math.abs(x) < limit));
    for (let j = 1; j < pts.length; j++) assert.ok(Math.abs(Math.hypot(pts[j][0] - pts[j-1][0], pts[j][1] - pts[j-1][1]) - d.length_mm / d.points) < 1e-9);
  }
  assert.ok(beyond, 'the exported crossings must remain visible');
});
