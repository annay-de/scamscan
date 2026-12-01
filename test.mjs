import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import scans from './app.js';

const load = file => JSON.parse(readFileSync(new URL(file, import.meta.url), 'utf8'));
const model = load('model.json');

test('JavaScript matches Python on all 20 holdout postings', () => {
  const rows = load('test_rows.json');
  assert.equal(rows.length, 20);
  for (const { text, probability } of rows) {
    assert.ok(Math.abs(scans.languageRisk(text, model).probability - probability) < 0.001);
  }
});

test('three CINs decode registration details and codes', () => {
  for (const [value, listed, state, year, type] of [
    ['u 62013-ka 2014 ptc 947381', false, 'Karnataka', 2014, 'Private limited'],
    ['L12345MH1998PLC765432', true, 'Maharashtra', 1998, 'Public limited'],
    ['U72900UT2025OPC123456', false, 'Uttarakhand', 2025, 'One person company']
  ]) {
    const cin = scans.decodeCIN(value);
    assert.deepEqual([cin.valid, cin.listed, cin.state, cin.year, cin.type], [true, listed, state, year, type]);
  }
});

test('GSTIN checksum, PAN decoding and malformed CIN extraction', () => {
  const prefix = '29AXXCV1234K1Z';
  const id = prefix + scans.gstChecksum(prefix);
  assert.equal(scans.decodeGSTIN(id).valid, true);
  assert.equal(scans.decodeGSTIN(id).pan.initial, 'V');
  for (let i = 0; i < id.length; i++) {
    for (const replacement of '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ') {
      if (replacement === id[i]) continue;
      assert.equal(scans.decodeGSTIN(id.slice(0, i) + replacement + id.slice(i + 1)).valid, false);
    }
  }
  assert.equal(scans.inspectIDs('CIN: X12345KA2018PTC123456').checks[0]?.number, 2);
});

const { default: samples } = await import('./samples.js');

test('fictional samples demonstrate all requested verdicts', () => {
  const now = new Date(2026, 11, 1);
  const reports = samples.map(sample => scans.analyse(sample.text, model, now));
  const [genuine, task, polished] = reports;
  assert.deepEqual(reports.map(report => scans.verdictFor(report).label),
    ['SAFE-LOOKING', 'LIKELY SCAM', 'LIKELY SCAM']);
  assert.equal(genuine.checks.some(check => check.hard), false);
  assert.equal(genuine.ids.find(id => id.kind === 'GSTIN')?.valid, true);
  assert.ok(task.signals.some(signal => signal.payment));
  assert.ok(polished.language.probability < 0.4);
  for (const number of [1, 3, 5]) {
    assert.ok(polished.checks.some(check => check.number === number && check.hard));
  }
  assert.equal(scans.verdictFor(genuine, 'likely_scam').label, 'SUSPICIOUS');
  assert.equal(scans.verdictFor(polished, 'likely_real').label, 'LIKELY SCAM');
});

test('investigation parser handles fences, surrounding text and quoted braces', () => {
  const report = { verdict:'unknown', summary:'Evidence includes {braces}.', findings:[] };
  assert.deepEqual(scans.parseInvestigation('\x60\x60\x60json\n' + JSON.stringify(report) + '\n\x60\x60\x60'), report);
  assert.deepEqual(scans.parseInvestigation('Intro {irrelevant} ' + JSON.stringify(report)), report);
  assert.throws(() => scans.parseInvestigation('No valid report.'));
});

test('Groq retries a failed 20b request exactly once with 120b', async t => {
  const expected = { verdict:'likely_scam', summary:'Example response.', findings:[] };
  const models = [];
  t.mock.method(globalThis, 'fetch', async (_url, options) => {
    const body = JSON.parse(options.body);
    models.push(body.model);
    assert.deepEqual(body.tools, [{ type:'browser_search' }]);
    assert.equal(body.tool_choice, 'required');
    return models.length === 1 ? { ok:false } : {
      ok:true,
      json:async () => ({ choices:[{ message:{ content:JSON.stringify(expected) } }] })
    };
  });
  const report = scans.analyse(samples[0].text, model);
  assert.deepEqual(await scans.investigate(report, 'mock-key', new AbortController().signal), expected);
  assert.deepEqual(models, ['openai/gpt-oss-20b', 'openai/gpt-oss-120b']);
});

test('job links reach the investigator separately from posting text', async t => {
  const link = 'https://jobs.example/roles/155?source=careers';
  const posting = 'Associate Software Engineer';
  const report = scans.analyse(`(${link})\n${posting}`, model);
  assert.equal(report.linkOnly, false);
  assert.equal(scans.analyse(link, model).linkOnly, true);
  t.mock.method(globalThis, 'fetch', async (_url, options) => {
    const { messages } = JSON.parse(options.body);
    const data = JSON.parse(messages[1].content);
    assert.deepEqual(data.links, [link]);
    assert.match(data.posting, /Associate Software Engineer/);
    assert.ok(!data.posting.includes(link));
    assert.match(messages[0].content, /official careers site/);
    const content = JSON.stringify({ verdict:'unknown', summary:'Listing inaccessible.', findings:[] });
    return { ok:true, json:async () => ({ choices:[{ message:{ content } }] }) };
  });
  assert.equal((await scans.investigate(report, 'mock-key', new AbortController().signal)).verdict, 'unknown');
});

test('Groq starts a fresh backup request after the primary times out', async t => {
  const deadlines = [];
  const requests = [];
  const expected = { verdict:'unknown', summary:'Backup model finished.', findings:[] };

  t.mock.method(AbortSignal, 'timeout', duration => {
    const controller = new AbortController();
    deadlines.push({ duration, controller });
    return controller.signal;
  });
  t.mock.method(globalThis, 'fetch', (_url, options) => {
    const { model } = JSON.parse(options.body);
    requests.push(model);
    if (requests.length === 1) {
      return new Promise((_, reject) => {
        options.signal.addEventListener('abort', () => reject(options.signal.reason), { once:true });
        deadlines[0].controller.abort(new DOMException('Timed out', 'TimeoutError'));
      });
    }
    assert.equal(options.signal.aborted, false);
    return Promise.resolve({
      ok:true,
      json:async () => ({ choices:[{ message:{ content:JSON.stringify(expected) } }] })
    });
  });

  const report = scans.analyse(samples[0].text, model);
  let retries = 0;
  const result = await scans.investigate(report, 'mock-key', new AbortController().signal, () => retries++);
  assert.deepEqual(result, expected);
  assert.deepEqual(requests, ['openai/gpt-oss-20b', 'openai/gpt-oss-120b']);
  assert.deepEqual(deadlines.map(deadline => deadline.duration), [18_000, 25_000]);
  assert.equal(retries, 1);
});
