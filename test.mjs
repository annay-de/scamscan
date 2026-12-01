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
