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
