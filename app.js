'use strict';

const WORD = /[\p{L}\p{N}]{2,}/gu;

function languageRisk(text, model) {
  const counts = new Map();
  for (const token of text.toLowerCase().match(WORD) ?? []) {
    if (Object.hasOwn(model.vocab, token)) {
      counts.set(token, (counts.get(token) ?? 0) + 1);
    }
  }
  let squaredNorm = 0;
  const terms = [];
  for (const [word, count] of counts) {
    const index = model.vocab[word];
    const weight = (1 + Math.log(count)) * model.idf[index];
    squaredNorm += weight ** 2;
    terms.push({ word, weight, coefficient: model.coef[index] });
  }
  const norm = Math.sqrt(squaredNorm) || 1;
  const contributions = terms.map(({ word, weight, coefficient }) => ({
    word, value: coefficient * weight / norm
  })).sort((a, b) => b.value - a.value);
  const logit = contributions.reduce((sum, term) => sum + term.value, model.intercept);
  return {
    probability: 1 / (1 + Math.exp(-logit)),
    riskWords: contributions.filter(term => term.value > 0).slice(0, 8),
    reassuringWords: contributions.filter(term => term.value < 0).slice(-5).reverse()
  };
}

if (typeof module !== 'undefined') module.exports = { languageRisk };
