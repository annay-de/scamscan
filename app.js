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

const GST_STATES = {
  '01':'Jammu & Kashmir','02':'Himachal Pradesh','03':'Punjab','04':'Chandigarh',
  '05':'Uttarakhand','06':'Haryana','07':'Delhi','08':'Rajasthan','09':'Uttar Pradesh',
  10:'Bihar',11:'Sikkim',12:'Arunachal Pradesh',13:'Nagaland',14:'Manipur',15:'Mizoram',
  16:'Tripura',17:'Meghalaya',18:'Assam',19:'West Bengal',20:'Jharkhand',21:'Odisha',
  22:'Chhattisgarh',23:'Madhya Pradesh',24:'Gujarat',26:'Dadra & Nagar Haveli and Daman & Diu',
  27:'Maharashtra',29:'Karnataka',30:'Goa',31:'Lakshadweep',32:'Kerala',33:'Tamil Nadu',
  34:'Puducherry',35:'Andaman & Nicobar',36:'Telangana',37:'Andhra Pradesh',38:'Ladakh',
  97:'Other Territory'
};

const CIN_STATE_CODES = {
  AP:'37',AR:'12',AS:'18',BR:'10',CT:'22',GA:'30',GJ:'24',HR:'06',HP:'02',JK:'01',
  JH:'20',KA:'29',KL:'32',MP:'23',MH:'27',MN:'14',ML:'17',MZ:'15',NL:'13',OR:'21',
  PB:'03',RJ:'08',SK:'11',TN:'33',TG:'36',TR:'16',UP:'09',UR:'05',UT:'05',WB:'19',
  AN:'35',CH:'04',DN:'26',DD:'26',DL:'07',LD:'31',PY:'34'
};

const CIN_TYPES = {
  PTC:'Private limited',PLC:'Public limited',OPC:'One person company',NPL:'Section 8 non-profit',
  GOI:'Central government',SGC:'State government',FTC:'Subsidiary of a foreign company',
  GAP:'Guarantee company',GAT:'Guarantee company',ULL:'Unlimited company',ULT:'Unlimited company'
};

const PAN_TYPES = {
  C:'Company',P:'Individual person',H:'Hindu undivided family',F:'Firm / LLP',
  A:'Association of persons',T:'Trust',B:'Body of individuals',L:'Local authority',
  J:'Artificial juridical person',G:'Government'
};

const CIN = /[LU]\d{5}[A-Z]{2}\d{4}[A-Z]{3}\d{6}/;
const PAN = /[A-Z]{5}\d{4}[A-Z]/;
const GSTIN = /\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[A-Z0-9]/;
const ALPHABET = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ';

function normalizeID(value) {
  return value.toUpperCase().replace(/[ \t\u00a0-]/g, '');
}

function gstChecksum(first14) {
  if (!/^[0-9A-Z]{14}$/.test(first14)) return null;
  const sum = [...first14].reduce((total, char, index) => {
    const product = ALPHABET.indexOf(char) * (index % 2 ? 2 : 1);
    return total + Math.floor(product / 36) + product % 36;
  }, 0);
  return ALPHABET[(36 - sum % 36) % 36];
}

function decodePAN(value) {
  const id = normalizeID(value);
  const holderType = PAN_TYPES[id[3]];
  return { kind:'PAN', id, holderType, initial:id[4], valid: id.length === 10 && PAN.test(id) && !!holderType };
}

function decodeGSTIN(value) {
  const id = normalizeID(value);
  const state = GST_STATES[id.slice(0, 2)];
  const pan = decodePAN(id.slice(2, 12));
  const checksumValid = gstChecksum(id.slice(0, 14)) === id[14];
  return {
    kind:'GSTIN', id, state, pan, checksumValid, holderType:pan.holderType, entity:id[12],
    valid: id.length === 15 && GSTIN.test(id) && !!state && pan.valid && checksumValid
  };
}

function decodeCIN(value) {
  const id = normalizeID(value);
  if (id.length !== 21 || !CIN.test(id)) return { kind:'CIN', id, valid:false };
  const stateCode = id.slice(6, 8);
  const state = stateCode === 'DN' ? 'Dadra & Nagar Haveli' : stateCode === 'DD' ? 'Daman & Diu' : GST_STATES[CIN_STATE_CODES[stateCode]];
  const typeCode = id.slice(12, 15);
  const type = CIN_TYPES[typeCode];
  return {
    kind:'CIN', id, listed:id[0] === 'L', industry:id.slice(1, 6), state, stateCode,
    year:Number(id.slice(8, 12)), type, typeCode, valid:!!state && !!type
  };
}

function findIDs(text, pattern, decode) {
  // Match each position explicitly so separators never remove boundaries around a candidate.
  const positions = pattern.source.match(/\[[^\]]+\]|\\d(?:\{\d+\})?|[A-Z]/g);
  const expanded = positions.flatMap(position => {
    const count = Number(position.match(/\{(\d+)\}$/)?.[1] ?? 1);
    return Array(count).fill(position.replace(/\{\d+\}$/, ''));
  }).join('[ \\t\\u00a0-]*');
  return [...text.matchAll(new RegExp('(?<![A-Z0-9])' + expanded + '(?![A-Z0-9])', 'gi'))]
    .map(match => decode(match[0]));
}

function companyName(text) {
  const labelled = text.match(/^\s*(?:company(?: name)?|employer|organisation|organization)\s*:\s*([^\r\n]+)/im);
  if (labelled) return labelled[1].trim();
  const suffix = /(?:private\s+limited|pvt\.?\s*ltd\.?|limited|ltd\.?|LLP)/i;
  for (const line of text.split(/\r?\n/)) {
    const match = line.match(new RegExp('^\\s*((?:(?:The|M/s\\.?)\\s+)?[\\p{L}\\p{N}][\\p{L}\\p{N}&. ’-]{1,75}?\\s+' + suffix.source + ')(?=$|[\\s,.:;()])', 'iu'));
    if (match) return match[1].trim().replace(/^.*?\b(?:at|from|with|on behalf of|offer from)\s+/i, '');
  }
  return '';
}

const CITIES = {
  Bengaluru:'29',Bangalore:'29',Mumbai:'27',Pune:'27',Gurugram:'06',Gurgaon:'06',
  Noida:'09',Hyderabad:'36',Chennai:'33',Kolkata:'19','New Delhi':'07',Delhi:'07',
  Ahmedabad:'24',Jaipur:'08',Kochi:'32',Chandigarh:'04'
};

function officePlaces(text) {
  const places = { ...CITIES, ...Object.fromEntries(Object.entries(GST_STATES).map(([code, name]) => [name, code])) };
  const names = Object.keys(places).sort((a, b) => b.length - a.length);
  const matcher = new RegExp('\\b(' + names.join('|') + ')\\b', 'gi');
  const locations = new Map();
  for (const line of text.split(/\r?\n/)) {
    const contextual = /\b(?:office|hq|headquarters|location|address|based|onsite|on-site)\b/i.test(line);
    for (const match of line.matchAll(matcher)) {
      if (!contextual && line.trim().toLowerCase() !== match[0].toLowerCase()) continue;
      const name = names.find(place => place.toLowerCase() === match[0].toLowerCase());
      locations.set(places[name], name);
    }
  }
  return locations;
}

function inspectIDs(text, now = new Date()) {
  const gstins = findIDs(text, GSTIN, decodeGSTIN);
  const cins = findIDs(text, CIN, decodeCIN);
  for (const match of text.matchAll(/\bCIN\s*(?:[:#=]\s*|[ \t]+)([A-Z0-9](?:[A-Z0-9 \t-]*[A-Z0-9])?)/gi)) {
    const raw = match[1];
    if (!cins.some(cin => normalizeID(raw).startsWith(cin.id))) cins.push(decodeCIN(raw));
  }
  const embedded = new Set(gstins.map(gst => gst.pan.id));
  const pans = findIDs(text, PAN, decodePAN).filter(pan => !embedded.has(pan.id));
  const ids = [...new Map([...cins, ...gstins, ...pans].map(id => [id.id, id])).values()];
  const company = companyName(text);
  const initial = company.replace(/^(?:(?:the|m\/s\.?)\s+)+/i, '').charAt(0).toUpperCase();
  const claimsCompany = /\b(?:company|(?:private|pvt\.?)\s+(?:limited|ltd)|ltd|registered corporation)\b/i.test(text);
  const registered = /\b(?:registered (?:Indian )?company|(?:private|pvt\.?)\s+(?:limited|ltd))\b/i.test(text);
  const years = [...text.matchAll(/\b(?:since|established(?:\s+in)?|founded(?:\s+in)?|incorporated(?:\s+in)?)\s+((?:18|19|20)\d{2})\b/gi)].map(match => Number(match[1]));
  for (const match of text.matchAll(/\b(\d{1,3})\s*\+?\s+years(?:\s+of\s+(?:operation|business|service|history))?\b(?!\s+(?:of\s+)?(?:experience|required|preferred))/gi)) {
    years.push(now.getFullYear() - Number(match[1]));
  }
  const oldest = Math.min(...years);
  const locations = officePlaces(text);
  const checks = [];
  const hardChecks = new Set([1, 3, 5, 6]);
  function add(number, message) {
    if (!checks.some(check => check.number === number && check.message === message)) {
      checks.push({ number, message, hard:hardChecks.has(number) });
    }
  }

  for (const cin of ids.filter(id => id.kind === 'CIN')) {
    if (!cin.valid) add(2, 'The CIN has an invalid format or an unknown state or company-type code.');
    if (cin.year > oldest) add(3, `Claims to be founded in ${oldest}; government ID says registered in ${cin.year}.`);
    if (cin.year >= now.getFullYear() - 1 && cin.year <= now.getFullYear()) {
      add(4, `The CIN shows ${cin.year} as the incorporation year, so the company may be less than 12 months old.`);
    }
    if (cin.listed === false && ['PTC','OPC'].includes(cin.typeCode) &&
        /\b(?:MNC|multinational|Fortune\s*500|global leader)\b|(?<!\bun)\blisted\s+(?:multinational|company|corporation|entity|on\b)|\b(?:publicly|stock.exchange)\s+listed\b/i.test(text)) {
      add(5, 'The letter claims listed or multinational status, while the CIN identifies an unlisted private company.');
    }
  }
  for (const gst of ids.filter(id => id.kind === 'GSTIN')) {
    if (!gst.checksumValid) add(1, 'This GSTIN is mathematically impossible — it was made up.');
    if (claimsCompany && gst.pan.id[3] !== 'C') {
      const holder = gst.holderType ?? 'an unknown holder type';
      add(6, gst.pan.id[3] === 'P' ? 'This GST number belongs to an individual, not a company.' :
        `The GSTIN embeds a PAN with holder type “${holder}”, while the sender claims to be a company.`);
    }
    for (const cin of cins) {
      if (gst.state && cin.state && gst.id.slice(0, 2) !== CIN_STATE_CODES[cin.stateCode]) {
        add(8, `The GSTIN points to ${gst.state} while the CIN points to ${cin.state}.`);
      }
    }
    for (const [code, place] of locations) {
      if (gst.state && code !== gst.id.slice(0, 2)) {
        add(8, `The GSTIN points to ${gst.state} while the letter names an office in ${place}.`);
      }
    }
  }
  for (const pan of [...pans, ...gstins.map(gst => gst.pan)]) {
    if (initial && pan.id[3] === 'C' && pan.initial !== initial) {
      add(7, `The PAN encodes the initial ${pan.initial}, while ${company} starts with ${initial}.`);
    }
  }
  if (registered && !cins.length && !gstins.length) {
    add(9, 'The sender claims to be a registered company but provides no CIN or GSTIN.');
  }
  return { ids, checks:checks.sort((a, b) => a.number - b.number), company };
}

if (typeof module !== 'undefined') Object.assign(module.exports, {
  gstChecksum, decodeGSTIN, decodeCIN, decodePAN, inspectIDs
});
