// Byte-level BPE (GPT-2 style), reading a Hugging Face `tokenizers` tokenizer.json with
// the ByteLevel pre-tokenizer / decoder. Only what this demo's tokenizer uses.

function bytesToUnicode() {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
  }
  const enc = new Array(256), dec = new Map();
  bs.forEach((b, i) => { enc[b] = String.fromCodePoint(cs[i]); dec.set(String.fromCodePoint(cs[i]), b); });
  return { enc, dec };
}

// The GPT-2 split pattern used by the ByteLevel pre-tokenizer (use_regex: true).
const SPLIT = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

export class ByteLevelBPE {
  constructor(json) {
    const m = json.model;
    if (m.type !== "BPE") throw new Error("expected a BPE tokenizer");
    this.vocab = new Map(Object.entries(m.vocab));
    this.idToToken = [];
    for (const [t, i] of this.vocab) this.idToToken[i] = t;
    for (const a of json.added_tokens || []) { this.vocab.set(a.content, a.id); this.idToToken[a.id] = a.content; }
    this.special = new Set((json.added_tokens || []).map((a) => a.id));
    this.ranks = new Map();
    m.merges.forEach((mg, i) => {
      const [a, b] = Array.isArray(mg) ? mg : mg.split(" ");
      this.ranks.set(a + " " + b, i);
    });
    const { enc, dec } = bytesToUnicode();
    this.byteEnc = enc;
    this.byteDec = dec;
    this.cache = new Map();
    this.utf8 = new TextEncoder();
    this.eos = this.vocab.get("<|endoftext|>");
  }

  bpe(word) {
    const hit = this.cache.get(word);
    if (hit) return hit;
    let parts = Array.from(word);
    while (parts.length > 1) {
      let best = -1, bestRank = Infinity;
      for (let i = 0; i < parts.length - 1; i++) {
        const r = this.ranks.get(parts[i] + " " + parts[i + 1]);
        if (r !== undefined && r < bestRank) { bestRank = r; best = i; }
      }
      if (best < 0) break;
      const a = parts[best], b = parts[best + 1], merged = [];
      for (let i = 0; i < parts.length; i++) {
        if (i < parts.length - 1 && parts[i] === a && parts[i + 1] === b) { merged.push(a + b); i++; }
        else merged.push(parts[i]);
      }
      parts = merged;
    }
    const ids = parts.map((p) => {
      const id = this.vocab.get(p);
      if (id === undefined) throw new Error(`token not in vocabulary: ${p}`);
      return id;
    });
    this.cache.set(word, ids);
    return ids;
  }

  encode(text) {
    const out = [];
    for (const piece of text.match(SPLIT) || []) {
      const mapped = Array.from(this.utf8.encode(piece), (b) => this.byteEnc[b]).join("");
      out.push(...this.bpe(mapped));
    }
    return out;
  }

  // Bytes of one token (special tokens give none).
  tokenBytes(id) {
    if (this.special.has(id)) return [];
    return Array.from(this.idToToken[id], (c) => this.byteDec.get(c));
  }

  decode(ids) {
    const bytes = [];
    for (const id of ids) bytes.push(...this.tokenBytes(id));
    return new TextDecoder().decode(new Uint8Array(bytes));
  }
}
