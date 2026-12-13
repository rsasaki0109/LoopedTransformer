// Minimal reader for PyTorch `torch.save` checkpoints (zip format, uncompressed entries)
// holding float32 tensors in plain dicts / OrderedDicts / lists. No code is executed:
// only the pickle opcodes torch uses for state dicts are interpreted, and the only
// globals accepted are the few torch / collections constructors listed below.

function readZip(buf) {
  const dv = new DataView(buf);
  const u8 = new Uint8Array(buf);
  // End of central directory (and the zip64 locator, when present).
  let eocd = -1;
  for (let i = buf.byteLength - 22; i >= Math.max(0, buf.byteLength - 70000); i--) {
    if (dv.getUint32(i, true) === 0x06054b50) { eocd = i; break; }
  }
  if (eocd < 0) throw new Error("not a zip file");
  let count = dv.getUint16(eocd + 10, true);
  let cdOff = dv.getUint32(eocd + 16, true);
  if (cdOff === 0xffffffff || count === 0xffff) {
    const loc = eocd - 20;
    if (dv.getUint32(loc, true) !== 0x07064b50) throw new Error("bad zip64 locator");
    const z64 = Number(dv.getBigUint64(loc + 8, true));
    count = Number(dv.getBigUint64(z64 + 32, true));
    cdOff = Number(dv.getBigUint64(z64 + 48, true));
  }
  const dec = new TextDecoder();
  const files = new Map();
  let p = cdOff;
  for (let n = 0; n < count; n++) {
    if (dv.getUint32(p, true) !== 0x02014b50) throw new Error("bad central directory");
    const method = dv.getUint16(p + 10, true);
    let size = dv.getUint32(p + 24, true);
    const nameLen = dv.getUint16(p + 28, true);
    const extraLen = dv.getUint16(p + 30, true);
    const commentLen = dv.getUint16(p + 32, true);
    let local = dv.getUint32(p + 42, true);
    const name = dec.decode(u8.subarray(p + 46, p + 46 + nameLen));
    // zip64 extra field: replaces the 0xffffffff fields, in order.
    let e = p + 46 + nameLen;
    const end = e + extraLen;
    while (e + 4 <= end) {
      const id = dv.getUint16(e, true), len = dv.getUint16(e + 2, true);
      if (id === 0x0001) {
        let q = e + 4;
        if (dv.getUint32(p + 24, true) === 0xffffffff) { size = Number(dv.getBigUint64(q, true)); q += 8; }
        if (dv.getUint32(p + 20, true) === 0xffffffff) q += 8;
        if (dv.getUint32(p + 42, true) === 0xffffffff) local = Number(dv.getBigUint64(q, true));
      }
      e += 4 + len;
    }
    if (method !== 0) throw new Error(`compressed zip entry ${name}`);
    const ln = dv.getUint16(local + 26, true), le = dv.getUint16(local + 28, true);
    const start = local + 30 + ln + le;
    files.set(name, { start, size });
    p += 46 + nameLen + extraLen + commentLen;
  }
  return files;
}

const STORAGE_DTYPES = { FloatStorage: Float32Array };

function unpickle(bytes, persistentLoad) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const dec = new TextDecoder();
  const stack = [], marks = [], memo = new Map();
  const MARK = Symbol("mark");
  const globals = {
    "collections OrderedDict": () => new Map(),
    "torch._utils _rebuild_tensor_v2": (storage, offset, size, stride) => ({ __tensor: true, storage, offset, size, stride }),
  };
  let i = 0;
  const popMark = () => { const m = marks.pop(); return stack.splice(m); };
  const setItem = (d, k, v) => { if (d instanceof Map) d.set(k, v); else d[k] = v; };
  for (;;) {
    const op = bytes[i++];
    switch (op) {
      case 0x80: i++; break; // PROTO
      case 0x7d: stack.push({}); break; // EMPTY_DICT
      case 0x5d: stack.push([]); break; // EMPTY_LIST
      case 0x29: stack.push([]); break; // EMPTY_TUPLE
      case 0x28: marks.push(stack.length); break; // MARK
      case 0x58: { const n = dv.getUint32(i, true); i += 4; stack.push(dec.decode(bytes.subarray(i, i + n))); i += n; break; } // BINUNICODE
      case 0x8c: { const n = bytes[i++]; stack.push(dec.decode(bytes.subarray(i, i + n))); i += n; break; } // SHORT_BINUNICODE
      case 0x71: memo.set(bytes[i++], stack[stack.length - 1]); break; // BINPUT
      case 0x72: memo.set(dv.getUint32(i, true), stack[stack.length - 1]); i += 4; break; // LONG_BINPUT
      case 0x68: stack.push(memo.get(bytes[i++])); break; // BINGET
      case 0x6a: stack.push(memo.get(dv.getUint32(i, true))); i += 4; break; // LONG_BINGET
      case 0x4b: stack.push(bytes[i++]); break; // BININT1
      case 0x4d: stack.push(dv.getUint16(i, true)); i += 2; break; // BININT2
      case 0x4a: stack.push(dv.getInt32(i, true)); i += 4; break; // BININT
      case 0x8a: { // LONG1
        const n = bytes[i++]; let v = 0n;
        for (let k = n - 1; k >= 0; k--) v = (v << 8n) | BigInt(bytes[i + k]);
        if (n && bytes[i + n - 1] & 0x80) v -= 1n << BigInt(8 * n);
        stack.push(Number(v)); i += n; break;
      }
      case 0x47: stack.push(dv.getFloat64(i, false)); i += 8; break; // BINFLOAT
      case 0x88: stack.push(true); break; // NEWTRUE
      case 0x89: stack.push(false); break; // NEWFALSE
      case 0x4e: stack.push(null); break; // NONE
      case 0x74: stack.push(popMark()); break; // TUPLE
      case 0x85: stack.push([stack.pop()]); break; // TUPLE1
      case 0x86: { const b = stack.pop(), a = stack.pop(); stack.push([a, b]); break; } // TUPLE2
      case 0x87: { const c = stack.pop(), b = stack.pop(), a = stack.pop(); stack.push([a, b, c]); break; } // TUPLE3
      case 0x63: { // GLOBAL
        let j = bytes.indexOf(10, i); const mod = dec.decode(bytes.subarray(i, j)); i = j + 1;
        j = bytes.indexOf(10, i); const name = dec.decode(bytes.subarray(i, j)); i = j + 1;
        const key = `${mod} ${name}`;
        if (key in globals) stack.push(globals[key]);
        else if (mod === "torch" && name in STORAGE_DTYPES) stack.push({ __storageType: name });
        else throw new Error(`unsupported pickle global ${key}`);
        break;
      }
      case 0x52: { const args = stack.pop(), fn = stack.pop(); stack.push(fn(...args)); break; } // REDUCE
      case 0x51: stack.push(persistentLoad(stack.pop())); break; // BINPERSID
      case 0x73: { const v = stack.pop(), k = stack.pop(); setItem(stack[stack.length - 1], k, v); break; } // SETITEM
      case 0x75: { const items = popMark(); const d = stack[stack.length - 1]; for (let k = 0; k < items.length; k += 2) setItem(d, items[k], items[k + 1]); break; } // SETITEMS
      case 0x61: { const v = stack.pop(); stack[stack.length - 1].push(v); break; } // APPEND
      case 0x65: { const items = popMark(); stack[stack.length - 1].push(...items); break; } // APPENDS
      case 0x62: stack.pop(); break; // BUILD (state of OrderedDict: ignored)
      case 0x2e: return stack.pop(); // STOP
      default: throw new Error(`unsupported pickle opcode 0x${op.toString(16)} at ${i - 1}`);
    }
  }
}

// Returns the unpickled object; tensors become {shape, data: Float32Array} in row-major order.
export function loadTorchCheckpoint(buf) {
  const files = readZip(buf);
  const pkl = [...files.keys()].find((k) => k.endsWith("/data.pkl"));
  if (!pkl) throw new Error("data.pkl not found");
  const prefix = pkl.slice(0, -"data.pkl".length);
  const { start, size } = files.get(pkl);
  const persistentLoad = (pid) => {
    const [, type, key] = pid; // ('storage', storage_type, key, location, numel)
    const Ctor = STORAGE_DTYPES[type.__storageType];
    const f = files.get(`${prefix}data/${key}`);
    if (f.start % Ctor.BYTES_PER_ELEMENT) {
      return new Ctor(buf.slice(f.start, f.start + f.size));
    }
    return new Ctor(buf, f.start, f.size / Ctor.BYTES_PER_ELEMENT);
  };
  const obj = unpickle(new Uint8Array(buf, start, size), persistentLoad);
  const fix = (v) => {
    if (v && v.__tensor) {
      const { storage, offset, size: shape, stride } = v;
      let expect = 1, contiguous = true;
      for (let d = shape.length - 1; d >= 0; d--) {
        if (shape[d] !== 1 && stride[d] !== expect) contiguous = false;
        expect *= shape[d];
      }
      if (contiguous) return { shape, data: storage.subarray(offset, offset + expect) };
      // e.g. channels-last conv weights: copy into row-major order
      const out = new storage.constructor(expect);
      const idx = new Array(shape.length).fill(0);
      for (let n = 0; n < expect; n++) {
        let src = offset;
        for (let d = 0; d < shape.length; d++) src += idx[d] * stride[d];
        out[n] = storage[src];
        for (let d = shape.length - 1; d >= 0; d--) { if (++idx[d] < shape[d]) break; idx[d] = 0; }
      }
      return { shape, data: out };
    }
    if (v instanceof Map) { const o = {}; for (const [k, x] of v) o[k] = fix(x); return o; }
    if (Array.isArray(v)) return v.map(fix);
    if (v && typeof v === "object") { const o = {}; for (const k of Object.keys(v)) o[k] = fix(v[k]); return o; }
    return v;
  };
  return fix(obj);
}
