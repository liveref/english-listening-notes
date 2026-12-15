// 받아쓰기 엔진(Whisper)을 기기 안에서 돌리는 작업자. 화면이 멈추지 않도록 따로 돈다.
import { pipeline, env, WhisperTextStreamer } from './tf.js';

const BASE = new URL('./', self.location.href).href;

env.allowLocalModels = false;
env.allowRemoteModels = true;
env.remoteHost = BASE;
env.remotePathTemplate = 'm/{model}/';
env.useBrowserCache = false;
env.useWasmCache = false;
env.backends.onnx.wasm.wasmPaths = {
  mjs: BASE + 'ort-wasm-simd-threaded.asyncify.mjs',
  wasm: BASE + 'ort-wasm-simd-threaded.asyncify.wasm',
};

// 모델 본체는 Hugging Face 공개 ONNX 저장소에서 받아 IndexedDB에 캐시한다.
const ASSETS = {
  'm/tiny/onnx/encoder_model_quantized.onnx': ['https://huggingface.co/Xenova/whisper-tiny.en/resolve/main/onnx/encoder_model_quantized.onnx', 10100000],
  'm/tiny/onnx/decoder_model_merged_quantized.onnx': ['https://huggingface.co/Xenova/whisper-tiny.en/resolve/main/onnx/decoder_model_merged_quantized.onnx', 30700000],
  'm/base/onnx/encoder_model_quantized.onnx': ['https://huggingface.co/Xenova/whisper-base.en/resolve/main/onnx/encoder_model_quantized.onnx', 20600000],
  'm/base/onnx/decoder_model_merged_quantized.onnx': ['https://huggingface.co/Xenova/whisper-base.en/resolve/main/onnx/decoder_model_merged_quantized.onnx', 52000000],
};
const realFetch = self.fetch.bind(self);
const dl = {};
function report() {
  const v = Object.values(dl);
  self.postMessage({ type: 'load', loaded: v.reduce((a, x) => a + x[0], 0), total: v.reduce((a, x) => a + x[1], 0) });
}
async function unzip(buf) {
  const d = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  if (d.getUint32(0, true) !== 0x04034b50) throw new Error('zip 형식 오류');
  const method = d.getUint16(8, true), csize = d.getUint32(18, true);
  const start = 30 + d.getUint16(26, true) + d.getUint16(28, true);
  const data = buf.subarray(start, start + csize);
  if (method === 0) return new Blob([data]);
  const ds = new Blob([data]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
  return await new Response(ds).blob();
}
env.fetch = async (url, opts) => {
  const u = String(url);
  const key = Object.keys(ASSETS).find(k => u.endsWith(k));
  if (!key) return realFetch(u, opts);
  const [remoteUrl, size] = ASSETS[key];
  const r = await realFetch(remoteUrl);
  if (!r.ok) throw new Error('엔진 파일을 받지 못했어요 (' + r.status + ')');
  const total = +r.headers.get('content-length') || size;
  dl[key] = [0, total]; report();
  const rd = r.body.getReader(); const parts = []; let got = 0, last = 0;
  for (;;) {
    const { done, value } = await rd.read(); if (done) break;
    parts.push(value); got += value.length; dl[key] = [got, total];
    if (got - last > 500000) { last = got; report(); }
  }
  report();
  const blob = new Blob(parts, { type: 'application/octet-stream' });
  return new Response(blob, { status: 200, headers: { 'content-length': String(blob.size) } });
};

// 받은 엔진을 기기(IndexedDB)에 저장해서 다음부터는 다시 받지 않는다.
const DB = 'whisper-store';
function idb() {
  return new Promise((ok, no) => {
    const r = indexedDB.open(DB, 1);
    r.onupgradeneeded = () => r.result.createObjectStore('files');
    r.onsuccess = () => ok(r.result);
    r.onerror = () => no(r.error);
  });
}
async function idbDo(mode, fn) {
  const db = await idb();
  return new Promise((ok, no) => {
    const tx = db.transaction('files', mode);
    const req = fn(tx.objectStore('files'));
    tx.oncomplete = () => ok(req && req.result);
    tx.onerror = () => no(tx.error);
  });
}
let canStore = true;
try { await idb(); } catch (e) { canStore = false; }
if (canStore) {
  env.useCustomCache = true;
  env.customCache = {
    async match(k) {
      try {
        const b = await idbDo('readonly', s => s.get(String(k)));
        return b ? new Response(b, { headers: { 'content-length': String(b.size) } }) : undefined;
      } catch (e) { return undefined; }
    },
    async put(k, res) {
      try { const b = await res.blob(); await idbDo('readwrite', s => s.put(b, String(k))); } catch (e) { }
    },
  };
}

const FILES = ['config.json', 'generation_config.json', 'preprocessor_config.json', 'tokenizer.json', 'tokenizer_config.json', 'onnx/encoder_model_quantized.onnx', 'onnx/decoder_model_merged_quantized.onnx'];
async function stored(model) {
  if (!canStore) return false;
  try {
    const keys = await idbDo('readonly', s => s.getAllKeys());
    return FILES.every(f => keys.some(k => String(k).endsWith('m/' + model + '/' + f)));
  } catch (e) { return false; }
}

let asr = null, current = null;
async function load(model) {
  if (asr && current === model) return asr;
  asr = null;
  for (const k in dl) delete dl[k];
  asr = await pipeline('automatic-speech-recognition', model, {
    dtype: { encoder_model: 'q8', decoder_model_merged: 'q8' },
    device: 'wasm',
  });
  current = model;
  return asr;
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === 'status') {
      const out = {};
      for (const m of ['tiny', 'base']) out[m] = await stored(m);
      self.postMessage({ type: 'status', stored: out, canStore });
    } else if (data.type === 'load') {
      await load(data.model);
      self.postMessage({ type: 'ready', model: data.model, stored: await stored(data.model) });
    } else if (data.type === 'run') {
      const a = await load(data.model);
      self.postMessage({ type: 'ready', model: data.model, stored: await stored(data.model) });
      const t0 = performance.now();
      let tokens = 0, lastPost = 0;
      const streamer = new WhisperTextStreamer(a.tokenizer, {
        skip_prompt: true,
        skip_special_tokens: true,
        callback_function: (text) => {
          const now = performance.now();
          if (now - lastPost > 400) {
            lastPost = now;
            self.postMessage({ type: 'progress', tokens, text: String(text || '').trim(), secs: (now - t0) / 1000 });
          }
        },
        token_callback_function: () => { tokens++; },
      });
      const out = await a(data.pcm, {
        return_timestamps: true,
        chunk_length_s: 30,
        stride_length_s: 5,
        max_new_tokens: 128,
        no_repeat_ngram_size: 3,
        streamer,
      });
      self.postMessage({ type: 'done', chunks: out.chunks.map(c => ({ s: c.timestamp[0] ?? 0, e: c.timestamp[1] ?? c.timestamp[0] ?? 0, t: c.text.trim() })), secs: (performance.now() - t0) / 1000 });
    } else if (data.type === 'clear') {
      if (canStore) await idbDo('readwrite', s => s.clear());
      asr = null; current = null;
      self.postMessage({ type: 'cleared' });
    }
  } catch (e) {
    self.postMessage({ type: 'error', message: String(e && e.message || e) });
  }
};
self.postMessage({ type: 'boot' });
