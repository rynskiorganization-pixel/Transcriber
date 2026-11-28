// Runs Whisper (speech-to-text) and pyannote (speaker segmentation) locally
// in the browser via transformers.js. Audio never leaves the device.
import {
  pipeline,
  AutoProcessor,
  AutoModelForAudioFrameClassification,
  Tensor,
  env,
} from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3';

env.allowLocalModels = false;
env.backends.onnx.wasm.numThreads = 1; // GitHub Pages can't enable threads; avoids extra memory

let asr = null;
let asrKey = '';
let device = 'wasm';

// Phrases Whisper is known to invent on silence/noise (esp. in Polish).
const HALLUCINATIONS = [
  /amara\.org/i,
  /^napisy (stworzone|wykonane|przygotowane)/i,
  /^(dziękuję( bardzo)?( za uwagę)?|thank you( very much)?|thanks for watching)[.!]?$/i,
  /^(\.|…|-)+$/,
];

async function hasWebGPU() {
  try { return !!(self.navigator.gpu && (await self.navigator.gpu.requestAdapter())); }
  catch { return false; }
}

async function loadASR(model, prefer) {
  const key = model + '|' + prefer;
  if (asr && asrKey === key) return asr;
  const gpu = prefer !== 'wasm' && (await hasWebGPU());
  if (model.includes('large') && !gpu) {
    throw new Error('The large model needs WebGPU (desktop Chrome/Edge). Pick "small" or "base".');
  }
  device = gpu ? 'webgpu' : 'wasm';
  // The encoder is what "hears" the audio: keep it full precision (fp32) for
  // accuracy, and compress only the decoder. Tiny stays fully compressed.
  const dtype = gpu
    ? { encoder_model: model.includes('large') ? 'fp16' : 'fp32', decoder_model_merged: 'q4' }
    : model.includes('tiny') ? 'q8' : { encoder_model: 'fp32', decoder_model_merged: 'q8' };
  postMessage({ type: 'status', text: `Loading ${model.split('/')[1]} (${device})…` });
  asr = await pipeline('automatic-speech-recognition', model, {
    device,
    dtype,
    progress_callback: (p) => {
      if (p.status === 'progress' && p.total) {
        postMessage({ type: 'download', file: p.file, loaded: p.loaded, total: p.total });
      }
    },
  });
  asrKey = key;
  // Warm up so the first real chunk isn't slow (skipped on CPU to save memory).
  if (gpu) await asr(new Float32Array(16000), { return_timestamps: true });
  postMessage({ type: 'ready', device });
  return asr;
}

function clean(text) {
  const t = (text || '').trim();
  if (!t) return '';
  return HALLUCINATIONS.some((r) => r.test(t)) ? '' : t;
}

// transformers.js has no language detection: without a language it silently
// uses English, and Whisper then TRANSLATES Polish speech into English.
// So we detect it ourselves: one decoder step after <|startoftranscript|>,
// and compare the model's scores for the candidate language tokens only.
const CANDIDATES = ['pl', 'en'];
const CODES = { polish: 'pl', english: 'en', pl: 'pl', en: 'en' };
let detectFailed = false;

async function detectLanguage(p, audio) {
  const slice = audio.subarray(0, Math.min(audio.length, 30 * 16000));
  const { input_features } = await p.processor(slice);
  const gc = p.model.generation_config;
  const decoder_input_ids = new Tensor('int64', BigInt64Array.from([BigInt(gc.decoder_start_token_id)]), [1, 1]);
  const out = await p.model({ input_features, decoder_input_ids });
  const row = out.logits.data;
  const vocab = out.logits.dims.at(-1);
  const base = row.length - vocab; // last position
  let best = null, bestV = -Infinity;
  for (const c of CANDIDATES) {
    const id = gc.lang_to_id?.[`<|${c}|>`];
    if (id != null && row[base + id] > bestV) { bestV = row[base + id]; best = c; }
  }
  try {
    out.logits.dispose?.();
    for (const t of Object.values(out.past_key_values ?? {})) t?.dispose?.();
    out.encoder_outputs?.dispose?.();
  } catch {}
  return best;
}

async function transcribe({ id, audio, offset, language, model, prefer }) {
  const p = await loadASR(model, prefer);
  const dur = audio.length / 16000;
  let lang = CODES[language] || null;
  if (!lang) {
    try { lang = await detectLanguage(p, audio); }
    catch (err) {
      if (!detectFailed) postMessage({ type: 'status', text: 'Language detection failed, using Polish: ' + (err?.message || err) });
      detectFailed = true;
    }
    lang = lang || 'pl'; // never fall back to English (that would translate Polish)
  }
  const out = await p(audio, {
    language: lang,
    task: 'transcribe',
    return_timestamps: true,
    chunk_length_s: 30,
    stride_length_s: 5,
  });
  const chunks = out.chunks && out.chunks.length ? out.chunks : [{ timestamp: [0, dur], text: out.text }];
  const segments = [];
  for (const c of chunks) {
    const text = clean(c.text);
    if (!text) continue;
    const s = c.timestamp?.[0] ?? 0;
    const e = c.timestamp?.[1] ?? dur;
    segments.push({ start: offset + s, end: offset + Math.min(e, dur), text, lang });
  }
  postMessage({ type: 'segments', id, segments });
}

let diarModel = null;
let diarProc = null;
async function diarize({ audio }) {
  const id = 'onnx-community/pyannote-segmentation-3.0';
  if (!diarModel) {
    postMessage({ type: 'status', text: 'Loading speaker model…' });
    diarProc = await AutoProcessor.from_pretrained(id);
    diarModel = await AutoModelForAudioFrameClassification.from_pretrained(id, { device: 'wasm', dtype: 'fp32' });
  }
  postMessage({ type: 'status', text: 'Identifying speakers…' });
  const inputs = await diarProc(audio);
  const { logits } = await diarModel(inputs);
  const raw = diarProc.post_process_speaker_diarization(logits, audio.length)[0];
  const labels = diarModel.config.id2label;
  const turns = [];
  for (const r of raw) {
    const label = String(labels[r.id] ?? r.id);
    if (/NO_SPEAKER/i.test(label)) continue;
    // Overlapping speech comes as "SPEAKER_1+SPEAKER_2": attribute to the first.
    turns.push({ speaker: label.split('+')[0], start: r.start, end: r.end });
  }
  postMessage({ type: 'speakers', turns });
}

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'load') await loadASR(m.model, m.prefer);
    else if (m.type === 'transcribe') await transcribe(m);
    else if (m.type === 'diarize') await diarize(m);
  } catch (err) {
    postMessage({ type: 'error', id: m.id, where: m.type, message: String(err?.message || err) });
  }
};
