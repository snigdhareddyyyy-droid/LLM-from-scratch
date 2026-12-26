// Runs the model away from the page, so the page never freezes.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs";
import { encode, decode } from "https://cdn.jsdelivr.net/npm/gpt-tokenizer@4.1.2/esm/encoding/r50k_base.js";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

const LAYERS = 12, HEADS = 12, WIDTH = 768, HEAD_WIDTH = 64, RANK = 8, VOCAB = 50257;
const END = 50256; // <|endoftext|>
const PARTS = 4, MAX_TOKENS = 1024;
const ADAPTER_SIZE = 2 * LAYERS * WIDTH * RANK;
const floats = (data, dims) => new ort.Tensor("float32", data, dims);
const ints = (list) => new ort.Tensor("int64", BigInt64Array.from(list, BigInt), [list.length]);
const tokenize = (text) => encode(text, { disallowedSpecial: new Set() }); // special tokens count as plain text

let session, adapters;

async function download(name, onBytes) {
  const url = new URL(`model/${name}`, self.location);
  const cache = await caches?.open("llm-from-scratch-v1").catch(() => null);
  const saved = await cache?.match(url);
  const response = saved ?? (await fetch(url));
  if (!response.ok) throw new Error(`Could not download ${name} (${response.status})`);
  const chunks = [];
  let size = 0;
  for (const reader = response.body.getReader(); ; ) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    size += value.length;
    onBytes(value.length);
  }
  const bytes = new Uint8Array(size);
  let at = 0;
  for (const chunk of chunks) { bytes.set(chunk, at); at += chunk.length; }
  // Keep it for the next visit; a full disk only means downloading again
  if (!saved) await cache?.put(url, new Response(bytes)).catch(() => {});
  return bytes;
}

async function load(progress) {
  let received = 0;
  const onBytes = (n) => progress({ received: (received += n) });
  const names = [...Array(PARTS).keys()].map((i) => `gpt2.onnx.${i}`).concat("spam_disguise.bin", "instruct.bin");
  const files = await Promise.all(names.map((name) => download(name, onBytes)));
  progress({ starting: true });

  const model = new Uint8Array(files.slice(0, PARTS).reduce((sum, f) => sum + f.length, 0));
  let at = 0;
  for (const part of files.slice(0, PARTS)) { model.set(part, at); at += part.length; }
  session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"] });

  const read = (bytes) => {
    const all = new Float32Array(bytes.buffer);
    return {
      a: floats(all.slice(0, ADAPTER_SIZE), [2 * LAYERS, WIDTH, RANK]),
      b: floats(all.slice(ADAPTER_SIZE, 2 * ADAPTER_SIZE), [2 * LAYERS, RANK, WIDTH]),
      head: all.slice(2 * ADAPTER_SIZE),
    };
  };
  adapters = {
    base: read(new Uint8Array(2 * ADAPTER_SIZE * 4)), // all zeros: the original GPT-2
    spam: read(files[PARTS]),
    instruct: read(files[PARTS + 1]),
  };
}

function run(ids, adapter, layers = [LAYERS - 1], past = null) {
  const empty = () => floats(new Float32Array(0), [LAYERS, HEADS, 0, HEAD_WIDTH]);
  return session.run({
    ids: new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), [1, ids.length]),
    lora_a: adapters[adapter].a,
    lora_b: adapters[adapter].b,
    past_keys: past?.keys ?? empty(),
    past_values: past?.values ?? empty(),
    layers: ints(layers),
  });
}

function softmax(scores) {
  let max = -Infinity;
  for (const s of scores) if (s > max) max = s;
  const probs = Float32Array.from(scores, (s) => Math.exp(s - max));
  let sum = 0;
  for (const p of probs) sum += p;
  return probs.map((p) => p / sum);
}

function best(scores, k) {
  const top = [];
  for (let i = 0; i < scores.length; i++) {
    if (top.length < k || scores[i] > scores[top[top.length - 1]]) {
      let at = top.findIndex((j) => scores[i] > scores[j]);
      if (at < 0) at = top.length;
      top.splice(at, 0, i);
      if (top.length > k) top.pop();
    }
  }
  return top;
}

function choose(logits, temperature, topK) {
  if (temperature <= 0) return best(logits, 1)[0];
  const top = best(logits, topK);
  const probs = softmax(top.map((i) => logits[i] / temperature));
  let left = Math.random();
  for (let i = 0; i < top.length; i++) if ((left -= probs[i]) < 0) return top[i];
  return top[0];
}

let stopRequested = false;

async function generate({ prompt, adapter, maxTokens, temperature = 0, topK = 40 }, progress) {
  const ids = tokenize(prompt);
  if (!ids.length) throw new Error("Type something first.");
  if (ids.length + maxTokens > MAX_TOKENS) throw new Error("That text is too long for this model.");
  const made = [];
  let input = ids, past = null;
  while (made.length < maxTokens && !stopRequested) {
    const out = await run(input, adapter, undefined, past);
    const next = choose(out.logits.data, temperature, topK);
    if (next === END) break;
    made.push(next);
    progress({ text: decode(made) });
    input = [next];
    past = out;
    await new Promise((resolve) => setTimeout(resolve)); // lets a "stop" message in
  }
  return { ids, made, text: decode(made) };
}

function spamScores(results, layer) {
  // The spam adapter's own output layer: two rows of weights, then two biases
  const { head } = adapters.spam;
  return [0, 1].map((row) => {
    let sum = head[2 * WIDTH + row];
    for (let i = 0; i < WIDTH; i++) sum += head[row * WIDTH + i] * results[layer * WIDTH + i];
    return sum;
  });
}

// How far each word pushed the verdict: score the message again without it
async function explain({ text }, progress) {
  const words = text.match(/\S+/g), effects = [];
  const score = async (list) => {
    const { results } = await run(list.length ? tokenize(list.join(" ")) : [END], "spam");
    const [normal, spam] = spamScores(results.data, LAYERS - 1);
    return spam - normal;
  };
  const full = await score(words);
  for (let i = 0; i < words.length && !stopRequested; i++) {
    effects.push(full - (await score(words.toSpliced(i, 1))));
    progress({ done: i + 1, total: words.length });
    await new Promise((resolve) => setTimeout(resolve)); // lets a "stop" message in
  }
  return { words, effects };
}

// What each layer thinks after reading `ids`, and what the last token looks at
async function inspect({ ids, adapter }) {
  const out = await run(ids, adapter, [...Array(LAYERS).keys()]);
  const n = ids.length, attention = [];
  for (let layer = 0; layer < LAYERS; layer++) {
    attention.push([]);
    for (let head = 0; head < HEADS; head++) {
      const row = ((layer * HEADS + head) * n + n - 1) * n;
      attention[layer].push(Array.from(out.attention.data.subarray(row, row + n)));
    }
  }
  const guesses = [...Array(LAYERS).keys()].map((layer) => {
    const probs = softmax(out.logits.data.subarray(layer * VOCAB, (layer + 1) * VOCAB));
    return best(probs, 3).map((i) => [decode([i]), probs[i]]);
  });
  return { attention, guesses, spam: adapter === "spam" ? guesses.map((_, layer) => softmax(spamScores(out.results.data, layer))[1]) : null };
}

const actions = {
  load: (_, progress) => load(progress),
  generate,
  inspect,
  explain,
  tokens: ({ text }) => {
    const ids = tokenize(text);
    if (ids.length > 256) throw new Error("Please keep the text under 256 tokens, about 190 words.");
    return { ids };
  },
  words: ({ ids }) => ids.map((id) => decode([id])),
};

let queue = Promise.resolve();
self.onmessage = ({ data: { id, action, args } }) => {
  if (action === "stop") return void (stopRequested = true);
  // One job at a time: the model can't run twice at once
  queue = queue.then(async () => {
    stopRequested = false;
    try {
      const result = await actions[action](args, (progress) => self.postMessage({ id, progress }));
      self.postMessage({ id, result });
    } catch (error) {
      self.postMessage({ id, error: error.message });
    }
  });
};
