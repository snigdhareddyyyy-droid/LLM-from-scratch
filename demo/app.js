const $ = (id) => document.getElementById(id);
const percent = (p) => (p > 0 && p < 0.001 ? "<0.1%" : `${(100 * p).toFixed(1)}%`);
const shown = (token) => token.replace(/\n/g, "↵").trim() || (token.includes("\n") ? "↵" : "space");

const MODES = {
  write: {
    label: "Start of the text", go: "Continue it", adapter: "base",
    examples: ["The Eiffel Tower is in the city of", "Once upon a time, a small robot", "The best way to learn how something works is"],
  },
  instruct: {
    label: "Instruction", go: "Answer", adapter: "instruct",
    examples: ["What is the opposite of 'light'?", "What is a synonym of 'luminous'?", "Rewrite this sentence in the past tense: She walks to school."],
  },
  spam: {
    label: "Message", go: "Check it", adapter: "spam",
    examples: ["Congratulations! Claim your free $1000 prize now", "Are we still on for dinner tonight?", "You have won a free prize, call now", "WINNER!! Text CLAIM to 87121 to get your fr33 c45h pr1z3 today", "Y0u h4ve w0n a fr33 pr1ze, c4ll n0w"],
  },
};

let mode = "write", ready = false, busy = false;
// What the lower half shows: the tokens read, the chosen one, and results per token
let view = null;

// --- Talking to the worker -------------------------------------------------
let worker, nextId = 0;
const waiting = new Map();
function ask(action, args, onProgress) {
  return new Promise((resolve, reject) => {
    const id = nextId++;
    waiting.set(id, { resolve, reject, onProgress });
    worker.postMessage({ id, action, args });
  });
}
function startWorker() {
  worker = new Worker("worker.js", { type: "module" });
  worker.onmessage = ({ data }) => {
    const job = waiting.get(data.id);
    if (data.progress) return job.onProgress?.(data.progress);
    waiting.delete(data.id);
    data.error ? job.reject(new Error(data.error)) : job.resolve(data.result);
  };
  worker.onerror = () => {
    for (const job of waiting.values()) job.reject(new Error("The model could not start. Check your connection and reload the page."));
    waiting.clear();
  };
}

// --- Loading ---------------------------------------------------------------
$("load").onclick = async () => {
  $("load").disabled = true;
  $("bar").hidden = false;
  $("load-note").className = "";
  startWorker();
  try {
    await ask("load", null, ({ received, starting }) => {
      $("bar").value = starting ? 100 : Math.min(99, received / 1.427e6);
      $("load-note").textContent = starting ? "Starting the model…" : `Downloading: ${Math.round(received / 1e6)} of 143 MB`;
    });
    ready = true;
    $("loader").hidden = true;
    $("text").focus();
  } catch (error) {
    worker.terminate();
    waiting.clear();
    $("load").disabled = false;
    $("load").textContent = "Try again";
    $("load-note").textContent = error.message;
    $("load-note").className = "error";
    $("bar").hidden = true;
  }
  updateButtons();
};

function updateButtons() {
  $("go").disabled = !ready || busy;
  $("go").textContent = MODES[mode].go;
  $("stop").hidden = !busy;
  if (!busy) $("status").textContent = ready ? "" : "Load the model first.";
}

// --- Asking ----------------------------------------------------------------
function setMode(next) {
  mode = next;
  for (const tab of document.querySelectorAll("[role=tab]")) {
    const on = tab.dataset.mode === mode;
    tab.ariaSelected = String(on);
    tab.tabIndex = on ? 0 : -1;
    if (on) $("form").setAttribute("aria-labelledby", tab.id);
  }
  $("text-label").textContent = MODES[mode].label;
  $("text").value = MODES[mode].examples[0];
  $("sampling").hidden = mode !== "write";
  $("answer").replaceChildren();
  $("examples").replaceChildren(...MODES[mode].examples.map((text) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = text;
    button.onclick = () => ($("text").value = text);
    return button;
  }));
  updateButtons();
}
const tabs = [...document.querySelectorAll("[role=tab]")];
tabs.forEach((tab, i) => {
  tab.onclick = () => { if (!busy) setMode(tab.dataset.mode); };
  tab.onkeydown = ({ key }) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[key];
    if (!step || busy) return;
    const next = tabs[(i + step + tabs.length) % tabs.length];
    setMode(next.dataset.mode);
    next.focus();
  };
});
$("temperature").oninput = () => ($("temperature-value").textContent = $("temperature").value);
$("stop").onclick = () => worker.postMessage({ action: "stop" });

function addAnswer(title) {
  const box = document.createElement("div"), heading = document.createElement("h3"), body = document.createElement("p");
  heading.textContent = title;
  box.append(heading, body);
  $("answer").append(box);
  return body;
}

// Colours each word by how far removing it moved the verdict
function drawEffects(box, words, effects) {
  const most = Math.max(...effects.map(Math.abs), 1e-9);
  box.className = "effects";
  box.replaceChildren(...effects.flatMap((effect, i) => {
    const mark = document.createElement("mark");
    mark.textContent = words[i];
    mark.className = effect > 0 ? "to-spam" : "to-fine";
    mark.style.setProperty("--w", (Math.abs(effect) / most).toFixed(3));
    mark.title = `${effect > 0 ? "Towards spam" : "Towards fine"}: ${Math.abs(effect).toFixed(1)}`;
    return [mark, " "];
  }));
  const strongest = (sign) => {
    const order = effects.map((_, i) => i).filter((i) => sign * effects[i] > 0.15 * most);
    return order.sort((a, b) => sign * (effects[b] - effects[a])).slice(0, 3).map((i) => `“${words[i]}”`).join(", ") || "nothing much";
  };
  const note = document.createElement("div");
  note.className = "hint";
  for (const [name, sign] of [["to-spam", 1], ["to-fine", -1]]) {
    const line = document.createElement("div"), key = document.createElement("mark");
    key.className = name;
    key.style.setProperty("--w", 1);
    key.textContent = sign > 0 ? "Towards spam" : "Towards fine";
    line.append(key, ` ${strongest(sign)}`);
    note.append(line);
  }
  if (effects.length < words.length) note.append(`Stopped after ${effects.length} of ${words.length} words.`);
  box.after(note);
}

// The prompt style that the instruction adapter was trained on
const instructionPrompt = (text) =>
  "Below is an instruction that describes a task. Write a response that appropriately completes the request." +
  `\n\n### Instruction:\n${text}\n\n### Response:\n`;

$("form").onsubmit = async (event) => {
  event.preventDefault();
  if (!ready || busy) return;
  const text = $("text").value.trim();
  if (!text) return void ($("status").textContent = "Type something first.");
  busy = true;
  updateButtons();
  $("answer").replaceChildren();
  $("status").textContent = "Thinking…";
  let message = "";
  try {
    if (mode === "spam") {
      const { ids } = await ask("tokens", { text });
      await show(ids, "spam", ids.length - 1);
      const spam = view.results.get(ids.length - 1).spam.at(-1);
      const body = addAnswer("Verdict");
      body.className = "verdict";
      body.textContent = spam > 0.5 ? "Looks like spam" : "Looks fine";
      const detail = document.createElement("p");
      detail.textContent = `Chance of spam: ${percent(spam)}`;
      body.after(detail);
      const why = addAnswer("What drove it");
      const { words, effects } = await ask("explain", { text }, ({ done, total }) =>
        (why.textContent = `Trying it without each word: ${done} of ${total}`));
      drawEffects(why, words, effects);
    } else {
      const prompt = mode === "instruct" ? instructionPrompt(text) : text;
      const { ids: promptIds } = await ask("tokens", { text: prompt });
      const body = addAnswer(mode === "instruct" ? "After finetuning" : "Continuation");
      const options = mode === "write"
        ? { maxTokens: 40, temperature: Number($("temperature").value) } : { maxTokens: 50 };
      const write = (made) => {
        body.textContent = mode === "write" ? made : made.trim();
        if (mode === "write") {
          const start = document.createElement("span");
          start.className = "prompt";
          start.textContent = text;
          body.prepend(start);
        }
      };
      const result = await ask("generate", { prompt, adapter: MODES[mode].adapter, ...options }, (p) => write(p.text));
      write(result.text || (mode === "write" ? "" : "(no answer)"));
      if (mode === "instruct") {
        const before = addAnswer("Before: the original GPT-2");
        const original = await ask("generate", { prompt, adapter: "base", ...options }, (p) => (before.textContent = p.text.trim()));
        before.textContent = original.text.trim() || "(no answer)";
      }
      await show([...promptIds, ...result.made], MODES[mode].adapter, promptIds.length - 1);
    }
  } catch (error) {
    message = error.message;
  }
  busy = false;
  updateButtons();
  $("status").textContent = message;
};

// --- Looking inside --------------------------------------------------------
async function show(ids, adapter, selected) {
  const words = await ask("words", { ids });
  view = { ids, words, adapter, selected, results: new Map() };
  drawTokens();
  await select(selected);
}

async function select(index) {
  const current = view;
  current.selected = index;
  if (!current.results.has(index)) {
    if (!current.ids) return; // the opening example only has stored results
    $("tokens").ariaBusy = "true";
    current.results.set(index, await ask("inspect", { ids: current.ids.slice(0, index + 1), adapter: current.adapter }));
    $("tokens").ariaBusy = "false";
  }
  if (view === current && current.selected === index) drawInside();
}

function drawTokens() {
  $("tokens").replaceChildren(...view.words.flatMap((word, i) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = word.replace(/\n/g, "↵");
    button.onclick = () => select(i).catch((error) => ($("status").textContent = error.message));
    return word.includes("\n") ? [button, document.createElement("br")] : [button];
  }));
}

function row(cells) {
  const tr = document.createElement("tr");
  tr.append(...cells.map((cell) => {
    const td = document.createElement("td");
    if (typeof cell === "number") {
      const bar = document.createElement("div"), fill = document.createElement("i"), label = document.createElement("span");
      bar.className = "bar";
      fill.style.setProperty("--p", cell);
      label.textContent = percent(cell);
      bar.append(fill, label);
      td.append(bar);
    } else td.textContent = cell;
    return td;
  }));
  return tr;
}

function drawInside() {
  const { words, selected, results, adapter } = view;
  const { guesses, spam, attention } = results.get(selected);
  const word = shown(words[selected]);
  $("inside-note").textContent = `The model reads left to right in small pieces of text called tokens. This shows its state just after reading “${word}”. Choose any other piece to move there.`;

  // Layer by layer
  $("layers-title").textContent = spam ? "Spam score after each layer" : "Its next-word guess after each layer";
  $("layers-hint").textContent = spam
    ? "The score if the model stopped at that layer. Only the last one is used."
    : "The likeliest next word if the model stopped at that layer. The last one is its real prediction.";
  const head = document.createElement("tr");
  for (const title of spam ? ["Layer", "Chance of spam"] : ["Layer", "Guess", "How sure"]) {
    const th = document.createElement("th");
    th.textContent = title;
    head.append(th);
  }
  $("layers").tHead.replaceChildren(head);
  $("layers").tBodies[0].replaceChildren(...guesses.map((guess, i) => {
    const tr = row(spam ? [String(i + 1), spam[i]] : [String(i + 1), shown(guess[0][0]), guess[0][1]]);
    if (!spam) tr.title = guess.map(([w, p]) => `${shown(w)} ${percent(p)}`).join(", ");
    return tr;
  }));

  // Attention
  const heads = attention[$("layer").value - 1];
  const weights = $("head").value === "all"
    ? heads[0].map((_, i) => heads.reduce((sum, h) => sum + h[i], 0) / heads.length)
    : heads[$("head").value - 1];
  // The first token usually soaks up most attention, so shading compares the rest
  const strongest = Math.max(...weights.slice(1), 1e-9);
  [...$("tokens").querySelectorAll("button")].forEach((button, i) => {
    const w = weights[i];
    button.ariaPressed = String(i === selected);
    button.style.setProperty("--w", w === undefined ? 0 : Math.min(1, w / strongest).toFixed(3));
    button.title = w === undefined ? "Not read yet at this point" : `${percent(w)} of the attention`;
  });
  const order = weights.map((_, i) => i).sort((a, b) => weights[b] - weights[a]).slice(0, 6);
  $("looked").tBodies[0].replaceChildren(...order.map((i) => row([shown(words[i]), weights[i]])));
  $("first-note").textContent = weights[0] > 0.4 && selected > 0
    ? `The first word often collects attention that isn't needed elsewhere, so it isn't used to set the shading.` : "";
}

for (let i = 1; i <= 12; i++) {
  $("layer").add(new Option(i, i));
  $("head").add(new Option(i, i));
}
$("head").add(new Option("Average", "all"), 0);
$("layer").value = 10;
$("head").value = "all";
$("layer").onchange = $("head").onchange = () => view?.results.has(view.selected) && drawInside();

// --- Opening view: a stored result, so there is something to see before loading
setMode("write");
const example = await (await fetch("example.json")).json();
if (!view) {
  view = { words: example.words, adapter: "base", results: new Map(example.results.map((r, i) => [i, r])) };
  drawTokens();
  await select(example.words.length - 1);
}
