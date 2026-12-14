"use strict";

const $ = id => document.getElementById(id);
const settings = [[55, 92, 2], [62, 100, 0], [85, 100, 0]];
const sliders = ["temperature", "top_p", "min_p"];
const presets = [...document.querySelectorAll("[data-preset]")];
const examples = [
  "Lucy heard a frog singing outside her window.",
  "It was time for bed. Lily hugged her teddy bear.",
  "That night, Lily had a dream.",
  "One sunny day, Mia was walking along the beach.",
  "It was Tom's birthday. His dad gave him a big box.",
  "One day, a boy named Leo made a red kite with his dad.",
  "On the way to school, Sam heard a tiny meow inside his bag.",
  "Mia had one egg left and two hungry friends at her door.",
  "When the rain stopped, Ben saw a trail of wet footprints in the kitchen.",
  $("prompt").value,
];
let index = 0;
let online = false;
let saved = false;
let busy = false;
let shuffled = false;
let deviceInfo = "";
let lastSeed = null;

function showSettings() {
  for (const id of sliders) {
    const slider = $(id);
    const value = (slider.valueAsNumber / 100).toFixed(2);
    const progress = (slider.valueAsNumber - slider.min) / (slider.max - slider.min);
    slider.style.setProperty("--fill", progress * 100 + "%");
    slider.setAttribute("aria-valuetext", value);
    $(id + "Out").value = value;
  }
  presets.forEach((button, i) => {
    const selected = settings[i].every((v, j) => v === Number($(sliders[j]).value));
    button.setAttribute("aria-pressed", selected);
  });
}

function preset(i) {
  settings[i].forEach((value, j) => $(sliders[j]).value = value);
  showSettings();
}

sliders.forEach(id => $(id).oninput = showSettings);
presets.forEach((button, i) => button.onclick = () => preset(i));

function randomSeed() {
  const n = crypto.getRandomValues(new Uint32Array(1))[0];
  $("seed").value = String(n) === $("seed").value ? (n + 1) >>> 0 : n;
}

$("seed").oninput = () => {
  shuffled = false;
  $("lock").checked = $("seed").value !== "";
};
$("lock").onchange = () => {
  shuffled = false;
  if ($("lock").checked && !$("seed").value) randomSeed();
  if (!$("lock").checked) $("seed").value = "";
};
$("shuffle").onclick = () => {
  randomSeed();
  shuffled = true;
};
$("reuse").onclick = () => {
  $("seed").value = lastSeed;
  $("seed").oninput();
};

function clearStory() {
  $("facts").textContent = deviceInfo;
  $("copy").disabled = true;
  $("copyLabel").textContent = "Copy story";
  $("blank").hidden = false;
  for (const id of ["story", "finish", "latency"]) $(id).hidden = true;
  for (const id of ["opening", "text"]) $(id).textContent = "";
  for (const id of ["speed", "count", "first", "total"]) $(id).textContent = "—";
}

function updateOpening() {
  clearStory();
  const field = $("prompt");
  $("length").textContent = field.value.length + " / 1023";
  const valid = field.value.trim() && !/[^\x20-\x7E]/.test(field.value);
  field.setCustomValidity(valid ? "" : "Enter one line of printable ASCII text.");
}

$("prompt").oninput = updateOpening;
$("example").onclick = () => {
  $("prompt").value = examples[index++ % examples.length];
  updateOpening();
};
$("prompt").onkeydown = event => {
  if (event.key === "Enter") {
    event.preventDefault();
    if (online && !busy) $("form").requestSubmit();
  }
};

function controls() {
  for (const field of $("form").elements) field.disabled = busy || saved;
  $("send").disabled = busy || !online;
  $("check").disabled = busy;
  $("reuse").disabled = busy;
}

function board({board: b, port}) {
  online = !saved;
  $("state").dataset.mode = saved ? "saved" : "on";
  $("state").textContent = saved ? "Saved example" : "Connected · " + port;
  $("specs").textContent = b.cpu_hz / 1e6 + " MHz · " + b.psram_bytes / 1048576 + " MiB";
  deviceInfo = [
    "ESP32-S3 · " + $("specs").textContent + " PSRAM · ESP-IDF " + b.idf,
    "30M model · " + b.model_bytes.toLocaleString() + " bytes",
    "Model SHA-256  " + b.model_sha256,
    "Firmware ELF  " + b.elf_sha256,
  ].join("\n");
  $("facts").textContent = deviceInfo;
}

function plot(values) {
  if (!values || values.length < 2) return;
  const sorted = [...values].sort((a, b) => a - b);
  const ms = p => (sorted[Math.ceil(p * sorted.length) - 1] / 1000).toFixed(2) + " ms";
  $("percentiles").textContent = "p50 " + ms(0.5) + " · p95 " + ms(0.95);
  $("plot").setAttribute("aria-label", "Token latency over time, " + $("percentiles").textContent);
  const points = values.map((v, i) => {
    const x = i * 600 / (values.length - 1);
    const y = 42 - v * 40 / sorted.at(-1);
    return x.toFixed(2) + "," + y.toFixed(2);
  }).join(" ");
  $("trace").setAttribute("points", points);
  $("area").setAttribute("points", "0,42 " + points + " 600,42");
  $("latency").hidden = false;
}

function story({run, sampling}) {
  const ended = run.ids.at(-1) === 0;
  const temp = (sampling.temperature / 100).toFixed(2);
  $("opening").textContent = run.prompt;
  $("text").textContent = ended ? run.text.replace(/<\|endoftext\|>$/, "") : run.text;
  $("ending").textContent = (ended ? "End of story" : "Token limit") + " · T " + temp;
  if (saved) $("ending").textContent += " · Seed " + run.seed;
  lastSeed = run.seed;
  $("reuse").textContent = "Use seed " + lastSeed;
  $("blank").hidden = true;
  $("story").hidden = false;
  $("finish").hidden = false;
  $("copy").disabled = false;
  $("story").scrollTop = 0;
  $("count").textContent = run.ids.length;
  $("speed").textContent = (run.ids.length * 1e6 / run.decode_us).toFixed(1);
  $("first").textContent = (run.ttft_us / 1000).toFixed(1);
  $("total").textContent = (run.host_delivery_us / 1000).toFixed(0);
  $("facts").textContent += [
    "", "Seed " + lastSeed + " · " + run.input_ids.length + " input tokens",
    "Temperature " + temp + " · Top P " + sampling.top_p / 100 + " · Min P " + sampling.min_p / 100,
    "Word guard " + (sampling.guard ? "on" : "off"),
    "Prefill " + (run.prefill_us / 1000).toFixed(2) + " ms · Decode " + (run.decode_us / 1000).toFixed(2) + " ms",
  ].join("\n");
  plot(run.latency_us);
}

function savedExample({run, sampling}) {
  saved = true;
  $("form").classList.add("saved");
  for (const id of ["example", "shuffle", "send", "check", "reuse"]) $(id).hidden = true;
  $("hint").hidden = false;
  $("prompt").value = run.prompt;
  $("tokens").value = run.ids.length;
  $("seed").value = run.seed;
  $("seed").oninput();
  $("guard").checked = Boolean(sampling.guard);
  for (const id of sliders) $(id).value = sampling[id];
  showSettings();
  updateOpening();
}

async function request(path, options = {}) {
  const response = await fetch(path, {...options, signal: AbortSignal.timeout(path === "/generate" ? 315000 : 12000)});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}

async function exchange(payload) {
  if (busy) return;
  busy = true;
  controls();
  $("error").hidden = true;
  $("deviceDetails").open = false;
  if (payload) $("action").textContent = "Generating…";
  try {
    let data;
    if (payload) {
      data = await request("/generate", {
        method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload),
      });
    } else {
      data = await request("/status", {headers: {"X-Booltree": "1"}});
      if (data.saved) savedExample(data);
    }
    board(data);
    if (data.run) story(data);
    if (payload && matchMedia("(max-width:800px)").matches) {
      $("monitor").scrollIntoView({block: "nearest"});
    }
  } catch (error) {
    online = false;
    deviceInfo = "";
    $("specs").textContent = "";
    clearStory();
    $("state").dataset.mode = "off";
    $("state").textContent = saved ? "Unavailable" : "Disconnected";
    $("error").textContent = error.message === "Failed to fetch"
      ? "Restart the local Booltree server and refresh this page." : error.message;
    $("error").hidden = false;
  } finally {
    busy = false;
    $("action").textContent = "Generate on ESP32";
    controls();
  }
}

$("check").onclick = () => {
  clearStory();
  $("state").dataset.mode = "checking";
  $("state").textContent = "Connecting";
  exchange();
};
$("form").onsubmit = event => {
  event.preventDefault();
  if (!online || busy) return;
  // A trailing space becomes an isolated BPE token.
  $("prompt").value = $("prompt").value.trimEnd();
  updateOpening();
  if (!$("lock").checked && !shuffled) randomSeed();
  shuffled = false;
  const sampling = {index: 0};
  for (const id of sliders) sampling[id] = Number($(id).value);
  exchange({
    prompt: $("prompt").value, tokens: Number($("tokens").value), seed: Number($("seed").value),
    guard: $("guard").checked, sampling,
  });
};
$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("story").textContent);
    $("copyLabel").textContent = "Copied";
    setTimeout(() => $("copyLabel").textContent = "Copy story", 1600);
  } catch {
    getSelection().selectAllChildren($("story"));
    $("copyLabel").textContent = "Copy selection";
  }
};
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && $("deviceDetails").open) {
    $("deviceDetails").open = false;
    $("deviceDetails").querySelector("summary").focus();
  }
});
document.addEventListener("click", event => {
  if (!$("deviceDetails").contains(event.target)) $("deviceDetails").open = false;
});

showSettings();
updateOpening();
exchange();
