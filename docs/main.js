// Runs the DenseNet121 on one leaf photo, in this tab.
import * as ort from "./ort/ort.wasm.min.mjs";

const CLASSES = ["Early blight", "Healthy", "Late blight"]; // the model's output order
const SIZE = 224;
const MAX_PIXELS = 4e6; // iPhones draw nothing on a canvas above about 16.7 million pixels
const $ = (id) => document.getElementById(id);

ort.env.wasm.wasmPaths = new URL("./ort/", import.meta.url).href;
ort.env.wasm.numThreads = 1; // GitHub Pages does not send the headers threads need

let session;
let newest = 0; // a click during a run replaces it

function say(text, error = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", error);
}

async function download(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  const total = 30; // MB
  const chunks = [];
  let received = 0;
  for (const reader = response.body.getReader(); ; ) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    say(`Loading the model, ${Math.round(received / 1e6)} of ${total} MB`);
  }
  return new Uint8Array(await new Blob(chunks).arrayBuffer());
}

// Nearest-neighbour resize to 224 x 224, raw 0-255 RGB: what Keras did in training.
function toTensor(image) {
  const canvas = document.createElement("canvas");
  const scale = Math.min(1, Math.sqrt(MAX_PIXELS / (image.naturalWidth * image.naturalHeight)));
  const width = (canvas.width = Math.max(1, Math.floor(image.naturalWidth * scale)));
  const height = (canvas.height = Math.max(1, Math.floor(image.naturalHeight * scale)));
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.drawImage(image, 0, 0, width, height);
  const { data } = context.getImageData(0, 0, width, height);
  canvas.width = canvas.height = 0; // phones are slow to give this memory back
  const input = new Float32Array(SIZE * SIZE * 3);
  for (let y = 0, i = 0; y < SIZE; y++) {
    const row = Math.floor(((y + 0.5) * height) / SIZE) * width;
    for (let x = 0; x < SIZE; x++) {
      const from = (row + Math.floor(((x + 0.5) * width) / SIZE)) * 4;
      input[i++] = data[from];
      input[i++] = data[from + 1];
      input[i++] = data[from + 2];
    }
  }
  return new ort.Tensor("float32", input, [1, SIZE, SIZE, 3]);
}

// decode() can refuse a photo that the browser does show, so ask the image itself too.
async function opened(photo) {
  await photo.decode().catch(() => {});
  if (!photo.complete) await new Promise((done) => (photo.onload = photo.onerror = done));
  return photo.naturalWidth > 0;
}

// On a phone the answer is below the samples: bring it into view.
function showAnswer() {
  if (!matchMedia("(max-width: 48rem)").matches) return;
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  document.querySelector(".run-line").scrollIntoView({ behavior: still ? "auto" : "smooth", block: "start" });
}

async function classify(source, sample) {
  const run = ++newest;
  const photo = $("photo");
  photo.alt = sample ? `Sample leaf: ${sample.title}` : "Your photo";
  $("result").hidden = false;
  $("answer").textContent = "Reading the leaf...";
  $("truth").textContent = "";
  for (const bar of $("bars").children) {
    bar.className = "";
    bar.querySelector(".value").textContent = "";
    bar.querySelector(".fill").style.width = "0";
  }
  let url;
  try {
    url = await source;
  } catch {
    if (run !== newest) return;
    $("answer").textContent = "No result";
    for (const radio of document.querySelectorAll("[name=sample]")) radio.checked = false; // so it can be tapped again
    return say("This sample leaf did not download. Check your connection and tap it again.", true);
  }
  if (run !== newest) return;
  photo.src = url;
  const ok = await opened(photo);
  if (run !== newest) return;
  if (!ok) {
    $("answer").textContent = "No result";
    return say("This browser cannot open that file. If it is an iPhone HEIC photo, save it as a JPEG first, or take a screenshot of it.", true);
  }
  if (!session) return;
  say("Classifying...");
  await new Promise((done) => setTimeout(done, 30)); // let the page draw first
  const start = performance.now();
  let probs;
  try {
    ({ probs } = await session.run({ image: toTensor(photo) }));
  } catch (error) {
    console.error(error);
    if (run !== newest) return;
    $("answer").textContent = "No result";
    return say("The model could not run on this photo. Try a smaller one, or reload the page.", true);
  }
  if (run !== newest) return;
  const values = [...probs.data];
  const top = values.indexOf(Math.max(...values));
  [...$("bars").children].forEach((bar, i) => {
    bar.classList.toggle("top", i === top);
    bar.querySelector(".value").textContent = `${(values[i] * 100).toFixed(1)}%`;
    bar.querySelector(".fill").style.width = `${values[i] * 100}%`;
  });
  $("answer").textContent = `Model says: ${CLASSES[top]}`;
  $("truth").textContent = !sample
    ? "Your own photo, so there is no label to check against. The model always answers with one of its three classes, even if the photo is not a potato leaf."
    : `Dataset label: ${sample.label}. ${sample.label === CLASSES[top] ? "Correct." : "Wrong."}`;
  say(`Done in ${((performance.now() - start) / 1000).toFixed(1)} s on this device.`);
  window.lastResult = values; // read by scripts/check_browser.mjs
}

// Each sample is downloaded once and kept, so choosing one does not depend on the connection.
function leaf(sample) {
  sample.url ??= (async () => {
    for (let attempt = 1; ; attempt++) {
      try {
        const response = await fetch(`samples/${sample.file}`);
        if (!response.ok) throw new Error(`${sample.file}: HTTP ${response.status}`);
        return URL.createObjectURL(await response.blob());
      } catch (error) {
        if (attempt === 3) {
          sample.url = undefined; // the next tap starts over
          throw error;
        }
        await new Promise((done) => setTimeout(done, 400 * attempt));
      }
    }
  })();
  return sample.url;
}

const samples = await (await fetch("samples/samples.json")).json();
let current = () => choose(samples[0]);
const choose = (sample) => classify(leaf(sample), sample);

samples.forEach((sample, i) => {
  const item = document.createElement("li");
  item.innerHTML = `<label><img alt="" width="256" height="256">
    <input type="radio" name="sample" ${i ? "" : "checked"}><span class="sample-title">${sample.title}</span>
    <span class="sample-facts">Label: ${sample.label.toLowerCase()}</span></label>`;
  leaf(sample).then((url) => (item.querySelector("img").src = url), () => {});
  item.querySelector("input").addEventListener("change", () => {
    (current = () => choose(sample))();
    leaf(sample).then((url) => (item.querySelector("img").src = url), () => {});
    showAnswer();
  });
  $("samples").append(item);
});

let lastUrl;
$("file").addEventListener("click", ({ target }) => (target.value = "")); // so the same photo can be picked twice
$("file").addEventListener("change", ({ target }) => {
  const file = target.files[0];
  if (!file) return;
  const url = URL.createObjectURL(file);
  if (lastUrl) URL.revokeObjectURL(lastUrl);
  lastUrl = url;
  for (const radio of document.querySelectorAll("[name=sample]")) radio.checked = false;
  (current = () => classify(url))();
  showAnswer();
});

try {
  session = await ort.InferenceSession.create(await download("models/densenet121.onnx"));
  await current();
} catch (error) {
  console.error(error);
  say("The model could not be loaded or run in this browser. Reload the page to try again.", true);
}
