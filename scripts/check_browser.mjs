// Open the demo in Chrome and compare each sample's answer with Keras'. The class must be the same;
// probabilities may move a little on borderline leaves, as Chrome decodes JPEG files differently.
// npm i playwright, serve docs/ (python -m http.server -d docs 8123), then: node scripts/check_browser.mjs
import { chromium } from "playwright";
import { readFileSync } from "node:fs";

const url = process.argv[2] ?? "http://127.0.0.1:8123/";
const shots = process.argv[3];
const samples = JSON.parse(readFileSync(new URL("../docs/samples/samples.json", import.meta.url)));
const browser = await chromium.launch({ channel: "chrome" });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
const problems = [];
page.on("pageerror", (e) => problems.push(e.message));
page.on("response", (r) => r.status() >= 400 && problems.push(`${r.status()} ${r.url()}`));
await page.goto(url);
let worst = 0;
const top = (v) => v.indexOf(Math.max(...v));
for (const [i, sample] of samples.entries()) {
  if (i) {
    await page.evaluate(() => (window.lastResult = null));
    await page.locator("[name=sample]").nth(i).check();
  }
  await page.waitForFunction(() => window.lastResult, null, { timeout: 120000 });
  const got = await page.evaluate(() => window.lastResult);
  if (top(got) !== top(sample.keras)) problems.push(`${sample.file}: another class than Keras`);
  worst = Math.max(worst, ...got.map((v, k) => Math.abs(v - sample.keras[k])));
  console.log(sample.file, got.map((v) => v.toFixed(4)).join(" "), "Keras", sample.keras.join(" "), await page.textContent("#status"));
}
if (shots) {
  await page.locator("[name=sample]").nth(0).check();
  await page.waitForFunction(() => document.querySelector("#status").textContent.startsWith("Done"));
  await page.waitForTimeout(400);
  await page.screenshot({ path: `${shots}/top.jpg`, type: "jpeg", quality: 85 });
  await page.screenshot({ path: `${shots}/full.png`, fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: `${shots}/phone.png` });
  console.log("phone overflow px", await page.evaluate(() => document.documentElement.scrollWidth - innerWidth));
}
await browser.close();
console.log("largest difference", worst.toFixed(4), "problems", problems);
process.exit(problems.length ? 1 : 0);
