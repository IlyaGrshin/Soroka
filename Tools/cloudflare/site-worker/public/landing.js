// The landing's sequence: the icon arrives, the greeting is dictated into the page, then the download appears, then
// «Что нового» under it.
// The greeting's sentences are the page's own text (#said, one span each), so crawlers and screen readers get it
// without running this; the misheard first guess for the app's name is the stage's data-revision.
import { start } from "/dictation.js";

const stage = document.getElementById("stage");
const sentences = [...document.querySelectorAll("#said > span")].map((span) => span.textContent);
const reveal = (id) => document.getElementById(id).classList.add("shown");

requestAnimationFrame(() => requestAnimationFrame(() => reveal("icon")));
start(stage, sentences, stage.dataset.revision).then(() => {
  reveal("actions");
  // «Что нового» arrives once the download has (its first transition ends; no transitions with Reduce Motion).
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) reveal("changelog");
  else document.getElementById("actions").addEventListener("transitionend", () => reveal("changelog"), { once: true });
});

// The language switch remembers the choice, so the Worker stops sending this browser to its Accept-Language page.
document.querySelector("a.language").addEventListener("click", (event) => {
  const lang = event.currentTarget.getAttribute("hreflang");
  document.cookie = `lang=${lang}; Path=/; Max-Age=31536000; SameSite=Lax; Secure`;
});
