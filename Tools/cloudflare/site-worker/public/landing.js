// The landing's sequence: the icon arrives, the greeting is dictated into the page, then the download appears, then
// «Что нового» under it.
// The greeting's sentences are the page's own text (#said, one span each), so crawlers and screen readers get it
// without running this; the misheard first guess for the app's name is the stage's data-revision.
import { start } from "/dictation.js";

// A phone can't use the Mac download: its own app takes that place, and the greeting speaks of the phone. Done before the
// greeting is read below, so nothing changes in front of the visitor. iPads keep the Mac page: there is no app for them.
const phone = /iPhone|iPod/.test(navigator.userAgent) ? "iphone" : /Android/.test(navigator.userAgent) ? "android" : null;
if (phone) {
  const template = document.querySelector(`template[data-phone="${phone}"]`);
  document.getElementById("actions").replaceChildren(template.content);
  for (const word of document.querySelectorAll("[data-for]")) word.textContent = template.dataset[word.dataset.for];
}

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
