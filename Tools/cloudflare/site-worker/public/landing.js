// The landing's sequence: the icon arrives, the greeting is dictated into the page, then the download appears.
// The greeting's sentences are the page's own text (#said, one span each), so crawlers and screen readers get it
// without running this; the misheard first guess for the app's name is the stage's data-revision.
import { start } from "/dictation.js";

const stage = document.getElementById("stage");
const sentences = [...document.querySelectorAll("#said > span")].map((span) => span.textContent);
const reveal = (id) => document.getElementById(id).classList.add("shown");

requestAnimationFrame(() => requestAnimationFrame(() => reveal("icon")));
start(stage, sentences, stage.dataset.revision).then(() => reveal("actions"));
