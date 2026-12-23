// Shows the customer's message and "typing..." while we answer, and keeps the newest message in view.
"use strict";

const log = document.getElementById("log");
const form = document.getElementById("send");
const box = form.elements.text;
const pending = document.getElementById("pending");

let sent = "";
let shown = "";
let atNewest = true;

function scrollToNewest() {
  log.scrollTop = log.scrollHeight;
}

log.addEventListener("scroll", () => {
  atNewest = log.scrollHeight - log.scrollTop - log.clientHeight < 40;
});

// The phone keyboard makes the list shorter, which would hide the newest message.
window.addEventListener("resize", () => {
  if (atNewest) scrollToNewest();
});

// htmx has already read the form by now, so the box can be emptied.
document.body.addEventListener("htmx:beforeRequest", (event) => {
  if (event.detail.elt !== form) return;
  sent = box.value;
  box.value = "";
  document.getElementById("pending-text").textContent = sent;
  pending.hidden = false;
  scrollToNewest();
});

// An unchanged list is left alone, so a link being pressed or text being selected survives the poll.
document.body.addEventListener("htmx:beforeSwap", (event) => {
  if (event.detail.serverResponse === shown) event.detail.shouldSwap = false;
  else shown = event.detail.serverResponse;
});

document.body.addEventListener("htmx:afterSwap", () => {
  if (atNewest) scrollToNewest();
});

document.body.addEventListener("htmx:afterRequest", (event) => {
  if (event.detail.elt !== form) return;
  pending.hidden = true;
  // Not sent: give the customer their text back.
  if (!event.detail.successful && !box.value) box.value = sent;
});

scrollToNewest();
