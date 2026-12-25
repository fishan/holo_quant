const $ = id => document.getElementById(id);
const P = D.public, NIGHTS = Object.fromEntries(P.nights.map(n => [n.date, n]));
const LAST = P.nights[P.nights.length - 1].date;
const iso = d => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
const human = s => s.split("-").reverse().join(".");
// A night is named by the date of its evening; `hours` after midnight still belong to the previous evening.
const nightOf = hours => { const d = new Date(); d.setHours(d.getHours() - hours); return iso(d); };
async function sha(x) {
  const b = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(JSON.stringify(x)));
  return [...new Uint8Array(b)].map(v => v.toString(16).padStart(2, "0")).join("");
}
const load = (key, empty) => JSON.parse(localStorage.getItem(key) || JSON.stringify(empty));
const save = (key, x) => localStorage.setItem(key, JSON.stringify(x));
function download(name, x) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(x, null, 1)], {type: "application/json"}));
  a.download = name; a.click();
}
function show(...ids) { document.querySelectorAll("section").forEach(s => s.hidden = !ids.includes(s.id)); }
window.addEventListener("error", e => { $("fault").hidden = false; $("fault").textContent = "Ошибка: " + e.message; });
window.addEventListener("unhandledrejection", e => { $("fault").hidden = false; $("fault").textContent = "Ошибка: " + e.reason; });
