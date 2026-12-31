import "@fontsource-variable/manrope";
import "./style.css";
import {
  asset, CONDITION, conditionOf, count, kindName, LEVEL, load, MOTION,
  type Basemap, type Drive, type Listed, type Spot,
} from "./data";
import type { DriveMap } from "./map";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const esc = (s: string) => s.replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);
const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
const km = (m: number) => `${(m / 1000).toFixed(1)} km`;
const desktop = matchMedia("(min-width: 900px)");

let drive: Drive;
let map: DriveMap | undefined;
let active = -1;

const marks = (spot: Spot) =>
  `<svg class="marks" preserveAspectRatio="xMidYMax slice" viewBox="0 0 ${spot.photo!.w} ${spot.photo!.h}" aria-hidden="true">${spot.photo!.marks
    .map(({ box: [a, b, c, d], lead }) => {
      const { w, h } = spot.photo!;
      return `<rect class="${lead ? "lead" : ""}" x="${a * w}" y="${b * h}" width="${(c - a) * w}" height="${(d - b) * h}" rx="10"/>`;
    })
    .join("")}</svg>`;

const photo = (spot: Spot, size: "" | "-card") =>
  asset(drive.id, `photos/${String(spot.photo!.n).padStart(2, "0")}${size}.webp`);

/** Finds, not cracks: one long crack can be found more than once. */
const heading = (spot: Spot) =>
  spot.main !== "Pothole" && count(spot) > 2 ? "Cracks close together" : kindName(spot.main);
const where = (spot: Spot) =>
  [spot.road, spot.near && `near ${spot.near}`].filter(Boolean).join(" ");

function card(spot: Spot, i: number): string {
  const level = LEVEL[spot.level];
  const felt = spot.motion.map((m) => `<span class="felt">${MOTION[m]}</span>`).join("");
  return `<li><button type="button" class="card" data-i="${i}">
    <span class="shot"><img src="${photo(spot, "-card")}" width="720" height="480" alt="" ${i > 1 ? 'loading="lazy"' : ""} decoding="async">${marks(spot)}</span>
    <span class="words"><b class="n" style="--c:${level.color}">${spot.n}</b>
      <span><strong>${heading(spot)}</strong>
      <small>${esc(where(spot))}</small>
      <em style="--c:${level.color}">${level.text}</em><small class="finds">${plural(count(spot), "find")}</small>${felt}</span></span>
  </button></li>`;
}

function more(): string {
  const roads = drive.roads.map((r) => {
    const c = conditionOf(r.score);
    return `<li><span><strong>${esc(r.name)}</strong><small>${km(r.length_m)} driven</small></span>
      <span class="bar" aria-hidden="true"><i style="width:${r.score}%;background:${c.color}"></i></span>
      <span class="score">${r.score}<small>${c.text}</small></span></li>`;
  }).join("");
  const felt = drive.sensors
    ? `<h2>What the car felt</h2><p class="big">${plural(drive.sensors.bumps, "bump")}, ${plural(drive.sensors.swerves, "swerve")}</p>
       <p>The phone also records how the car moves. When a bump lands on something the camera saw, that spot moves up the list.</p>`
    : "";
  return `<div class="inner">
    <h2>Roughest road first</h2>
    <p>Each road gets a score out of 100. Higher is better.</p>
    <ul class="roads">${roads}</ul>
    ${felt}
    <h2>How it works</h2>
    <ol class="steps">
      <li><strong>Drive.</strong> A camera on the windshield films the road.</li>
      <li><strong>Find.</strong> AI models check a picture every 5 metres. ${drive.frames} were checked here.</li>
      <li><strong>Sort.</strong> ${drive.findings} finds close to each other become ${plural(drive.spots.length, "spot")}, worst first.</li>
    </ol>
    <p class="note">These are things to go and check, not an official road survey. The AI can be wrong, and nobody has confirmed these spots on site. ${drive.removed ? `${plural(drive.removed, "false alarm")} ${drive.removed === 1 ? "was" : "were"} taken out by hand. ` : ""}Vehicles and people are blurred.${
      drive.sensors ? "" : " This drive was filmed before the phone sensors were added, so it has no bump data."
    }</p>
    <p class="links"><a href="https://mohamadawad.vercel.app/projects/pavescan-ai">About the project</a></p>
  </div>`;
}

function pick(i: number, scroll: boolean) {
  if (!(i >= 0)) return;
  $("whole").hidden = false;
  const cards = [...$("rail").querySelectorAll<HTMLElement>(".card")];
  if (scroll && cards[i])
    cards[i].scrollIntoView({ behavior: "smooth", block: "nearest", inline: "center" });
  if (i === active) return;
  active = i;
  cards.forEach((c, at) => c.setAttribute("aria-current", String(at === i)));
  map?.go(i);
}

function open(i: number) {
  const spot = drive.spots[i], view = $<HTMLDialogElement>("viewer");
  const last = drive.spots.filter((s) => s.photo).length - 1;
  const lead = spot.photo!.marks.find((m) => m.lead) ?? spot.photo!.marks[0];
  const [a, b, c, d] = lead?.box ?? [0, 0, 1, 1];
  const zoom = Math.min(3.2, Math.max(1.4, 0.7 / Math.max(c - a, d - b)));
  // Keep the picture covering its frame while the mark moves to the middle.
  const slide = (mid: number) => Math.min(0, Math.max(1 - zoom, 0.5 - mid * zoom)) * 100;
  view.innerHTML = `<div class="photo"><div class="pan" style="--z:${zoom};--x:${slide((a + c) / 2)}%;--y:${slide((b + d) / 2)}%">
      <img src="${photo(spot, "")}" width="${spot.photo!.w}" height="${spot.photo!.h}" alt="${kindName(spot.main)} seen from the windshield">${marks(spot)}</div></div>
    <div class="about"><p><strong>${spot.n}. ${heading(spot)}</strong><small>${esc(where(spot))} · ${plural(count(spot), "find")}</small></p>
      <div class="tools"><button type="button" data-do="zoom" aria-pressed="false">Zoom in</button>
      <button type="button" data-do="marks" aria-pressed="true">Boxes</button>
      <a href="https://www.google.com/maps?q=${spot.at[1]},${spot.at[0]}" target="_blank" rel="noopener">Google Maps</a></div>
      <div class="tools"><button type="button" data-do="prev" ${i ? "" : "disabled"}>Previous</button>
      <button type="button" data-do="next" ${i < last ? "" : "disabled"}>Next</button>
      <button type="button" data-do="close" class="close">Close</button></div></div>`;
  view.onclick = (e) => {
    const target = e.target as HTMLElement;
    const what = target === view ? "close" : target.closest(".photo") ? "zoom" : target.dataset.do;
    if (what === "close") view.close();
    if (what === "prev" || what === "next") {
      const to = i + (what === "next" ? 1 : -1);
      pick(to, true);
      open(to);
    }
    if (what === "zoom" || what === "marks") {
      const on = view.classList.toggle(what === "zoom" ? "zoomed" : "bare");
      const button = view.querySelector<HTMLElement>(`[data-do=${what}]`)!;
      button.setAttribute("aria-pressed", String(what === "zoom" ? on : !on));
      if (what === "zoom") button.textContent = on ? "Zoom out" : "Zoom in";
    }
  };
  view.classList.remove("zoomed", "bare");
  if (!view.open) view.showModal();
}

/** The card resting in the middle of the rail is the one the map shows. */
function followSwipes(rail: HTMLElement) {
  let timer = 0;
  rail.addEventListener("scroll", () => {
    if (desktop.matches) return;
    clearTimeout(timer);
    timer = window.setTimeout(() => {
      const middle = rail.scrollLeft + rail.clientWidth / 2;
      const items = [...rail.children] as HTMLElement[];
      const gap = (el: HTMLElement) => Math.abs(el.offsetLeft + el.offsetWidth / 2 - middle);
      pick(items.indexOf(items.reduce((a, b) => (gap(b) < gap(a) ? b : a))), false);
    }, 90);
  }, { passive: true });
}

const padding = () => {
  if (desktop.matches) return { top: 60, bottom: 60, right: 60, left: 470 };
  const stage = document.querySelector<HTMLElement>(".stage")!;
  const head = document.querySelector<HTMLElement>(".top")!;
  return { top: head.offsetHeight + 14, bottom: stage.getBoundingClientRect().bottom - $("rail").getBoundingClientRect().top + 14, left: 34, right: 34 };
};

async function start() {
  const wanted = new URLSearchParams(location.search).get("drive");
  const list = await load<Listed[]>("./drives/index.json");
  const chosen = list.find((d) => d.id === wanted) ?? list[0];
  const base = load<Basemap>(asset(chosen.id, "map.json"));
  drive = await load<Drive>(asset(chosen.id, "drive.json"));

  document.title = `${drive.title} | PaveScan`;
  $("title").textContent = drive.title;
  $("facts").innerHTML = `<span>${km(drive.length_m)}</span><span>${plural(drive.spots.length, "spot")} to check</span>
    <span class="key">${CONDITION.map((c) => `<i style="background:${c.color}"></i>${c.text}`).join(" ")}</span>`;
  const rail = $("rail");
  rail.innerHTML = drive.spots.filter((s) => s.photo).map(card).join("");
  $("more").innerHTML = more();
  $("app").removeAttribute("aria-busy");

  rail.addEventListener("click", (e) => {
    const hit = (e.target as HTMLElement).closest<HTMLElement>(".card");
    if (!hit) return;
    const i = Number(hit.dataset.i);
    if (i === active || !desktop.matches) open(i);
    pick(i, true);
  });
  $("whole").addEventListener("click", () => {
    active = -1;
    $("whole").hidden = true;
    rail.querySelectorAll(".card").forEach((c) => c.setAttribute("aria-current", "false"));
    map?.whole();
  });

  const { drawMap } = await import("./map");
  // Inside another page the frame can start with no size, and a map drawn then
  // is framed for a screen of nothing.
  while (!$("map").clientHeight) await new Promise(requestAnimationFrame);
  // Labels are drawn once, so give their font a chance, but never let it stop the map.
  await document.fonts.load("600 14px 'Manrope Variable'").catch(() => undefined);
  map = await drawMap($("map"), drive, await base, padding, (i) => pick(i, true));
  $("map").classList.add("ready");
  followSwipes(rail);
  // Show the whole drive long enough to read, then go to the worst spot.
  setTimeout(() => active === -1 && $("whole").hidden && pick(0, false), 1500);
}

start().catch((error) => {
  console.error(error);
  $("title").textContent = "The map could not load";
  $("facts").textContent = "Check your connection and refresh the page.";
});
