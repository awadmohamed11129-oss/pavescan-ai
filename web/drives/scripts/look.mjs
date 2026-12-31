// Opens the page at phone and laptop size, checks it works, and saves pictures.
//   node scripts/look.mjs http://localhost:5199/ OUT_DIR
import { chromium } from "@playwright/test";

const [url, out] = process.argv.slice(2);
const browser = await chromium.launch({ channel: "msedge", args: ["--use-angle=default", "--enable-gpu"] });
const problems = [];

async function visit(name, options, steps) {
  const page = await (await browser.newContext(options)).newPage();
  page.on("console", (m) => m.type() === "error" && problems.push(`${name}: ${m.text()}`));
  page.on("pageerror", (e) => problems.push(`${name}: ${e.message}`));
  const t = Date.now();
  await page.goto(url);
  const seen = await page.evaluate(() => [innerWidth, document.documentElement.scrollWidth]);
  if (seen[0] !== options.viewport.width || seen[1] > seen[0]) problems.push(`${name}: width ${seen}`);
  await page.waitForSelector(".card img");
  const cards = Date.now() - t;
  await page.waitForSelector("#map.ready", { timeout: 30000 });
  console.log(name, "cards", cards, "ms, map", Date.now() - t, "ms");
  const shot = (n) => page.screenshot({ path: `${out}/${name}-${n}.png` });
  await steps(page, shot);
  await page.context().close();
}

await visit("phone", { viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, hasTouch: true, isMobile: true }, async (page, shot) => {
  await page.waitForTimeout(900);
  await shot("1-whole");
  await page.waitForTimeout(4500);
  await shot("2-worst");
  await page.evaluate(() => document.querySelector("#rail").children[4].scrollIntoView({ inline: "center", behavior: "smooth" }));
  await page.waitForTimeout(4000);
  await shot("3-swiped");
  if ((await page.getAttribute(".card[aria-current=true]", "data-i")) !== "4") problems.push("phone: swiping did not pick the card");
  await page.tap(".card[aria-current=true]");
  await page.waitForTimeout(700);
  await shot("4-picture");
  await page.tap("[data-do=zoom]");
  await page.waitForTimeout(900);
  await shot("5-zoomed");
  await page.tap("[data-do=close]");
  await page.evaluate(() => document.querySelector("#more").scrollIntoView());
  await page.waitForTimeout(500);
  await page.screenshot({ path: `${out}/phone-6-more.png`, fullPage: true });
});
await visit("laptop", { viewport: { width: 1440, height: 850 } }, async (page, shot) => {
  await page.waitForTimeout(5500);
  await shot("1");
  await page.click("#whole");
  await page.waitForTimeout(2500);
  await shot("2-whole");
});
await browser.close();
console.log(problems.length ? problems.join("\n") : "no problems");
process.exit(problems.length ? 1 : 0);
