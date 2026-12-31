import { readFileSync } from "node:fs";
import { defineConfig } from "vite";

/** Nobody has looked at the pictures of an unchecked drive, so it cannot ship. */
const onlyCheckedDrives = {
  name: "only-checked-drives",
  apply: "build" as const,
  buildStart() {
    const list = JSON.parse(readFileSync("public/drives/index.json", "utf8"));
    const unchecked = list.filter((d: { checked: boolean }) => !d.checked);
    if (unchecked.length)
      throw new Error(
        `Look at the pictures first, then publish with --checked: ${unchecked.map((d: { id: string }) => d.id).join(", ")}`,
      );
  },
};

/** The portfolio serves this page at /drives with no slash at the end, so files
 *  need a fixed starting point there. Unset, the build works from any folder. */
const site = process.env.DRIVES_SITE;
const forSite = {
  name: "for-site",
  transformIndexHtml: {
    order: "pre" as const,
    handler: (html: string) =>
      site
        ? html.replace(
            '<meta charset="utf-8" />',
            `<meta charset="utf-8" />
    <base href="/drives/" />
    <link rel="canonical" href="${site}/drives" />
    <meta property="og:title" content="Where Toronto roads are cracking" />
    <meta property="og:description" content="Road damage found from windshield video, on a map, worst spots first." />
    <meta property="og:url" content="${site}/drives" />
    <meta property="og:image" content="${site}/images/pavescan/drive-map-share.jpg" />
    <meta name="twitter:card" content="summary_large_image" />`,
          )
        : html,
  },
};

export default defineConfig({
  base: "./",
  plugins: [onlyCheckedDrives, forSite],
  build: { target: "es2022", chunkSizeWarningLimit: 1200 },
});
