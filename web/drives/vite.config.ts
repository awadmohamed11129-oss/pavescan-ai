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

export default defineConfig({
  base: "./",
  plugins: [onlyCheckedDrives],
  build: { target: "es2022", chunkSizeWarningLimit: 1200 },
});
