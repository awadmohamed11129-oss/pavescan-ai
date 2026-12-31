import type { FeatureCollection } from "geojson";

export type Level = "critical" | "urgent" | "monitor" | "routine";
export type Mark = { box: [number, number, number, number]; kind: string; lead: boolean };
export type Spot = {
  n: number;
  at: [number, number];
  level: Level;
  kinds: Record<string, number>;
  main: string;
  road: string | null;
  near: string | null;
  motion: ("felt" | "avoided")[];
  photo: { n: number; w: number; h: number; marks: Mark[] } | null;
};
export type Drive = {
  id: string;
  title: string;
  length_m: number;
  frames: number;
  findings: number;
  removed: number;
  condition: { score: number; rating: string };
  sensors: { bumps: number; swerves: number } | null;
  roads: { name: string; length_m: number; score: number }[];
  route: { score: number; rating: string; run: number; line: [number, number][] }[];
  events: { kind: string; at: [number, number] }[];
  spots: Spot[];
};
export type Listed = { id: string; title: string; length_m: number; spots: number };
export type Basemap = Record<"main" | "streets" | "buildings" | "green" | "water", FeatureCollection>;

export const LEVEL: Record<Level, { text: string; color: string }> = {
  critical: { text: "Look here first", color: "#ff7a59" },
  urgent: { text: "Look soon", color: "#ffb454" },
  monitor: { text: "Keep an eye on it", color: "#a6d8ee" },
  routine: { text: "Minor", color: "#6f8ea3" },
};

const KIND: Record<string, string> = {
  Pothole: "Possible pothole",
  Alligator_Crack: "Broken patch",
  Transverse_Crack: "Crack across the road",
  Longitudinal_Crack: "Crack along the road",
};
export const kindName = (kind: string) => KIND[kind] ?? "Crack";

export const MOTION = { felt: "The car felt it", avoided: "The driver swerved" } as const;

/** The same cut-offs the report uses, in three colours people can tell apart. */
export const CONDITION = [
  { from: 86, text: "Good", color: "#58d0ad" },
  { from: 71, text: "Wearing", color: "#ffcf5c" },
  { from: 0, text: "Rough", color: "#ff7a59" },
] as const;
export const conditionOf = (score: number) => CONDITION.find((c) => score >= c.from)!;

export const count = (spot: Spot) => Object.values(spot.kinds).reduce((a, b) => a + b, 0);

export const asset = (id: string, file: string) => `./drives/${id}/${file}`;

export async function load<T>(path: string): Promise<T> {
  const answer = await fetch(path);
  if (!answer.ok) throw new Error(`${path}: ${answer.status}`);
  return answer.json() as Promise<T>;
}
