import maplibregl, { type ExpressionSpecification, type GeoJSONSource, type LngLatBoundsLike } from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
import { CONDITION, LEVEL, type Basemap, type Drive } from "./data";

export type DriveMap = {
  whole(animate?: boolean): void;
  go(index: number): void;
  resize(): void;
};

const calm = matchMedia("(prefers-reduced-motion: reduce)");
const FONT = ["Manrope Variable"];

const byScore: ExpressionSpecification = [
  "step", ["get", "score"], CONDITION[2].color, CONDITION[1].from, CONDITION[1].color, CONDITION[0].from, CONDITION[0].color,
];
const byLevel: ExpressionSpecification = [
  "match", ["get", "level"], "critical", LEVEL.critical.color, "urgent", LEVEL.urgent.color, "monitor", LEVEL.monitor.color, LEVEL.routine.color,
];
const wide = (a: number, b: number, c: number): ExpressionSpecification => [
  "interpolate", ["exponential", 1.5], ["zoom"], 10, a, 14, b, 18, c,
];

/** Which way the road runs at a spot, so the camera looks down it like a driver. */
function heading(drive: Drive, at: [number, number]): number {
  let best = { d: Infinity, angle: 0 };
  const squeeze = Math.cos((at[1] * Math.PI) / 180);
  for (const { line } of drive.route) {
    for (let i = 1; i < line.length; i++) {
      const [x1, y1] = line[i - 1], [x2, y2] = line[i];
      const d = ((x1 + x2) / 2 - at[0]) ** 2 + ((y1 + y2) / 2 - at[1]) ** 2;
      if (d < best.d && (x1 !== x2 || y1 !== y2))
        best = { d, angle: (Math.atan2((x2 - x1) * squeeze, y2 - y1) * 180) / Math.PI };
    }
  }
  return best.angle;
}

export async function drawMap(
  box: HTMLElement,
  drive: Drive,
  base: Basemap,
  padding: () => maplibregl.PaddingOptions,
  onPick: (index: number) => void,
): Promise<DriveMap> {
  const all = drive.route.flatMap((r) => r.line);
  const lon = all.map((p) => p[0]), lat = all.map((p) => p[1]);
  const bounds: LngLatBoundsLike = [Math.min(...lon), Math.min(...lat), Math.max(...lon), Math.max(...lat)];
  const src = (data: GeoJSON.GeoJSON) => ({ type: "geojson" as const, data });
  const shape = (properties: object, geometry: GeoJSON.Geometry) =>
    ({ type: "Feature", properties, geometry }) as GeoJSON.Feature;

  const map = new maplibregl.Map({
    container: box,
    attributionControl: false,
    bounds,
    fitBoundsOptions: { padding: padding() },
    maxPitch: 65,
    minZoom: 9.5,
    maxZoom: 18.5,
    dragRotate: true,
    fadeDuration: 150,
    style: {
      version: 8,
      light: { anchor: "viewport", color: "#cfe9f7", intensity: 0.35 },
      sources: {
        green: src(base.green), water: src(base.water), main: src(base.main),
        streets: src(base.streets), buildings: src(base.buildings),
        route: src({
          type: "FeatureCollection",
          features: drive.route.map((r) => shape({ score: r.score }, { type: "LineString", coordinates: r.line })),
        }),
        spots: src({
          type: "FeatureCollection",
          features: drive.spots.map((s, i) => shape(
            { i, n: s.photo ? String(s.n) : "", level: s.level, order: -s.n },
            { type: "Point", coordinates: s.at },
          )),
        }),
        events: src({
          type: "FeatureCollection",
          features: drive.events.map((e) => shape(
            { text: e.kind === "bump" ? "bump" : "swerve" }, { type: "Point", coordinates: e.at },
          )),
        }),
        active: src({ type: "FeatureCollection", features: [] }),
      },
      layers: [
        { id: "ground", type: "background", paint: { "background-color": "#071321" } },
        { id: "green", type: "fill", source: "green", paint: { "fill-color": "#0b2230" } },
        { id: "water", type: "fill", source: "water", paint: { "fill-color": "#11344d" } },
        {
          id: "streets", type: "line", source: "streets", minzoom: 12.5,
          layout: { "line-cap": "round", "line-join": "round" },
          paint: { "line-color": "#1b374a", "line-width": wide(0.5, 2, 22) },
        },
        {
          id: "main", type: "line", source: "main",
          layout: { "line-cap": "round", "line-join": "round" },
          paint: {
            "line-color": ["case", [">=", ["get", "r"], 3], "#2b4d64", "#1f3d52"],
            "line-width": ["interpolate", ["exponential", 1.5], ["zoom"], 10, ["case", [">=", ["get", "r"], 3], 1.8, 0.9], 14, 4, 18, 34],
          },
        },
        {
          id: "glow", type: "line", source: "route",
          layout: { "line-cap": "round", "line-join": "round" },
          paint: { "line-color": byScore, "line-width": wide(12, 20, 54), "line-blur": wide(10, 16, 40), "line-opacity": 0.5 },
        },
        {
          id: "route", type: "line", source: "route",
          layout: { "line-cap": "round", "line-join": "round" },
          paint: { "line-color": byScore, "line-width": wide(4, 5, 13) },
        },
        {
          id: "buildings", type: "fill-extrusion", source: "buildings", minzoom: 13.5,
          paint: {
            "fill-extrusion-color": "#1b3a50",
            "fill-extrusion-height": ["interpolate", ["linear"], ["zoom"], 13.5, 0, 15, ["get", "h"]],
            "fill-extrusion-opacity": 0.82,
          },
        },
        {
          id: "names", type: "symbol", source: "main", minzoom: 11.5,
          layout: {
            "symbol-placement": "line", "symbol-spacing": 340, "text-field": ["get", "n"],
            "text-font": FONT, "text-size": ["interpolate", ["linear"], ["zoom"], 11.5, 10, 16, 14],
          },
          paint: { "text-color": "#9dbccd", "text-halo-color": "#071321", "text-halo-width": 1.6 },
        },
        {
          id: "small-names", type: "symbol", source: "streets", minzoom: 15,
          layout: {
            "symbol-placement": "line", "symbol-spacing": 280, "text-field": ["get", "n"],
            "text-font": FONT, "text-size": 12,
          },
          paint: { "text-color": "#83a3b6", "text-halo-color": "#071321", "text-halo-width": 1.4 },
        },
        {
          id: "events", type: "symbol", source: "events", minzoom: 14,
          layout: { "text-field": ["get", "text"], "text-font": FONT, "text-size": 12, "text-offset": [0, 1.4] },
          paint: { "text-color": "#58d0ad", "text-halo-color": "#071321", "text-halo-width": 2 },
        },
        {
          id: "active", type: "circle", source: "active",
          paint: { "circle-radius": 25, "circle-color": "#ffffff", "circle-opacity": 0.14, "circle-stroke-color": "#ffffff", "circle-stroke-width": 2 },
        },
        {
          id: "dots", type: "circle", source: "spots", minzoom: 12, filter: ["==", ["get", "n"], ""],
          paint: { "circle-radius": 4, "circle-color": byLevel, "circle-stroke-color": "#071321", "circle-stroke-width": 1.5 },
        },
        {
          id: "spots", type: "circle", source: "spots", filter: ["!=", ["get", "n"], ""],
          layout: { "circle-sort-key": ["get", "order"] },
          paint: {
            "circle-radius": ["interpolate", ["linear"], ["zoom"], 10, 5, 13, 11, 15, 14],
            "circle-color": byLevel, "circle-stroke-color": "#071321", "circle-stroke-width": 2,
          },
        },
        {
          id: "numbers", type: "symbol", source: "spots", minzoom: 12.8, filter: ["!=", ["get", "n"], ""],
          layout: { "text-field": ["get", "n"], "text-font": FONT, "text-size": 13, "symbol-sort-key": ["-", ["get", "order"]] },
          paint: { "text-color": "#071321" },
        },
      ],
    },
  });
  map.touchZoomRotate.enableRotation();
  for (const layer of ["spots", "dots"]) {
    map.on("click", layer, (e) => onPick(Number(e.features?.[0]?.properties.i)));
    map.on("mouseenter", layer, () => (map.getCanvas().style.cursor = "pointer"));
    map.on("mouseleave", layer, () => (map.getCanvas().style.cursor = ""));
  }
  map.getCanvas().setAttribute("aria-label", "Map of the drive. The list has the same spots.");
  await map.once("load");

  const mark = (at?: [number, number]) =>
    (map.getSource("active") as GeoJSONSource).setData({
      type: "FeatureCollection",
      features: at ? [shape({}, { type: "Point", coordinates: at })] : [],
    });

  return {
    whole(animate = true) {
      mark();
      map.fitBounds(bounds, { padding: padding(), pitch: 0, bearing: 0, duration: animate && !calm.matches ? 1600 : 0 });
    },
    go(index) {
      const { at } = drive.spots[index];
      mark(at);
      // An offset, because padding given to a flight would stay on the map and
      // be added again the next time the whole drive is framed.
      const { top, bottom, left, right } = padding() as Required<maplibregl.PaddingOptions>;
      map.flyTo({
        center: at, zoom: 16.4, pitch: 55, bearing: heading(drive, at),
        offset: [(left - right) / 2, (top - bottom) / 2],
        curve: 1.3, speed: 1.9, maxDuration: 2600, animate: !calm.matches,
      });
    },
    resize: () => map.resize(),
  };
}
