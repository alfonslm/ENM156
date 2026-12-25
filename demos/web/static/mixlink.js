// Noise levels and links as in #115's demos/web/noise.py.

// Each source's highest level, as in noise.py's SOURCES. 0 is off. The
// server's list replaces this one (setSources); the stand-in uses it as it is.
export const SOURCES = { pink: 100, brown: 100, hum: 100, fan: 100, rain: 70, clicks: 60, siren: 100 };

export function setSources(sources) {
  for (const name of Object.keys(SOURCES)) delete SOURCES[name];
  Object.assign(SOURCES, sources);
}

// The RMS of a source alone at this level (above 0), in dBFS.
export const dbfs = (level) => -65 + level / 2;

// The RMS of a mix in dBFS: sources add up as powers. -Infinity when all are off.
export function mixDbfs(mixLevels) {
  const power = Object.values(mixLevels)
    .filter((level) => level > 0)
    .reduce((sum, level) => sum + 10 ** (dbfs(level) / 10), 0);
  return 10 * Math.log10(power);
}

// Levels and seed from a link. Unknown names and bad values are left out.
export function parseLink(link) {
  const parsed = { levels: {}, seed: "0" };
  for (const part of link.replace(/^[#?]/, "").split("&")) {
    const [key, value] = part.split("=");
    if (key === "seed" && /^[0-9a-f]{1,16}$/i.test(value)) {
      parsed.seed = BigInt(`0x${value}`).toString(16);
    } else if (key in SOURCES && /^\d+$/.test(value)) {
      parsed.levels[key] = Math.min(Number(value), SOURCES[key]);
    }
  }
  return parsed;
}

// Why noise.py would refuse this link, or null. "" is no noise.
export function linkProblem(link) {
  for (const part of link.split("&").filter(Boolean)) {
    const [key, value] = part.split("=");
    const fine =
      key === "seed" ? /^[0-9a-f]{1,16}$/i.test(value) : key in SOURCES && /^\d+$/.test(value) && Number(value) <= SOURCES[key];
    if (!fine) return `"${part}" in the noise settings isn't name=level or seed=hex`;
  }
  return null;
}
