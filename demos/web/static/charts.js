// The charts the audience watches: they start over with each take.

import { listening, take } from "./listen.js";
import { setupSpectrograms } from "./spectrogram.js";
import { setupSpikes } from "./spikes.js";
import { setupEnergy } from "./energy.js";

export function setupCharts(session) {
  const resets = [];
  const onReset = (reset) => resets.push(reset);
  setupSpectrograms(session, onReset);
  setupSpikes(session, onReset);
  const showEnergy = setupEnergy(session, onReset);
  listening.addEventListener("state", () => {
    if (take.state === "recording") resets.forEach((reset) => reset());
    if (take.state === "looping") showEnergy(); // the take's totals
  });
  document.getElementById("stand-in").hidden = !session.standIn;
  document.getElementById("charts").hidden = false;
}
