// Pickers for models A and B, each with the checkpoint's settings and test scores.

let session;

export function setupModels(serverSession) {
  session = serverSession;
  for (const [slot, index] of [["a", 0], ["b", 1]]) {
    const select = document.getElementById(`model-${slot}`);
    select.replaceChildren(
      ...session.models.map((m) =>
        Object.assign(new Option(m.live ? `${m.name} (can't run live)` : m.name, m.name), {
          disabled: Boolean(m.live),
          title: m.live ?? "",
        }),
      ),
    );
    const live = session.models.filter((m) => !m.live);
    select.value = live[Math.min(index, live.length - 1)]?.name ?? "";
    select.addEventListener("change", changed);
  }
  changed();
}

function describe(model) {
  if (!model) return "No checkpoint can run live.";
  const rate = model.sampleRate ? `, ${model.sampleRate / 1000} kHz` : "";
  const settings = `${model.type}, layers ${model.hidden.join("-")}${rate}`;
  if (!model.scores) return `${settings}. No test scores.`;
  const scores = Object.entries(model.scores).map(([name, value]) => `${name} ${Number.isFinite(value) ? value.toFixed(2) : "n/a"}`);
  return `${settings}. Test: ${scores.join(", ")}.`;
}

function changed() {
  const name = (slot) => document.getElementById(`model-${slot}`).value;
  for (const slot of ["a", "b"]) {
    document.getElementById(`model-${slot}-info`).textContent = describe(session.models.find((m) => m.name === name(slot)));
  }
  session.chooseModels(name("a"), name("b"));
}
