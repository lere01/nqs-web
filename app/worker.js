// Observables worker: caches the active bank's payload, computes off the
// main thread. Protocol: {type:"load", id, payload, header} then
// {type:"compute", id, indices} -> {type:"result", id, results}.
import { computeObservables } from "./core.js";

const banks = new Map();

self.onmessage = (e) => {
  const msg = e.data;
  if (msg.type === "load") {
    banks.set(msg.id, { payload: new Uint8Array(msg.payload), header: msg.header });
    self.postMessage({ type: "loaded", id: msg.id });
  } else if (msg.type === "compute") {
    const bank = banks.get(msg.id);
    if (!bank) {
      self.postMessage({ type: "error", id: msg.id, error: "bank not loaded" });
      return;
    }
    const t0 = performance.now();
    const results = computeObservables(bank.payload, msg.indices, bank.header);
    results.elapsed_ms = performance.now() - t0;
    self.postMessage({ type: "result", id: msg.id, results });
  }
};
