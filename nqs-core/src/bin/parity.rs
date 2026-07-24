//! Parity vs torch golden vectors (local only - vectors are gitignored).
//! Usage: cargo run --release --bin parity -- ../models/j1j2-6x6-dpmixer-J2_0.5

use nqs_core::{Model, StepState};
use serde_json::Value;

fn main() {
    let base = std::env::args().nth(1).expect("usage: parity <models/model-id>");
    let weights = std::fs::read(format!("{base}.safetensors")).expect("weights");
    let config = std::fs::read_to_string(format!("{base}.config.json")).expect("config");
    let vectors: Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{base}.vectors.json")).expect("vectors")).unwrap();

    let model = Model::load(&weights, &config).expect("load");
    let p = model.cfg.p;
    let n_cfg = vectors["configs_from_bank"].as_u64().unwrap() as usize;
    let steps = vectors["steps"].as_array().unwrap();

    let mut worst_prob = 0f64;
    let mut worst_inter = 0f64;

    // Intermediates for config 0, steps 0..3.
    {
        let mut st = StepState::new(model.cfg.num_layers);
        let inters = vectors["intermediates_config0"].as_array().unwrap();
        for (step_i, inter) in inters.iter().enumerate() {
            let (_, trace) = model.traced_step(&mut st);
            let cmp = |ours: &[f32], theirs: &Value, label: &str| -> f64 {
                let theirs: Vec<f64> =
                    theirs.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
                let mut w = 0f64;
                for (a, b) in ours.iter().zip(theirs.iter()) {
                    w = w.max((*a as f64 - b).abs());
                }
                if w > 1e-4 {
                    eprintln!("  step {step_i} {label}: max |d| = {w:.3e}");
                }
                w
            };
            worst_inter = worst_inter.max(cmp(&trace.embed, &inter["embed"], "embed"));
            for (li, lay) in inter["layers"].as_array().unwrap().iter().enumerate() {
                for key in ["q", "static", "dynamic", "token_mix", "out"] {
                    let ours = &trace.per_layer[li][key];
                    worst_inter =
                        worst_inter.max(cmp(ours, &lay[key], &format!("L{li}.{key}")));
                }
            }
            // Teacher-force the recorded state for config 0.
            let forced = steps[step_i]["forced_state"].as_array().unwrap()[0].as_u64().unwrap();
            model.commit(&mut st, forced as usize);
        }
    }

    // Teacher-forced masked probabilities for all configs.
    for c in 0..n_cfg {
        let mut st = StepState::new(model.cfg.num_layers);
        for step in steps.iter().take(p) {
            let probs = model.step_probs(&mut st);
            let want = step["probs"].as_array().unwrap()[c].as_array().unwrap();
            for (kk, w) in want.iter().enumerate() {
                let diff = (probs[kk] as f64 - w.as_f64().unwrap()).abs();
                worst_prob = worst_prob.max(diff);
            }
            let forced = step["forced_state"].as_array().unwrap()[c].as_u64().unwrap() as usize;
            model.commit(&mut st, forced);
        }
    }

    println!("worst intermediate |d| = {worst_inter:.3e} (gate 1e-4)");
    println!("worst probability  |d| = {worst_prob:.3e} (gate 1e-5)");
    if worst_inter > 1e-4 || worst_prob > 1e-5 {
        eprintln!("PARITY FAILED");
        std::process::exit(1);
    }
    println!("parity: OK");
}
