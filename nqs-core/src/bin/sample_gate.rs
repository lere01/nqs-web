//! Statistical gate: sample N configurations from the Rust model and
//! compare order parameters against the sealed bank's full-bank values.
//! Usage: cargo run --release --bin sample_gate -- <models/model-id> [N] [seed]

use nqs_core::{Model, Mulberry32};

fn order2(samples: &[Vec<u8>], l: usize, sign: impl Fn(usize, usize) -> f64) -> f64 {
    let n_sites = l * l;
    let mut acc = 0f64;
    for s in samples {
        let mut signed = 0f64;
        for i in 0..n_sites {
            let (x, y) = (i / l, i % l);
            let spin = 1.0 - 2.0 * s[i] as f64;
            signed += sign(x, y) * spin;
        }
        let ord = signed / n_sites as f64;
        acc += ord * ord;
    }
    acc / samples.len() as f64
}

fn main() {
    let base = std::env::args().nth(1).expect("usage: sample_gate <models/model-id> [N] [seed]");
    let n: usize = std::env::args().nth(2).map(|s| s.parse().unwrap()).unwrap_or(131_072);
    let seed: u32 = std::env::args().nth(3).map(|s| s.parse().unwrap()).unwrap_or(7);
    let weights = std::fs::read(format!("{base}.safetensors")).expect("weights");
    let config = std::fs::read_to_string(format!("{base}.config.json")).expect("config");
    let model = Model::load(&weights, &config).expect("load");
    let l = model.cfg.l;

    let t0 = std::time::Instant::now();
    let mut rng = Mulberry32::new(seed);
    let samples: Vec<Vec<u8>> = (0..n).map(|_| model.sample_one(&mut rng)).collect();
    let elapsed = t0.elapsed().as_secs_f64();

    // Sector sanity: every sample must hit the U(1) target exactly.
    let target = model.cfg.total_ones as u32;
    for s in &samples {
        assert_eq!(s.iter().map(|&b| b as u32).sum::<u32>(), target, "sector violation");
    }

    let neel = order2(&samples, l, |x, y| if (x + y) % 2 == 0 { 1.0 } else { -1.0 });
    let stripe_x = order2(&samples, l, |x, _| if x % 2 == 0 { 1.0 } else { -1.0 });
    let stripe_y = order2(&samples, l, |_, y| if y % 2 == 0 { 1.0 } else { -1.0 });
    println!(
        "{{\"n\": {n}, \"seed\": {seed}, \"rate_per_s\": {:.0}, \"order_neel_z2\": {neel:.6}, \"order_stripe_x_z2\": {stripe_x:.6}, \"order_stripe_y_z2\": {stripe_y:.6}}}",
        n as f64 / elapsed
    );
}
