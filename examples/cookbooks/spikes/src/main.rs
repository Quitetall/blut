//! Command line: spikes detect --signal F --threshold X --refractory N --out F
//! The signal is little-endian f32; the output is one sample index per line.
use std::{collections::HashMap, error::Error, fs};

fn main() -> Result<(), Box<dyn Error>> {
    let mut words = std::env::args().skip(1);
    if words.next().as_deref() != Some("detect") {
        return Err("usage: spikes detect --signal F --threshold X --refractory N --out F".into());
    }
    let mut flags: HashMap<String, String> = HashMap::new();
    while let Some(name) = words.next() {
        let value = words.next().ok_or_else(|| format!("{name} needs a value"))?;
        flags.insert(name, value);
    }
    let flag = |name: &str| flags.get(name).ok_or_else(|| format!("missing {name}"));

    let threshold: f32 = flag("--threshold")?.parse()?;
    let refractory: usize = flag("--refractory")?.parse()?;
    let signal: Vec<f32> = fs::read(flag("--signal")?)?
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let lines: String = spikes::detect(&signal, threshold, refractory)
        .iter()
        .map(|i| format!("{i}\n"))
        .collect();
    fs::write(flag("--out")?, lines)?;
    Ok(())
}
