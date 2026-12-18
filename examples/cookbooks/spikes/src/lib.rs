//! Threshold-crossing detector for one-channel signals.

/// Sample indices where `signal` rises through `threshold`, at least
/// `refractory` samples apart.
pub fn detect(signal: &[f32], threshold: f32, refractory: usize) -> Vec<usize> {
    let mut events: Vec<usize> = Vec::new();
    for i in 1..signal.len() {
        let rises = signal[i - 1] < threshold && signal[i] >= threshold;
        let clear = events.last().is_none_or(|last| i - last >= refractory);
        if rises && clear {
            events.push(i);
        }
    }
    events
}
