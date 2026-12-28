//! Funzioni matematiche e statistiche pure condivise tra predittore, WFO e metriche.

/// Calcola una frequenza empirica smorzata con prior bayesiano beta-binomiale.
pub fn smoothed_rate(successes: f64, trials: f64, prior_mean: f64, prior_weight: f64) -> f64 {
    (successes + prior_weight * prior_mean) / (trials + prior_weight)
}

/// Determina il numero di posizioni pagate per la scommessa Piazzato in base ai partenti.
pub fn place_slots_for_field(active_count: usize) -> u32 {
    if active_count <= 3 {
        1
    } else if active_count <= 7 {
        2
    } else {
        3
    }
}

/// Calcola una media pesata con decadimento esponenziale sugli elementi più recenti.
pub fn weighted_decay_avg(values: &[f64], decay: f64) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for (i, &v) in values.iter().enumerate() {
        let w = decay.powi(i as i32);
        num += w * v;
        den += w;
    }
    num / den.max(1e-9)
}

/// Calcola i punteggi z-score limitati nell'intervallo `[-2.8, 2.8]`.
pub fn z_scores(values: &[f64]) -> Vec<f64> {
    if values.is_empty() {
        return Vec::new();
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    let std = var.sqrt();
    if std < 1e-6 {
        return vec![0.0; values.len()];
    }
    values
        .iter()
        .map(|v| ((v - mean) / std).clamp(-2.8, 2.8))
        .collect()
}

/// Trasforma un vettore di logit in probabilità normalizzate tramite softmax con temperatura.
pub fn softmax(logits: &[f64], temperature: f64) -> Vec<f64> {
    if logits.is_empty() {
        return Vec::new();
    }
    let temp = temperature.max(0.05);
    let scaled: Vec<f64> = logits.iter().map(|x| x * temp).collect();
    let max_val = scaled.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = scaled.iter().map(|x| (x - max_val).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum.max(1e-12)).collect()
}

/// Combina i logit della rete fisica come residuo centrato sopra `ln(p_mkt)` preservando la pendenza favorito-outsider.
pub fn blend_residual_market_probs(
    logits: &[f64],
    market_probs: &[f64],
    temperature: f64,
    market_weight: f64,
) -> Vec<f64> {
    let n = logits.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1.0];
    }
    let w_mkt = market_weight.clamp(0.0, 1.0);
    if w_mkt <= 0.0 {
        return softmax(logits, temperature);
    }
    if w_mkt >= 1.0 || market_probs.len() != n {
        let sum: f64 = market_probs.iter().copied().sum();
        if sum > 1e-12 && market_probs.len() == n {
            return market_probs.iter().map(|&p| p / sum).collect();
        }
        return softmax(logits, temperature);
    }
    let mean_l = logits.iter().sum::<f64>() / n as f64;
    let beta = (1.0 - w_mkt) * temperature.max(0.05);
    let comb: Vec<f64> = logits
        .iter()
        .zip(market_probs.iter())
        .map(|(&l, &mp)| mp.max(1e-9).ln() + beta * (l - mean_l))
        .collect();
    softmax(&comb, 1.0)
}

/// Formula esatta di Harville per la probabilità di piazzamento nei primi `k` (1, 2 o 3).
pub fn harville_place_probabilities(win_probs: &[f64], k: usize) -> Vec<f64> {
    let n = win_probs.len();
    if n == 0 {
        return Vec::new();
    }
    if k <= 1 || n <= 1 {
        return win_probs.to_vec();
    }
    let mut out = vec![0.0; n];
    for i in 0..n {
        let pi = win_probs[i];
        let mut p_top2 = pi;
        for a in 0..n {
            if a == i {
                continue;
            }
            let pa = win_probs[a];
            let rem1 = (1.0 - pa).max(1e-12);
            p_top2 += pa * (pi / rem1);
        }
        if k == 2 {
            out[i] = p_top2.clamp(0.0, 0.999);
            continue;
        }
        let mut p_third = 0.0;
        for a in 0..n {
            if a == i {
                continue;
            }
            let pa = win_probs[a];
            let rem1 = (1.0 - pa).max(1e-12);
            for b in 0..n {
                if b == i || b == a {
                    continue;
                }
                let pb = win_probs[b];
                let rem2 = (1.0 - pa - pb).max(1e-12);
                p_third += pa * (pb / rem1) * (pi / rem2);
            }
        }
        out[i] = (p_top2 + p_third).clamp(0.0, 0.999);
    }
    out
}

/// Rimuove il margine del bookmaker (de-vig) da un vettore di quote opzionali se la copertura supera `min_coverage`.
pub fn de_vig_odds(odds: &[Option<f64>], min_coverage: f64) -> Option<Vec<f64>> {
    let n = odds.len();
    if n == 0 {
        return None;
    }
    let valid: Vec<f64> = odds.iter().filter_map(|&q| q.filter(|&v| v > 1.0)).collect();
    if valid.is_empty() || (valid.len() as f64 / n as f64) < min_coverage {
        return None;
    }
    let max_odd = valid.iter().cloned().fold(0.0_f64, f64::max).max(10.0);
    let inv: Vec<f64> = odds
        .iter()
        .map(|&q| 1.0 / q.filter(|&v| v > 1.0).unwrap_or(max_odd * 1.25))
        .collect();
    let sum_inv: f64 = inv.iter().sum();
    (sum_inv > 0.0).then(|| inv.into_iter().map(|v| v / sum_inv).collect())
}

/// Calcola deviazione standard campionaria di una serie di rendimenti giornalieri.
pub fn sample_std_dev(values: &[f64]) -> Option<f64> {
    if values.len() < 2 {
        return None;
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    Some(var.sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifica che le probabilità di piazzamento Harville sommino a k.
    #[test]
    fn test_harville_and_devig() {
        let p = vec![0.35, 0.25, 0.15, 0.10, 0.06, 0.04, 0.03, 0.02];
        let sum2: f64 = harville_place_probabilities(&p, 2).iter().sum();
        let sum3: f64 = harville_place_probabilities(&p, 3).iter().sum();
        assert!((sum2 - 2.0).abs() < 1e-6);
        assert!((sum3 - 3.0).abs() < 1e-6);

        let partial = vec![Some(2.0), Some(3.0), None, None];
        assert!(de_vig_odds(&partial, 0.90).is_none());
        let full = vec![Some(2.0), Some(3.0), Some(6.0)];
        let probs = de_vig_odds(&full, 0.90).unwrap();
        assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }

    /// Verifica che il blending residuo ancorato al mercato non distorca la curva favorito-outsider.
    #[test]
    fn test_blend_residual_market_probs() {
        let mkt = vec![0.50, 0.30, 0.20];
        let eq = blend_residual_market_probs(&[0.5, 0.5, 0.5], &mkt, 1.2, 0.70);
        for (a, b) in eq.iter().zip(mkt.iter()) {
            assert!((a - b).abs() < 1e-9, "Logit uguali devono restituire il mercato esatto");
        }
        let boosted = blend_residual_market_probs(&[1.2, 0.5, 0.5], &mkt, 1.0, 0.70);
        assert!(boosted[0] > eq[0]);
        assert!((boosted.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        let pure = blend_residual_market_probs(&[1.2, 0.5, -0.3], &mkt, 1.3, 0.0);
        let sm = softmax(&[1.2, 0.5, -0.3], 1.3);
        for (a, b) in pure.iter().zip(sm.iter()) {
            assert!((a - b).abs() < 1e-9);
        }
    }
}
