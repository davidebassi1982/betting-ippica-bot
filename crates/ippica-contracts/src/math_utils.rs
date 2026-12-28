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
    apply_market_residual(logits, market_probs, (1.0 - w_mkt) * temperature.max(0.05))
}

/// Applica un residuo centrato `alpha * (res_logits - mean)` sopra `ln(p_mkt)` (modello Benter / residuo puro).
pub fn apply_market_residual(res_logits: &[f64], market_probs: &[f64], alpha: f64) -> Vec<f64> {
    let n = res_logits.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1.0];
    }
    if market_probs.len() != n {
        return softmax(res_logits, alpha.max(0.05));
    }
    let sum_m: f64 = market_probs.iter().copied().sum();
    if sum_m <= 1e-12 {
        return softmax(res_logits, alpha.max(0.05));
    }
    let a = alpha.max(0.0);
    if a <= 1e-9 {
        return market_probs.iter().map(|&p| p / sum_m).collect();
    }
    let mean_r = res_logits.iter().sum::<f64>() / n as f64;
    let comb: Vec<f64> = res_logits
        .iter()
        .zip(market_probs.iter())
        .map(|(&r, &mp)| (mp / sum_m).max(1e-9).ln() + a * (r - mean_r))
        .collect();
    softmax(&comb, 1.0)
}

/// Esponente empirico di Stern/Henery per correggere il bias di Harville sui favoriti nel Piazzato.
pub const PLACE_HARVILLE_GAMMA: f64 = 0.78;

/// Formula di Harville scontata secondo Stern/Henery (`p_i^gamma`) per la probabilità di piazzamento nei primi `k` (1, 2 o 3).
pub fn harville_place_probabilities_gamma(win_probs: &[f64], k: usize, gamma: f64) -> Vec<f64> {
    let n = win_probs.len();
    if n == 0 {
        return Vec::new();
    }
    if k <= 1 || n <= 1 {
        return win_probs.to_vec();
    }
    let g_exp = gamma.clamp(0.50, 1.20);
    let g: Vec<f64> = win_probs.iter().map(|&p| p.max(1e-12).powf(g_exp)).collect();
    let g_sum: f64 = g.iter().sum();
    let mut out = vec![0.0; n];
    for i in 0..n {
        let pi = win_probs[i];
        let mut p_top2 = pi;
        for a in 0..n {
            if a == i {
                continue;
            }
            let pa = win_probs[a];
            let rem1 = (g_sum - g[a]).max(1e-12);
            p_top2 += pa * (g[i] / rem1);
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
            let rem1 = (g_sum - g[a]).max(1e-12);
            for b in 0..n {
                if b == i || b == a {
                    continue;
                }
                let rem2 = (g_sum - g[a] - g[b]).max(1e-12);
                p_third += pa * (g[b] / rem1) * (g[i] / rem2);
            }
        }
        out[i] = (p_top2 + p_third).clamp(0.0, 0.999);
    }
    out
}

/// Formula di Harville scontata (`gamma = PLACE_HARVILLE_GAMMA`) per la probabilità di piazzamento nei primi `k` (1, 2 o 3).
pub fn harville_place_probabilities(win_probs: &[f64], k: usize) -> Vec<f64> {
    harville_place_probabilities_gamma(win_probs, k, PLACE_HARVILLE_GAMMA)
}

/// Stima la quota Piazzato implicita a partire dalla probabilità di piazzamento di mercato e dall'aggio empirico `place_vig`.
pub fn estimate_place_odds(market_place_prob: f64, place_vig: f64) -> f64 {
    (1.0 / (market_place_prob.max(0.04) * place_vig.clamp(1.05, 1.80))).clamp(1.05, 15.0)
}

/// Esponente empirico Power de-vig per correggere il Favorite-Longshot Bias su quote al totalizzatore/fisse.
pub const MARKET_DEVIG_POWER: f64 = 1.15;

/// Rimuove il margine del bookmaker (de-vig Power `p_i ∝ (1/q_i)^power`) da un vettore di quote opzionali
/// se la copertura supera `min_coverage`.
pub fn de_vig_odds_power(odds: &[Option<f64>], min_coverage: f64, power: f64) -> Option<Vec<f64>> {
    let n = odds.len();
    if n == 0 {
        return None;
    }
    let valid: Vec<f64> = odds.iter().filter_map(|&q| q.filter(|&v| v > 1.0)).collect();
    if valid.is_empty() || (valid.len() as f64 / n as f64) < min_coverage {
        return None;
    }
    let max_odd = valid.iter().cloned().fold(0.0_f64, f64::max).max(10.0);
    let k = power.clamp(0.80, 1.50);
    let weights: Vec<f64> = odds
        .iter()
        .map(|&q| (1.0 / q.filter(|&v| v > 1.0).unwrap_or(max_odd * 1.25)).powf(k))
        .collect();
    let sum_w: f64 = weights.iter().sum();
    (sum_w > 0.0).then(|| weights.into_iter().map(|v| v / sum_w).collect())
}

/// Rimuove il margine del bookmaker usando `de_vig_odds_power` con `MARKET_DEVIG_POWER = 1.15`.
pub fn de_vig_odds(odds: &[Option<f64>], min_coverage: f64) -> Option<Vec<f64>> {
    de_vig_odds_power(odds, min_coverage, MARKET_DEVIG_POWER)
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

/// Codifica la freschezza agonistica in base ai giorni trascorsi dall'ultima corsa.
pub fn encode_layoff_score(days: Option<i64>) -> f64 {
    match days {
        Some(d) if d <= 5 => -0.4,
        Some(d) if d <= 28 => 0.6,
        Some(d) if d <= 60 => 0.1,
        Some(d) if d <= 120 => -0.5,
        Some(_) => -1.0,
        None => 0.0,
    }
}

/// Codifica il piccolo differenziale anagrafico legato al sesso (`m`/`c`/`f`) per disciplina.
pub fn encode_sex_bonus(sex: Option<&str>, disc: crate::domain::Discipline) -> f64 {
    let low = sex.unwrap_or("").trim().to_ascii_lowercase();
    match disc {
        crate::domain::Discipline::Trotto => match low.as_str() {
            "m" => 0.08,
            "f" => -0.08,
            _ => 0.0,
        },
        crate::domain::Discipline::Galoppo => match low.as_str() {
            "m" => 0.06,
            "c" => 0.02,
            "f" => -0.08,
            _ => 0.0,
        },
    }
}

/// Calcola `(signed_r2, ulcer_index_eur, max_dd_eur)` sulla serie cronologica dei P&L per scommessa.
/// `signed_r2` ∈ `[-1.0, +1.0]` misura quanto la curva cumulata si avvicina a una retta omogenea
/// (`+1.0` = salita perfettamente lineare, `0.0` = piatta/rumorosa, `-1.0` = discesa lineare).
pub fn compute_equity_shape_metrics(bet_pls: &[f64], stake_eur: f64) -> (f64, f64, f64) {
    let _safe_stake = stake_eur.max(1e-6);
    let m = bet_pls.len();
    if m == 0 {
        return (0.0, 0.0, 0.0);
    }
    let mut cum = Vec::with_capacity(m + 1);
    cum.push(0.0_f64);
    let mut y = 0.0_f64;
    let mut hwm = 0.0_f64;
    let mut max_dd = 0.0_f64;
    let mut dd_sq_sum = 0.0_f64;
    for &pl in bet_pls {
        y += pl;
        cum.push(y);
        if y > hwm {
            hwm = y;
        }
        let dd = hwm - y;
        if dd > max_dd {
            max_dd = dd;
        }
        dd_sq_sum += dd * dd;
    }
    let ulcer_index_eur = (dd_sq_sum / m as f64).sqrt();
    if m == 1 {
        let s = if y > 0.0 {
            0.5
        } else if y < 0.0 {
            -0.5
        } else {
            0.0
        };
        return (s, ulcer_index_eur, max_dd);
    }
    let n = (m + 1) as f64;
    let mean_t = m as f64 / 2.0;
    let mean_y = cum.iter().sum::<f64>() / n;
    let mut cov = 0.0_f64;
    let mut var_t = 0.0_f64;
    let mut var_y = 0.0_f64;
    for (i, &yi) in cum.iter().enumerate() {
        let dt = i as f64 - mean_t;
        let dy = yi - mean_y;
        cov += dt * dy;
        var_t += dt * dt;
        var_y += dy * dy;
    }
    let signed_r2 = if var_t <= 1e-12 || var_y <= 1e-12 {
        0.0
    } else {
        let r2 = ((cov * cov) / (var_t * var_y)).clamp(0.0, 1.0);
        if cov >= 0.0 {
            r2
        } else {
            -r2
        }
    };
    (signed_r2, ulcer_index_eur, max_dd)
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

    /// Verifica che `apply_market_residual` lasci invariato il mercato con `alpha=0` o residui costanti.
    #[test]
    fn test_apply_market_residual() {
        let mkt = vec![0.55, 0.30, 0.15];
        let zero = apply_market_residual(&[2.0, -1.0, 0.5], &mkt, 0.0);
        for (a, b) in zero.iter().zip(mkt.iter()) {
            assert!((a - b).abs() < 1e-9);
        }
        let flat = apply_market_residual(&[0.7, 0.7, 0.7], &mkt, 1.0);
        for (a, b) in flat.iter().zip(mkt.iter()) {
            assert!((a - b).abs() < 1e-9);
        }
        let adj = apply_market_residual(&[0.5, 0.0, 0.0], &mkt, 1.0);
        assert!(adj[0] > mkt[0] && adj[1] < mkt[1]);
        assert!((adj.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }

    /// Verifica che le metriche di forma dell'equity premino salite lineari omogenee rispetto a profili lotteria o in discesa.
    #[test]
    fn test_equity_shape_metrics() {
        let (r2_lin, ui_lin, dd_lin) = compute_equity_shape_metrics(&[10.0, 10.0, 10.0, 10.0, 10.0], 10.0);
        assert!(r2_lin > 0.99, "r2 lineare atteso ~1.0, ottenuto {r2_lin}");
        assert!(ui_lin.abs() < 1e-9);
        assert!(dd_lin.abs() < 1e-9);

        let (r2_lot, ui_lot, dd_lot) = compute_equity_shape_metrics(&[-10.0, -10.0, -10.0, -10.0, 90.0], 10.0);
        assert!(r2_lot < 0.50, "r2 lotteria atteso < 0.50, ottenuto {r2_lot}");
        assert!(ui_lot > 15.0, "ulcer lotteria atteso > 15, ottenuto {ui_lot}");
        assert!((dd_lot - 40.0).abs() < 1e-9);

        let (r2_down, ui_down, dd_down) = compute_equity_shape_metrics(&[-10.0, -10.0, -10.0, -10.0], 10.0);
        assert!(r2_down < -0.99, "r2 discesa atteso ~-1.0, ottenuto {r2_down}");
        assert!(ui_down > 15.0);
        assert!((dd_down - 40.0).abs() < 1e-9);

        assert_eq!(compute_equity_shape_metrics(&[], 10.0), (0.0, 0.0, 0.0));
    }

    /// Verifica che Stern/Henery (`gamma = 0.78`) conservi la somma `k`, riduca i favoriti e alzi gli outsider.
    #[test]
    fn test_harville_stern_reduces_favorite_bias() {
        let p = vec![0.45, 0.25, 0.14, 0.08, 0.04, 0.04];
        let raw2 = harville_place_probabilities_gamma(&p, 2, 1.0);
        let st2 = harville_place_probabilities_gamma(&p, 2, PLACE_HARVILLE_GAMMA);
        let raw3 = harville_place_probabilities_gamma(&p, 3, 1.0);
        let st3 = harville_place_probabilities_gamma(&p, 3, PLACE_HARVILLE_GAMMA);
        assert!((st2.iter().sum::<f64>() - 2.0).abs() < 1e-6);
        assert!((st3.iter().sum::<f64>() - 3.0).abs() < 1e-6);
        assert!(st2[0] < raw2[0], "Il favorito top-2 deve diminuire con Stern");
        assert!(st3[0] < raw3[0], "Il favorito top-3 deve diminuire con Stern");
        assert!(st3[4] > raw3[4], "L'outsider top-3 deve aumentare con Stern");
        assert!(estimate_place_odds(0.50, 1.25) < estimate_place_odds(0.50, 1.15));
    }

    /// Verifica che il de-vig Power (`k = 1.15`) sommi a `1.0`, alzi il favorito e abbassi gli outsider vs proporzionale.
    #[test]
    fn test_power_devig_corrects_favorite_longshot_bias() {
        let odds = vec![Some(2.0), Some(4.0), Some(12.0), Some(25.0)];
        let prop = de_vig_odds_power(&odds, 0.90, 1.0).unwrap();
        let pow = de_vig_odds(&odds, 0.90).unwrap();
        assert!((pow.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert!(pow[0] > prop[0], "Il favorito deve salire con Power de-vig");
        assert!(pow[3] < prop[3], "Il longshot deve scendere con Power de-vig");
    }
}
