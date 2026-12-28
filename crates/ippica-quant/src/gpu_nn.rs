//! Addestramento su GPU (WGSL / `wgpu`) di una rete neurale Race-Level
//! Self-Attention Residuo 1-Head (`(N × 16) -> N`, 361 parametri) ancorata a `base_logit`,
//! con modalità adattiva lineare (`Lin16`, 15 DOF) ed Early Stopping su validation disgiunto.

use bytemuck::{Pod, Zeroable};
use ippica_contracts::{NeuralWeights, NN_HIDDEN_DIM, NN_INPUT_DIM, NN_PARAM_COUNT};
use std::sync::{Mutex, OnceLock};
use wgpu::util::DeviceExt;

const MAX_RUNNERS_PER_RACE: usize = 40;
const MAX_GPU_RACES: usize = 40_000;
const L2_DECAY: f32 = 2.5e-2;
const ATTN_SCALE: f32 = 0.353_553_38_f32; // 1.0 / sqrt(8.0)

/// Scala la regolarizzazione L2 in modo inversamente proporzionale alla radice del campione per evitare overfitting nei segmenti piccoli.
fn adaptive_l2_decay(num_races: usize) -> f32 {
    (L2_DECAY * (2000.0 / num_races.max(20) as f32).sqrt()).clamp(L2_DECAY, 0.25)
}

const W_ENC_OFF: usize = 0;
const B_ENC_OFF: usize = 128;
const W_Q_OFF: usize = 136;
const W_K_OFF: usize = 200;
const W_V_OFF: usize = 264;
const W_OUT_H_OFF: usize = 328;
const W_OUT_C_OFF: usize = 336;
const B_OUT_OFF: usize = 344;
const SKIP_OFF: usize = 345;

const WGSL_SHADER: &str = r#"
struct TrainParams {
    num_races: u32,
    step: u32,
    lr: f32,
    l2: f32,
    mode_flags: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

struct RaceMeta {
    offset: u32,
    count: u32,
    winner_rel: u32,
    weight: f32,
}

@group(0) @binding(0) var<uniform> params: TrainParams;
@group(0) @binding(1) var<storage, read> feats: array<f32>;
@group(0) @binding(2) var<storage, read> races: array<RaceMeta>;
@group(0) @binding(3) var<storage, read_write> theta: array<f32>;
@group(0) @binding(4) var<storage, read_write> per_race_grads: array<f32>;
@group(0) @binding(5) var<storage, read_write> adam_m: array<f32>;
@group(0) @binding(6) var<storage, read_write> adam_v: array<f32>;
@group(0) @binding(7) var<storage, read> base_logits: array<f32>;

const IN_DIM: u32 = 16u;
const HID_DIM: u32 = 8u;
const W_ENC_OFF: u32 = 0u;
const B_ENC_OFF: u32 = 128u;
const W_Q_OFF: u32 = 136u;
const W_K_OFF: u32 = 200u;
const W_V_OFF: u32 = 264u;
const W_OUT_H_OFF: u32 = 328u;
const W_OUT_C_OFF: u32 = 336u;
const B_OUT_OFF: u32 = 344u;
const SKIP_OFF: u32 = 345u;
const P_COUNT: u32 = 361u;
const SCALE: f32 = 0.35355339;

@compute @workgroup_size(64)
fn grad_race(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    if (r >= params.num_races) { return; }
    let g_base = r * P_COUNT;
    for (var p = 0u; p < P_COUNT; p = p + 1u) {
        per_race_grads[g_base + p] = 0.0;
    }
    let rmeta = races[r];
    let cnt = rmeta.count;
    if (cnt == 0u || cnt > 40u || rmeta.winner_rel >= cnt) { return; }

    var h_arr: array<f32, 320>;
    var q_arr: array<f32, 320>;
    var k_arr: array<f32, 320>;
    var v_arr: array<f32, 320>;
    var dq_arr: array<f32, 320>;
    var dk_arr: array<f32, 320>;
    var dv_arr: array<f32, 320>;
    var logits: array<f32, 40>;
    var d_logits: array<f32, 40>;
    var alpha: array<f32, 40>;
    var d_alpha: array<f32, 40>;

    // 1) Encoder condiviso e proiezioni Q, K, V
    for (var ri = 0u; ri < cnt; ri = ri + 1u) {
        let f_base = (rmeta.offset + ri) * IN_DIM;
        let h_base = ri * HID_DIM;
        for (var d = 0u; d < HID_DIM; d = d + 1u) {
            var z = theta[B_ENC_OFF + d];
            for (var c = 0u; c < IN_DIM; c = c + 1u) {
                z = z + theta[W_ENC_OFF + d * IN_DIM + c] * feats[f_base + c];
            }
            let zc = clamp(z, -16.0, 16.0);
            let sig = 1.0 / (1.0 + exp(-zc));
            h_arr[h_base + d] = zc * sig;
        }
        for (var o = 0u; o < HID_DIM; o = o + 1u) {
            let row = o * HID_DIM;
            var sq = 0.0;
            var sk = 0.0;
            var sv = 0.0;
            for (var d = 0u; d < HID_DIM; d = d + 1u) {
                let hd = h_arr[h_base + d];
                sq = sq + theta[W_Q_OFF + row + d] * hd;
                sk = sk + theta[W_K_OFF + row + d] * hd;
                sv = sv + theta[W_V_OFF + row + d] * hd;
            }
            q_arr[h_base + o] = sq;
            k_arr[h_base + o] = sk;
            v_arr[h_base + o] = sv;
            dq_arr[h_base + o] = 0.0;
            dk_arr[h_base + o] = 0.0;
            dv_arr[h_base + o] = 0.0;
        }
    }

    // 2) Forward Self-Attention 1-Head e logit per tutta la corsa
    var max_logit: f32 = -1e30;
    for (var i = 0u; i < cnt; i = i + 1u) {
        let qi = i * HID_DIM;
        var max_s: f32 = -1e30;
        for (var j = 0u; j < cnt; j = j + 1u) {
            let kj = j * HID_DIM;
            var dot: f32 = 0.0;
            for (var o = 0u; o < HID_DIM; o = o + 1u) {
                dot = dot + q_arr[qi + o] * k_arr[kj + o];
            }
            let s = dot * SCALE;
            alpha[j] = s;
            if (s > max_s) { max_s = s; }
        }
        var sum_e: f32 = 0.0;
        for (var j = 0u; j < cnt; j = j + 1u) {
            let e = exp(alpha[j] - max_s);
            alpha[j] = e;
            sum_e = sum_e + e;
        }
        let inv_se = 1.0 / max(sum_e, 1e-12);
        var ctx: array<f32, 8>;
        for (var o = 0u; o < HID_DIM; o = o + 1u) { ctx[o] = 0.0; }
        for (var j = 0u; j < cnt; j = j + 1u) {
            let a = alpha[j] * inv_se;
            let vj = j * HID_DIM;
            for (var o = 0u; o < HID_DIM; o = o + 1u) {
                ctx[o] = ctx[o] + a * v_arr[vj + o];
            }
        }
        var acc = theta[B_OUT_OFF];
        let f_base = (rmeta.offset + i) * IN_DIM;
        for (var o = 0u; o < HID_DIM; o = o + 1u) {
            acc = acc + theta[W_OUT_H_OFF + o] * h_arr[qi + o] + theta[W_OUT_C_OFF + o] * ctx[o];
        }
        for (var c = 0u; c < IN_DIM; c = c + 1u) {
            acc = acc + theta[SKIP_OFF + c] * feats[f_base + c];
        }
        let total_l = acc + base_logits[rmeta.offset + i];
        logits[i] = total_l;
        if (total_l > max_logit) { max_logit = total_l; }
    }

    // 3) Softmax cross-entropy gradient
    var sum_l: f32 = 0.0;
    for (var i = 0u; i < cnt; i = i + 1u) {
        sum_l = sum_l + exp(logits[i] - max_logit);
    }
    let inv_sl = 1.0 / max(sum_l, 1e-12);
    for (var i = 0u; i < cnt; i = i + 1u) {
        let prob = exp(logits[i] - max_logit) * inv_sl;
        let y_val = select(0.0, 1.0, i == rmeta.winner_rel);
        d_logits[i] = (prob - y_val) * rmeta.weight;
    }

    // 4) Backward attraverso head di uscita e blocco Self-Attention
    for (var i = 0u; i < cnt; i = i + 1u) {
        let qi = i * HID_DIM;
        let dl = d_logits[i];
        let f_base = (rmeta.offset + i) * IN_DIM;
        per_race_grads[g_base + B_OUT_OFF] = per_race_grads[g_base + B_OUT_OFF] + dl;
        for (var c = 0u; c < IN_DIM; c = c + 1u) {
            per_race_grads[g_base + SKIP_OFF + c] = per_race_grads[g_base + SKIP_OFF + c] + dl * feats[f_base + c];
        }

        var max_s: f32 = -1e30;
        for (var j = 0u; j < cnt; j = j + 1u) {
            let kj = j * HID_DIM;
            var dot: f32 = 0.0;
            for (var o = 0u; o < HID_DIM; o = o + 1u) {
                dot = dot + q_arr[qi + o] * k_arr[kj + o];
            }
            let s = dot * SCALE;
            alpha[j] = s;
            if (s > max_s) { max_s = s; }
        }
        var sum_e: f32 = 0.0;
        for (var j = 0u; j < cnt; j = j + 1u) {
            let e = exp(alpha[j] - max_s);
            alpha[j] = e;
            sum_e = sum_e + e;
        }
        let inv_se = 1.0 / max(sum_e, 1e-12);
        var ctx: array<f32, 8>;
        var d_ctx: array<f32, 8>;
        for (var o = 0u; o < HID_DIM; o = o + 1u) {
            ctx[o] = 0.0;
            d_ctx[o] = dl * theta[W_OUT_C_OFF + o];
        }
        for (var j = 0u; j < cnt; j = j + 1u) {
            let a = alpha[j] * inv_se;
            alpha[j] = a;
            let vj = j * HID_DIM;
            var da: f32 = 0.0;
            for (var o = 0u; o < HID_DIM; o = o + 1u) {
                let vo = v_arr[vj + o];
                ctx[o] = ctx[o] + a * vo;
                da = da + d_ctx[o] * vo;
                dv_arr[vj + o] = dv_arr[vj + o] + a * d_ctx[o];
            }
            d_alpha[j] = da;
        }
        for (var o = 0u; o < HID_DIM; o = o + 1u) {
            per_race_grads[g_base + W_OUT_H_OFF + o] = per_race_grads[g_base + W_OUT_H_OFF + o] + dl * h_arr[qi + o];
            per_race_grads[g_base + W_OUT_C_OFF + o] = per_race_grads[g_base + W_OUT_C_OFF + o] + dl * ctx[o];
        }
        var dot_a_da: f32 = 0.0;
        for (var j = 0u; j < cnt; j = j + 1u) {
            dot_a_da = dot_a_da + alpha[j] * d_alpha[j];
        }
        for (var j = 0u; j < cnt; j = j + 1u) {
            let d_s = alpha[j] * (d_alpha[j] - dot_a_da) * SCALE;
            let kj = j * HID_DIM;
            for (var o = 0u; o < HID_DIM; o = o + 1u) {
                dq_arr[qi + o] = dq_arr[qi + o] + d_s * k_arr[kj + o];
                dk_arr[kj + o] = dk_arr[kj + o] + d_s * q_arr[qi + o];
            }
        }
    }

    // 5) Backward attraverso W_Q, W_K, W_V ed encoder SiLU
    for (var ri = 0u; ri < cnt; ri = ri + 1u) {
        let hb = ri * HID_DIM;
        for (var o = 0u; o < HID_DIM; o = o + 1u) {
            let row = o * HID_DIM;
            let dqo = dq_arr[hb + o];
            let dko = dk_arr[hb + o];
            let dvo = dv_arr[hb + o];
            for (var d = 0u; d < HID_DIM; d = d + 1u) {
                let hd = h_arr[hb + d];
                per_race_grads[g_base + W_Q_OFF + row + d] = per_race_grads[g_base + W_Q_OFF + row + d] + dqo * hd;
                per_race_grads[g_base + W_K_OFF + row + d] = per_race_grads[g_base + W_K_OFF + row + d] + dko * hd;
                per_race_grads[g_base + W_V_OFF + row + d] = per_race_grads[g_base + W_V_OFF + row + d] + dvo * hd;
            }
        }
        let f_base = (rmeta.offset + ri) * IN_DIM;
        for (var d = 0u; d < HID_DIM; d = d + 1u) {
            var dh = d_logits[ri] * theta[W_OUT_H_OFF + d];
            for (var o = 0u; o < HID_DIM; o = o + 1u) {
                let row = o * HID_DIM;
                dh = dh
                    + theta[W_Q_OFF + row + d] * dq_arr[hb + o]
                    + theta[W_K_OFF + row + d] * dk_arr[hb + o]
                    + theta[W_V_OFF + row + d] * dv_arr[hb + o];
            }
            var z = theta[B_ENC_OFF + d];
            for (var c = 0u; c < IN_DIM; c = c + 1u) {
                z = z + theta[W_ENC_OFF + d * IN_DIM + c] * feats[f_base + c];
            }
            let zc = clamp(z, -16.0, 16.0);
            let sig = 1.0 / (1.0 + exp(-zc));
            let dsilu = sig * (1.0 + zc * (1.0 - sig));
            let dz = dh * dsilu;
            per_race_grads[g_base + B_ENC_OFF + d] = per_race_grads[g_base + B_ENC_OFF + d] + dz;
            for (var c = 0u; c < IN_DIM; c = c + 1u) {
                per_race_grads[g_base + W_ENC_OFF + d * IN_DIM + c] =
                    per_race_grads[g_base + W_ENC_OFF + d * IN_DIM + c] + dz * feats[f_base + c];
            }
        }
    }
}

@compute @workgroup_size(64)
fn reduce_adam(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= P_COUNT || p == B_OUT_OFF || p == SKIP_OFF + 3u) { return; }
    if (params.mode_flags == 1u && p < SKIP_OFF) { return; }
    var g: f32 = 0.0;
    for (var r = 0u; r < params.num_races; r = r + 1u) {
        g = g + per_race_grads[r * P_COUNT + p];
    }
    g = g / max(f32(params.num_races), 1.0);
    let is_bias = (p >= B_ENC_OFF && p < W_Q_OFF) || p == B_OUT_OFF;
    if (!is_bias) {
        g = g + params.l2 * theta[p];
    }
    g = clamp(g, -5.0, 5.0);
    let b1 = 0.9;
    let b2 = 0.999;
    let m = b1 * adam_m[p] + (1.0 - b1) * g;
    let v = b2 * adam_v[p] + (1.0 - b2) * g * g;
    adam_m[p] = m;
    adam_v[p] = v;
    let t = max(f32(params.step), 1.0);
    let m_hat = m / (1.0 - pow(b1, t));
    let v_hat = v / (1.0 - pow(b2, t));
    theta[p] = theta[p] - params.lr * m_hat / (sqrt(v_hat) + 1e-8);
}
"#;

/// Metadati allineati a 16 byte per ciascuna corsa caricata nei buffer GPU.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuRaceMeta {
    offset: u32,
    count: u32,
    winner_rel: u32,
    weight: f32,
}

/// Uniform buffer (32 byte, allineato a 16 byte) con gli iperparametri dell'epoca corrente su GPU.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuTrainParams {
    num_races: u32,
    step: u32,
    lr: f32,
    l2: f32,
    mode_flags: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

/// Risorse `wgpu` inizializzate una sola volta e riutilizzate tra tutti i fold WFO.
struct GpuRuntime {
    device: wgpu::Device,
    queue: wgpu::Queue,
    bgl: wgpu::BindGroupLayout,
    grad_pipeline: wgpu::ComputePipeline,
    adam_pipeline: wgpu::ComputePipeline,
    device_name: String,
}

/// Crea il runtime GPU e precompila le due pipeline di compute WGSL.
fn init_gpu_runtime() -> Option<GpuRuntime> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
    let adapter = futures_lite::future::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))?;
    let info = adapter.get_info();
    let (device, queue) = futures_lite::future::block_on(
        adapter.request_device(&wgpu::DeviceDescriptor::default(), None),
    )
    .ok()?;

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ippica_attn_wgsl"),
        source: wgpu::ShaderSource::Wgsl(WGSL_SHADER.into()),
    });
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty,
        count: None,
    };
    let buf_ty = |read_only, uniform| wgpu::BindingType::Buffer {
        ty: if uniform {
            wgpu::BufferBindingType::Uniform
        } else {
            wgpu::BufferBindingType::Storage { read_only }
        },
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("attn_bgl"),
        entries: &[
            entry(0, buf_ty(true, true)),
            entry(1, buf_ty(true, false)),
            entry(2, buf_ty(true, false)),
            entry(3, buf_ty(false, false)),
            entry(4, buf_ty(false, false)),
            entry(5, buf_ty(false, false)),
            entry(6, buf_ty(false, false)),
            entry(7, buf_ty(true, false)),
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("attn_pl"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });
    let mk_pipe = |label, ep| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some(ep),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let grad_pipeline = mk_pipe("grad_race_pipe", "grad_race");
    let adam_pipeline = mk_pipe("reduce_adam_pipe", "reduce_adam");
    let device_name = format!("GPU: {} ({:?}) — Self-Attention Residuo 1-Head (N×16 → N)", info.name, info.backend);
    Some(GpuRuntime { device, queue, bgl, grad_pipeline, adam_pipeline, device_name })
}

/// Restituisce l'istanza condivisa protetta da mutex del runtime GPU se disponibile.
fn gpu_runtime() -> &'static Mutex<Option<GpuRuntime>> {
    static RT: OnceLock<Mutex<Option<GpuRuntime>>> = OnceLock::new();
    RT.get_or_init(|| Mutex::new(init_gpu_runtime()))
}

/// Compatta le corse valide, i `base_logits` e i pesi normalizzati (`somma == num_races`) per GPU o CPU.
fn pack_training_data(
    races_feats: &[Vec<[f32; NN_INPUT_DIM]>],
    winners: &[Option<usize>],
    base_logits: &[Vec<f32>],
    race_weights: &[f32],
) -> (Vec<f32>, Vec<f32>, Vec<GpuRaceMeta>) {
    let valid_indices: Vec<usize> = races_feats
        .iter()
        .zip(winners.iter())
        .enumerate()
        .filter_map(|(i, (rf, w))| {
            let wr = (*w)?;
            (!rf.is_empty() && rf.len() <= MAX_RUNNERS_PER_RACE && wr < rf.len()).then_some(i)
        })
        .collect();
    let start = valid_indices.len().saturating_sub(MAX_GPU_RACES);
    let mut flat_feats = Vec::new();
    let mut flat_base = Vec::new();
    let mut metas = Vec::with_capacity(valid_indices.len() - start);
    let mut offset = 0u32;
    let mut w_sum = 0.0_f32;
    for &idx in &valid_indices[start..] {
        let rf = &races_feats[idx];
        let count = rf.len() as u32;
        let raw_w = race_weights.get(idx).copied().unwrap_or(1.0);
        let safe_w = if raw_w.is_finite() && raw_w > 0.0 { raw_w.clamp(0.25, 2.50) } else { 1.0 };
        w_sum += safe_w;
        metas.push(GpuRaceMeta { offset, count, winner_rel: winners[idx].unwrap() as u32, weight: safe_w });
        let bl = base_logits.get(idx);
        for (ri, row) in rf.iter().enumerate() {
            flat_feats.extend_from_slice(row);
            let b = bl.and_then(|v| v.get(ri).copied()).unwrap_or(0.0);
            flat_base.push(if b.is_finite() { b } else { 0.0 });
        }
        offset += count;
    }
    if !metas.is_empty() && w_sum > 1e-6 {
        let norm = metas.len() as f32 / w_sum;
        for m in &mut metas {
            m.weight *= norm;
        }
    }
    (flat_feats, flat_base, metas)
}

/// Dati di validazione disgiunta passati al trainer per Early Stopping su cross-entropy residua.
pub type ValDataset<'a> = (
    &'a [Vec<[f32; NN_INPUT_DIM]>],
    &'a [Option<usize>],
    &'a [Vec<f32>],
);

/// Valuta la cross-entropy media residua di `theta` su un dataset di validazione disgiunto.
fn eval_val_ce(theta: &[f32], val_feats: &[Vec<[f32; NN_INPUT_DIM]>], val_wins: &[Option<usize>], val_bases: &[Vec<f32>]) -> f64 {
    let nw = NeuralWeights { input_dim: NN_INPUT_DIM, hidden_dim: NN_HIDDEN_DIM, weights: theta.to_vec() };
    let mut sum_loss = 0.0_f64;
    let mut cnt = 0usize;
    for (i, rf) in val_feats.iter().enumerate() {
        let Some(wr) = val_wins.get(i).copied().flatten() else { continue };
        if rf.is_empty() || wr >= rf.len() { continue; }
        let ls = nw.forward_logits(rf);
        let bl = val_bases.get(i);
        let mut tot = Vec::with_capacity(rf.len());
        let mut mx = f64::NEG_INFINITY;
        for (ri, &l) in ls.iter().enumerate() {
            let v = l + bl.and_then(|v| v.get(ri).copied()).unwrap_or(0.0) as f64;
            if v > mx { mx = v; }
            tot.push(v);
        }
        let se: f64 = tot.iter().map(|&x| (x - mx).exp()).sum();
        sum_loss += -((tot[wr] - mx) - se.max(1e-12).ln());
        cnt += 1;
    }
    if cnt > 0 { sum_loss / cnt as f64 } else { f64::INFINITY }
}

/// Esegue l'addestramento residuo della rete Self-Attention su GPU (o fallback CPU) senza callback di controllo.
#[allow(dead_code)]
pub fn train_neural_network(
    races_feats: &[Vec<[f32; NN_INPUT_DIM]>],
    winners: &[Option<usize>],
    base_logits: &[Vec<f32>],
    race_weights: &[f32],
    epochs: u32,
    lr: f32,
) -> (NeuralWeights, String) {
    train_neural_network_ex(races_feats, winners, base_logits, race_weights, None, None, false, epochs, lr, &|_, _| true)
}

/// Esegue l'addestramento residuo su GPU (o fallback CPU) invocando `on_epoch(step, tot)` per progresso/pausa/stop.
#[allow(dead_code)]
pub fn train_neural_network_controlled(
    races_feats: &[Vec<[f32; NN_INPUT_DIM]>],
    winners: &[Option<usize>],
    base_logits: &[Vec<f32>],
    race_weights: &[f32],
    epochs: u32,
    lr: f32,
    on_epoch: &dyn Fn(u32, u32) -> bool,
) -> (NeuralWeights, String) {
    train_neural_network_ex(races_feats, winners, base_logits, race_weights, None, None, false, epochs, lr, on_epoch)
}

/// Esegue l'addestramento residuo su GPU (o fallback CPU) partendo da pesi iniziali opzionali (`init_weights`).
#[allow(dead_code, clippy::too_many_arguments)]
pub fn train_neural_network_warm(
    races_feats: &[Vec<[f32; NN_INPUT_DIM]>],
    winners: &[Option<usize>],
    base_logits: &[Vec<f32>],
    race_weights: &[f32],
    init_weights: Option<&NeuralWeights>,
    epochs: u32,
    lr: f32,
    on_epoch: &dyn Fn(u32, u32) -> bool,
) -> (NeuralWeights, String) {
    train_neural_network_ex(races_feats, winners, base_logits, race_weights, None, init_weights, false, epochs, lr, on_epoch)
}

/// Addestramento esteso su GPU (o fallback CPU) con supporto a `linear_only` (15 DOF) ed Early Stopping su `val_data`.
#[allow(clippy::too_many_arguments)]
pub fn train_neural_network_ex(
    races_feats: &[Vec<[f32; NN_INPUT_DIM]>],
    winners: &[Option<usize>],
    base_logits: &[Vec<f32>],
    race_weights: &[f32],
    val_data: Option<ValDataset<'_>>,
    init_weights: Option<&NeuralWeights>,
    linear_only: bool,
    epochs: u32,
    lr: f32,
    on_epoch: &dyn Fn(u32, u32) -> bool,
) -> (NeuralWeights, String) {
    let init = init_weights
        .filter(|w| w.is_compatible())
        .cloned()
        .unwrap_or_else(|| {
            if linear_only {
                NeuralWeights::init_linear_only()
            } else {
                NeuralWeights::init_deterministic()
            }
        });
    let (flat_feats, flat_base, metas) = pack_training_data(races_feats, winners, base_logits, race_weights);
    let num_races = metas.len();
    let clamped_epochs = epochs.clamp(10, 500);
    let safe_lr = lr.clamp(1e-4, 0.2);

    if let Ok(guard) = gpu_runtime().lock() {
        if let Some(ref rt) = *guard {
            if num_races == 0 {
                return (init, rt.device_name.clone());
            }
            let trained = run_on_gpu(rt, &flat_feats, &flat_base, &metas, &init.weights, val_data, linear_only, clamped_epochs, safe_lr, on_epoch);
            return (
                NeuralWeights { input_dim: NN_INPUT_DIM, hidden_dim: NN_HIDDEN_DIM, weights: trained },
                rt.device_name.clone(),
            );
        }
    }
    let label = String::from("CPU Fallback — Self-Attention Residuo 1-Head (N×16 → N)");
    if num_races == 0 {
        return (init, label);
    }
    let trained = train_cpu_fallback(&flat_feats, &flat_base, &metas, init.weights, val_data, linear_only, clamped_epochs, safe_lr, on_epoch);
    (NeuralWeights { input_dim: NN_INPUT_DIM, hidden_dim: NN_HIDDEN_DIM, weights: trained }, label)
}

/// Copia il vettore corrente dei parametri `theta` dalla GPU alla RAM tramite staging buffer.
fn readback_theta(rt: &GpuRuntime, theta_buf: &wgpu::Buffer, fallback: &[f32]) -> Vec<f32> {
    let read_size = (NN_PARAM_COUNT * std::mem::size_of::<f32>()) as u64;
    let staging = rt.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("attn_read"), size: read_size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    let mut enc = rt.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("attn_copy") });
    enc.copy_buffer_to_buffer(theta_buf, 0, &staging, 0, read_size);
    rt.queue.submit(Some(enc.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| { let _ = tx.send(res); });
    rt.device.poll(wgpu::Maintain::Wait);
    if rx.recv().ok().and_then(Result::ok).is_some() {
        let data = slice.get_mapped_range();
        let out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        return out;
    }
    fallback.to_vec()
}

/// Esegue il ciclo Adam full-batch nei compute shader WGSL della GPU con supporto a `linear_only` ed Early Stopping.
#[allow(clippy::too_many_arguments)]
fn run_on_gpu(
    rt: &GpuRuntime,
    flat_feats: &[f32],
    flat_base: &[f32],
    metas: &[GpuRaceMeta],
    init_theta: &[f32],
    val_data: Option<ValDataset<'_>>,
    linear_only: bool,
    epochs: u32,
    lr: f32,
    on_epoch: &dyn Fn(u32, u32) -> bool,
) -> Vec<f32> {
    let num_races = metas.len() as u32;
    let l2 = adaptive_l2_decay(metas.len());
    let mode_flags = u32::from(linear_only);
    let init_params = GpuTrainParams { num_races, step: 1, lr, l2, mode_flags, _p0: 0, _p1: 0, _p2: 0 };
    let params_buf = rt.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("attn_params"),
        contents: bytemuck::bytes_of(&init_params),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let feats_buf = rt.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("attn_feats"),
        contents: bytemuck::cast_slice(flat_feats),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let base_buf = rt.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("attn_base_logits"),
        contents: bytemuck::cast_slice(flat_base),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let races_buf = rt.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("attn_races"),
        contents: bytemuck::cast_slice(metas),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let theta_buf = rt.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("attn_theta"),
        contents: bytemuck::cast_slice(init_theta),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let grads_bytes = (metas.len() * NN_PARAM_COUNT * std::mem::size_of::<f32>()) as u64;
    let grads_buf = rt.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("attn_grads"),
        size: grads_bytes,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let zeros = vec![0.0_f32; NN_PARAM_COUNT];
    let mk_adam = |lbl| rt.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(lbl), contents: bytemuck::cast_slice(&zeros), usage: wgpu::BufferUsages::STORAGE,
    });
    let m_buf = mk_adam("attn_adam_m");
    let v_buf = mk_adam("attn_adam_v");

    let bg = rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("attn_bg"),
        layout: &rt.bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: feats_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: races_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: theta_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: grads_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: m_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: v_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: base_buf.as_entire_binding() },
        ],
    });

    let race_wg = num_races.div_ceil(64);
    let param_wg = (NN_PARAM_COUNT as u32).div_ceil(64);
    let use_es = val_data.is_some_and(|(vf, _, _)| !vf.is_empty());
    let mut best_val_loss = if let Some((vf, vw, vb)) = val_data.filter(|(vf, _, _)| !vf.is_empty()) {
        eval_val_ce(init_theta, vf, vw, vb)
    } else {
        f64::INFINITY
    };
    let mut best_theta = init_theta.to_vec();
    let mut bad_checks = 0usize;

    for step in 1..=epochs {
        if step == 1 || step % 5 == 0 || step == epochs {
            if !on_epoch(step, epochs) {
                break;
            }
        }
        let p = GpuTrainParams { num_races, step, lr, l2, mode_flags, _p0: 0, _p1: 0, _p2: 0 };
        rt.queue.write_buffer(&params_buf, 0, bytemuck::bytes_of(&p));
        let mut enc = rt.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("attn_enc") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("attn_grad"), timestamp_writes: None });
            pass.set_pipeline(&rt.grad_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(race_wg, 1, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("attn_adam"), timestamp_writes: None });
            pass.set_pipeline(&rt.adam_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(param_wg, 1, 1);
        }
        rt.queue.submit(Some(enc.finish()));

        if use_es && (step % 5 == 0 || step == epochs) {
            if let Some((vf, vw, vb)) = val_data {
                let cur_theta = readback_theta(rt, &theta_buf, init_theta);
                let vl = eval_val_ce(&cur_theta, vf, vw, vb);
                if vl < best_val_loss - 1e-4 {
                    best_val_loss = vl;
                    best_theta = cur_theta;
                    bad_checks = 0;
                } else {
                    bad_checks += 1;
                    if bad_checks >= 4 {
                        return best_theta;
                    }
                }
            }
        }
    }

    if use_es {
        best_theta
    } else {
        readback_theta(rt, &theta_buf, init_theta)
    }
}

/// Calcola il gradiente analitico della cross-entropy residua di una singola corsa su CPU.
fn accumulate_race_grad_cpu(flat_feats: &[f32], flat_base: &[f32], meta: &GpuRaceMeta, theta: &[f32], grad: &mut [f32]) {
    let cnt = meta.count as usize;
    let off = meta.offset as usize;
    if cnt == 0 || meta.winner_rel as usize >= cnt {
        return;
    }
    let mut h = vec![[0.0_f32; NN_HIDDEN_DIM]; cnt];
    let mut q = vec![[0.0_f32; NN_HIDDEN_DIM]; cnt];
    let mut k = vec![[0.0_f32; NN_HIDDEN_DIM]; cnt];
    let mut v = vec![[0.0_f32; NN_HIDDEN_DIM]; cnt];
    for ri in 0..cnt {
        let fb = (off + ri) * NN_INPUT_DIM;
        for d in 0..NN_HIDDEN_DIM {
            let mut z = theta[B_ENC_OFF + d];
            for c in 0..NN_INPUT_DIM {
                z += theta[W_ENC_OFF + d * NN_INPUT_DIM + c] * flat_feats[fb + c];
            }
            let zc = z.clamp(-16.0, 16.0);
            h[ri][d] = zc / (1.0 + (-zc).exp());
        }
        for o in 0..NN_HIDDEN_DIM {
            let row = o * NN_HIDDEN_DIM;
            let (mut sq, mut sk, mut sv) = (0.0_f32, 0.0_f32, 0.0_f32);
            for d in 0..NN_HIDDEN_DIM {
                let hd = h[ri][d];
                sq += theta[W_Q_OFF + row + d] * hd;
                sk += theta[W_K_OFF + row + d] * hd;
                sv += theta[W_V_OFF + row + d] * hd;
            }
            q[ri][o] = sq;
            k[ri][o] = sk;
            v[ri][o] = sv;
        }
    }

    let mut logits = vec![0.0_f32; cnt];
    let mut alphas = vec![vec![0.0_f32; cnt]; cnt];
    let mut ctxs = vec![[0.0_f32; NN_HIDDEN_DIM]; cnt];
    let mut max_l = f32::NEG_INFINITY;
    for i in 0..cnt {
        let mut max_s = f32::NEG_INFINITY;
        for j in 0..cnt {
            let dot: f32 = (0..NN_HIDDEN_DIM).map(|o| q[i][o] * k[j][o]).sum();
            let s = dot * ATTN_SCALE;
            alphas[i][j] = s;
            if s > max_s { max_s = s; }
        }
        let mut sum_e = 0.0_f32;
        for j in 0..cnt {
            let e = (alphas[i][j] - max_s).exp();
            alphas[i][j] = e;
            sum_e += e;
        }
        let inv_se = 1.0 / sum_e.max(1e-12);
        for j in 0..cnt {
            let a = alphas[i][j] * inv_se;
            alphas[i][j] = a;
            for o in 0..NN_HIDDEN_DIM { ctxs[i][o] += a * v[j][o]; }
        }
        let fb = (off + i) * NN_INPUT_DIM;
        let mut acc = theta[B_OUT_OFF];
        for o in 0..NN_HIDDEN_DIM {
            acc += theta[W_OUT_H_OFF + o] * h[i][o] + theta[W_OUT_C_OFF + o] * ctxs[i][o];
        }
        for c in 0..NN_INPUT_DIM { acc += theta[SKIP_OFF + c] * flat_feats[fb + c]; }
        let total_l = acc + flat_base[off + i];
        logits[i] = total_l;
        if total_l > max_l { max_l = total_l; }
    }

    let sum_l: f32 = logits.iter().map(|&l| (l - max_l).exp()).sum();
    let d_logits: Vec<f32> = (0..cnt)
        .map(|i| {
            let base = (logits[i] - max_l).exp() / sum_l.max(1e-12)
                - if i as u32 == meta.winner_rel { 1.0 } else { 0.0 };
            base * meta.weight
        })
        .collect();

    let mut dq = vec![[0.0_f32; NN_HIDDEN_DIM]; cnt];
    let mut dk = vec![[0.0_f32; NN_HIDDEN_DIM]; cnt];
    let mut dv = vec![[0.0_f32; NN_HIDDEN_DIM]; cnt];
    for i in 0..cnt {
        let dl = d_logits[i];
        let fb = (off + i) * NN_INPUT_DIM;
        grad[B_OUT_OFF] += dl;
        for c in 0..NN_INPUT_DIM { grad[SKIP_OFF + c] += dl * flat_feats[fb + c]; }
        let mut d_ctx = [0.0_f32; NN_HIDDEN_DIM];
        for o in 0..NN_HIDDEN_DIM {
            grad[W_OUT_H_OFF + o] += dl * h[i][o];
            grad[W_OUT_C_OFF + o] += dl * ctxs[i][o];
            d_ctx[o] = dl * theta[W_OUT_C_OFF + o];
        }
        let mut d_alpha = vec![0.0_f32; cnt];
        for j in 0..cnt {
            let a = alphas[i][j];
            let mut da = 0.0_f32;
            for o in 0..NN_HIDDEN_DIM {
                da += d_ctx[o] * v[j][o];
                dv[j][o] += a * d_ctx[o];
            }
            d_alpha[j] = da;
        }
        let dot_a_da: f32 = (0..cnt).map(|j| alphas[i][j] * d_alpha[j]).sum();
        for j in 0..cnt {
            let d_s = alphas[i][j] * (d_alpha[j] - dot_a_da) * ATTN_SCALE;
            for o in 0..NN_HIDDEN_DIM {
                dq[i][o] += d_s * k[j][o];
                dk[j][o] += d_s * q[i][o];
            }
        }
    }

    for ri in 0..cnt {
        for o in 0..NN_HIDDEN_DIM {
            let row = o * NN_HIDDEN_DIM;
            for d in 0..NN_HIDDEN_DIM {
                let hd = h[ri][d];
                grad[W_Q_OFF + row + d] += dq[ri][o] * hd;
                grad[W_K_OFF + row + d] += dk[ri][o] * hd;
                grad[W_V_OFF + row + d] += dv[ri][o] * hd;
            }
        }
        let fb = (off + ri) * NN_INPUT_DIM;
        for d in 0..NN_HIDDEN_DIM {
            let mut dh = d_logits[ri] * theta[W_OUT_H_OFF + d];
            for o in 0..NN_HIDDEN_DIM {
                let row = o * NN_HIDDEN_DIM;
                dh += theta[W_Q_OFF + row + d] * dq[ri][o]
                    + theta[W_K_OFF + row + d] * dk[ri][o]
                    + theta[W_V_OFF + row + d] * dv[ri][o];
            }
            let mut z = theta[B_ENC_OFF + d];
            for c in 0..NN_INPUT_DIM { z += theta[W_ENC_OFF + d * NN_INPUT_DIM + c] * flat_feats[fb + c]; }
            let zc = z.clamp(-16.0, 16.0);
            let sig = 1.0 / (1.0 + (-zc).exp());
            let dz = dh * (sig * (1.0 + zc * (1.0 - sig)));
            grad[B_ENC_OFF + d] += dz;
            for c in 0..NN_INPUT_DIM { grad[W_ENC_OFF + d * NN_INPUT_DIM + c] += dz * flat_feats[fb + c]; }
        }
    }
}

/// Implementazione CPU equivalente per ambienti privi di adattatore GPU (con `linear_only` ed Early Stopping).
#[allow(clippy::too_many_arguments)]
fn train_cpu_fallback(
    flat_feats: &[f32],
    flat_base: &[f32],
    metas: &[GpuRaceMeta],
    mut theta: Vec<f32>,
    val_data: Option<ValDataset<'_>>,
    linear_only: bool,
    epochs: u32,
    lr: f32,
    on_epoch: &dyn Fn(u32, u32) -> bool,
) -> Vec<f32> {
    let (mut m, mut v) = (vec![0.0_f32; NN_PARAM_COUNT], vec![0.0_f32; NN_PARAM_COUNT]);
    let inv_n = 1.0 / metas.len().max(1) as f32;
    let l2 = adaptive_l2_decay(metas.len());
    let use_es = val_data.is_some_and(|(vf, _, _)| !vf.is_empty());
    let mut best_val_loss = if let Some((vf, vw, vb)) = val_data.filter(|(vf, _, _)| !vf.is_empty()) {
        eval_val_ce(&theta, vf, vw, vb)
    } else {
        f64::INFINITY
    };
    let mut best_theta = theta.clone();
    let mut bad_checks = 0usize;

    for step in 1..=epochs {
        if step == 1 || step % 5 == 0 || step == epochs {
            if !on_epoch(step, epochs) {
                break;
            }
        }
        let mut grad = vec![0.0_f32; NN_PARAM_COUNT];
        for meta in metas {
            accumulate_race_grad_cpu(flat_feats, flat_base, meta, &theta, &mut grad);
        }
        let t = step as f32;
        for p in 0..NN_PARAM_COUNT {
            if p == B_OUT_OFF || p == SKIP_OFF + 3 { continue; }
            if linear_only && p < SKIP_OFF { continue; }
            let is_bias = (p >= B_ENC_OFF && p < W_Q_OFF) || p == B_OUT_OFF;
            let mut g = grad[p] * inv_n;
            if !is_bias { g += l2 * theta[p]; }
            g = g.clamp(-5.0, 5.0);
            m[p] = 0.9 * m[p] + 0.1 * g;
            v[p] = 0.999 * v[p] + 0.001 * g * g;
            theta[p] -= lr * (m[p] / (1.0 - 0.9_f32.powf(t))) / ((v[p] / (1.0 - 0.999_f32.powf(t))).sqrt() + 1e-8);
        }
        if use_es && (step % 5 == 0 || step == epochs) {
            if let Some((vf, vw, vb)) = val_data {
                let vl = eval_val_ce(&theta, vf, vw, vb);
                if vl < best_val_loss - 1e-4 {
                    best_val_loss = vl;
                    best_theta = theta.clone();
                    bad_checks = 0;
                } else {
                    bad_checks += 1;
                    if bad_checks >= 4 {
                        return best_theta;
                    }
                }
            }
        }
    }
    if use_es { best_theta } else { theta }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifica che l'addestramento Self-Attention residuo riduca la cross-entropy loss e riporti il dispositivo usato.
    #[test]
    fn test_nn_training_reduces_loss() {
        let mut races = Vec::new();
        let mut winners = Vec::new();
        let mut bases = Vec::new();
        for _ in 0..24 {
            races.push(vec![
                [-0.8_f32, -0.5, -0.2, 0.0, -0.7, -0.6, -0.4, -0.2, -0.4, -0.3, -0.2, -0.1, -0.3, -0.2, -0.2, -0.1],
                [1.4_f32, 0.8, 0.6, 0.5, 1.1, 0.9, 0.7, 0.5, 0.6, 0.5, 0.4, 0.3, 0.5, 0.3, 0.4, 0.2],
                [0.1_f32, -0.1, 0.0, 0.5, 0.0, -0.1, 0.1, 0.0, 0.1, 0.0, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
            ]);
            bases.push(vec![0.2_f32, -0.3, 0.1]);
            winners.push(Some(1));
        }
        let init = NeuralWeights::init_deterministic();
        let ce = |w: &NeuralWeights| -> f64 {
            let ls = w.forward_logits(&races[0]);
            let tot: Vec<f64> = ls.iter().zip(bases[0].iter()).map(|(&l, &b)| l + b as f64).collect();
            let mx = tot.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let se: f64 = tot.iter().map(|&x| (x - mx).exp()).sum();
            -((tot[1] - mx) - se.ln())
        };
        let l0 = ce(&init);
        let weights = vec![1.0_f32; races.len()];
        let (trained, dev) = train_neural_network(&races, &winners, &bases, &weights, 80, 0.03);
        let l1 = ce(&trained);
        assert!(l1 < l0, "loss must decrease: l0={l0}, l1={l1}, dev={dev}");
        assert!(dev.contains("Self-Attention Residuo"));
    }

    /// Verifica che i gradienti analitici residui e pesati di tutti i 361 parametri corrispondano alle differenze finite centrali.
    #[test]
    fn test_attention_gradients_match_finite_diff() {
        let r0 = vec![
            [-0.9_f32, -0.4, 0.3, 0.5, -0.8, -0.5, -0.3, 0.1, -0.4, -0.2, 0.1, -0.3, -0.4, -0.1, -0.2, 0.1],
            [1.1_f32, 0.5, -0.2, 0.5, 0.9, 0.7, 0.6, 0.4, 0.6, 0.4, 0.3, 0.2, 0.5, 0.2, 0.3, 0.2],
            [0.2_f32, -0.1, 0.4, 0.5, 0.1, 0.0, -0.2, -0.1, 0.1, 0.0, -0.1, 0.0, 0.0, -0.1, 0.0, -0.1],
            [-0.4_f32, 0.0, -0.5, 0.5, -0.2, -0.2, -0.1, -0.4, -0.5, -0.2, -0.2, -0.1, -0.2, 0.0, -0.1, -0.2],
        ];
        let r1 = vec![
            [0.6_f32, 0.2, 0.1, 0.0, 0.4, 0.3, 0.2, 0.1, 0.1, 0.2, 0.1, 0.2, 0.3, 0.1, 0.1, 0.0],
            [-0.5_f32, -0.3, -0.2, 0.0, -0.7, -0.5, -0.4, -0.2, -0.5, -0.3, -0.1, -0.2, -0.3, -0.1, -0.2, -0.1],
            [1.0_f32, 0.4, 0.3, 0.0, 0.9, 0.6, 0.5, 0.3, 0.6, 0.4, 0.2, 0.3, 0.4, 0.2, 0.3, 0.1],
        ];
        let races = [r0, r1];
        let bases = [vec![0.4_f32, -0.3, 0.1, -0.2], vec![-0.2_f32, 0.5, -0.3]];
        let wins = [Some(1), Some(2)];
        let r_weights = [1.6_f32, 0.4_f32];
        let (flat, flat_base, metas) = pack_training_data(&races, &wins, &bases, &r_weights);
        let theta = NeuralWeights::init_deterministic().weights;
        let mut grad = vec![0.0_f32; NN_PARAM_COUNT];
        for meta in &metas {
            accumulate_race_grad_cpu(&flat, &flat_base, meta, &theta, &mut grad);
        }

        let eps = 1e-3_f32;
        let ce_for = |w: &[f32]| -> f64 {
            let nw = NeuralWeights { input_dim: NN_INPUT_DIM, hidden_dim: NN_HIDDEN_DIM, weights: w.to_vec() };
            let mut loss = 0.0_f64;
            for (idx, meta) in metas.iter().enumerate() {
                let ls = nw.forward_logits(&races[idx]);
                let tot: Vec<f64> = ls.iter().zip(bases[idx].iter()).map(|(&l, &b)| l + b as f64).collect();
                let mx = tot.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let se: f64 = tot.iter().map(|&x| (x - mx).exp()).sum();
                let wi = meta.winner_rel as usize;
                loss += (meta.weight as f64) * -((tot[wi] - mx) - se.ln());
            }
            loss
        };
        let mut max_err = 0.0_f64;
        for p in 0..NN_PARAM_COUNT {
            let mut wp = theta.clone(); wp[p] += eps;
            let mut wm = theta.clone(); wm[p] -= eps;
            let fd = (ce_for(&wp) - ce_for(&wm)) / (2.0 * eps as f64);
            let err = (grad[p] as f64 - fd).abs();
            if err > max_err { max_err = err; }
        }
        assert!(max_err < 3e-3, "max gradient error too large: {max_err}");
    }

    /// Verifica che il compute shader WGSL su GPU produca pesi identici al fallback CPU con `base_logits` e pesi disomogenei.
    #[test]
    fn test_attention_gpu_matches_cpu() {
        let races = vec![
            vec![
                [-0.8_f32, -0.5, -0.2, 0.5, -0.6, -0.4, -0.3, -0.1, -0.4, -0.2, 0.1, -0.2, -0.3, -0.2, -0.1, -0.1],
                [1.2_f32, 0.7, 0.4, 0.5, 1.0, 0.8, 0.6, 0.4, 0.6, 0.4, 0.3, 0.2, 0.5, 0.3, 0.2, 0.2],
                [0.0_f32, -0.2, -0.2, 0.5, -0.4, -0.4, -0.3, -0.3, 0.1, -0.1, -0.2, 0.0, 0.0, -0.1, -0.1, 0.0],
            ],
            vec![
                [0.6_f32, 0.2, 0.1, 0.0, 0.4, 0.3, 0.2, 0.1, 0.1, 0.2, 0.0, 0.1, 0.2, 0.1, 0.0, 0.1],
                [-0.5_f32, -0.3, -0.2, 0.0, -0.7, -0.5, -0.4, -0.2, -0.5, -0.3, -0.2, -0.1, -0.3, -0.2, -0.1, -0.1],
                [1.0_f32, 0.4, 0.3, 0.0, 0.9, 0.6, 0.5, 0.3, 0.6, 0.4, 0.2, 0.2, 0.4, 0.2, 0.2, 0.1],
            ],
        ];
        let bases = vec![vec![0.5_f32, -0.4, -0.1], vec![-0.3_f32, 0.4, -0.1]];
        let winners = vec![Some(1), Some(2)];
        let r_weights = [1.6_f32, 0.4_f32];
        let (flat, flat_base, metas) = pack_training_data(&races, &winners, &bases, &r_weights);
        let init = NeuralWeights::init_deterministic().weights;
        let cpu1 = train_cpu_fallback(&flat, &flat_base, &metas, init.clone(), None, false, 10, 0.02, &|_, _| true);
        let (gpu1, dev) = train_neural_network(&races, &winners, &bases, &r_weights, 10, 0.02);
        let (p1, d1) = cpu1.iter().zip(gpu1.weights.iter()).enumerate()
            .map(|(i, (a, b))| (i, (a - b).abs()))
            .max_by(|x, y| x.1.partial_cmp(&y.1).unwrap())
            .unwrap();
        assert!(d1 < 1e-4, "Step-10 GPU/CPU mismatch on {dev}: p={p1} cpu={} gpu={} diff={d1}", cpu1[p1], gpu1.weights[p1]);

        let cpu = train_cpu_fallback(&flat, &flat_base, &metas, init, None, false, 20, 0.02, &|_, _| true);
        let (gpu, _) = train_neural_network(&races, &winners, &bases, &r_weights, 20, 0.02);
        let (p20, max_diff) = cpu.iter().zip(gpu.weights.iter()).enumerate()
            .map(|(i, (a, b))| (i, (a - b).abs()))
            .max_by(|x, y| x.1.partial_cmp(&y.1).unwrap())
            .unwrap();
        assert!(max_diff < 1e-3, "Step-20 GPU/CPU mismatch on {dev}: p={p20} cpu={} gpu={} diff={max_diff}", cpu[p20], gpu.weights[p20]);
    }

    /// Verifica che `linear_only` lasci azzerati tutti i pesi di Self-Attention e che l'Early Stopping preservi il checkpoint migliore.
    #[test]
    fn test_early_stopping_and_linear_only_mode() {
        let train_races = vec![
            vec![[1.2_f32; NN_INPUT_DIM], [-1.2_f32; NN_INPUT_DIM]]; 12
        ];
        let train_wins = vec![Some(0); 12];
        let train_bases = vec![vec![0.0_f32, 0.0]; 12];
        let r_weights = vec![1.0_f32; 12];

        // Validation invertita: il checkpoint precoce deve avere val loss <= epoch finale senza Early Stopping
        let val_races = vec![
            vec![[1.2_f32; NN_INPUT_DIM], [-1.2_f32; NN_INPUT_DIM]]; 6
        ];
        let val_wins = vec![Some(1); 6];
        let val_bases = vec![vec![0.0_f32, 0.0]; 6];
        let init_lin = NeuralWeights::init_linear_only();
        let l_init = eval_val_ce(&init_lin.weights, &val_races, &val_wins, &val_bases);

        let (es_w, _dev) = train_neural_network_ex(
            &train_races, &train_wins, &train_bases, &r_weights,
            Some((&val_races, &val_wins, &val_bases)),
            None, true, 60, 0.04, &|_, _| true,
        );
        assert!(es_w.weights[..SKIP_OFF].iter().all(|&v| v == 0.0), "In linear_only 0..SKIP_OFF devono restare 0.0");
        assert_eq!(es_w.weights[SKIP_OFF + 3], 0.0, "w_skip[3] (Terr) deve restare congelato");
        let l_es = eval_val_ce(&es_w.weights, &val_races, &val_wins, &val_bases);
        assert!(l_es <= l_init + 1e-6, "Early stopping deve fermarsi al checkpoint migliore: l_es={l_es} > l_init={l_init}");
    }
}
