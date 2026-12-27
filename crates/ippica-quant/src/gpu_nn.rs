//! Addestramento su GPU (WGSL / `wgpu`) di una rete neurale residuale MLP `8 -> 32 -> 1 + skip`
//! con fallback CPU identico nel caso non sia presente un adattatore GPU.

use bytemuck::{Pod, Zeroable};
use ippica_contracts::{NeuralWeights, NN_HIDDEN_DIM, NN_INPUT_DIM, NN_PARAM_COUNT};
use std::sync::{Mutex, OnceLock};
use wgpu::util::DeviceExt;

const MAX_RUNNERS_PER_RACE: usize = 40;
const MAX_GPU_RACES: usize = 40_000;
const L2_DECAY: f32 = 1e-3;

const WGSL_SHADER: &str = r#"
struct TrainParams {
    num_races: u32,
    step: u32,
    lr: f32,
    l2: f32,
}

struct RaceMeta {
    offset: u32,
    count: u32,
    winner_rel: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: TrainParams;
@group(0) @binding(1) var<storage, read> feats: array<f32>;
@group(0) @binding(2) var<storage, read> races: array<RaceMeta>;
@group(0) @binding(3) var<storage, read_write> theta: array<f32>;
@group(0) @binding(4) var<storage, read_write> per_race_grads: array<f32>;
@group(0) @binding(5) var<storage, read_write> adam_m: array<f32>;
@group(0) @binding(6) var<storage, read_write> adam_v: array<f32>;

const IN_DIM: u32 = 8u;
const HID_DIM: u32 = 32u;
const B1_OFF: u32 = 256u;
const W2_OFF: u32 = 288u;
const B2_OFF: u32 = 320u;
const SKIP_OFF: u32 = 321u;
const P_COUNT: u32 = 329u;

@compute @workgroup_size(64)
fn grad_race(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    if (r >= params.num_races) { return; }
    let g_base = r * P_COUNT;
    for (var p = 0u; p < P_COUNT; p = p + 1u) {
        per_race_grads[g_base + p] = 0.0;
    }
    let rmeta = races[r];
    if (rmeta.count == 0u || rmeta.count > 40u || rmeta.winner_rel >= rmeta.count) { return; }

    var logits: array<f32, 40>;
    var max_logit: f32 = -1e30;
    for (var k = 0u; k < rmeta.count; k = k + 1u) {
        let f_base = (rmeta.offset + k) * IN_DIM;
        var acc = theta[B2_OFF];
        for (var j = 0u; j < HID_DIM; j = j + 1u) {
            let row = j * IN_DIM;
            var z = theta[B1_OFF + j];
            for (var i = 0u; i < IN_DIM; i = i + 1u) {
                z = z + theta[row + i] * feats[f_base + i];
            }
            let zc = clamp(z, -16.0, 16.0);
            let sig = 1.0 / (1.0 + exp(-zc));
            acc = acc + theta[W2_OFF + j] * (zc * sig);
        }
        for (var i = 0u; i < IN_DIM; i = i + 1u) {
            acc = acc + theta[SKIP_OFF + i] * feats[f_base + i];
        }
        logits[k] = acc;
        if (acc > max_logit) { max_logit = acc; }
    }

    var sum_exp: f32 = 0.0;
    for (var k = 0u; k < rmeta.count; k = k + 1u) {
        sum_exp = sum_exp + exp(logits[k] - max_logit);
    }
    let inv_sum = 1.0 / max(sum_exp, 1e-12);

    for (var k = 0u; k < rmeta.count; k = k + 1u) {
        let prob = exp(logits[k] - max_logit) * inv_sum;
        let y_val = select(0.0, 1.0, k == rmeta.winner_rel);
        let d_logit = prob - y_val;
        let f_base = (rmeta.offset + k) * IN_DIM;
        per_race_grads[g_base + B2_OFF] = per_race_grads[g_base + B2_OFF] + d_logit;
        for (var i = 0u; i < IN_DIM; i = i + 1u) {
            let xi = feats[f_base + i];
            per_race_grads[g_base + SKIP_OFF + i] = per_race_grads[g_base + SKIP_OFF + i] + d_logit * xi;
        }
        for (var j = 0u; j < HID_DIM; j = j + 1u) {
            let row = j * IN_DIM;
            var z = theta[B1_OFF + j];
            for (var i = 0u; i < IN_DIM; i = i + 1u) {
                z = z + theta[row + i] * feats[f_base + i];
            }
            let zc = clamp(z, -16.0, 16.0);
            let sig = 1.0 / (1.0 + exp(-zc));
            let silu_z = zc * sig;
            let dsilu = sig * (1.0 + zc * (1.0 - sig));
            per_race_grads[g_base + W2_OFF + j] = per_race_grads[g_base + W2_OFF + j] + d_logit * silu_z;
            let dz = d_logit * theta[W2_OFF + j] * dsilu;
            per_race_grads[g_base + B1_OFF + j] = per_race_grads[g_base + B1_OFF + j] + dz;
            for (var i = 0u; i < IN_DIM; i = i + 1u) {
                let xi = feats[f_base + i];
                per_race_grads[g_base + row + i] = per_race_grads[g_base + row + i] + dz * xi;
            }
        }
    }
}

@compute @workgroup_size(64)
fn reduce_adam(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= P_COUNT) { return; }
    var g: f32 = 0.0;
    for (var r = 0u; r < params.num_races; r = r + 1u) {
        g = g + per_race_grads[r * P_COUNT + p];
    }
    g = g / max(f32(params.num_races), 1.0);
    let is_bias = (p >= B1_OFF && p < W2_OFF) || p == B2_OFF;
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
    _pad: u32,
}

/// Uniform buffer con gli iperparametri dell'epoca corrente su GPU.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuTrainParams {
    num_races: u32,
    step: u32,
    lr: f32,
    l2: f32,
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
        label: Some("ippica_nn_wgsl"),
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
        label: Some("nn_bgl"),
        entries: &[
            entry(0, buf_ty(true, true)),
            entry(1, buf_ty(true, false)),
            entry(2, buf_ty(true, false)),
            entry(3, buf_ty(false, false)),
            entry(4, buf_ty(false, false)),
            entry(5, buf_ty(false, false)),
            entry(6, buf_ty(false, false)),
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("nn_pl"),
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
    let device_name = format!("GPU: {} ({:?}) — Rete Neurale MLP 8→32→1", info.name, info.backend);
    Some(GpuRuntime { device, queue, bgl, grad_pipeline, adam_pipeline, device_name })
}

/// Restituisce l'istanza condivisa protetta da mutex del runtime GPU se disponibile.
fn gpu_runtime() -> &'static Mutex<Option<GpuRuntime>> {
    static RT: OnceLock<Mutex<Option<GpuRuntime>>> = OnceLock::new();
    RT.get_or_init(|| Mutex::new(init_gpu_runtime()))
}

/// Compatta le corse valide in array piatti pronti per l'upload su GPU o per il fallback CPU.
fn pack_training_data(
    races_feats: &[Vec<[f32; NN_INPUT_DIM]>],
    winners: &[Option<usize>],
) -> (Vec<f32>, Vec<GpuRaceMeta>) {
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
    let mut metas = Vec::with_capacity(valid_indices.len() - start);
    let mut offset = 0u32;
    for &idx in &valid_indices[start..] {
        let rf = &races_feats[idx];
        let count = rf.len() as u32;
        metas.push(GpuRaceMeta { offset, count, winner_rel: winners[idx].unwrap() as u32, _pad: 0 });
        for row in rf {
            flat_feats.extend_from_slice(row);
        }
        offset += count;
    }
    (flat_feats, metas)
}

/// Esegue l'addestramento della rete neurale su GPU (o fallback CPU) senza callback di controllo.
#[allow(dead_code)]
pub fn train_neural_network(
    races_feats: &[Vec<[f32; NN_INPUT_DIM]>],
    winners: &[Option<usize>],
    epochs: u32,
    lr: f32,
) -> (NeuralWeights, String) {
    train_neural_network_controlled(races_feats, winners, epochs, lr, &|_, _| true)
}

/// Esegue l'addestramento su GPU (o fallback CPU) invocando `on_epoch(step, tot)` per progresso/pausa/stop.
pub fn train_neural_network_controlled(
    races_feats: &[Vec<[f32; NN_INPUT_DIM]>],
    winners: &[Option<usize>],
    epochs: u32,
    lr: f32,
    on_epoch: &dyn Fn(u32, u32) -> bool,
) -> (NeuralWeights, String) {
    let init = NeuralWeights::init_deterministic();
    let (flat_feats, metas) = pack_training_data(races_feats, winners);
    let num_races = metas.len();
    let clamped_epochs = epochs.clamp(10, 500);
    let safe_lr = lr.clamp(1e-4, 0.2);

    if let Ok(guard) = gpu_runtime().lock() {
        if let Some(ref rt) = *guard {
            if num_races == 0 {
                return (init, rt.device_name.clone());
            }
            let trained = run_on_gpu(rt, &flat_feats, &metas, &init.weights, clamped_epochs, safe_lr, on_epoch);
            return (
                NeuralWeights { input_dim: NN_INPUT_DIM, hidden_dim: NN_HIDDEN_DIM, weights: trained },
                rt.device_name.clone(),
            );
        }
    }
    let label = String::from("CPU Fallback — Rete Neurale MLP 8→32→1");
    if num_races == 0 {
        return (init, label);
    }
    let trained = train_cpu_fallback(&flat_feats, &metas, init.weights, clamped_epochs, safe_lr, on_epoch);
    (NeuralWeights { input_dim: NN_INPUT_DIM, hidden_dim: NN_HIDDEN_DIM, weights: trained }, label)
}

/// Esegue il ciclo Adam full-batch interamente nei compute shader WGSL della GPU.
fn run_on_gpu(
    rt: &GpuRuntime,
    flat_feats: &[f32],
    metas: &[GpuRaceMeta],
    init_theta: &[f32],
    epochs: u32,
    lr: f32,
    on_epoch: &dyn Fn(u32, u32) -> bool,
) -> Vec<f32> {
    let num_races = metas.len() as u32;
    let init_params = GpuTrainParams { num_races, step: 1, lr, l2: L2_DECAY };
    let params_buf = rt.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("nn_params"),
        contents: bytemuck::bytes_of(&init_params),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let feats_buf = rt.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("nn_feats"),
        contents: bytemuck::cast_slice(flat_feats),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let races_buf = rt.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("nn_races"),
        contents: bytemuck::cast_slice(metas),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let theta_buf = rt.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("nn_theta"),
        contents: bytemuck::cast_slice(init_theta),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let grads_bytes = (metas.len() * NN_PARAM_COUNT * std::mem::size_of::<f32>()) as u64;
    let grads_buf = rt.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("nn_grads"),
        size: grads_bytes,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let zeros = vec![0.0_f32; NN_PARAM_COUNT];
    let mk_adam = |lbl| rt.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(lbl), contents: bytemuck::cast_slice(&zeros), usage: wgpu::BufferUsages::STORAGE,
    });
    let m_buf = mk_adam("nn_adam_m");
    let v_buf = mk_adam("nn_adam_v");

    let bg = rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("nn_bg"),
        layout: &rt.bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: feats_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: races_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: theta_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: grads_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: m_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: v_buf.as_entire_binding() },
        ],
    });

    let race_wg = num_races.div_ceil(64);
    let param_wg = (NN_PARAM_COUNT as u32).div_ceil(64);
    for step in 1..=epochs {
        if step == 1 || step % 5 == 0 || step == epochs {
            if !on_epoch(step, epochs) {
                break;
            }
        }
        let p = GpuTrainParams { num_races, step, lr, l2: L2_DECAY };
        rt.queue.write_buffer(&params_buf, 0, bytemuck::bytes_of(&p));
        let mut enc = rt.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("nn_enc") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("nn_grad"), timestamp_writes: None });
            pass.set_pipeline(&rt.grad_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(race_wg, 1, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("nn_adam"), timestamp_writes: None });
            pass.set_pipeline(&rt.adam_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(param_wg, 1, 1);
        }
        rt.queue.submit(Some(enc.finish()));
    }

    let read_size = (NN_PARAM_COUNT * std::mem::size_of::<f32>()) as u64;
    let staging = rt.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("nn_read"), size: read_size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    let mut enc = rt.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("nn_copy") });
    enc.copy_buffer_to_buffer(&theta_buf, 0, &staging, 0, read_size);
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
    init_theta.to_vec()
}

/// Implementazione CPU equivalente per ambienti privi di adattatore GPU.
fn train_cpu_fallback(
    flat_feats: &[f32],
    metas: &[GpuRaceMeta],
    mut theta: Vec<f32>,
    epochs: u32,
    lr: f32,
    on_epoch: &dyn Fn(u32, u32) -> bool,
) -> Vec<f32> {
    let (b1_off, w2_off, b2_off, skip_off) = (256usize, 288usize, 320usize, 321usize);
    let (mut m, mut v) = (vec![0.0_f32; NN_PARAM_COUNT], vec![0.0_f32; NN_PARAM_COUNT]);
    let inv_n = 1.0 / metas.len().max(1) as f32;
    for step in 1..=epochs {
        if step == 1 || step % 5 == 0 || step == epochs {
            if !on_epoch(step, epochs) {
                break;
            }
        }
        let mut grad = vec![0.0_f32; NN_PARAM_COUNT];
        for meta in metas {
            let cnt = meta.count as usize;
            let mut logits = vec![0.0_f32; cnt];
            let mut max_l = f32::NEG_INFINITY;
            for k in 0..cnt {
                let fb = (meta.offset as usize + k) * NN_INPUT_DIM;
                let mut acc = theta[b2_off];
                for j in 0..NN_HIDDEN_DIM {
                    let mut z = theta[b1_off + j];
                    for i in 0..NN_INPUT_DIM { z += theta[j * NN_INPUT_DIM + i] * flat_feats[fb + i]; }
                    let zc = z.clamp(-16.0, 16.0);
                    acc += theta[w2_off + j] * (zc / (1.0 + (-zc).exp()));
                }
                for i in 0..NN_INPUT_DIM { acc += theta[skip_off + i] * flat_feats[fb + i]; }
                logits[k] = acc; max_l = max_l.max(acc);
            }
            let sum_e: f32 = logits.iter().map(|&l| (l - max_l).exp()).sum();
            for k in 0..cnt {
                let dl = (logits[k] - max_l).exp() / sum_e.max(1e-12) - if k as u32 == meta.winner_rel { 1.0 } else { 0.0 };
                let fb = (meta.offset as usize + k) * NN_INPUT_DIM;
                grad[b2_off] += dl;
                for i in 0..NN_INPUT_DIM { grad[skip_off + i] += dl * flat_feats[fb + i]; }
                for j in 0..NN_HIDDEN_DIM {
                    let mut z = theta[b1_off + j];
                    for i in 0..NN_INPUT_DIM { z += theta[j * NN_INPUT_DIM + i] * flat_feats[fb + i]; }
                    let zc = z.clamp(-16.0, 16.0);
                    let sig = 1.0 / (1.0 + (-zc).exp());
                    grad[w2_off + j] += dl * (zc * sig);
                    let dz = dl * theta[w2_off + j] * (sig * (1.0 + zc * (1.0 - sig)));
                    grad[b1_off + j] += dz;
                    for i in 0..NN_INPUT_DIM { grad[j * NN_INPUT_DIM + i] += dz * flat_feats[fb + i]; }
                }
            }
        }
        let t = step as f32;
        for p in 0..NN_PARAM_COUNT {
            let is_bias = (p >= b1_off && p < w2_off) || p == b2_off;
            let mut g = grad[p] * inv_n;
            if !is_bias { g += L2_DECAY * theta[p]; }
            g = g.clamp(-5.0, 5.0);
            m[p] = 0.9 * m[p] + 0.1 * g;
            v[p] = 0.999 * v[p] + 0.001 * g * g;
            theta[p] -= lr * (m[p] / (1.0 - 0.9_f32.powf(t))) / ((v[p] / (1.0 - 0.999_f32.powf(t))).sqrt() + 1e-8);
        }
    }
    theta
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifica che l'addestramento neurale riduca la cross-entropy loss e riporti il dispositivo usato.
    #[test]
    fn test_nn_training_reduces_loss() {
        let mut races = Vec::new();
        let mut winners = Vec::new();
        for _ in 0..24 {
            races.push(vec![
                [-0.8_f32, -0.5, -0.2, 0.0, -0.3, 0.0, 1.4, 0.0],
                [1.4_f32, 1.1, 0.6, 0.4, 0.8, 0.0, 1.4, 0.0],
                [0.1_f32, -0.1, 0.0, -0.1, -0.1, 0.0, 1.4, 0.0],
            ]);
            winners.push(Some(1));
        }
        let init = NeuralWeights::init_deterministic();
        let ce = |w: &NeuralWeights| -> f64 {
            let ls = w.forward_logits(&races[0]);
            let mx = ls.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let se: f64 = ls.iter().map(|&x| (x - mx).exp()).sum();
            -((ls[1] - mx) - se.ln())
        };
        let l0 = ce(&init);
        let (trained, dev) = train_neural_network(&races, &winners, 80, 0.03);
        let l1 = ce(&trained);
        assert!(l1 < l0, "loss must decrease: l0={l0}, l1={l1}, dev={dev}");
        assert!(dev.contains("Rete Neurale"));
        println!("Dispositivo training test: {dev} | loss {l0:.4} -> {l1:.4}");
    }
}
