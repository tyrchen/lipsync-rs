//! Deterministic diffusion samplers (`DDIM` and 2nd-order `DPM-Solver++`) and Dynamic CFG
//! schedule evaluation for LatentSync 1.6 (`scaled_linear` beta schedule, `T = 1000`).

use lipsync_rs_core::{GuidanceSchedule, SamplerKind};
use mlx_rs::{Array, Dtype};

use crate::error::{LatentSyncError, Result};

const NUM_TRAIN_TIMESTEPS: usize = 1000;
const BETA_START: f64 = 0.00085;
const BETA_END: f64 = 0.012;

/// Evaluates the effective CFG scale for zero-based denoising step `step_idx` of `total_steps`.
#[must_use]
pub fn guidance_scale_for_step(
    schedule: GuidanceSchedule,
    step_idx: usize,
    _total_steps: usize,
) -> f32 {
    match schedule {
        GuidanceSchedule::Fixed { scale } => scale,
        GuidanceSchedule::Dynamic {
            early_scale,
            late_scale,
            early_steps,
        } => {
            if step_idx < (early_steps as usize) {
                early_scale
            } else {
                late_scale
            }
        }
        _ => 1.0,
    }
}

/// Unified LatentSync 1.6 noise scheduler supporting both `DDIM` (`eta = 0`) and 2nd-order
/// data-prediction `DPM-Solver++`.
#[derive(Debug, Clone)]
pub struct DiffusionSampler {
    kind: SamplerKind,
    alphas_cumprod: Vec<f64>,
    timesteps: Vec<usize>,
    prev_x0: Option<Array>,
    prev_lambda: Option<f64>,
}

impl DiffusionSampler {
    /// Builds a sampler with the SD 1.5 / LatentSync `scaled_linear` schedule (`T = 1000`)
    /// configured for `num_steps` denoising iterations.
    ///
    /// # Errors
    ///
    /// Returns [`LatentSyncError::InvalidInput`] if `num_steps == 0` or `> 1000`.
    pub fn new(kind: SamplerKind, num_steps: usize) -> Result<Self> {
        if num_steps == 0 || num_steps > NUM_TRAIN_TIMESTEPS {
            return Err(LatentSyncError::InvalidInput {
                reason: format!("num_steps must be in 1..={NUM_TRAIN_TIMESTEPS}, got {num_steps}"),
            });
        }
        let sqrt_start = BETA_START.sqrt();
        let sqrt_end = BETA_END.sqrt();
        let mut alphas_cumprod = Vec::with_capacity(NUM_TRAIN_TIMESTEPS);
        let mut acc = 1.0_f64;
        for i in 0..NUM_TRAIN_TIMESTEPS {
            let frac = (i as f64) / ((NUM_TRAIN_TIMESTEPS - 1) as f64);
            let sb = sqrt_start + frac * (sqrt_end - sqrt_start);
            let beta = sb * sb;
            acc *= 1.0 - beta;
            alphas_cumprod.push(acc);
        }

        let step_ratio = NUM_TRAIN_TIMESTEPS / num_steps;
        // Match LatentSync `configs/scheduler_config.json` (`steps_offset: 1`).
        let mut timesteps: Vec<usize> = (0..num_steps)
            .map(|i| (i * step_ratio + 1).min(NUM_TRAIN_TIMESTEPS - 1))
            .collect();
        timesteps.reverse();

        Ok(Self {
            kind,
            alphas_cumprod,
            timesteps,
            prev_x0: None,
            prev_lambda: None,
        })
    }

    /// Returns the descending list of integer timesteps for the current schedule.
    #[must_use]
    pub fn timesteps(&self) -> &[usize] {
        &self.timesteps
    }

    /// Resets multistep solver history before starting a new video chunk.
    pub fn reset_chunk(&mut self) {
        self.prev_x0 = None;
        self.prev_lambda = None;
    }

    /// Performs one denoising step at `step_idx`, returning the updated latent tensor in the
    /// same dtype as `sample` (all schedule arithmetic runs in FP32 to avoid FP16 drift).
    ///
    /// # Errors
    ///
    /// Propagates MLX array exceptions or index errors.
    pub fn step(&mut self, noise_pred: &Array, step_idx: usize, sample: &Array) -> Result<Array> {
        let t = *self
            .timesteps
            .get(step_idx)
            .ok_or_else(|| LatentSyncError::InvalidInput {
                reason: format!("step_idx {step_idx} out of bounds"),
            })?;
        let step_ratio = NUM_TRAIN_TIMESTEPS / self.timesteps.len();
        let prev_t_signed = (t as isize) - (step_ratio as isize);

        let alpha_t = self.alphas_cumprod[t];
        // Match LatentSync `configs/scheduler_config.json` (`set_alpha_to_one: false`).
        let alpha_prev = if prev_t_signed >= 0 {
            self.alphas_cumprod[prev_t_signed as usize]
        } else {
            self.alphas_cumprod[0]
        };

        let out_dtype = sample.dtype();
        let x_f32 = sample.as_dtype(Dtype::Float32)?;
        let eps_f32 = noise_pred.as_dtype(Dtype::Float32)?;

        let sqrt_alpha_t = alpha_t.sqrt() as f32;
        let sqrt_one_minus_alpha_t = (1.0 - alpha_t).sqrt() as f32;
        let sqrt_alpha_prev = alpha_prev.sqrt() as f32;
        let sqrt_one_minus_alpha_prev = (1.0 - alpha_prev).sqrt() as f32;

        // Data prediction x0 = (x_t - sqrt(1 - alpha_t) * eps) / sqrt(alpha_t)
        let x0 = x_f32
            .subtract(eps_f32.multiply(Array::from_f32(sqrt_one_minus_alpha_t))?)?
            .divide(Array::from_f32(sqrt_alpha_t))?;

        let next = match self.kind {
            SamplerKind::DpmSolverPp if prev_t_signed >= 0 => {
                // 2nd-order multistep DPM-Solver++ (2M) in log-SNR space.
                let lambda_t = 0.5 * (alpha_t / (1.0 - alpha_t)).ln();
                let lambda_prev = 0.5 * (alpha_prev / (1.0 - alpha_prev)).ln();
                let h = lambda_prev - lambda_t;
                let exp_neg_h = (-h).exp();

                let d_est =
                    if let (Some(prev_x0), Some(prev_lambda)) = (&self.prev_x0, self.prev_lambda) {
                        let h_prev = lambda_t - prev_lambda;
                        let r = (h_prev / h).clamp(0.1, 10.0) as f32;
                        let diff = x0.subtract(prev_x0)?;
                        x0.add(diff.multiply(Array::from_f32(0.5 / r))?)?
                    } else {
                        x0.clone()
                    };

                self.prev_x0 = Some(x0);
                self.prev_lambda = Some(lambda_t);

                let c_x = sqrt_one_minus_alpha_prev / sqrt_one_minus_alpha_t;
                let c_d = ((alpha_prev.sqrt()) * (1.0 - exp_neg_h)) as f32;
                x_f32
                    .multiply(Array::from_f32(c_x))?
                    .add(d_est.multiply(Array::from_f32(c_d))?)?
            }
            _ => {
                // Deterministic DDIM (eta = 0) and exact final step for DPM-Solver++.
                self.prev_x0 = Some(x0.clone());
                self.prev_lambda = None;
                x0.multiply(Array::from_f32(sqrt_alpha_prev))?
                    .add(eps_f32.multiply(Array::from_f32(sqrt_one_minus_alpha_prev))?)?
            }
        };

        Ok(next.as_dtype(out_dtype)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_build_10_step_ddim_schedule_and_dynamic_cfg() {
        let s = DiffusionSampler::new(SamplerKind::Ddim, 10).unwrap();
        assert_eq!(
            s.timesteps(),
            &[901, 801, 701, 601, 501, 401, 301, 201, 101, 1]
        );

        let sched = GuidanceSchedule::Dynamic {
            early_scale: 1.5,
            late_scale: 1.0,
            early_steps: 4,
        };
        assert!((guidance_scale_for_step(sched, 0, 10) - 1.5).abs() < 1e-6);
        assert!((guidance_scale_for_step(sched, 3, 10) - 1.5).abs() < 1e-6);
        assert!((guidance_scale_for_step(sched, 4, 10) - 1.0).abs() < 1e-6);
        assert!((guidance_scale_for_step(sched, 9, 10) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_should_converge_dpm_and_ddim_towards_zero_signal() {
        for kind in [SamplerKind::Ddim, SamplerKind::DpmSolverPp] {
            let mut sampler = DiffusionSampler::new(kind, 10).unwrap();
            let z = Array::from_slice(&[1.0_f32, -1.0, 0.5, -0.5], &[1, 1, 1, 4]);
            let t0 = sampler.timesteps()[0];
            let sigma0 = (1.0 - sampler.alphas_cumprod[t0]).sqrt() as f32;
            let mut x = z.multiply(Array::from_f32(sigma0)).unwrap();
            for step in 0..10 {
                // Constant true noise `z` corresponds to ground-truth `x0 = 0`.
                x = sampler.step(&z, step, &x).unwrap();
                x.eval().unwrap();
            }
            let max_abs = x.abs().unwrap().max(false).unwrap();
            max_abs.eval().unwrap();
            assert!(
                max_abs.item_exact::<f32>() < 5e-2,
                "kind={kind:?} residual={}",
                max_abs.item_exact::<f32>()
            );
        }
    }
}
