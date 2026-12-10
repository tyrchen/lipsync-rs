//! Native Apple Core ML (ANE/GPU) GFPGAN 512x512 face restoration enhancer.
//!
//! Runs `GFPGAN.mlmodelc` (or auto-compiles `GFPGAN.mlpackage`) directly on Apple Neural Engine
//! and Metal GPU with zero Python or ONNXRuntime dependencies.

use std::path::Path;

use objc2::{AnyThread, rc::Retained, runtime::ProtocolObject};
use objc2_core_foundation::CFData;
use objc2_core_graphics::{
    CGBitmapInfo, CGColorRenderingIntent, CGColorSpace, CGDataProvider, CGImage, CGImageAlphaInfo,
};
use objc2_core_ml::{
    MLComputeUnits, MLDictionaryFeatureProvider, MLFeatureProvider, MLFeatureValue, MLModel,
    MLModelConfiguration,
};
use objc2_core_video::{
    CVPixelBufferGetBaseAddress, CVPixelBufferGetBytesPerRow, CVPixelBufferGetHeight,
    CVPixelBufferGetPixelFormatType, CVPixelBufferGetWidth, CVPixelBufferLockBaseAddress,
    CVPixelBufferLockFlags, CVPixelBufferUnlockBaseAddress, kCVPixelFormatType_32ARGB,
    kCVPixelFormatType_32BGRA, kCVPixelFormatType_32RGBA,
};
use objc2_foundation::{NSDictionary, NSString, NSURL};

use crate::error::{FaceDetectError, Result};

/// Native GFPGAN Core ML input/output resolution (`512x512`).
pub const GFPGAN_SIZE: u32 = 512;

/// Native Core ML GFPGAN 512x512 face restoration engine running on Apple Silicon ANE/GPU.
#[derive(Debug)]
pub struct GfpganCoreMlEnhancer {
    model: Retained<MLModel>,
    input_name: Retained<NSString>,
    output_name: Retained<NSString>,
}

impl GfpganCoreMlEnhancer {
    /// Loads a compiled `GFPGAN.mlmodelc` directory (or compiles `GFPGAN.mlpackage` on first
    /// load) using `MLComputeUnits::All` (ANE + GPU + CPU).
    ///
    /// # Errors
    ///
    /// Returns [`FaceDetectError::CoreMl`] if the model path is invalid or Core ML fails to load.
    #[allow(unsafe_code)]
    pub fn load(model_path: &Path) -> Result<Self> {
        let path_str = model_path.to_str().ok_or_else(|| FaceDetectError::CoreMl {
            message: format!("non-UTF-8 model path: {}", model_path.display()),
        })?;
        let ns_path = NSString::from_str(path_str);
        let url = NSURL::fileURLWithPath(&ns_path);

        let is_compiled = model_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("mlmodelc"));

        // SAFETY: Core ML Objective-C factory methods follow standard NSError out-parameter rules.
        unsafe {
            let compiled_url = if is_compiled {
                url
            } else {
                #[allow(deprecated)]
                MLModel::compileModelAtURL_error(&url).map_err(|err| FaceDetectError::CoreMl {
                    message: format!(
                        "failed to compile Core ML package: {}",
                        err.localizedDescription()
                    ),
                })?
            };

            let config = MLModelConfiguration::new();
            // IMPORTANT: StyleGAN2 ModulatedConv (`UnaryPower` + `UnaryRsqrt`) in GFPGAN overflows
            // FP16 on Apple Neural Engine (`MLComputeUnits::All`), collapsing output to flat gray.
            // `CPUAndGPU` routes cleanly through Metal GPU with full dynamic range.
            config.setComputeUnits(MLComputeUnits::CPUAndGPU);
            let model = MLModel::modelWithContentsOfURL_configuration_error(&compiled_url, &config)
                .map_err(|err| FaceDetectError::CoreMl {
                    message: format!(
                        "failed to load Core ML model: {}",
                        err.localizedDescription()
                    ),
                })?;

            // Read actual input/output image feature names from modelDescription (defaults to
            // `x_1` and `activation_out` for `mlboydaisuke/GFPGAN-CoreML`).
            let desc = model.modelDescription();
            let input_name = desc
                .inputDescriptionsByName()
                .allKeys()
                .firstObject()
                .unwrap_or_else(|| NSString::from_str("x_1"));
            let output_name = desc
                .outputDescriptionsByName()
                .allKeys()
                .firstObject()
                .unwrap_or_else(|| NSString::from_str("activation_out"));

            Ok(Self {
                model,
                input_name,
                output_name,
            })
        }
    }

    /// Restores a face RGB24 image (`src_w x src_h`, e.g., `256x256` from MuseTalk) to a
    /// razor-sharp `512x512` RGB24 buffer via Core ML GFPGAN on Apple Neural Engine / GPU.
    ///
    /// # Errors
    ///
    /// Returns [`FaceDetectError::InvalidBuffer`] on bad dimensions or [`FaceDetectError::CoreMl`]
    /// if Core ML prediction fails.
    #[allow(unsafe_code)]
    pub fn enhance_rgb24_to_512(&self, rgb24: &[u8], src_w: u32, src_h: u32) -> Result<Vec<u8>> {
        let w = usize::try_from(src_w).unwrap_or(0);
        let h = usize::try_from(src_h).unwrap_or(0);
        let expected = w.saturating_mul(h).saturating_mul(3);
        if w == 0 || h == 0 || rgb24.len() != expected {
            return Err(FaceDetectError::InvalidBuffer {
                width: src_w,
                height: src_h,
                expected,
                actual: rgb24.len(),
            });
        }

        let mut rgba = Vec::with_capacity(w * h * 4);
        for px in rgb24.as_chunks::<3>().0 {
            rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }

        // SAFETY: `rgba` is copied into an immutable `CFData` owned by `CGImage`.
        let cg_image = unsafe { create_cg_image_rgba(&rgba, w, h) }?;

        // SAFETY: Core ML `featureValueWithCGImage` automatically resizes `src_w x src_h` ->
        // `512x512` and normalizes per model specification; `CVPixelBuffer` is locked for read
        // and unlocked before returning.
        unsafe {
            let feat_val =
                MLFeatureValue::featureValueWithCGImage_pixelsWide_pixelsHigh_pixelFormatType_options_error(
                    &cg_image,
                    GFPGAN_SIZE as isize,
                    GFPGAN_SIZE as isize,
                    kCVPixelFormatType_32BGRA,
                    None,
                )
                .map_err(|err| FaceDetectError::CoreMl {
                    message: format!("failed to build Core ML image input: {}", err.localizedDescription()),
                })?;

            let key_ref: &NSString = &self.input_name;
            let val_obj: &objc2::runtime::AnyObject =
                &*(Retained::as_ptr(&feat_val).cast::<objc2::runtime::AnyObject>());
            let dict = NSDictionary::from_slices(&[key_ref], &[val_obj]);

            let provider = MLDictionaryFeatureProvider::initWithDictionary_error(
                MLDictionaryFeatureProvider::alloc(),
                &dict,
            )
            .map_err(|err| FaceDetectError::CoreMl {
                message: format!(
                    "failed to build feature provider: {}",
                    err.localizedDescription()
                ),
            })?;

            let provider_proto: &ProtocolObject<dyn MLFeatureProvider> =
                ProtocolObject::from_ref(&*provider);
            let output = self
                .model
                .predictionFromFeatures_error(provider_proto)
                .map_err(|err| FaceDetectError::CoreMl {
                    message: format!(
                        "GFPGAN Core ML prediction failed: {}",
                        err.localizedDescription()
                    ),
                })?;

            let out_val = output
                .featureValueForName(&self.output_name)
                .ok_or_else(|| FaceDetectError::CoreMl {
                    message: format!("missing output feature `{}`", self.output_name),
                })?;
            let px_buf = out_val
                .imageBufferValue()
                .ok_or_else(|| FaceDetectError::CoreMl {
                    message: "GFPGAN output feature is not a CVPixelBuffer".to_owned(),
                })?;

            let lock_status =
                CVPixelBufferLockBaseAddress(&px_buf, CVPixelBufferLockFlags::ReadOnly);
            if lock_status != 0 {
                return Err(FaceDetectError::CoreMl {
                    message: format!("CVPixelBufferLockBaseAddress failed: {lock_status}"),
                });
            }

            let out_w = CVPixelBufferGetWidth(&px_buf);
            let out_h = CVPixelBufferGetHeight(&px_buf);
            let stride = CVPixelBufferGetBytesPerRow(&px_buf);
            let fmt = CVPixelBufferGetPixelFormatType(&px_buf);
            let base = CVPixelBufferGetBaseAddress(&px_buf).cast::<u8>();

            let mut out_rgb = vec![0_u8; out_w * out_h * 3];
            if !base.is_null() {
                for y in 0..out_h {
                    let row = std::slice::from_raw_parts(base.add(y * stride), out_w * 4);
                    let dst_row = &mut out_rgb[y * out_w * 3..(y + 1) * out_w * 3];
                    if fmt == kCVPixelFormatType_32BGRA {
                        for x in 0..out_w {
                            dst_row[x * 3] = row[x * 4 + 2];
                            dst_row[x * 3 + 1] = row[x * 4 + 1];
                            dst_row[x * 3 + 2] = row[x * 4];
                        }
                    } else if fmt == kCVPixelFormatType_32ARGB {
                        for x in 0..out_w {
                            dst_row[x * 3] = row[x * 4 + 1];
                            dst_row[x * 3 + 1] = row[x * 4 + 2];
                            dst_row[x * 3 + 2] = row[x * 4 + 3];
                        }
                    } else if fmt == kCVPixelFormatType_32RGBA {
                        for x in 0..out_w {
                            dst_row[x * 3] = row[x * 4];
                            dst_row[x * 3 + 1] = row[x * 4 + 1];
                            dst_row[x * 3 + 2] = row[x * 4 + 2];
                        }
                    } else {
                        // Default BGRA fallback for Apple GPU pixel buffers
                        for x in 0..out_w {
                            dst_row[x * 3] = row[x * 4 + 2];
                            dst_row[x * 3 + 1] = row[x * 4 + 1];
                            dst_row[x * 3 + 2] = row[x * 4];
                        }
                    }
                }
            }
            let _ = CVPixelBufferUnlockBaseAddress(&px_buf, CVPixelBufferLockFlags::ReadOnly);

            if out_w != (GFPGAN_SIZE as usize) || out_h != (GFPGAN_SIZE as usize) {
                return Err(FaceDetectError::CoreMl {
                    message: format!("unexpected GFPGAN output dims {out_w}x{out_h}"),
                });
            }
            Ok(out_rgb)
        }
    }
}

#[allow(unsafe_code)]
unsafe fn create_cg_image_rgba(
    rgba: &[u8],
    width: usize,
    height: usize,
) -> Result<objc2_core_foundation::CFRetained<CGImage>> {
    let cf_data = CFData::from_bytes(rgba);
    let provider =
        CGDataProvider::with_cf_data(Some(&cf_data)).ok_or(FaceDetectError::CgImageCreate)?;
    let color_space = CGColorSpace::new_device_rgb().ok_or(FaceDetectError::CgImageCreate)?;
    let bitmap_info = CGBitmapInfo(CGImageAlphaInfo::NoneSkipLast.0);
    let img = unsafe {
        CGImage::new(
            width,
            height,
            8,
            32,
            width * 4,
            Some(&color_space),
            bitmap_info,
            Some(&provider),
            std::ptr::null(),
            false,
            CGColorRenderingIntent::RenderingIntentDefault,
        )
    };
    img.ok_or(FaceDetectError::CgImageCreate)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    #[test]
    #[ignore = "requires local compiled GFPGAN.mlmodelc"]
    fn test_should_run_gfpgan_coreml_on_256_face() {
        let model_path = PathBuf::from(
            "/Users/tchen/.gemini/antigravity-cli/brain/2e07334a-f6e3-4fc6-bf23-e7d6b8fe1546/\
             scratch/ab_test/weights/gfpgan-coreml/GFPGAN.mlmodelc",
        );
        let enhancer = GfpganCoreMlEnhancer::load(&model_path).unwrap();
        let dummy = vec![128_u8; 256 * 256 * 3];
        let out = enhancer.enhance_rgb24_to_512(&dummy, 256, 256).unwrap();
        assert_eq!(out.len(), 512 * 512 * 3);
    }
}
