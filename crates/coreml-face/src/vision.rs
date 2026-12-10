//! Native macOS Apple Vision (`VNDetectFaceLandmarksRequest`) face & 76-point landmark
//! detector running on Core ML / Apple Neural Engine with zero external model files.

use std::ptr::NonNull;

use objc2::AnyThread;
use objc2_core_foundation::{CFData, CGPoint, CGRect};
use objc2_core_graphics::{
    CGBitmapInfo, CGColorRenderingIntent, CGColorSpace, CGDataProvider, CGImage, CGImageAlphaInfo,
};
use objc2_foundation::{NSArray, NSDictionary};
use objc2_vision::{
    VNDetectFaceLandmarksRequest, VNDetectFaceLandmarksRequestRevision3, VNFaceLandmarkRegion2D,
    VNFaceObservation, VNImageRequestHandler, VNRequest, VNRequestFaceLandmarksConstellation,
};

use crate::error::{FaceDetectError, Result};

/// Detected face bounding box and dense landmarks in pixel coordinates (top-left origin).
#[derive(Debug, Clone, PartialEq)]
pub struct FaceLandmarks {
    /// Axis-aligned bounding box `[x1, y1, x2, y2]` in pixels.
    pub bbox: [f32; 4],
    /// Five canonical keypoints `[left_eye, right_eye, nose_tip, left_mouth, right_mouth]`
    /// in image pixel coordinates (viewer's left eye first, matching InsightFace ordering).
    pub kps5: [[f32; 2]; 5],
    /// Three alignment keypoints `[left_eyebrow_center, right_eyebrow_center, nose_bridge]`
    /// matching LatentSync 1.6's 3:4 upright `AlignRestore` template.
    pub ls_align_3pt: [[f32; 2]; 3],
    /// Jawline / face contour polygon points in pixel coordinates (left temple -> chin -> right
    /// temple).
    pub jaw_contour: Vec<[f32; 2]>,
    /// Outer lip contour polygon points in pixel coordinates.
    pub outer_lips: Vec<[f32; 2]>,
    /// Inner lip contour polygon points in pixel coordinates.
    pub inner_lips: Vec<[f32; 2]>,
    /// Normalized mouth vertical opening (`lip_gap_px / inter_ocular_px`); smaller means more
    /// closed / neutral.
    pub lip_openness: f32,
}

/// Stateless Apple Vision / Core ML face landmark detector (runs on ANE/GPU).
#[derive(Debug, Default, Clone, Copy)]
pub struct CoreMlFaceDetector;

impl CoreMlFaceDetector {
    /// Creates a new detector handle.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Runs `VNDetectFaceLandmarksRequest` (76-point constellation, revision 3) on an `RGB24`
    /// image buffer and returns the largest detected face, or `None` if no face is visible.
    ///
    /// # Errors
    ///
    /// Returns [`FaceDetectError::InvalidBuffer`] if `rgb.len() != width * height * 3`, or
    /// [`FaceDetectError::VisionRequest`] if Vision fails.
    #[allow(unsafe_code)]
    pub fn detect_rgb(&self, rgb: &[u8], width: u32, height: u32) -> Result<Option<FaceLandmarks>> {
        let w = usize::try_from(width).unwrap_or(0);
        let h = usize::try_from(height).unwrap_or(0);
        let expected = w.saturating_mul(h).saturating_mul(3);
        if w == 0 || h == 0 || rgb.len() != expected {
            return Err(FaceDetectError::InvalidBuffer {
                width,
                height,
                expected,
                actual: rgb.len(),
            });
        }

        // Convert RGB24 -> RGBA32 because CoreGraphics CGImage requires 32-bit aligned RGBX/RGBA.
        let mut rgba = Vec::with_capacity(w * h * 4);
        for px in rgb.as_chunks::<3>().0 {
            rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }

        // SAFETY: `rgba` is a valid contiguous buffer copied into `CFData`, so `CGImage` owns its
        // backing bytes independently of `rgba`'s stack lifetime.
        let cg_image = unsafe { create_cg_image_rgba(&rgba, w, h) }?;

        // SAFETY: Vision Obj-C request creation and execution follow Apple's thread-safe
        // synchronous `VNImageRequestHandler::performRequests_error` contract.
        unsafe {
            let request = VNDetectFaceLandmarksRequest::new();
            request.setRevision(VNDetectFaceLandmarksRequestRevision3);
            request.setConstellation(VNRequestFaceLandmarksConstellation::Constellation76Points);

            let options = NSDictionary::new();
            let handler = VNImageRequestHandler::initWithCGImage_options(
                VNImageRequestHandler::alloc(),
                &cg_image,
                &options,
            );

            let req_ref: &VNRequest = &request;
            let requests = NSArray::from_slice(&[req_ref]);
            handler.performRequests_error(&requests).map_err(|err| {
                FaceDetectError::VisionRequest {
                    message: err.localizedDescription().to_string(),
                }
            })?;

            let Some(results) = request.results() else {
                return Ok(None);
            };
            if results.is_empty() {
                return Ok(None);
            }

            // Pick the face with the largest bounding box area.
            let mut best_obs: Option<objc2::rc::Retained<VNFaceObservation>> = None;
            let mut best_area = -1.0_f64;
            for obs in results.iter() {
                let bb = obs.boundingBox();
                let area = bb.size.width * bb.size.height;
                if area > best_area {
                    best_area = area;
                    best_obs = Some(obs);
                }
            }

            let Some(obs) = best_obs else {
                return Ok(None);
            };
            Ok(extract_face_landmarks(&obs, width as f32, height as f32))
        }
    }
}

#[allow(unsafe_code)]
unsafe fn create_cg_image_rgba(
    rgba: &[u8],
    width: usize,
    height: usize,
) -> Result<objc2_core_foundation::CFRetained<CGImage>> {
    // SAFETY: `CFData::from_bytes` copies `rgba` into an immutable CFData buffer.
    let cf_data = CFData::from_bytes(rgba);
    let provider =
        CGDataProvider::with_cf_data(Some(&cf_data)).ok_or(FaceDetectError::CgImageCreate)?;
    let color_space = CGColorSpace::new_device_rgb().ok_or(FaceDetectError::CgImageCreate)?;
    let bitmap_info = CGBitmapInfo(CGImageAlphaInfo::NoneSkipLast.0);
    // SAFETY: All dimensions, stride (`width * 4`), and color space match the RGBA buffer.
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

#[allow(unsafe_code)]
unsafe fn region_points_in_pixels(
    region: &VNFaceLandmarkRegion2D,
    bbox: CGRect,
    img_w: f32,
    img_h: f32,
) -> Vec<[f32; 2]> {
    // SAFETY: `pointCount` matches the valid slice length returned by `normalizedPoints`.
    let count = unsafe { region.pointCount() };
    if count == 0 {
        return Vec::new();
    }
    let ptr: *const CGPoint = unsafe { region.normalizedPoints() };
    let Some(nn) = NonNull::new(ptr.cast_mut()) else {
        return Vec::new();
    };
    let slice = unsafe { std::slice::from_raw_parts(nn.as_ptr(), count) };

    let bx = bbox.origin.x as f32;
    let by = bbox.origin.y as f32;
    let bw = bbox.size.width as f32;
    let bh = bbox.size.height as f32;

    slice
        .iter()
        .map(|pt| {
            let x = (bx + (pt.x as f32) * bw) * img_w;
            let y = (1.0 - (by + (pt.y as f32) * bh)) * img_h;
            [x, y]
        })
        .collect()
}

fn centroid(pts: &[[f32; 2]]) -> Option<[f32; 2]> {
    if pts.is_empty() {
        return None;
    }
    let n = pts.len() as f32;
    let (sx, sy) = pts
        .iter()
        .fold((0.0_f32, 0.0_f32), |(ax, ay), p| (ax + p[0], ay + p[1]));
    Some([sx / n, sy / n])
}

#[allow(unsafe_code)]
unsafe fn extract_face_landmarks(
    obs: &VNFaceObservation,
    img_w: f32,
    img_h: f32,
) -> Option<FaceLandmarks> {
    let bb = unsafe { obs.boundingBox() };
    let x1 = (bb.origin.x as f32) * img_w;
    let x2 = ((bb.origin.x + bb.size.width) as f32) * img_w;
    let y1 = (1.0 - (bb.origin.y + bb.size.height) as f32) * img_h;
    let y2 = (1.0 - (bb.origin.y as f32)) * img_h;
    let bbox = [x1, y1, x2, y2];

    let landmarks = unsafe { obs.landmarks() }?;

    let left_eye_pts = unsafe { landmarks.leftPupil() }
        .or_else(|| unsafe { landmarks.leftEye() })
        .map(|r| unsafe { region_points_in_pixels(&r, bb, img_w, img_h) })
        .unwrap_or_default();
    let right_eye_pts = unsafe { landmarks.rightPupil() }
        .or_else(|| unsafe { landmarks.rightEye() })
        .map(|r| unsafe { region_points_in_pixels(&r, bb, img_w, img_h) })
        .unwrap_or_default();
    let left_brow_pts = unsafe { landmarks.leftEyebrow() }
        .map(|r| unsafe { region_points_in_pixels(&r, bb, img_w, img_h) })
        .unwrap_or_default();
    let right_brow_pts = unsafe { landmarks.rightEyebrow() }
        .map(|r| unsafe { region_points_in_pixels(&r, bb, img_w, img_h) })
        .unwrap_or_default();
    let nose_crest_pts = unsafe { landmarks.noseCrest() }
        .map(|r| unsafe { region_points_in_pixels(&r, bb, img_w, img_h) })
        .unwrap_or_default();
    let nose_pts = unsafe { landmarks.nose() }
        .map(|r| unsafe { region_points_in_pixels(&r, bb, img_w, img_h) })
        .unwrap_or_default();
    let outer_lips = unsafe { landmarks.outerLips() }
        .map(|r| unsafe { region_points_in_pixels(&r, bb, img_w, img_h) })
        .unwrap_or_default();
    let inner_lips = unsafe { landmarks.innerLips() }
        .map(|r| unsafe { region_points_in_pixels(&r, bb, img_w, img_h) })
        .unwrap_or_default();
    let jaw_contour = unsafe { landmarks.faceContour() }
        .map(|r| unsafe { region_points_in_pixels(&r, bb, img_w, img_h) })
        .unwrap_or_default();

    let mut le = centroid(&left_eye_pts)?;
    let mut re = centroid(&right_eye_pts)?;
    // Guarantee viewer-left eye is index 0 and viewer-right eye is index 1 (InsightFace order).
    if le[0] > re[0] {
        std::mem::swap(&mut le, &mut re);
    }

    // Nose tip: Vision `nose` traces around the base of the nose; centroid sits right on the tip.
    let nose_tip = centroid(&nose_pts)?;

    // Mouth corners: leftmost and rightmost points of `outer_lips`.
    let left_mouth = *outer_lips.iter().min_by(|a, b| a[0].total_cmp(&b[0]))?;
    let right_mouth = *outer_lips.iter().max_by(|a, b| a[0].total_cmp(&b[0]))?;

    let eye_dist = ((re[0] - le[0]).hypot(re[1] - le[1])).max(1.0);
    let gap_src = if inner_lips.len() >= 4 {
        &inner_lips
    } else {
        &outer_lips
    };
    let min_y = gap_src.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    let max_y = gap_src
        .iter()
        .map(|p| p[1])
        .fold(f32::NEG_INFINITY, f32::max);
    let lip_openness = ((max_y - min_y).max(0.0)) / eye_dist;

    let mut lb = centroid(&left_brow_pts).unwrap_or(le);
    let mut rb = centroid(&right_brow_pts).unwrap_or(re);
    if lb[0] > rb[0] {
        std::mem::swap(&mut lb, &mut rb);
    }
    // LatentSync 1.6's InsightFace `[74, 77, 83, 86]` sits ~4px above the nose tip (not at the
    // eye-level bridge), so using `nose_tip` matches its 3:4 template and keeps glasses clear of
    // the lower-face mask.
    let _ = &nose_crest_pts;

    Some(FaceLandmarks {
        bbox,
        kps5: [le, re, nose_tip, left_mouth, right_mouth],
        ls_align_3pt: [lb, rb, nose_tip],
        jaw_contour,
        outer_lips,
        inner_lips,
        lip_openness,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_return_none_on_blank_image_without_crashing() {
        let det = CoreMlFaceDetector::new();
        let blank = vec![128_u8; 128 * 128 * 3];
        let res = det.detect_rgb(&blank, 128, 128).unwrap();
        assert!(res.is_none());
    }
}
