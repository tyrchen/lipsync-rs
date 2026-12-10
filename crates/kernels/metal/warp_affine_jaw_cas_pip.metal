// Fused GPU post-processing kernel:
// 1. Inverse-affine bilinear sample from generated face RGB (FP16 [0..1]) + jaw feather mask
// 2. Optional luma-only Contrast Adaptive Sharpening (CAS / clamped Unsharp Mask) inside face
// 3. Seamless alpha blend onto background frame RGB (FP16 [0..1])
// 4. Output RGBA uint8 with optional circular/rounded-rect anti-aliased PiP alpha mask
//
// params float32[10]:
//   [0..6]: inv_affine (a, b, tx, c, d, ty) mapping out(x,y) -> face(u,v)
//   [6]:    cas_strength (0.0 disables sharpening)
//   [7]:    pip_mode (0=full_opaque, 1=circle, 2=rounded_rect)
//   [8]:    pip_radius (circle radius or corner radius in px)
//   [9]:    unused padding
uint x = thread_position_in_grid.x;
uint y = thread_position_in_grid.y;
uint W = bg_shape[1];
uint H = bg_shape[0];
if (x >= W || y >= H) return;

uint bg_off = (y * W + x) * 3;
float r = float(bg[bg_off]);
float g = float(bg[bg_off + 1]);
float b = float(bg[bg_off + 2]);

float fx = params[0] * float(x) + params[1] * float(y) + params[2];
float fy = params[3] * float(x) + params[4] * float(y) + params[5];
float cas_strength = params[6];

uint FW = face_shape[1];
uint FH = face_shape[0];
if (fx >= 1.0f && fx < float(FW - 2) && fy >= 1.0f && fy < float(FH - 2)) {
    uint x0 = uint(fx);
    uint y0 = uint(fy);
    float dx = fx - float(x0);
    float dy = fy - float(y0);
    float w00 = (1.0f - dx) * (1.0f - dy);
    float w10 = dx * (1.0f - dy);
    float w01 = (1.0f - dx) * dy;
    float w11 = dx * dy;

    uint i00 = y0 * FW + x0;
    uint i10 = i00 + 1;
    uint i01 = i00 + FW;
    uint i11 = i01 + 1;

    float m = w00 * float(mask[i00]) + w10 * float(mask[i10])
            + w01 * float(mask[i01]) + w11 * float(mask[i11]);

    if (m > 0.001f) {
        float fr = w00 * float(face[i00 * 3])     + w10 * float(face[i10 * 3])
                 + w01 * float(face[i01 * 3])     + w11 * float(face[i11 * 3]);
        float fg = w00 * float(face[i00 * 3 + 1]) + w10 * float(face[i10 * 3 + 1])
                 + w01 * float(face[i01 * 3 + 1]) + w11 * float(face[i11 * 3 + 1]);
        float fb = w00 * float(face[i00 * 3 + 2]) + w10 * float(face[i10 * 3 + 2])
                 + w01 * float(face[i01 * 3 + 2]) + w11 * float(face[i11 * 3 + 2]);

        if (cas_strength > 0.001f) {
            // 4-neighbor luma CAS detail boost (clamped to prevent ringing)
            uint iu = (y0 - 1) * FW + x0;
            uint id = (y0 + 1) * FW + x0;
            uint il = y0 * FW + (x0 - 1);
            uint ir = y0 * FW + (x0 + 1);
            float yc = 0.299f * fr + 0.587f * fg + 0.114f * fb;
            float yu = 0.299f * float(face[iu*3]) + 0.587f * float(face[iu*3+1]) + 0.114f * float(face[iu*3+2]);
            float yd = 0.299f * float(face[id*3]) + 0.587f * float(face[id*3+1]) + 0.114f * float(face[id*3+2]);
            float yl = 0.299f * float(face[il*3]) + 0.587f * float(face[il*3+1]) + 0.114f * float(face[il*3+2]);
            float yr = 0.299f * float(face[ir*3]) + 0.587f * float(face[ir*3+1]) + 0.114f * float(face[ir*3+2]);
            float blur_y = 0.25f * (yu + yd + yl + yr);
            float delta = clamp((yc - blur_y) * cas_strength, -0.11f, 0.11f);
            fr = clamp(fr + delta, 0.0f, 1.0f);
            fg = clamp(fg + delta, 0.0f, 1.0f);
            fb = clamp(fb + delta, 0.0f, 1.0f);
        }

        r = fr * m + r * (1.0f - m);
        g = fg * m + g * (1.0f - m);
        b = fb * m + b * (1.0f - m);
    }
}

float alpha = 1.0f;
int pip_mode = int(params[7]);
float pip_r = params[8];
if (pip_mode == 1) {
    float cx = float(x) - float(W) * 0.5f + 0.5f;
    float cy = float(y) - float(H) * 0.5f + 0.5f;
    float dist = sqrt(cx * cx + cy * cy);
    alpha = clamp(pip_r - dist + 0.5f, 0.0f, 1.0f);
} else if (pip_mode == 2) {
    float hx = float(W) * 0.5f - pip_r;
    float hy = float(H) * 0.5f - pip_r;
    float qx = abs(float(x) - float(W) * 0.5f + 0.5f) - hx;
    float qy = abs(float(y) - float(H) * 0.5f + 0.5f) - hy;
    float dist = length(max(float2(qx, qy), float2(0.0f))) + min(max(qx, qy), 0.0f) - pip_r;
    alpha = clamp(-dist + 0.5f, 0.0f, 1.0f);
}

uint out_off = (y * W + x) * 4;
out[out_off]     = uchar(clamp(r * 255.0f + 0.5f, 0.0f, 255.0f));
out[out_off + 1] = uchar(clamp(g * 255.0f + 0.5f, 0.0f, 255.0f));
out[out_off + 2] = uchar(clamp(b * 255.0f + 0.5f, 0.0f, 255.0f));
out[out_off + 3] = uchar(clamp(alpha * 255.0f + 0.5f, 0.0f, 255.0f));
