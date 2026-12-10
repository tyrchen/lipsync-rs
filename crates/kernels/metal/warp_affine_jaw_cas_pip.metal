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

        if (cas_strength > 0.001f && x0 >= 2 && x0 + 2 < FW && y0 >= 2 && y0 + 2 < FH) {
            // Dual-radius (1px + 2px) luma-only CAS detail boost: recovers both fine lip/teeth
            // texture and 256px-upscaled lower-lip edge crispness without chroma artifacts.
            uint iu1 = (y0 - 1) * FW + x0;
            uint id1 = (y0 + 1) * FW + x0;
            uint il1 = y0 * FW + (x0 - 1);
            uint ir1 = y0 * FW + (x0 + 1);
            uint iu2 = (y0 - 2) * FW + x0;
            uint id2 = (y0 + 2) * FW + x0;
            uint il2 = y0 * FW + (x0 - 2);
            uint ir2 = y0 * FW + (x0 + 2);
            float yc = 0.299f * fr + 0.587f * fg + 0.114f * fb;
            float yu1 = 0.299f * float(face[iu1*3]) + 0.587f * float(face[iu1*3+1]) + 0.114f * float(face[iu1*3+2]);
            float yd1 = 0.299f * float(face[id1*3]) + 0.587f * float(face[id1*3+1]) + 0.114f * float(face[id1*3+2]);
            float yl1 = 0.299f * float(face[il1*3]) + 0.587f * float(face[il1*3+1]) + 0.114f * float(face[il1*3+2]);
            float yr1 = 0.299f * float(face[ir1*3]) + 0.587f * float(face[ir1*3+1]) + 0.114f * float(face[ir1*3+2]);
            float yu2 = 0.299f * float(face[iu2*3]) + 0.587f * float(face[iu2*3+1]) + 0.114f * float(face[iu2*3+2]);
            float yd2 = 0.299f * float(face[id2*3]) + 0.587f * float(face[id2*3+1]) + 0.114f * float(face[id2*3+2]);
            float yl2 = 0.299f * float(face[il2*3]) + 0.587f * float(face[il2*3+1]) + 0.114f * float(face[il2*3+2]);
            float yr2 = 0.299f * float(face[ir2*3]) + 0.587f * float(face[ir2*3+1]) + 0.114f * float(face[ir2*3+2]);
            float blur1 = 0.25f * (yu1 + yd1 + yl1 + yr1);
            float blur2 = 0.25f * (yu2 + yd2 + yl2 + yr2);
            float detail = 0.65f * (yc - blur1) + 0.35f * (yc - blur2);
            float delta = clamp(detail * cas_strength, -0.14f, 0.14f);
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
