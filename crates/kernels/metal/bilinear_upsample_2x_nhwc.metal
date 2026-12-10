// Single-pass 2x bilinear upsample (PyTorch `align_corners=False`, 0.75/0.25 edge weights)
// for 4-D NHWC `[B, H, W, C]` tensors.
// Grid: (2 * W * C, 2 * H, B), Threadgroup: (min(256, 2 * W * C), 1, 1)
// Template param: T (half / bfloat / float)
uint xc = thread_position_in_grid.x;
uint oy = thread_position_in_grid.y;
uint b = thread_position_in_grid.z;

uint B = x_shape[0];
uint H = x_shape[1];
uint W = x_shape[2];
uint C = x_shape[3];

uint out_h = H << 1;
uint out_w = W << 1;
uint out_wc = out_w * C;
if (xc >= out_wc || oy >= out_h || b >= B) {
    return;
}

uint ox = xc / C;
uint c = xc - ox * C;

uint iy = oy >> 1;
uint y0 = ((oy & 1u) == 0u) ? ((iy > 0u) ? (iy - 1u) : 0u) : iy;
uint y1 = ((oy & 1u) == 0u) ? iy : ((iy + 1u < H) ? (iy + 1u) : (H - 1u));
float wy0 = ((oy & 1u) == 0u) ? 0.25f : 0.75f;
float wy1 = 1.0f - wy0;

uint ix = ox >> 1;
uint x0 = ((ox & 1u) == 0u) ? ((ix > 0u) ? (ix - 1u) : 0u) : ix;
uint x1 = ((ox & 1u) == 0u) ? ix : ((ix + 1u < W) ? (ix + 1u) : (W - 1u));
float wx0 = ((ox & 1u) == 0u) ? 0.25f : 0.75f;
float wx1 = 1.0f - wx0;

uint base_b = b * H * W * C;
float v00 = float(x[base_b + (y0 * W + x0) * C + c]);
float v01 = float(x[base_b + (y0 * W + x1) * C + c]);
float v10 = float(x[base_b + (y1 * W + x0) * C + c]);
float v11 = float(x[base_b + (y1 * W + x1) * C + c]);

float top = v00 * wx0 + v01 * wx1;
float bot = v10 * wx0 + v11 * wx1;
uint out_off = (b * out_h + oy) * out_wc + xc;
out[out_off] = T(top * wy0 + bot * wy1);
