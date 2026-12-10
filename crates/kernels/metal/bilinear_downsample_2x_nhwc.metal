// Single-pass 0.5x bilinear downsample (exact 2x2 box average for even H, W)
// for 4-D NHWC `[B, H, W, C]` tensors.
// Grid: ((W / 2) * C, H / 2, B), Threadgroup: (min(256, (W / 2) * C), 1, 1)
// Template param: T (half / bfloat / float)
uint xc = thread_position_in_grid.x;
uint oy = thread_position_in_grid.y;
uint b = thread_position_in_grid.z;

uint B = x_shape[0];
uint H = x_shape[1];
uint W = x_shape[2];
uint C = x_shape[3];

uint out_h = H >> 1;
uint out_w = W >> 1;
uint out_wc = out_w * C;
if (xc >= out_wc || oy >= out_h || b >= B) {
    return;
}

uint ox = xc / C;
uint c = xc - ox * C;
uint y0 = oy << 1;
uint y1 = y0 + 1u;
uint x0 = ox << 1;
uint x1 = x0 + 1u;

uint base_b = b * H * W * C;
float v00 = float(x[base_b + (y0 * W + x0) * C + c]);
float v01 = float(x[base_b + (y0 * W + x1) * C + c]);
float v10 = float(x[base_b + (y1 * W + x0) * C + c]);
float v11 = float(x[base_b + (y1 * W + x1) * C + c]);

uint out_off = (b * out_h + oy) * out_wc + xc;
out[out_off] = T(0.25f * (v00 + v01 + v10 + v11));
