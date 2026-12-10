// Fused GroupNorm(32) [+ optional SiLU] in NHWC layout.
// Grid: (32 * 256, N, 1), Threadgroup: (256, 1, 1)
// Template params: T (half/bfloat/float), APPLY_SILU (bool), EPS_1E6 (bool: true=1e-6, false=1e-5)
uint g = threadgroup_position_in_grid.x;
uint n = threadgroup_position_in_grid.y;
uint tid = thread_position_in_threadgroup.x;
uint tg_size = threads_per_threadgroup.x;

uint H = x_shape[1];
uint W = x_shape[2];
uint C = x_shape[3];
uint G = 32;
uint D = C / G;
uint HW = H * W;
uint total = HW * D;
uint batch_base = n * HW * C + g * D;

float sum = 0.0f;
float sq_sum = 0.0f;
for (uint idx = tid; idx < total; idx += tg_size) {
    uint p = idx / D;
    uint d = idx - p * D;
    float v = float(x[batch_base + p * C + d]);
    sum += v;
    sq_sum += v * v;
}

sum = simd_sum(sum);
sq_sum = simd_sum(sq_sum);

threadgroup float s_sum[8];
threadgroup float s_sq[8];
uint lane = tid & 31;
uint sg = tid >> 5;
if (lane == 0) {
    s_sum[sg] = sum;
    s_sq[sg] = sq_sum;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid < 8) {
    uint n_sg = tg_size >> 5;
    float a = (tid < n_sg) ? s_sum[tid] : 0.0f;
    float b = (tid < n_sg) ? s_sq[tid] : 0.0f;
    a = simd_sum(a);
    b = simd_sum(b);
    if (tid == 0) {
        float mean = a / float(total);
        float var = max(b / float(total) - mean * mean, 0.0f);
        float eps = EPS_1E6 ? 1e-6f : 1e-5f;
        s_sum[0] = mean;
        s_sq[0] = rsqrt(var + eps);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float mean = s_sum[0];
float inv_std = s_sq[0];
uint w_base = g * D;

for (uint idx = tid; idx < total; idx += tg_size) {
    uint p = idx / D;
    uint d = idx - p * D;
    uint off = batch_base + p * C + d;
    float v = (float(x[off]) - mean) * inv_std;
    v = v * float(weight[w_base + d]) + float(bias[w_base + d]);
    if (APPLY_SILU) {
        v = v / (1.0f + exp(-v));
    }
    out[off] = T(v);
}
