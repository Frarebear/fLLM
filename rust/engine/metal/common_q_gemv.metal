// Shared code of the quantized linear kernels (package p06a): parameter block, function constants and the matrix-vector kernel
// body for batch 1..8. Only shared code lives here (no `kernel` keyword is spelled out, see Q_KERNEL), so that the backend
// prepends this file to every compile unit. The kernels themselves are instantiated in q_mv_*.metal.
//
// out[tok][row_base + r] = scale * row_scale(r) * dot(x[tok], w[r]) + bias[row_base + r]  (+ out[...] if flags & 2)
//
// Verification level: L0 (clang-shim syntax check and CPU emulation only).

// Function constant: number of tokens per threadgroup column of the matrix-vector kernels (1..8). Indices 500..509 are reserved
// for package p06a.
constant uint q_fc_nb [[function_constant(500)]];

#define Q_MV_NSG 2  // simdgroups per threadgroup of the matrix-vector kernels

#ifdef __METAL_VERSION__
// A lane consumes two high-bit bytes and both pairs of low-bit bytes.
// Reuse those loads for all four groups in the 128-value half block.
template <typename F> struct q_pair_decode { Q_CONST bool enabled = false; };
template <> struct q_pair_decode<q_fmt_q6_k> { Q_CONST bool enabled = true; };

Q_FUNC void q_pairs6(q_bytes w, device const float *x, device float *out, device const float *bias,
                     constant q_params &p, uint3 tg, uint sg, uint lane) {
    const uint row = (tg.x * Q_MV_NSG + sg) * 4;
    const uint n = lane / 16, j = (lane % 16) * 2;
    float sums[4] = {0,0,0,0};
    for (uint block = 0; block < p.nb_blocks; ++block) {
        device const float2 *xp = (device const float2 *)(x + block * 256 + n * 128 + j);
        float2 xa[4] = {xp[0],xp[16],xp[32],xp[48]};
        #pragma clang loop unroll(full)
        for (uint r=0; r<4; ++r) {
            q_bytes q = w + (ulong(min(row+r,p.rows-1u)) * p.nb_blocks + block) * 210;
            uint hi = q_u16(q,128+n*32+j);
            uint lo[2] = {q_u16(q,n*64+j),q_u16(q,n*64+32+j)};
            float acc = 0;
            #pragma clang loop unroll(full)
            for (uint g=0; g<4; ++g) {
                uint u = ((lo[g%2] >> ((g/2)*4)) & 0x0f0fu) | (((hi >> (2*g)) & 0x0303u) << 4);
                float2 v = float2(u & 255u,u >> 8) - 32.f;
                acc += dot(xa[g],v) * q_s8(q[192+n*8+j/16+g*2]);
            }
            sums[r] += q_f16(q,208)*acc;
        }
    }
    #pragma clang loop unroll(full)
    for (uint r=0; r<4; ++r) {
        float sum = simd_sum(sums[r]);
        if (lane==0 && row+r<p.rows) {
            uint i=p.row_base+row+r;
            float v=q_finish(sum,1.f,p,bias,row+r);
            if (p.flags & 2u) v+=out[i];
            out[i]=v;
        }
    }
}

// A Q4_K byte supplies weights for two groups 32 columns apart. Read
// the packed word once and reuse the activation sums for all four rows.
template <typename F> struct q_pair4 { Q_CONST bool enabled = false; };
template <> struct q_pair4<q_fmt_q4_k> { Q_CONST bool enabled = true; };

Q_FUNC void q_pairs4(q_bytes w, device const float *x, device float *out, device const float *bias,
                     constant q_params &p, uint3 tg, uint sg, uint lane) {
    const uint row = (tg.x * Q_MV_NSG + sg) * 4;
    const uint group = (lane / 8) * 2, j = (lane % 8) * 4;
    float sums[4] = {0,0,0,0};
    for (uint block = 0; block < p.nb_blocks; ++block) {
        device const float4 *xp = (device const float4 *)(x + block * 256 + group * 32 + j);
        float4 a = xp[0], b = xp[8];
        float sa = dot(a,float4(1.f)), sb = dot(b,float4(1.f));
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) {
            q_bytes q = w + (ulong(min(row+r,p.rows-1u)) * p.nb_blocks + block) * 144;
            uint u = q_u32(q,16 + group * 16 + j);
            uint4 bytes = uint4(u,u>>8,u>>16,u>>24);
            float sc0,mn0,sc1,mn1;
            q_scale_min_k4(q+4,group,sc0,mn0);
            q_scale_min_k4(q+4,group+1,sc1,mn1);
            float lo = dot(a,float4(bytes & 15u));
            float hi = dot(b,float4((bytes >> 4u) & 15u));
            sums[r] += q_f16(q,0)*(lo*sc0 + hi*sc1) - q_f16(q,2)*(sa*mn0 + sb*mn1);
        }
    }
    #pragma clang loop unroll(full)
    for (uint r=0; r<4; ++r) {
        float sum = simd_sum(sums[r]);
        if (lane==0 && row+r<p.rows) {
            uint i=p.row_base+row+r;
            float v=q_finish(sum,1.f,p,bias,row+r);
            if (p.flags & 2u) v+=out[i];
            out[i]=v;
        }
    }
}
#endif

// NR weight rows per simdgroup, NB (= nb) tokens at once. Lane l of a simdgroup handles the chunks l, l + width, ... of a row.
// Grid: x = ceil(rows / (Q_MV_NSG * NR)) threadgroups, y = ceil(batch / nb); threadgroup = Q_MV_NSG * simd width threads.
template <typename F, int NR>
Q_FUNC void q_mv_body(q_bytes w, device const float *x, device float *out, device const float *bias, constant q_params &p,
                      uint nb, uint3 tg, uint sg, uint lane, uint sgw) {
    const uint row0 = (tg.x * Q_MV_NSG + sg) * NR;
    const uint tok0 = tg.y * nb;
    const uint nchunks = p.cols >> 3;

    float acc[NR][8];
    #pragma clang loop unroll(full)
    for (int r = 0; r < NR; ++r)
        #pragma clang loop unroll(full)
        for (int b = 0; b < 8; ++b) acc[r][b] = 0.0f;

    uint rowc[NR];
    #pragma clang loop unroll(full)
    for (int r = 0; r < NR; ++r) rowc[r] = min(row0 + uint(r), p.rows - 1u);

    for (uint ci = lane; ci < nchunks; ci += sgw) {
        const uint blk = ci / F::CPB;
        const uint c = ci % F::CPB;
        float4 xa[8];
        float4 xb[8];
        #pragma clang loop unroll(full)
        for (uint b = 0; b < 8; ++b) {
            xa[b] = float4(0.0f);
            xb[b] = float4(0.0f);
            if (b < nb && tok0 + b < p.batch) {
                device const float4 *xp = (device const float4 *)(x + ulong(tok0 + b) * p.x_stride + ulong(ci) * 8u);
                xa[b] = xp[0];
                xb[b] = xp[1];
            }
        }
        #pragma clang loop unroll(full)
        for (int r = 0; r < NR; ++r) {
            float wv[8];
            q_dec8<F>(w, rowc[r], blk, c, p, wv);
            const float4 w0 = float4(wv[0], wv[1], wv[2], wv[3]);
            const float4 w1 = float4(wv[4], wv[5], wv[6], wv[7]);
            #pragma clang loop unroll(full)
            for (uint b = 0; b < 8; ++b) {
                if (b < nb) acc[r][b] += dot(w0, xa[b]) + dot(w1, xb[b]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (int r = 0; r < NR; ++r) {
        const uint row = row0 + uint(r);
        const float rs = row < p.rows ? F::row_scale(w, p.plane1, row) : 1.0f;
        #pragma clang loop unroll(full)
        for (uint b = 0; b < 8; ++b) {
            if (b < nb) {
                const float s = simd_sum(acc[r][b]);
                if (lane == 0u && row < p.rows && tok0 + b < p.batch) {
                    float v = q_finish(s, rs, p, bias, row);
                    const ulong idx = ulong(tok0 + b) * p.out_stride + p.row_base + row;
                    if ((p.flags & 2u) != 0u) v += out[idx];
                    out[idx] = v;
                }
            }
        }
    }
}

// Kernel template, instantiated per format in q_mv_*.metal. Buffers: 0 weights, 1 x (f32), 2 out (f32), 3 bias (f32), 4 q_params.
#define Q_MV_KERNEL_ARGS                                                                                                      \
    q_bytes w [[buffer(0)]], device const float *x [[buffer(1)]], device float *out [[buffer(2)]],                          \
        device const float *bias [[buffer(3)]], constant q_params &p [[buffer(4)]],                                          \
        uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],                                 \
        uint lane [[thread_index_in_simdgroup]], uint sgw [[threads_per_simdgroup]]

template <typename F>
Q_KERNEL void q_mv_r4_t(Q_MV_KERNEL_ARGS) {
#ifdef __METAL_VERSION__
    if (q_pair4<F>::enabled && q_fc_nb == 1 && p.batch == 1 && sgw == 32) {
        q_pairs4(w,x,out,bias,p,tg,sg,lane);
        return;
    }
    if (q_pair_decode<F>::enabled && q_fc_nb == 1 && p.batch == 1 && sgw == 32) {
        q_pairs6(w,x,out,bias,p,tg,sg,lane);
        return;
    }
#endif
    q_mv_body<F, 4>(w, x, out, bias, p, q_fc_nb, tg, sg, lane, sgw);
}

template <typename F>
Q_KERNEL void q_mv_r2_t(Q_MV_KERNEL_ARGS) {
    q_mv_body<F, 2>(w, x, out, bias, p, q_fc_nb, tg, sg, lane, sgw);
}
