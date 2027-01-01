#include "common.h"
#include "dequantize.h"

// Packed prefill for Q4_0 and Q4_K weights on GPUs without fast low-precision matrix units (Apple M1-M4).
//
// Their 8x8 simdgroup_multiply_accumulate runs FP32 as fast as FP16, so one FP32 multiply can carry two 4-bit weights:
//
//     P = (a - 8) + R*(b - 8)          a, b = the nibbles of the same input column in output rows 2p and 2p+1
//     acc = sum_k x_k * P_k = lo + R*hi,   lo = sum_k x_k (a_k - 8),   hi = sum_k x_k (b_k - 8)
//
// Everything stays an integer below 2^24, so FP32 is exact, if the activations x are small integers. They are rounded per
// 32 inputs with the scale s = max(max|x|/127, sum|x|/343.9): then |lo|, |hi| <= 8 * (343.9 + 16 * 0.5) < 2880 < R/2, and
// 2880*R + 2880 < 2^24. After every 32 inputs (one Q4_0 block) the accumulator is split, hi = rint(acc/R), lo = acc - R*hi,
// and both halves are scaled by s * d. Q4_0 has no offset term. Q4_K has one per 32 weights: there a weight is
// d*sc*q - dmin*m = (d*sc)*(q - 8) + (8*d*sc - dmin*m), and the second part is added as offset * sum(x) over the 32 inputs.

constant float PACK_R = 5792.0f;   // gap between the two packed weights: both sums may reach 2,880 and all stays exact (< 2^24)

// round the activations: one thread per (token, 32 inputs); tokens ne11 .. npad-1 are written as zeros
kernel void kernel_packed_round_x_f32(
        constant ggml_metal_kargs_mul_mm_packed & args,
        device const char * src1,
        device       char * xq,
        device      float * xs,
        device      float * xsum,
        uint2 tpig[[thread_position_in_grid]]) {
    const int g = tpig.x;          // group of 32 inputs
    const int t = tpig.y;          // token
    const int G = args.ne00/32;

    if (g >= G) {
        return;
    }

    device char4 * q = (device char4 *)(xq + (uint64_t) t*args.ne00 + 32*g);

    if (t >= args.ne11) {
        for (int i = 0; i < 8; i++) {
            q[i] = char4(0);
        }
        xs[(uint64_t) t*G + g] = 0.0f;
        xsum[(uint64_t) t*G + g] = 0.0f;
        return;
    }

    device const float4 * x = (device const float4 *)(src1 + (uint64_t) t*args.nb11) + 8*g;

    float4 v[8];
    float4 mx = 0.0f;
    float4 ab = 0.0f;
    float4 sm = 0.0f;
    for (int i = 0; i < 8; i++) {
        v[i] = x[i];
        mx = max(mx, abs(v[i]));
        ab += abs(v[i]);
        sm += v[i];
    }

    const float s = max(max(max(max(mx.x, mx.y), max(mx.z, mx.w))/127.0f, (ab.x + ab.y + ab.z + ab.w)/343.9f), 1e-20f);
    const float r = 1.0f/s;

    for (int i = 0; i < 8; i++) {
        q[i] = char4(rint(v[i]*r));
    }
    xs[(uint64_t) t*G + g] = s;
    xsum[(uint64_t) t*G + g] = sm.x + sm.y + sm.z + sm.w;
}

// per format: the 4-bit value q (0..15) of input k (0..31) of chunk c in a weight row, and the chunk's scale and offset
// (weight = scale*(q - 8) + offset)
template<typename block_q> struct pk_format;

template<> struct pk_format<block_q4_0> {
    static constexpr constant bool has_offset = false;
    // the bytes holding inputs k..k+3 (k a multiple of 4) of chunk c, and the shift of their nibble
    static inline device const uchar * qs(device const block_q4_0 * row, int c, short k, thread short & sh) {
        sh = k < 16 ? 0 : 4;
        return row[c].qs + (k % 16);
    }
    static inline float2 scale(device const block_q4_0 * row, int c) {   // (scale, offset)
        return float2((float) row[c].d, 0.0f);
    }
};

template<> struct pk_format<block_q4_K> {
    static constexpr constant bool has_offset = true;
    static inline device const uchar * qs(device const block_q4_K * row, int c, short k, thread short & sh) {
        const short j = c % 8;                                  // sub-block: low nibbles for even j, high for odd
        sh = 4*(j & 1);
        return row[c/8].qs + 32*(j/2) + k;
    }
    static inline float2 scale(device const block_q4_K * row, int c) {   // (scale, offset)
        device const block_q4_K * b = row + c/8;
        const short j = c % 8;
        device const uchar * sc = b->scales;
        uchar s, m;
        if (j < 4) {
            s = sc[j] & 63; m = sc[j + 4] & 63;
        } else {
            s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
            m = (sc[j + 4] >>  4) | ((sc[j    ] >> 6) << 4);
        }
        const float d = (float) b->d * s;
        return float2(d, 8.0f*d - (float) b->dmin * m);
    }
};

// one threadgroup = 4 simdgroups = 128 tokens x 32 outputs (16 packed row pairs); one simdgroup = 32 tokens x 16 pairs,
// held as 4 x 2 accumulator tiles of 8x8
#define PK_FM 4     // 8x8 tiles along tokens per simdgroup
#define PK_FP 2     // 8x8 tiles along row pairs per simdgroup
#define PK_TP 16    // row pairs per threadgroup
#define PK_TM 128   // tokens per threadgroup

template<typename block_q>
kernel void kernel_mul_mm_packed(
        constant ggml_metal_kargs_mul_mm_packed & args,
        device const char * src0,
        device const char * xq,
        device const float * xs,
        device const float * xsum,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    threadgroup float * Wf = (threadgroup float *) shmem;             // [32 inputs][16 pairs] packed weights
    threadgroup float * dA = Wf + 32*PK_TP;                            // [16] scale of row 2p
    threadgroup float * dB = dA + PK_TP;                               // [16] scale of row 2p+1
    threadgroup float * oA = dB + PK_TP;                               // [16] offset of row 2p   (Q4_K)
    threadgroup float * oB = oA + PK_TP;                               // [16] offset of row 2p+1 (Q4_K)
    using F = pk_format<block_q>;

    const int K  = args.ne00;
    const int G  = K/32;
    const int o0 = tgpig.x*32;                                         // first output row of this threadgroup
    const int t0 = tgpig.y*PK_TM + sgitg*PK_FM*8;                      // first token of this simdgroup

    // position of this thread's two elements in an 8x8 simdgroup matrix (row er, columns ec and ec+1)
    const short qid = tiisg/4;
    const short er  = (qid & 4) + ((tiisg/2) % 4);
    const short ec  = (qid & 2)*2 + (tiisg % 2)*2;

    // unpacking work of this thread: one row pair, 4 consecutive inputs
    const short up = tiitg/8;
    const short uk = (tiitg % 8)*4;
    device const block_q * wa = (device const block_q *)(src0 + (uint64_t)(o0 + 2*up    )*args.nb01);
    device const block_q * wb = (device const block_q *)(src0 + (uint64_t)(o0 + 2*up + 1)*args.nb01);

    float2 lo[PK_FM][PK_FP];
    float2 hi[PK_FM][PK_FP];
    FOR_UNROLL (short i = 0; i < PK_FM; i++) {
        FOR_UNROLL (short j = 0; j < PK_FP; j++) {
            lo[i][j] = 0.0f;
            hi[i][j] = 0.0f;
        }
    }

    for (int c = 0; c < G; c++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            short sha, shb;
            device const uchar * qa = F::qs(wa, c, uk, sha);
            device const uchar * qb = F::qs(wb, c, uk, shb);
            FOR_UNROLL (short i = 0; i < 4; i++) {
                const float a = (float)((qa[i] >> sha) & 15) - 8.0f;
                const float b = (float)((qb[i] >> shb) & 15) - 8.0f;
                Wf[(uk + i)*PK_TP + up] = fma(b, PACK_R, a);
            }
            if (uk == 0) {
                const float2 fa = F::scale(wa, c);
                const float2 fb = F::scale(wb, c);
                dA[up] = fa.x; oA[up] = fa.y;
                dB[up] = fb.x; oB[up] = fb.y;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc[PK_FM][PK_FP];
        FOR_UNROLL (short i = 0; i < PK_FM; i++) {
            FOR_UNROLL (short j = 0; j < PK_FP; j++) {
                acc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }
        }

        FOR_UNROLL (short k = 0; k < 32; k += 8) {
            simdgroup_float8x8 A[PK_FM];
            simdgroup_float8x8 B[PK_FP];
            FOR_UNROLL (short i = 0; i < PK_FM; i++) {
                const char2 v = *(device const packed_char2 *)(xq + (uint64_t)(t0 + i*8 + er)*K + 32*c + k + ec);
                reinterpret_cast<thread float2 &>(A[i].thread_elements()) = float2(v);
            }
            FOR_UNROLL (short j = 0; j < PK_FP; j++) {
                reinterpret_cast<thread float2 &>(B[j].thread_elements()) =
                    *(threadgroup const packed_float2 *)(Wf + (k + er)*PK_TP + j*8 + ec);
            }
            FOR_UNROLL (short i = 0; i < PK_FM; i++) {
                FOR_UNROLL (short j = 0; j < PK_FP; j++) {
                    simdgroup_multiply_accumulate(acc[i][j], A[i], B[j], acc[i][j]);
                }
            }
        }

        // split and scale: every 32 inputs (one Q4_0 block, one Q4_K sub-block)
        float xsm[PK_FM];
        if (F::has_offset) {
            FOR_UNROLL (short i = 0; i < PK_FM; i++) {
                xsm[i] = xsum[(uint64_t)(t0 + i*8 + er)*G + c];
            }
        }
        FOR_UNROLL (short j = 0; j < PK_FP; j++) {
            const float2 SL = float2(dA[j*8 + ec], dA[j*8 + ec + 1]);
            const float2 SH = float2(dB[j*8 + ec], dB[j*8 + ec + 1]);
            FOR_UNROLL (short i = 0; i < PK_FM; i++) {
                const float  s = xs[(uint64_t)(t0 + i*8 + er)*G + c];
                const float2 v = reinterpret_cast<thread float2 &>(acc[i][j].thread_elements());
                const float2 h = rint(v*(1.0f/PACK_R));
                const float2 l = fma(h, float2(-PACK_R), v);
                lo[i][j] = fma(l, s*SL, lo[i][j]);
                hi[i][j] = fma(h, s*SH, hi[i][j]);
            }
            if (F::has_offset) {
                const float2 OL = float2(oA[j*8 + ec], oA[j*8 + ec + 1]);
                const float2 OH = float2(oB[j*8 + ec], oB[j*8 + ec + 1]);
                FOR_UNROLL (short i = 0; i < PK_FM; i++) {
                    lo[i][j] = fma(OL, xsm[i], lo[i][j]);
                    hi[i][j] = fma(OH, xsm[i], hi[i][j]);
                }
            }
        }
    }

    FOR_UNROLL (short i = 0; i < PK_FM; i++) {
        const int t = t0 + i*8 + er;
        if (t >= args.ne11) {
            continue;
        }
        device float * y = (device float *)(dst + (uint64_t) t*args.nb1) + o0;
        FOR_UNROLL (short j = 0; j < PK_FP; j++) {
            const int o = 2*(j*8 + ec);
            y[o + 0] = lo[i][j].x;
            y[o + 1] = hi[i][j].x;
            y[o + 2] = lo[i][j].y;
            y[o + 3] = hi[i][j].y;
        }
    }
}

typedef decltype(kernel_mul_mm_packed<block_q4_0>) mul_mm_packed_t;

template [[host_name("kernel_mul_mm_packed_q4_0_f32")]] kernel mul_mm_packed_t kernel_mul_mm_packed<block_q4_0>;
template [[host_name("kernel_mul_mm_packed_q4_K_f32")]] kernel mul_mm_packed_t kernel_mul_mm_packed<block_q4_K>;
