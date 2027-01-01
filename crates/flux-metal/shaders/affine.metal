#include <metal_stdlib>
using namespace metal;

namespace affine {

// 量化字沿输入维连续排列。每个 SIMD 组把激活向量复用于四个输出通道。
template<uint Bits, typename Coeff>
inline void mv(device const uint *w, device const Coeff *scales, device const Coeff *biases,
               device const float *x, device float *y, uint4 p, uint2 g, uint lane, uint sg) {
    constexpr uint pack = 32 / Bits;
    uint first = g.x * 16 + sg * 4;
    if (first >= p.y) return;
    float4 acc = 0;
    for (uint col = lane * pack; col < p.x; col += 32 * pack) {
        device const float4 *in = (device const float4 *)(x + g.y * p.x + col);
        float4 a = in[0], b = Bits == 4 ? in[1] : 0.0f;
        float4 even = float4(a.xz, b.xz);
        float4 odd = float4(a.yw, b.yw);
        float sum = dot(a + b, float4(1));
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            if (first + i >= p.y) break;
            uint at = (first + i) * p.x + col;
            uint word = w[at / pack];
            float v;
            if (Bits == 4) {
                v = dot(float4(as_type<uchar4>(word & 0x0f0f0f0fu)), even)
                  + dot(float4(as_type<uchar4>((word >> 4) & 0x0f0f0f0fu)), odd);
            } else {
                v = dot(float4(as_type<uchar4>(word)), a);
            }
            acc[i] = fma(float(scales[at / p.w]), v, fma(float(biases[at / p.w]), sum, acc[i]));
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        if (p.y % 4 == 0) *(device float4 *)(y + g.y * p.y + first) = acc;
        else for (uint i = 0; i < 4 && first + i < p.y; ++i)
            y[g.y * p.y + first + i] = acc[i];
    }
}

// W × Xᵀ。相邻两项沿输入维存储在同一个量化字内，解包后直接装入矩阵寄存器。
template<uint Bits, uint Tiles, typename Coeff>
inline void mm(device const uint *w, device const Coeff *scales, device const Coeff *biases,
               device const float *x, device float *y, uint4 p, uint2 g, uint lane) {
    constexpr uint pack = 32 / Bits;
    uint r = ((lane & 16) >> 2) + ((lane & 4) >> 1) + ((lane & 2) >> 1);
    uint c = ((lane & 8) >> 1) + ((lane & 1) << 1);
    uint base = g.x * 32;
    uint t = g.y * (8 * Tiles);
    simdgroup_float8x8 acc[4][Tiles];
    for (uint j = 0; j < 4; ++j)
        for (uint m = 0; m < Tiles; ++m)
            acc[j][m] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint stride = p.x / p.w;
    for (uint group = 0; group < stride; ++group) {
        float4 scale, bias;
        for (uint j = 0; j < 4; ++j) {
            uint at = (base + j * 8 + r) * stride + group;
            scale[j] = float(scales[at]);
            bias[j] = float(biases[at]);
        }
        for (uint k = group * p.w; k < (group + 1) * p.w; k += 8) {
            simdgroup_float8x8 b[Tiles];
            for (uint m = 0; m < Tiles; ++m) {
                uint row = t + 8 * m;
                if (row + 8 <= p.z) {
                    simdgroup_load(b[m], x + row * p.x + k, p.x, ulong2(0), true);
                } else {
                    for (uint i = 0; i < 2; ++i) {
                        uint id = row + c + i;
                        b[m].thread_elements()[i] = id < p.z ? x[id * p.x + k + r] : 0.0f;
                    }
                }
            }
            for (uint j = 0; j < 4; ++j) {
                uint at = (base + j * 8 + r) * p.x + k + c;
                uint v = w[at / pack] >> ((c % pack) * Bits);
                float2 q = Bits == 4 ? float2(v & 15, (v >> 4) & 15) : float2(v & 255, (v >> 8) & 255);
                float2 weight = fma(q, float2(scale[j]), float2(bias[j]));
                simdgroup_float8x8 a;
                a.thread_elements()[0] = weight.x;
                a.thread_elements()[1] = weight.y;
                for (uint m = 0; m < Tiles; ++m)
                    simdgroup_multiply_accumulate(acc[j][m], a, b[m], acc[j][m]);
            }
        }
    }
    for (uint j = 0; j < 4; ++j) {
        for (uint m = 0; m < Tiles; ++m) {
            uint row = t + m * 8;
            if (row + 8 <= p.z) {
                simdgroup_store(acc[j][m], y + row * p.y + base + j * 8, p.y, ulong2(0), true);
            } else {
                for (uint i = 0; i < 2; ++i) {
                    uint id = row + c + i;
                    if (id < p.z) y[id * p.y + base + j * 8 + r] = acc[j][m].thread_elements()[i];
                }
            }
        }
    }
}
}

template<uint Bits, uint Tiles, typename Coeff>
kernel void affine_linear(device const uint *words [[buffer(0)]],
                          device const Coeff *scales [[buffer(1)]],
                          device const Coeff *biases [[buffer(2)]],
                          device const float *x [[buffer(3)]],
                          device float *y [[buffer(4)]],
                          constant uint4 &p [[buffer(5)]],
                          uint2 g [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    if (Tiles == 0)
        affine::mv<Bits>(words,scales,biases,x,y,p,g,lane,sg);
    else
        affine::mm<Bits,(Tiles > 0 ? Tiles : 1)>(words,scales,biases,x,y,p,g,lane);
}

#define AFFINE_IMPL(NAME, BITS, TILES, COEFF) \
    template [[host_name(NAME)]] kernel void affine_linear<BITS,TILES,COEFF>( \
        device const uint *,device const COEFF *,device const COEFF *,device const float *, \
        device float *,constant uint4 &,uint2,uint,uint);
AFFINE_IMPL("affine4_mv", 4, 0, bfloat)
AFFINE_IMPL("affine8_mv", 8, 0, bfloat)
AFFINE_IMPL("affine4_verify", 4, 1, bfloat)
AFFINE_IMPL("affine8_verify", 8, 1, bfloat)
AFFINE_IMPL("affine4_mv_f16", 4, 0, half)
AFFINE_IMPL("affine8_mv_f16", 8, 0, half)
AFFINE_IMPL("affine4_verify_f16", 4, 1, half)
AFFINE_IMPL("affine8_verify_f16", 8, 1, half)

// 单步与验证复用同一量化字，按固定的 K 分区和相同的求和顺序计算。
// 窄矩阵按输入维分段，宽矩阵的每个 SIMD 组独立完成归约。
template<uint Rows, uint Columns, uint Parts, bool Silu, bool Prepared = false>
inline void short_product(device const uint *words, device const bfloat *scales,
                          device const bfloat *biases, device const float4 *x,
                          device float *out, uint4 shape, uint2 block, uint lane,
                          uint part, threadgroup float *partial, device const float *sums = nullptr) {
    uint col = block.y * Columns;
    uint base = block.x * Rows;
    constexpr bool direct = Parts == 1 && Rows <= 2;
    float acc[Rows][Columns] = {};
    for (uint k = (part * 32 + lane) * 8; k < shape.x; k += 256 * Parts) {
        float4 even[Rows], odd[Rows];
        float total[Rows];
        for (uint row = 0; row < Rows; ++row) {
            uint src = direct ? (base + row) : min(base + row, shape.z - 1);
            uint at = (src * shape.x + k) / 4;
            float4 a = x[at], b = x[at + 1];
            if (Prepared) {
                even[row] = a;
                odd[row] = b;
                total[row] = sums[at / 2];
            } else {
                even[row] = float4(a.xz, b.xz);
                odd[row] = float4(a.yw, b.yw) * (direct ? 1.f / 16 : 1.f);
                total[row] = dot(a + b, float4(1));
            }
        }
        #pragma unroll
        for (uint j = 0; j < Columns; ++j) {
            uint index = (col + j) * shape.x + k;
            uint word = words[index / 8];
            float4 low = float4(as_type<uchar4>(word & 0x0f0f0f0fu));
            uint upper = (direct || Prepared) ? word & 0xf0f0f0f0u : (word >> 4) & 0x0f0f0f0fu;
            float4 high = float4(as_type<uchar4>(upper));
            float scale = float(scales[index / 64]), bias = float(biases[index / 64]);
            for (uint row = 0; row < Rows; ++row) {
                float dot_q = dot(low, even[row]) + dot(high, odd[row]);
                acc[row][j] = fma(scale, dot_q, fma(bias, total[row], acc[row][j]));
            }
        }
    }
    #pragma unroll
    for (uint i = 0; i < Rows * Columns; ++i) {
        float value = simd_sum(acc[i / Columns][i % Columns]);
        if (lane == 0) {
            if (Parts > 1) partial[i * Parts + part] = value;
            else if (base + i / Columns < shape.z) out[(base + i / Columns) * shape.y + col + i % Columns] = value;
        }
    }
    if (Parts > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (part == 0) {
            for (uint i = 0; i < Rows * Columns; ++i) {
                float value = simd_sum(lane < Parts ? partial[i * Parts + lane] : 0.0f);
                if (Silu) {
                    value *= .25f;
                    value *= 1.0f / (1.0f + exp(-value));
                }
                if (lane == 0 && base + i / Columns < shape.z)
                    out[(base + i / Columns) * shape.y + col + i % Columns] = value;
            }
        }
    }
}

// 同一批激活被多个投影复用。高四位保留原位置，对应的输入提前除以 16。
kernel void affine4_prepare(device const float4 *x [[buffer(0)]],
                            device float4 *pairs [[buffer(1)]],
                            device float *sums [[buffer(2)]],
                            uint i [[thread_position_in_grid]]) {
    float4 a = x[i * 2], b = x[i * 2 + 1];
    pairs[2 * i] = float4(a.xz, b.xz);
    pairs[2 * i + 1] = float4(a.yw, b.yw) * (1.f / 16);
    sums[i] = dot(a + b, float4(1));
}

template<uint Rows, uint Columns>
kernel void affine4_prepared(device const uint *words [[buffer(0)]],
                             device const bfloat *scales [[buffer(1)]],
                             device const bfloat *biases [[buffer(2)]],
                             device const float4 *pairs [[buffer(3)]],
                             device const float *sums [[buffer(4)]],
                             device float *out [[buffer(5)]],
                             constant uint4 &shape [[buffer(6)]],
                             uint2 block [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    short_product<Rows, Columns, 1, false, true>(
        words, scales, biases, pairs, out, shape, block.yx, lane, 0, nullptr, sums);
}

#define PREPARED(NAME, M, N) \
    template [[host_name(NAME)]] kernel void affine4_prepared<M,N>( \
        device const uint *,device const bfloat *,device const bfloat *,device const float4 *, \
        device const float *,device float *,constant uint4 &,uint2,uint);
PREPARED("affine4_prepared_three", 3, 4)
PREPARED("affine4_prepared_four", 4, 2)

template<uint Rows, uint Columns, uint Parts>
kernel void affine4_small(device const uint *words [[buffer(0)]],
                          device const bfloat *scales [[buffer(1)]],
                          device const bfloat *biases [[buffer(2)]],
                          device const float4 *x [[buffer(3)]],
                          device float *out [[buffer(4)]],
                          constant uint4 &shape [[buffer(5)]],
                          uint2 block [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint part [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[Parts * Rows * Columns];
    short_product<Rows, Columns, Parts, false>(words, scales, biases, x, out, shape,
                                               block, lane, part, partial);
}

#define SMALL_BATCH(NAME, M, N, PARTS) \
    template [[host_name(NAME)]] kernel void affine4_small<M,N,PARTS>( \
        device const uint *,device const bfloat *,device const bfloat *,device const float4 *, \
        device float *,constant uint4 &,uint2,uint,uint);
SMALL_BATCH("affine4_one", 1, 2, 1)
SMALL_BATCH("affine4_two", 2, 4, 1)
SMALL_BATCH("affine4_three", 3, 4, 1)
SMALL_BATCH("affine4_four", 4, 2, 1)
SMALL_BATCH("affine4_five", 5, 2, 1)
SMALL_BATCH("affine4_one_split", 1, 2, 4)
SMALL_BATCH("affine4_two_split", 2, 2, 4)
SMALL_BATCH("affine4_three_split", 3, 2, 4)
SMALL_BATCH("affine4_four_split", 4, 2, 4)

// 同一批输入的四个投影共用一次调度。宽投影每个 SIMD 组负责一组列，
// GDN 的两个窄门控投影沿 K 分四段，保留单独投影的累加次序。
template<uint Rows, uint Cols, bool Gates>
kernel void affine4_inputs(
    device const uint *w0 [[buffer(0)]], device const bfloat *s0 [[buffer(1)]],
    device const bfloat *b0 [[buffer(2)]], device float *y0 [[buffer(3)]],
    device const uint *w1 [[buffer(4)]], device const bfloat *s1 [[buffer(5)]],
    device const bfloat *b1 [[buffer(6)]], device float *y1 [[buffer(7)]],
    device const uint *w2 [[buffer(8)]], device const bfloat *s2 [[buffer(9)]],
    device const bfloat *b2 [[buffer(10)]], device float *y2 [[buffer(11)]],
    device const uint *w3 [[buffer(12)]], device const bfloat *s3 [[buffer(13)]],
    device const bfloat *b3 [[buffer(14)]], device float *y3 [[buffer(15)]],
    device const float4 *x [[buffer(16)]], device const float4 *pairs [[buffer(17)]],
    device const float *sums [[buffer(18)]], constant uint *dims [[buffer(19)]],
    uint2 block [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    uint n = dims[0], k = dims[1];
    uint end0 = dims[2], end1 = end0 + dims[3], end2 = end1 + dims[4];
    uint split = end1 / (Cols * 4);
    // 五、六行的宽投影分两批各三行，窄投影仍按最多四行一批处理。
    constexpr uint GateRows = Rows < 3 ? Rows : 4;
    threadgroup float partial[GateRows * 2 * 4];
    if (Gates && block.x >= split) {
        bool left = block.x - split < dims[4] / 2;
        uint col = block.x - split - (left ? 0 : dims[4] / 2);
        short_product<GateRows, 2, 4, false>(left ? w2 : w3, left ? s2 : s3, left ? b2 : b3,
            x, left ? y2 : y3, uint4(k, left ? dims[4] : dims[5], n, 64),
            uint2(block.y, col), lane, sg, partial);
        return;
    }
    uint col = (block.x * 4 + sg) * Cols;
    uint part = col < end0 ? 0 : (Gates || col < end1) ? 1 : col < end2 ? 2 : 3;
    uint start = part == 0 ? 0 : part == 1 ? end0 : part == 2 ? end1 : end2;
    auto w = part == 0 ? w0 : part == 1 ? w1 : part == 2 ? w2 : w3;
    auto s = part == 0 ? s0 : part == 1 ? s1 : part == 2 ? s2 : s3;
    auto b = part == 0 ? b0 : part == 1 ? b1 : part == 2 ? b2 : b3;
    auto y = part == 0 ? y0 : part == 1 ? y1 : part == 2 ? y2 : y3;
    short_product<Rows, Cols, 1, false, (Rows >= 3)>(w, s, b, Rows >= 3 ? pairs : x,
        y, uint4(k, dims[2 + part], n, 64), uint2(block.y, (col - start) / Cols), lane, 0,
        nullptr, sums);
}

#define INPUTS_IMPL(NAME, M, N, GATES) \
    template [[host_name(NAME)]] kernel void affine4_inputs<M, N, GATES>( \
        device const uint *, device const bfloat *, device const bfloat *, device float *, \
        device const uint *, device const bfloat *, device const bfloat *, device float *, \
        device const uint *, device const bfloat *, device const bfloat *, device float *, \
        device const uint *, device const bfloat *, device const bfloat *, device float *, \
        device const float4 *, device const float4 *, device const float *, constant uint *, \
        uint2, uint, uint);
INPUTS_IMPL("gdn_inputs_one", 1, 2, true)
INPUTS_IMPL("gdn_inputs_two", 2, 4, true)
INPUTS_IMPL("gdn_inputs_three", 3, 4, true)
INPUTS_IMPL("gdn_inputs_four", 4, 4, true)
INPUTS_IMPL("attn_inputs_one", 1, 2, false)
INPUTS_IMPL("attn_inputs_two", 2, 4, false)
INPUTS_IMPL("attn_inputs_three", 3, 4, false)
INPUTS_IMPL("attn_inputs_four", 4, 4, false)

// 草稿词表按原编号递增排列，每页 512 行。只平移权重的行地址，
// 输出仍连续写入，因而可以沿用现有的 Top-K 内核和归约顺序。
kernel void affine4_draft_pages(device const uint *words [[buffer(0)]],
                                device const bfloat *scales [[buffer(1)]],
                                device const bfloat *biases [[buffer(2)]],
                                device const float4 *x [[buffer(3)]],
                                device float *out [[buffer(4)]],
                                constant uint *params [[buffer(5)]],
                                uint2 block [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint offset = params[2 + (block.y * 2) / 512] * params[0];
    short_product<1, 2, 1, false>(words + offset / 8, scales + offset / 64, biases + offset / 64,
                                  x, out, uint4(params[0], params[1], 1, 64), block, lane, 0, nullptr);
}

inline float2 affine_pair(uint2 pack, uint index) {
    return float2((pack >> (4 * index)) & 15u);
}

inline float2 affine_pair(uint4 pack, uint index) {
    uint2 halves(pack[index / 4], pack[2 + index / 4]);
    return float2((halves >> (8 * (index % 4))) & 255u);
}

// 每次处理完整的 64 元素仿射组。权重和输入按同一顺序重排，
// 一个通道可连续读 16 个值，在寄存器中完成 8 次矩阵乘加。
template<uint Partitions, uint Tiles, typename Pack>
kernel void affine_rows(device const Pack *words [[buffer(0)]],
                         device const bfloat *scales [[buffer(1)]],
                         device const bfloat *biases [[buffer(2)]],
                         device const float4 *x [[buffer(3)]],
                         device float *out [[buffer(4)]],
                         constant uint4 &shape [[buffer(5)]],
                         uint2 block [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint part [[simdgroup_index_in_threadgroup]]) {
    uint r = ((lane & 16) >> 2) + ((lane & 4) >> 1) + ((lane & 2) >> 1);
    uint c = ((lane & 8) >> 1) + ((lane & 1) << 1);
    uint first = block.x * (Tiles * 8) + r;
    uint row = block.y * 8 + c;
    uint groups = shape.x / 64;
    threadgroup float2 partial[Partitions * Tiles * 32];
    simdgroup_float8x8 accum[Tiles];
    for (uint j = 0; j < Tiles; ++j)
        accum[j] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    for (uint g = part; g < groups; g += Partitions) {
        Pack pair[Tiles];
        float scale[Tiles], bias[Tiles];
        #pragma unroll
        for (uint j = 0; j < Tiles; ++j) {
            uint id = (first + 8 * j) * groups + g;
            pair[j] = words[id * 4 + c / 2];
            scale[j] = float(scales[id]);
            bias[j] = float(biases[id]);
        }
        uint index = row * (shape.x / 4) + 16 * g + r * 2;
        float4 a = row < shape.z ? x[index] : float4(0);
        float4 b = row < shape.z ? x[index + 1] : float4(0);
        index += shape.x / 4;
        float4 d = row + 1 < shape.z ? x[index] : float4(0);
        float4 e = row + 1 < shape.z ? x[index + 1] : float4(0);
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            simdgroup_float8x8 in;
            in.thread_elements()[0] = (i < 4 ? a : b)[i % 4];
            in.thread_elements()[1] = (i < 4 ? d : e)[i % 4];
            #pragma unroll
            for (uint j = 0; j < Tiles; ++j) {
                float2 q = affine_pair(pair[j], i);
                float2 f = fma(q, float2(scale[j]), float2(bias[j]));
                simdgroup_float8x8 weight;
                weight.thread_elements()[0] = f.x;
                weight.thread_elements()[1] = f.y;
                simdgroup_multiply_accumulate(accum[j], weight, in, accum[j]);
            }
        }
    }
    if (Partitions > 1) {
        for (uint j = 0; j < Tiles; ++j)
            partial[(part * Tiles + j) * 32 + lane] = float2(accum[j].thread_elements()[0], accum[j].thread_elements()[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (part == 0) {
        for (uint j = 0; j < Tiles; ++j) {
            float2 values(accum[j].thread_elements()[0], accum[j].thread_elements()[1]);
            for (uint s = 1; s < Partitions; ++s)
                values += partial[(s * Tiles + j) * 32 + lane];
            if (row < shape.z) out[row * shape.y + first + 8 * j] = values.x;
            if (row + 1 < shape.z) out[(row + 1) * shape.y + first + 8 * j] = values.y;
        }
    }
}

#define AFFINE_ROWS(NAME, PARTS, TILES, PACK) \
    template [[host_name(NAME)]] kernel void affine_rows<PARTS, TILES, PACK>( \
        device const PACK *,device const bfloat *,device const bfloat *,device const float4 *, \
        device float *,constant uint4 &,uint2,uint,uint);
AFFINE_ROWS("affine4_long", 1, 2, uint2)
AFFINE_ROWS("affine4_short", 2, 2, uint2)
AFFINE_ROWS("affine4_wide_k", 8, 2, uint2)
AFFINE_ROWS("affine4_narrow", 8, 1, uint2)
AFFINE_ROWS("affine8_narrow", 8, 1, uint4)

// 预填充时四路门值共用一次输入读取。短批次分开调度各路，保持 GPU 并行度。
template<uint Columns>
inline void injection(device const uint *words, device const bfloat *scales,
                      device const bfloat *biases, device const float4 *x,
                      device float *out, uint2 shape, uint2 block, uint tid,
                      uint lane, uint sg, threadgroup float *sums) {
    float4 acc[Columns] = {};
    uint col = block.x * Columns;
    for (uint j = tid; j < shape.x / 8; j += 256) {
        uint at = block.y * (shape.x / 4) + j * 2;
        float4 a = x[at], b = x[at+1];
        for (uint c = 0; c < Columns; ++c) {
            uint i = (col + c) * (shape.x / 8) + j;
            uint q = words[i];
            float4 low = float4(as_type<uchar4>(q & 0x0f0f0f0fu));
            float4 high = float4(as_type<uchar4>((q >> 4) & 0x0f0f0f0fu));
            float scale = float(scales[i/8]), bias = float(biases[i/8]);
            acc[c] = fma(fma(low, scale, bias), float4(a.xz,b.xz), acc[c]);
            acc[c] = fma(fma(high, scale, bias), float4(a.yw,b.yw), acc[c]);
        }
    }
    for (uint c = 0; c < Columns; ++c) {
        float value = simd_sum(dot(acc[c], float4(1)));
        if (lane == 0) sums[c * 8 + sg] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < Columns) {
        float value = simd_sum(lane < 8 ? sums[sg * 8 + lane] : 0.0f);
        if (lane == 0) out[block.y * shape.y + col + sg] = value;
    }
}

template<uint Columns>
kernel void affine4_injection(device const uint *words [[buffer(0)]],
                              device const bfloat *scales [[buffer(1)]],
                              device const bfloat *biases [[buffer(2)]],
                              device const float4 *x [[buffer(3)]],
                              device float *out [[buffer(4)]],
                              constant uint4 &shape [[buffer(5)]],
                              uint2 block [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[Columns * 8];
    injection<Columns>(words, scales, biases, x, out, shape.xy, block, tid, lane, sg, sums);
}

#define INJECTION(NAME, C) \
    template [[host_name(NAME)]] kernel void affine4_injection<C>( \
        device const uint *, device const bfloat *, device const bfloat *, device const float4 *, \
        device float *, constant uint4 &, uint2, uint, uint, uint);
INJECTION("affine4_injection", 1)
INJECTION("affine4_injection_four", 4)

// 一个网格同时计算带 SiLU 的低秩投影和四路注入门。两者读取同一份归一化输入。
template<uint Rows, uint Columns>
kernel void hc_low(device const uint *words [[buffer(0)]],
                   device const bfloat *scales [[buffer(1)]],
                   device const bfloat *biases [[buffer(2)]],
                   device const float4 *x [[buffer(3)]],
                   device float *low [[buffer(4)]],
                   device const uint *gate [[buffer(5)]],
                   device const bfloat *gate_scale [[buffer(6)]],
                   device const bfloat *gate_bias [[buffer(7)]],
                   device float *gains [[buffer(8)]],
                   constant uint2 &params [[buffer(9)]],
                   uint task [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[8 * Rows * Columns];
    if (task >= params.y) {
        uint id = task - params.y;
        injection<1>(gate, gate_scale, gate_bias, x, gains, uint2(8192, 4),
                     uint2(id % 4, id / 4), tid, lane, sg, partial);
    } else {
        constexpr uint groups = 256 / (2 * Columns);
        uint2 block(task / groups, task % groups * 2 + sg / 4);
        short_product<Rows, Columns, 4, true>(words, scales, biases, x, low,
            uint4(8192, 256, params.x, 64), block, lane, sg % 4,
            partial + sg / 4 * Rows * Columns * 4);
    }
}

#define HC_LOW(NAME, M, N) \
    template [[host_name(NAME)]] kernel void hc_low<M,N>(device const uint *, \
        device const bfloat *, device const bfloat *, device const float4 *, device float *, \
        device const uint *, device const bfloat *, device const bfloat *, device float *, \
        constant uint2 &, uint, uint, uint, uint);
HC_LOW("hc_low_one", 1, 1)
HC_LOW("hc_low_two", 2, 2)
HC_LOW("hc_low_three", 3, 4)

// 每个线程组展开 32×32 个原始权重，组内每个 SIMD 组负责 16 个输入行。
// 行尾加 4 个元素，避免转置装载时各行访问同一组共享存储单元。
template<uint Bits, uint Groups, typename Coeff>
[[max_total_threads_per_threadgroup(Groups * 32)]]
kernel void affine_mm(device const uint *words [[buffer(0)]],
                      device const Coeff *scales [[buffer(1)]],
                      device const Coeff *biases [[buffer(2)]],
                      device const float *x [[buffer(3)]],
                      device float *out [[buffer(4)]],
                      constant uint *shape [[buffer(5)]],
                      uint2 block [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint pitch = 36;
    threadgroup float weights[32 * pitch];
    uint n = block.x * 32;
    uint m = (block.y * Groups + sg) * 16;
    uint cols = shape[0], inputs = shape[1], group = shape[2];
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    for (uint base = 0; base < inputs; base += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint id = tid; id < 128; id += 32 * Groups) {
            uint row = id / 4, col = id % 4 * 8;
            uint at = (n + row) * inputs + base + col;
            float scale = float(scales[at / group]), bias = float(biases[at / group]);
            float4 lo, hi;
            if (Bits == 4) {
                uint word = words[at / 8];
                uint4 shifts = uint4(0, 4, 8, 12);
                lo = float4((uint4(word) >> shifts) & 15u);
                hi = float4((uint4(word >> 16) >> shifts) & 15u);
            } else {
                lo = float4(as_type<uchar4>(words[at / 4]));
                hi = float4(as_type<uchar4>(words[at / 4 + 1]));
            }
            threadgroup float4 *dst = (threadgroup float4 *)(weights + row * pitch + col);
            dst[0] = fma(lo, scale, bias);
            dst[1] = fma(hi, scale, bias);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k = 0; k < 32; k += 8) {
            simdgroup_float8x8 a[2];
            for (uint i = 0; i < 2; ++i)
                simdgroup_load(a[i], x + (m + 8 * i) * inputs + base + k, inputs);
            for (uint j = 0; j < 4; ++j) {
                simdgroup_float8x8 b;
                simdgroup_load(b, weights + 8 * j * pitch + k, pitch, ulong2(0), true);
                for (uint i = 0; i < 2; ++i)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b, acc[i][j]);
            }
        }
    }
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], out + (m + 8 * i) * cols + n + j * 8, cols);
}

#define AFFINE_MM(NAME, BITS, GROUPS, COEFF) \
    template [[host_name(NAME)]] kernel void affine_mm<BITS, GROUPS, COEFF>( \
        device const uint *,device const COEFF *,device const COEFF *,device const float *, \
        device float *,constant uint *,uint2,uint,uint);
AFFINE_MM("affine4_mm64", 4, 4, bfloat)
AFFINE_MM("affine4_mm32", 4, 2, bfloat)
AFFINE_MM("affine8_mm64", 8, 4, bfloat)
AFFINE_MM("affine8_mm32", 8, 2, bfloat)
AFFINE_MM("affine4_mm64_f16", 4, 4, half)
AFFINE_MM("affine4_mm32_f16", 4, 2, half)
AFFINE_MM("affine8_mm64_f16", 8, 4, half)
AFFINE_MM("affine8_mm32_f16", 8, 2, half)
