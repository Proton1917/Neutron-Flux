#pragma once
#include "linear.cuh"
#include <cub/block/block_scan.cuh>

namespace flux {
__global__ void top_experts(const float *logits, u32 *ids, float *weights, int n) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= n)
        return;
    int lane = threadIdx.x & 31;
    const float *src = logits + row * 256;
    float vals[8];
    float cur_v = -INFINITY;
    u32 cur_id = UINT32_MAX;
    int cur_j = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int id = j * 32 + lane;
        float v = src[id];
        vals[j] = v;
        if (v > cur_v || (v == cur_v && u32(id) < cur_id)) {
            cur_v = v;
            cur_id = u32(id);
            cur_j = j;
        }
    }
    float peak = 0.f, denom = 0.f;
    float probs[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float best_v = warp_max(cur_v);
        u32 best_id = __reduce_min_sync(0xffffffff, cur_v == best_v ? cur_id : UINT32_MAX);
        if (k == 0)
            peak = best_v;
        if (!lane)
            ids[row * 8 + k] = best_id;
        probs[k] = expf(best_v - peak);
        denom += probs[k];
        if (cur_id == best_id) {
            vals[cur_j] = -INFINITY;
            cur_v = -INFINITY;
            cur_id = UINT32_MAX;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int id = j * 32 + lane;
                float v = vals[j];
                if (v > cur_v || (v == cur_v && u32(id) < cur_id)) {
                    cur_v = v;
                    cur_id = u32(id);
                    cur_j = j;
                }
            }
        }
    }
    if (lane < 8)
        weights[row * 8 + lane] = probs[lane] / denom;
}

__global__ void expert_router(Matrix router, Matrix shared, const float *x, float *logits,
                              float *weights) {
    int row = blockIdx.y;
    const float *input = x + blockIdx.x * Hidden;
    if (row < 256) {
        float y =
            router.bits == 16 ? dot<16, true>(router, row, input) : dot<8, true>(router, row, input);
        if (threadIdx.x == 0)
            logits[blockIdx.x * 256 + row] = y;
    } else {
        float y = dot<8, true>(shared, 0, input);
        if (threadIdx.x == 0)
            weights[blockIdx.x] = y;
    }
}

struct ExpertTile {
    int expert, offset, count;
};
struct Groups {
    u32 *sizes;
    u32 *slots;
    ExpertTile *tiles;
    u32 *length;
};

__global__ void gather_slots(const u32 *ids, int n, Groups groups) {
    int slot = blockIdx.x * 256 + threadIdx.x;
    if (slot >= n * 8)
        return;
    int e = ids[slot];
    u32 index = atomicAdd(groups.sizes + e, 1u);
    groups.slots[e * n + index] = slot;
}

template <int TileTok> __global__ void make_tiles(int n, Groups groups) {
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage tmp;
    int e = threadIdx.x;
    int count = groups.sizes[e], first;
    int tiles = (count + TileTok - 1) / TileTok;
    Scan(tmp).ExclusiveSum(tiles, first);
    for (int j = 0; j < tiles; ++j)
        groups.tiles[first + j] = {e, e * n + j * TileTok, min(count - TileTok * j, TileTok)};
    if (e == 255)
        *groups.length = first + tiles;
}

__global__ void group_small_experts(const u32 *ids, int n, Groups groups) {
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage tmp;
    __shared__ u32 s_ids[DraftWidth * 8];
    int t = threadIdx.x;
    int total = n * 8;
    if (t < total)
        s_ids[t] = ids[t];
    __syncthreads();
    uint64_t mask = 0;
    for (int s = 0; s < total; ++s) {
        if (s_ids[s] == u32(t))
            mask |= 1ULL << s;
    }
    int count = __popcll(mask);
    int tile_idx = 0;
    Scan(tmp).ExclusiveSum(count > 0 ? 1 : 0, tile_idx);
    if (count > 0) {
        int off = tile_idx * DraftWidth;
        int idx = 0;
        while (mask) {
            int s = __ffsll(mask) - 1;
            groups.slots[off + idx++] = u32(s);
            mask &= mask - 1;
        }
        groups.tiles[tile_idx] = {t, off, count};
    }
    if (t == 255)
        *groups.length = tile_idx + (count > 0 ? 1 : 0);
}

// 8-bit G64 Split-K m16n8k16（Splits=8, Warps=4 每 warp 恰好 1 组无循环，1.54us）。
template <int Splits, int Warps>
__global__ void router_shared_splitk(Matrix router, Matrix shared_gate, const uint4 * __restrict__ xp,
                                     const float4 * __restrict__ gsum, float * __restrict__ partial,
                                     int n) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile = blockIdx.x;
    int split = blockIdx.y;
    constexpr int k_groups = Hidden >> 6; // 32
    constexpr int g_per = k_groups / Splits;
    int g0 = split * g_per;
    int g1 = g0 + g_per;
    bool is_shared = tile == 16;
    const Matrix &m = is_shared ? shared_gate : router;
    int tile_m = is_shared ? 0 : tile;
    const uint4 *w_tile = m.pw + size_t(tile_m) * k_groups * 64;
    const uint2 *sb_tile = m.psb + size_t(tile_m) * k_groups * 8;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    pdl_wait();
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    for (int g = g0 + warp; g < g1; g += Warps) {
        k16_group_accum<8>(w_tile, sb_tile, xp, gsum, g, lane, gid, c0, c1, n, d);
    }
    if constexpr (Warps > 1) {
        __shared__ float smem[Warps][32][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            smem[warp][lane][i] = d[i];
        __syncthreads();
        if (warp != 0)
            return;
#pragma unroll
        for (int w = 1; w < Warps; ++w)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                d[i] += smem[w][lane][i];
    }
    float *dst = partial + size_t(split) * n * 260;
    if (is_shared) {
        if (gid == 0) {
            if (c0 < n)
                dst[c0 * 260 + 256] = d[0];
            if (c1 < n)
                dst[c1 * 260 + 256] = d[1];
        }
    } else {
        int r_lo = tile * 16 + gid, r_hi = r_lo + 8;
        if (c0 < n) {
            dst[c0 * 260 + r_lo] = d[0];
            dst[c0 * 260 + r_hi] = d[2];
        }
        if (c1 < n) {
            dst[c1 * 260 + r_lo] = d[1];
            dst[c1 * 260 + r_hi] = d[3];
        }
    }
    pdl_signal();
}

// 单块零栈帧融合：归约路由 Split-K + 共享专家门控 + Top-8 Softmax + 64-bit 掩码专家去重分片。
template <int Splits>
__global__ void top_experts_group_splitk(const float * __restrict__ partial, u32 * __restrict__ ids,
                                         float * __restrict__ weights, float * __restrict__ gate_weight,
                                         Groups groups, int n) {
    pdl_wait();
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage tmp;
    __shared__ u32 s_ids[DraftWidth * 8];
    __shared__ float s_probs[DraftWidth][8];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (warp < n) {
        float vals[8];
        float cur_v = -INFINITY;
        u32 cur_id = UINT32_MAX;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int id = j * 32 + lane;
            float v = 0.f;
#pragma unroll
            for (int sp = 0; sp < Splits; ++sp)
                v += partial[(sp * n + warp) * 260 + id];
            vals[j] = v;
            if (v > cur_v || (v == cur_v && u32(id) < cur_id)) {
                cur_v = v;
                cur_id = u32(id);
            }
        }
        float peak = 0.f, denom = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float best_v = warp_max(cur_v);
            u32 best_id = __reduce_min_sync(0xffffffff, cur_v == best_v ? cur_id : UINT32_MAX);
            if (k == 0)
                peak = best_v;
            float p = expf(best_v - peak);
            denom += p;
            if (!lane) {
                ids[warp * 8 + k] = best_id;
                s_ids[warp * 8 + k] = best_id;
                s_probs[warp][k] = p;
            }
            if (cur_id == best_id) {
                cur_v = -INFINITY;
                cur_id = UINT32_MAX;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    u32 id = u32(j * 32 + lane);
                    if (id == best_id)
                        vals[j] = -INFINITY;
                    float v = vals[j];
                    if (v > cur_v || (v == cur_v && id < cur_id)) {
                        cur_v = v;
                        cur_id = id;
                    }
                }
            }
        }
        if (lane < 8)
            weights[warp * 8 + lane] = s_probs[warp][lane] / denom;
    }
    if (warp == 0 && lane < n) {
        float g = 0.f;
#pragma unroll
        for (int sp = 0; sp < Splits; ++sp)
            g += partial[(sp * n + lane) * 260 + 256];
        gate_weight[lane] = g;
    }
    if (n <= 1)
        return;
    __syncthreads();
    int t = threadIdx.x;
    int total = n * 8;
    uint64_t mask = 0;
    for (int s = 0; s < total; ++s) {
        if (s_ids[s] == u32(t))
            mask |= 1ULL << s;
    }
    int count = __popcll(mask);
    int tile_idx = 0;
    Scan(tmp).ExclusiveSum(count > 0 ? 1 : 0, tile_idx);
    if (count > 0) {
        int off = tile_idx * DraftWidth;
        int idx = 0;
        while (mask) {
            int s = __ffsll(mask) - 1;
            groups.slots[off + idx++] = u32(s);
            mask &= mask - 1;
        }
        groups.tiles[tile_idx] = {t, off, count};
    }
    if (t == 255)
        *groups.length = tile_idx + (count > 0 ? 1 : 0);
    pdl_signal();
}

// 短批次（1 <= n <= 8）专家 Gate+Up：Warps=8 饱和 SM，使用预打包的双段 FP16 m16n8k16。
template <int Warps, bool WithShared>
__global__ void moe_up_k16(Matrix gate, Matrix up, Matrix gate_s, Matrix up_s,
                           const uint4 * __restrict__ xp, const float4 * __restrict__ gsum,
                           const u32 * __restrict__ ids, Groups groups, float * __restrict__ inner,
                           float * __restrict__ shared, int n) {
    pdl_wait();
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    constexpr int k_groups = Hidden >> 6; // 32

    bool is_shared = WithShared && (blockIdx.y == u32(n * 8));
    if (!is_shared && n > 1 && blockIdx.y >= *groups.length)
        return;

    __shared__ u32 s_slots[DraftWidth];
    int cnt;
    const uint4 *gw_tile, *uw_tile;
    const uint2 *gsb_tile, *usb_tile;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    int tok_gid, tok_c0, tok_c1;
    u32 single_slot = 0;

    if (is_shared) {
        cnt = n;
        size_t base_tile = size_t(tile_m) * k_groups;
        gw_tile = gate_s.pw + base_tile * 32;
        gsb_tile = gate_s.psb + base_tile * 8;
        uw_tile = up_s.pw + base_tile * 32;
        usb_tile = up_s.psb + base_tile * 8;
        tok_gid = gid < cnt ? gid : -1;
        tok_c0 = c0 < cnt ? c0 : -1;
        tok_c1 = c1 < cnt ? c1 : -1;
    } else if (n == 1) {
        cnt = 1;
        single_slot = blockIdx.y;
        u32 expert = ids[single_slot];
        size_t base_tile = (size_t(expert) * 32 + tile_m) * k_groups;
        gw_tile = gate.pw + base_tile * 32;
        gsb_tile = gate.psb + base_tile * 8;
        uw_tile = up.pw + base_tile * 32;
        usb_tile = up.psb + base_tile * 8;
        tok_gid = gid == 0 ? 0 : -1;
        tok_c0 = c0 == 0 ? 0 : -1;
        tok_c1 = -1;
    } else {
        ExpertTile t = groups.tiles[blockIdx.y];
        cnt = t.count;
        if (threadIdx.x < cnt)
            s_slots[threadIdx.x] = groups.slots[t.offset + threadIdx.x];
        __syncthreads();
        size_t base_tile = (size_t(t.expert) * 32 + tile_m) * k_groups;
        gw_tile = gate.pw + base_tile * 32;
        gsb_tile = gate.psb + base_tile * 8;
        uw_tile = up.pw + base_tile * 32;
        usb_tile = up.psb + base_tile * 8;
        tok_gid = gid < cnt ? int(s_slots[gid] >> 3) : -1;
        tok_c0 = c0 < cnt ? int(s_slots[c0] >> 3) : -1;
        tok_c1 = c1 < cnt ? int(s_slots[c1] >> 3) : -1;
    }

    float dg[4] = {0.f, 0.f, 0.f, 0.f};
    float du[4] = {0.f, 0.f, 0.f, 0.f};
    int x_lane_off = tok_gid >= 0 ? (tok_gid * 4 + tid4) : 0;

    for (int g = warp; g < k_groups; g += Warps) {
        uint4 gw = __ldg(gw_tile + g * 32 + lane);
        uint2 gsb = __ldg(gsb_tile + g * 8 + gid);
        uint4 uw = __ldg(uw_tile + g * 32 + lane);
        uint2 usb = __ldg(usb_tile + g * 8 + gid);
        float2 gl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gsb.x));
        float2 gh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gsb.y));
        float2 ul = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&usb.x));
        float2 uh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&usb.y));
        const uint4 *xg = xp + g * 128 + x_lane_off;

        float qg[4] = {0.f, 0.f, 0.f, 0.f};
        float qu[4] = {0.f, 0.f, 0.f, 0.f};
        auto step = [&](u32 gwl, u32 gwh, u32 uwl, u32 uwh, int s0, int s1, int s_off) {
            uint4 xb = tok_gid >= 0 ? __ldg(xg + s_off) : make_uint4(0, 0, 0, 0);
            u32 bhi[2] = {xb.x, xb.y}, blo[2] = {xb.z, xb.w};
            u32 ag[4] = {decode4_f16(gwl, s0), decode4_f16(gwh, s0), decode4_f16(gwl, s1),
                         decode4_f16(gwh, s1)};
            u32 au[4] = {decode4_f16(uwl, s0), decode4_f16(uwh, s0), decode4_f16(uwl, s1),
                         decode4_f16(uwh, s1)};
            mma_m16n8k16_f16(qg, ag, bhi, qg);
            mma_m16n8k16_f16(qg, ag, blo, qg);
            mma_m16n8k16_f16(qu, au, bhi, qu);
            mma_m16n8k16_f16(qu, au, blo, qu);
        };
        step(gw.x, gw.z, uw.x, uw.z, 0, 4, 0);
        step(gw.x, gw.z, uw.x, uw.z, 8, 12, 32);
        step(gw.y, gw.w, uw.y, uw.w, 0, 4, 64);
        step(gw.y, gw.w, uw.y, uw.w, 8, 12, 96);

        float sx0 = 0.f, sx1 = 0.f;
        if (tok_c0 >= 0) {
            float4 s0 = __ldg(gsum + g * 8 + tok_c0);
            sx0 = (s0.x + s0.y) + (s0.z + s0.w);
        }
        if (tok_c1 >= 0) {
            float4 s1 = __ldg(gsum + g * 8 + tok_c1);
            sx1 = (s1.x + s1.y) + (s1.z + s1.w);
        }
        float gl_x = gl.x * F16InvPackScale, gh_x = gh.x * F16InvPackScale;
        float ul_x = ul.x * F16InvPackScale, uh_x = uh.x * F16InvPackScale;
        dg[0] = fmaf(gl_x, qg[0], fmaf(gl.y, sx0, dg[0]));
        dg[1] = fmaf(gl_x, qg[1], fmaf(gl.y, sx1, dg[1]));
        dg[2] = fmaf(gh_x, qg[2], fmaf(gh.y, sx0, dg[2]));
        dg[3] = fmaf(gh_x, qg[3], fmaf(gh.y, sx1, dg[3]));
        du[0] = fmaf(ul_x, qu[0], fmaf(ul.y, sx0, du[0]));
        du[1] = fmaf(ul_x, qu[1], fmaf(ul.y, sx1, du[1]));
        du[2] = fmaf(uh_x, qu[2], fmaf(uh.y, sx0, du[2]));
        du[3] = fmaf(uh_x, qu[3], fmaf(uh.y, sx1, du[3]));
    }
    if constexpr (Warps > 1) {
        __shared__ float smem[Warps][32][8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            smem[warp][lane][i] = dg[i];
            smem[warp][lane][i + 4] = du[i];
        }
        __syncthreads();
        if (warp != 0)
            return;
#pragma unroll
        for (int w = 1; w < Warps; ++w)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dg[i] += smem[w][lane][i];
                du[i] += smem[w][lane][i + 4];
            }
    }
    int r_lo = tile_m * 16 + gid, r_hi = r_lo + 8;
    if (is_shared) {
        if (c0 < cnt) {
            shared[c0 * 512 + r_lo] = silu(dg[0]) * du[0];
            shared[c0 * 512 + r_hi] = silu(dg[2]) * du[2];
        }
        if (c1 < cnt) {
            shared[c1 * 512 + r_lo] = silu(dg[1]) * du[1];
            shared[c1 * 512 + r_hi] = silu(dg[3]) * du[3];
        }
    } else if (n == 1) {
        if (c0 == 0) {
            inner[single_slot * 512 + r_lo] = silu(dg[0]) * du[0];
            inner[single_slot * 512 + r_hi] = silu(dg[2]) * du[2];
        }
    } else {
        if (c0 < cnt) {
            u32 s0 = s_slots[c0];
            inner[s0 * 512 + r_lo] = silu(dg[0]) * du[0];
            inner[s0 * 512 + r_hi] = silu(dg[2]) * du[2];
        }
        if (c1 < cnt) {
            u32 s1 = s_slots[c1];
            inner[s1 * 512 + r_lo] = silu(dg[1]) * du[1];
            inner[s1 * 512 + r_hi] = silu(dg[3]) * du[3];
        }
    }
    pdl_signal();
}

// 长预填充 / 高并发（n > 8）专家 Gate+Up：低寄存器零溢出 MT=1(8-tok) / MT=2(16-tok) 专家块，支持 1-pass / 2-pass FP16 MMA。
template <int Warps, int MT, bool FastF16 = false>
__global__ void moe_up_prefill_k16(Matrix gate, Matrix up, const uint4 * __restrict__ xp,
                                   const float4 * __restrict__ gsum, Groups groups,
                                   float * __restrict__ inner) {
    if (blockIdx.y >= *groups.length)
        return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    constexpr int k_groups = Hidden >> 6;
    constexpr int TileTok = MT * 8;

    __shared__ u32 s_slots[TileTok];
    ExpertTile t = groups.tiles[blockIdx.y];
    int cnt = t.count;
    if (threadIdx.x < cnt)
        s_slots[threadIdx.x] = groups.slots[t.offset + threadIdx.x];
    __syncthreads();

    int mt_cnt = (cnt + 7) >> 3;
    size_t base_tile = (size_t(t.expert) * 32 + tile_m) * k_groups;
    const uint4 *gw_tile = gate.pw + base_tile * 32;
    const uint2 *gsb_tile = gate.psb + base_tile * 8;
    const uint4 *uw_tile = up.pw + base_tile * 32;
    const uint2 *usb_tile = up.psb + base_tile * 8;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;

    int tok_gid[MT], tok_c0[MT], tok_c1[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int i_g = mt * 8 + gid, i_0 = mt * 8 + c0, i_1 = mt * 8 + c1;
        tok_gid[mt] = i_g < cnt ? int(s_slots[i_g] >> 3) : -1;
        tok_c0[mt] = i_0 < cnt ? int(s_slots[i_0] >> 3) : -1;
        tok_c1[mt] = i_1 < cnt ? int(s_slots[i_1] >> 3) : -1;
    }

    float dg[MT][4], du[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        dg[mt][0] = dg[mt][1] = dg[mt][2] = dg[mt][3] = du[mt][0] = du[mt][1] = du[mt][2] = du[mt][3] = 0.f;

    for (int g = warp; g < k_groups; g += Warps) {
        uint4 gw = __ldg(gw_tile + g * 32 + lane);
        uint2 gsb = __ldg(gsb_tile + g * 8 + gid);
        uint4 uw = __ldg(uw_tile + g * 32 + lane);
        uint2 usb = __ldg(usb_tile + g * 8 + gid);
        float2 gl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gsb.x));
        float2 gh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gsb.y));
        float2 ul = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&usb.x));
        float2 uh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&usb.y));

        float qg[MT][4], qu[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            qg[mt][0] = qg[mt][1] = qg[mt][2] = qg[mt][3] = qu[mt][0] = qu[mt][1] = qu[mt][2] = qu[mt][3] =
                0.f;

        auto step = [&](u32 gwl, u32 gwh, u32 uwl, u32 uwh, int s0, int s1, int sub) {
            u32 ag[4] = {decode4_f16(gwl, s0), decode4_f16(gwh, s0), decode4_f16(gwl, s1),
                         decode4_f16(gwh, s1)};
            u32 au[4] = {decode4_f16(uwl, s0), decode4_f16(uwh, s0), decode4_f16(uwl, s1),
                         decode4_f16(uwh, s1)};
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                if (mt < mt_cnt) {
                    int tg = tok_gid[mt];
                    uint4 xb = make_uint4(0, 0, 0, 0);
                    if (tg >= 0) {
                        size_t blk = size_t(tg >> 3) * k_groups + g;
                        xb = __ldg(xp + (blk * 4 + sub) * 32 + (tg & 7) * 4 + tid4);
                    }
                    u32 bhi[2] = {xb.x, xb.y};
                    mma_m16n8k16_f16(qg[mt], ag, bhi, qg[mt]);
                    mma_m16n8k16_f16(qu[mt], au, bhi, qu[mt]);
                    if constexpr (!FastF16) {
                        u32 blo[2] = {xb.z, xb.w};
                        mma_m16n8k16_f16(qg[mt], ag, blo, qg[mt]);
                        mma_m16n8k16_f16(qu[mt], au, blo, qu[mt]);
                    }
                }
            }
        };
        step(gw.x, gw.z, uw.x, uw.z, 0, 4, 0);
        step(gw.x, gw.z, uw.x, uw.z, 8, 12, 1);
        step(gw.y, gw.w, uw.y, uw.w, 0, 4, 2);
        step(gw.y, gw.w, uw.y, uw.w, 8, 12, 3);

        float gl_x = gl.x * F16InvPackScale, gh_x = gh.x * F16InvPackScale;
        float ul_x = ul.x * F16InvPackScale, uh_x = uh.x * F16InvPackScale;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if (mt < mt_cnt) {
                float sx0 = 0.f, sx1 = 0.f;
                if (tok_c0[mt] >= 0) {
                    size_t b0 = size_t(tok_c0[mt] >> 3) * k_groups + g;
                    float4 s0 = __ldg(gsum + b0 * 8 + (tok_c0[mt] & 7));
                    sx0 = (s0.x + s0.y) + (s0.z + s0.w);
                }
                if (tok_c1[mt] >= 0) {
                    size_t b1 = size_t(tok_c1[mt] >> 3) * k_groups + g;
                    float4 s1 = __ldg(gsum + b1 * 8 + (tok_c1[mt] & 7));
                    sx1 = (s1.x + s1.y) + (s1.z + s1.w);
                }
                dg[mt][0] = fmaf(gl_x, qg[mt][0], fmaf(gl.y, sx0, dg[mt][0]));
                dg[mt][1] = fmaf(gl_x, qg[mt][1], fmaf(gl.y, sx1, dg[mt][1]));
                dg[mt][2] = fmaf(gh_x, qg[mt][2], fmaf(gh.y, sx0, dg[mt][2]));
                dg[mt][3] = fmaf(gh_x, qg[mt][3], fmaf(gh.y, sx1, dg[mt][3]));
                du[mt][0] = fmaf(ul_x, qu[mt][0], fmaf(ul.y, sx0, du[mt][0]));
                du[mt][1] = fmaf(ul_x, qu[mt][1], fmaf(ul.y, sx1, du[mt][1]));
                du[mt][2] = fmaf(uh_x, qu[mt][2], fmaf(uh.y, sx0, du[mt][2]));
                du[mt][3] = fmaf(uh_x, qu[mt][3], fmaf(uh.y, sx1, du[mt][3]));
            }
        }
    }
    __shared__ float smem[Warps][32][8];
    int r_lo = tile_m * 16 + gid, r_hi = r_lo + 8;
    for (int mt = 0; mt < mt_cnt; ++mt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            smem[warp][lane][i] = dg[mt][i];
            smem[warp][lane][i + 4] = du[mt][i];
        }
        __syncthreads();
        if (warp == 0) {
            float fg[4] = {dg[mt][0], dg[mt][1], dg[mt][2], dg[mt][3]};
            float fu[4] = {du[mt][0], du[mt][1], du[mt][2], du[mt][3]};
#pragma unroll
            for (int w = 1; w < Warps; ++w)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    fg[i] += smem[w][lane][i];
                    fu[i] += smem[w][lane][i + 4];
                }
            int i0 = mt * 8 + c0, i1 = mt * 8 + c1;
            if (i0 < cnt) {
                u32 s0 = s_slots[i0];
                inner[size_t(s0) * 512 + r_lo] = silu(fg[0]) * fu[0];
                inner[size_t(s0) * 512 + r_hi] = silu(fg[2]) * fu[2];
            }
            if (i1 < cnt) {
                u32 s1 = s_slots[i1];
                inner[size_t(s1) * 512 + r_lo] = silu(fg[1]) * fu[1];
                inner[size_t(s1) * 512 + r_hi] = silu(fg[3]) * fu[3];
            }
        }
        if (mt + 1 < mt_cnt)
            __syncthreads();
    }
}

// 长预填充 / 高并发（n > 8）专家 Down：即用即解零寄存器溢出 + MT=1(8-tok)/MT=2(16-tok) + 动态缩放 FP16 MMA。
template <int Warps, int MT, bool FastF16 = false>
__global__ void moe_down_prefill_k16(Matrix down, const float * __restrict__ inner, Groups groups,
                                     float * __restrict__ out) {
    if (blockIdx.y >= *groups.length)
        return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    constexpr int k_groups = 512 >> 6; // 8
    constexpr int TileTok = MT * 8;

    __shared__ u32 s_slots[TileTok];
    ExpertTile t = groups.tiles[blockIdx.y];
    int cnt = t.count;
    if (threadIdx.x < cnt)
        s_slots[threadIdx.x] = groups.slots[t.offset + threadIdx.x];
    __syncthreads();

    int mt_cnt = (cnt + 7) >> 3;
    size_t base_tile = (size_t(t.expert) * 128 + tile_m) * k_groups;
    const uint4 *w_tile = down.pw + base_tile * 32;
    const uint2 *sb_tile = down.psb + base_tile * 8;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;

    float d[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.f;

    for (int g = warp; g < k_groups; g += Warps) {
        uint4 wq = __ldg(w_tile + g * 32 + lane);
        uint2 sb = __ldg(sb_tile + g * 8 + gid);
        float2 lo_sb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb.x));
        float2 hi_sb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb.y));

        for (int mt = 0; mt < mt_cnt; ++mt) {
            int i_g = mt * 8 + gid;
            const float *xk = i_g < cnt ? (inner + size_t(s_slots[i_g]) * 512 + (g << 6)) : nullptr;
            float2 xv0[4], xv1[4];
            float xsum_lane = 0.f, am = 0.f;
            if (xk) {
#pragma unroll
                for (int st = 0; st < 4; ++st) {
                    xv0[st] = *reinterpret_cast<const float2 *>(xk + st * 16 + tid4 * 2);
                    xv1[st] = *reinterpret_cast<const float2 *>(xk + st * 16 + 8 + tid4 * 2);
                    xsum_lane += (xv0[st].x + xv0[st].y) + (xv1[st].x + xv1[st].y);
                    am = fmaxf(am, fmaxf(fmaxf(fabsf(xv0[st].x), fabsf(xv0[st].y)),
                                         fmaxf(fabsf(xv1[st].x), fabsf(xv1[st].y))));
                }
            }
            am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 2));
            float x_scale = am > 256.f ? (am * (1.f / 16384.f)) : F16InvPackScale;
            float inv = am > 256.f ? (1.f / x_scale) : F16PackScale;
            float qd[4] = {0.f, 0.f, 0.f, 0.f};
            auto run_st = [&](u32 wl, u32 wh, int s0, int s1, int st) {
                u32 a[4] = {decode4_f16(wl, s0), decode4_f16(wh, s0), decode4_f16(wl, s1),
                            decode4_f16(wh, s1)};
                if constexpr (FastF16) {
                    u32 bhi[2] = {0, 0};
                    if (xk) {
                        __half2 h0 = __float22half2_rn(make_float2(xv0[st].x * inv, xv0[st].y * inv));
                        __half2 h1 = __float22half2_rn(make_float2(xv1[st].x * inv, xv1[st].y * inv));
                        bhi[0] = *reinterpret_cast<const u32 *>(&h0);
                        bhi[1] = *reinterpret_cast<const u32 *>(&h1);
                    }
                    mma_m16n8k16_f16(qd, a, bhi, qd);
                } else {
                    u32 bhi[2] = {0, 0}, blo[2] = {0, 0};
                    if (xk) {
                        uint4 xb = split_f16_pair_raw(make_float2(xv0[st].x * inv, xv0[st].y * inv),
                                                      make_float2(xv1[st].x * inv, xv1[st].y * inv));
                        bhi[0] = xb.x;
                        bhi[1] = xb.y;
                        blo[0] = xb.z;
                        blo[1] = xb.w;
                    }
                    mma_m16n8k16_f16(qd, a, bhi, qd);
                    mma_m16n8k16_f16(qd, a, blo, qd);
                }
            };
            run_st(wq.x, wq.z, 0, 4, 0);
            run_st(wq.x, wq.z, 8, 12, 1);
            run_st(wq.y, wq.w, 0, 4, 2);
            run_st(wq.y, wq.w, 8, 12, 3);
            xsum_lane += __shfl_xor_sync(0xffffffff, xsum_lane, 1);
            xsum_lane += __shfl_xor_sync(0xffffffff, xsum_lane, 2);
            float sx0 = __shfl_sync(0xffffffff, xsum_lane, c0 * 4);
            float sx1 = __shfl_sync(0xffffffff, xsum_lane, c1 * 4);
            float sc0 = __shfl_sync(0xffffffff, x_scale, c0 * 4);
            float sc1 = __shfl_sync(0xffffffff, x_scale, c1 * 4);
            d[mt][0] = fmaf(lo_sb.x * sc0, qd[0], fmaf(lo_sb.y, sx0, d[mt][0]));
            d[mt][1] = fmaf(lo_sb.x * sc1, qd[1], fmaf(lo_sb.y, sx1, d[mt][1]));
            d[mt][2] = fmaf(hi_sb.x * sc0, qd[2], fmaf(hi_sb.y, sx0, d[mt][2]));
            d[mt][3] = fmaf(hi_sb.x * sc1, qd[3], fmaf(hi_sb.y, sx1, d[mt][3]));
        }
    }
    __shared__ float smem[Warps][32][4];
    int r_lo = tile_m * 16 + gid, r_hi = r_lo + 8;
    for (int mt = 0; mt < mt_cnt; ++mt) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            smem[warp][lane][i] = d[mt][i];
        __syncthreads();
        if (warp == 0) {
            float fd[4] = {d[mt][0], d[mt][1], d[mt][2], d[mt][3]};
#pragma unroll
            for (int w = 1; w < Warps; ++w)
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    fd[i] += smem[w][lane][i];
            int i0 = mt * 8 + c0, i1 = mt * 8 + c1;
            if (i0 < cnt) {
                u32 s0 = s_slots[i0];
                out[size_t(s0) * Hidden + r_lo] = fd[0];
                out[size_t(s0) * Hidden + r_hi] = fd[2];
            }
            if (i1 < cnt) {
                u32 s1 = s_slots[i1];
                out[size_t(s1) * Hidden + r_lo] = fd[1];
                out[size_t(s1) * Hidden + r_hi] = fd[3];
            }
        }
        if (mt + 1 < mt_cnt)
            __syncthreads();
    }
}

// 专家 Down 投影：Warps=4 饱和 SM，双段 BF16 m16n8k16。
template <int Warps, bool WithShared>
__global__ void moe_down_k16(Matrix down, Matrix down_s, const float * __restrict__ inner,
                             const float * __restrict__ shared, const u32 * __restrict__ ids, Groups groups,
                             float * __restrict__ out, float * __restrict__ y, int n) {
    pdl_wait();
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    constexpr int k_groups = 512 >> 6; // 8

    bool is_shared = WithShared && (blockIdx.y == u32(n * 8));
    if (!is_shared && n > 1 && blockIdx.y >= *groups.length)
        return;

    __shared__ u32 s_slots[DraftWidth];
    int cnt;
    const uint4 *w_tile;
    const uint2 *sb_tile;
    const float *xg;
    u32 single_slot = 0;

    if (is_shared) {
        cnt = n;
        size_t base_tile = size_t(tile_m) * k_groups;
        w_tile = down_s.pw + base_tile * 32;
        sb_tile = down_s.psb + base_tile * 8;
        xg = gid < cnt ? (shared + gid * 512) : nullptr;
    } else if (n == 1) {
        cnt = 1;
        single_slot = blockIdx.y;
        u32 expert = ids[single_slot];
        size_t base_tile = (size_t(expert) * 128 + tile_m) * k_groups;
        w_tile = down.pw + base_tile * 32;
        sb_tile = down.psb + base_tile * 8;
        xg = gid == 0 ? (inner + single_slot * 512) : nullptr;
    } else {
        ExpertTile t = groups.tiles[blockIdx.y];
        cnt = t.count;
        if (threadIdx.x < cnt)
            s_slots[threadIdx.x] = groups.slots[t.offset + threadIdx.x];
        __syncthreads();
        size_t base_tile = (size_t(t.expert) * 128 + tile_m) * k_groups;
        w_tile = down.pw + base_tile * 32;
        sb_tile = down.psb + base_tile * 8;
        xg = gid < cnt ? (inner + s_slots[gid] * 512) : nullptr;
    }

    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    for (int g = warp; g < k_groups; g += Warps) {
        uint4 wq = __ldg(w_tile + g * 32 + lane);
        uint2 sb = __ldg(sb_tile + g * 8 + gid);
        float2 lo_sb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb.x));
        float2 hi_sb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&sb.y));
        const float *xk = xg ? (xg + (g << 6)) : nullptr;

        float qd[4] = {0.f, 0.f, 0.f, 0.f};
        float xsum_lane = 0.f;
        float2 xv0[4], xv1[4];
        float am = 0.f;
        if (xk) {
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                xv0[st] = *reinterpret_cast<const float2 *>(xk + st * 16 + tid4 * 2);
                xv1[st] = *reinterpret_cast<const float2 *>(xk + st * 16 + 8 + tid4 * 2);
                xsum_lane += (xv0[st].x + xv0[st].y) + (xv1[st].x + xv1[st].y);
                am = fmaxf(am, fmaxf(fmaxf(fabsf(xv0[st].x), fabsf(xv0[st].y)),
                                     fmaxf(fabsf(xv1[st].x), fabsf(xv1[st].y))));
            }
        }
        am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 2));
        float x_scale = am > 256.f ? (am * (1.f / 16384.f)) : F16InvPackScale;
        float inv = am > 256.f ? (1.f / x_scale) : F16PackScale;
        auto step = [&](u32 wl, u32 wh, int s0, int s1, int st) {
            u32 bhi[2] = {0, 0}, blo[2] = {0, 0};
            if (xk) {
                float2 s0v = make_float2(xv0[st].x * inv, xv0[st].y * inv);
                float2 s1v = make_float2(xv1[st].x * inv, xv1[st].y * inv);
                uint4 xb = split_f16_pair_raw(s0v, s1v);
                bhi[0] = xb.x;
                bhi[1] = xb.y;
                blo[0] = xb.z;
                blo[1] = xb.w;
            }
            u32 a[4] = {decode4_f16(wl, s0), decode4_f16(wh, s0), decode4_f16(wl, s1),
                        decode4_f16(wh, s1)};
            mma_m16n8k16_f16(qd, a, bhi, qd);
            mma_m16n8k16_f16(qd, a, blo, qd);
        };
        step(wq.x, wq.z, 0, 4, 0);
        step(wq.x, wq.z, 8, 12, 1);
        step(wq.y, wq.w, 0, 4, 2);
        step(wq.y, wq.w, 8, 12, 3);

        xsum_lane += __shfl_xor_sync(0xffffffff, xsum_lane, 1);
        xsum_lane += __shfl_xor_sync(0xffffffff, xsum_lane, 2);
        float sx0 = __shfl_sync(0xffffffff, xsum_lane, c0 * 4);
        float sx1 = __shfl_sync(0xffffffff, xsum_lane, c1 * 4);
        float sc0 = __shfl_sync(0xffffffff, x_scale, c0 * 4);
        float sc1 = __shfl_sync(0xffffffff, x_scale, c1 * 4);
        d[0] = fmaf(lo_sb.x * sc0, qd[0], fmaf(lo_sb.y, sx0, d[0]));
        d[1] = fmaf(lo_sb.x * sc1, qd[1], fmaf(lo_sb.y, sx1, d[1]));
        d[2] = fmaf(hi_sb.x * sc0, qd[2], fmaf(hi_sb.y, sx0, d[2]));
        d[3] = fmaf(hi_sb.x * sc1, qd[3], fmaf(hi_sb.y, sx1, d[3]));
    }
    if constexpr (Warps > 1) {
        __shared__ float smem[Warps][32][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            smem[warp][lane][i] = d[i];
        __syncthreads();
        if (warp != 0)
            return;
#pragma unroll
        for (int w = 1; w < Warps; ++w)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                d[i] += smem[w][lane][i];
    }
    int r_lo = tile_m * 16 + gid, r_hi = r_lo + 8;
    if (is_shared) {
        if (c0 < cnt) {
            y[c0 * Hidden + r_lo] = d[0];
            y[c0 * Hidden + r_hi] = d[2];
        }
        if (c1 < cnt) {
            y[c1 * Hidden + r_lo] = d[1];
            y[c1 * Hidden + r_hi] = d[3];
        }
    } else if (n == 1) {
        if (c0 == 0) {
            out[single_slot * Hidden + r_lo] = d[0];
            out[single_slot * Hidden + r_hi] = d[2];
        }
    } else {
        if (c0 < cnt) {
            u32 s0 = s_slots[c0];
            out[s0 * Hidden + r_lo] = d[0];
            out[s0 * Hidden + r_hi] = d[2];
        }
        if (c1 < cnt) {
            u32 s1 = s_slots[c1];
            out[s1 * Hidden + r_lo] = d[1];
            out[s1 * Hidden + r_hi] = d[3];
        }
    }
    pdl_signal();
}

// MTP 8-bit 共享专家交错融合 Gate+Up+SwiGLU（Warps=8，激活 xp 只读一次同时算 gate 与 up）。
template <int Warps>
__global__ void shared_up_k16_8bit(Matrix gate_s, Matrix up_s, const uint4 * __restrict__ xp,
                                   const float4 * __restrict__ gsum, float * __restrict__ shared, int n) {
    pdl_wait();
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int tile_m = blockIdx.x;
    constexpr int k_groups = Hidden >> 6;
    const uint4 *gw_tile = gate_s.pw + size_t(tile_m) * k_groups * 64;
    const uint2 *gsb_tile = gate_s.psb + size_t(tile_m) * k_groups * 8;
    const uint4 *uw_tile = up_s.pw + size_t(tile_m) * k_groups * 64;
    const uint2 *usb_tile = up_s.psb + size_t(tile_m) * k_groups * 8;
    int c0 = tid4 * 2, c1 = tid4 * 2 + 1;
    bool active = gid < n;
    float dg[4] = {0.f, 0.f, 0.f, 0.f};
    float du[4] = {0.f, 0.f, 0.f, 0.f};
    for (int g = warp; g < k_groups; g += Warps) {
        uint4 glo = __ldg(gw_tile + (g * 32 + lane) * 2 + 0);
        uint4 ghi = __ldg(gw_tile + (g * 32 + lane) * 2 + 1);
        uint4 ulo = __ldg(uw_tile + (g * 32 + lane) * 2 + 0);
        uint4 uhi = __ldg(uw_tile + (g * 32 + lane) * 2 + 1);
        uint2 gsb = __ldg(gsb_tile + g * 8 + gid);
        uint2 usb = __ldg(usb_tile + g * 8 + gid);
        float2 gl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gsb.x));
        float2 gh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gsb.y));
        float2 ul = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&usb.x));
        float2 uh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&usb.y));
        const uint4 *xg = xp + g * 128 + lane;
        float qg[4] = {0.f, 0.f, 0.f, 0.f};
        float qu[4] = {0.f, 0.f, 0.f, 0.f};
        auto step = [&](u32 gwl, u32 gwh, u32 uwl, u32 uwh, int off) {
            uint4 xb = active ? __ldg(xg + off) : make_uint4(0, 0, 0, 0);
            u32 bhi[2] = {xb.x, xb.y}, blo[2] = {xb.z, xb.w};
            u32 ag[4] = {decode8_f16(gwl, 0), decode8_f16(gwh, 0), decode8_f16(gwl, 8), decode8_f16(gwh, 8)};
            u32 au[4] = {decode8_f16(uwl, 0), decode8_f16(uwh, 0), decode8_f16(uwl, 8), decode8_f16(uwh, 8)};
            mma_m16n8k16_f16(qg, ag, bhi, qg);
            mma_m16n8k16_f16(qg, ag, blo, qg);
            mma_m16n8k16_f16(qu, au, bhi, qu);
            mma_m16n8k16_f16(qu, au, blo, qu);
        };
        step(glo.x, ghi.x, ulo.x, uhi.x, 0);
        step(glo.y, ghi.y, ulo.y, uhi.y, 32);
        step(glo.z, ghi.z, ulo.z, uhi.z, 64);
        step(glo.w, ghi.w, ulo.w, uhi.w, 96);
        float sx0 = 0.f, sx1 = 0.f;
        if (c0 < n) {
            float4 s0 = __ldg(gsum + g * 8 + c0);
            sx0 = (s0.x + s0.y) + (s0.z + s0.w);
        }
        if (c1 < n) {
            float4 s1 = __ldg(gsum + g * 8 + c1);
            sx1 = (s1.x + s1.y) + (s1.z + s1.w);
        }
        float gl_x = gl.x * F16InvPackScale, gh_x = gh.x * F16InvPackScale;
        float ul_x = ul.x * F16InvPackScale, uh_x = uh.x * F16InvPackScale;
        dg[0] = fmaf(gl_x, qg[0], fmaf(gl.y, sx0, dg[0]));
        dg[1] = fmaf(gl_x, qg[1], fmaf(gl.y, sx1, dg[1]));
        dg[2] = fmaf(gh_x, qg[2], fmaf(gh.y, sx0, dg[2]));
        dg[3] = fmaf(gh_x, qg[3], fmaf(gh.y, sx1, dg[3]));
        du[0] = fmaf(ul_x, qu[0], fmaf(ul.y, sx0, du[0]));
        du[1] = fmaf(ul_x, qu[1], fmaf(ul.y, sx1, du[1]));
        du[2] = fmaf(uh_x, qu[2], fmaf(uh.y, sx0, du[2]));
        du[3] = fmaf(uh_x, qu[3], fmaf(uh.y, sx1, du[3]));
    }
    if constexpr (Warps > 1) {
        __shared__ float smem[Warps][32][8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            smem[warp][lane][i] = dg[i];
            smem[warp][lane][i + 4] = du[i];
        }
        __syncthreads();
        if (warp != 0)
            return;
#pragma unroll
        for (int w = 1; w < Warps; ++w)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dg[i] += smem[w][lane][i];
                du[i] += smem[w][lane][i + 4];
            }
    }
    int r_lo = tile_m * 16 + gid, r_hi = r_lo + 8;
    if (c0 < n) {
        shared[c0 * 512 + r_lo] = silu(dg[0]) * du[0];
        shared[c0 * 512 + r_hi] = silu(dg[2]) * du[2];
    }
    if (c1 < n) {
        shared[c1 * 512 + r_lo] = silu(dg[1]) * du[1];
        shared[c1 * 512 + r_hi] = silu(dg[3]) * du[3];
    }
    pdl_signal();
}

__global__ void swiglu(float *x, const float *up) {
    int i = blockIdx.x * 256 + threadIdx.x;
    x[i] = silu(x[i]) * up[i];
}

__global__ void merge_experts(const float * __restrict__ out, const float * __restrict__ routed,
                              const float * __restrict__ weights, const float * __restrict__ gate,
                              float * __restrict__ streams, const float * __restrict__ gains) {
    int idx4 = blockIdx.x * 256 + threadIdx.x;
    int col4 = idx4 & ((Hidden / 4) - 1);
    int row = idx4 / (Hidden / 4);
    float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < 8; k++) {
        float w = weights[row * 8 + k];
        float4 r = reinterpret_cast<const float4 *>(routed + size_t(row * 8 + k) * Hidden)[col4];
        y.x = fmaf(r.x, w, y.x);
        y.y = fmaf(r.y, w, y.y);
        y.z = fmaf(r.z, w, y.z);
        y.w = fmaf(r.w, w, y.w);
    }
    float g = sigmoid(gate[row]);
    float4 s = reinterpret_cast<const float4 *>(out)[idx4];
    float4 val = make_float4(fmaf(s.x, g, y.x), fmaf(s.y, g, y.y), fmaf(s.z, g, y.z), fmaf(s.w, g, y.w));
#pragma unroll
    for (int b = 0; b < 4; b++) {
        float scale = 2.f * sigmoid(gains[row * 4 + b] * 0.25f);
        float4 *dst = reinterpret_cast<float4 *>(streams + size_t(row) * Width + b * Hidden) + col4;
        float4 cur = *dst;
        cur.x = fmaf(scale, val.x, cur.x);
        cur.y = fmaf(scale, val.y, cur.y);
        cur.z = fmaf(scale, val.z, cur.z);
        cur.w = fmaf(scale, val.w, cur.w);
        *dst = cur;
    }
}

struct Moe {
    Matrix router, shared_gate, gate, up, down, gate_s, up_s, down_s;

    Moe(Weights &w, const string &s)
        : router(w.matrix(s + ".gate", 256, Hidden)),
          shared_gate(w.matrix(s + ".shared_expert_gate", 1, Hidden)),
          gate(w.matrix(s + ".switch_mlp.gate_proj", 512, Hidden, 256)),
          up(w.matrix(s + ".switch_mlp.up_proj", 512, Hidden, 256)),
          down(w.matrix(s + ".switch_mlp.down_proj", Hidden, 512, 256)),
          gate_s(w.matrix(s + ".shared_expert.gate_proj", 512, Hidden)),
          up_s(w.matrix(s + ".shared_expert.up_proj", 512, Hidden)),
          down_s(w.matrix(s + ".shared_expert.down_proj", Hidden, 512)) {
        // Rounding the activation and the router to FP16 can swap the last
        // selected expert with the first rejected one on long prompts.
        router.packed_only = router.pw && router.bits == 8;
        require(gate.bits == 4 && up.bits == 4 && down.bits == 4 && gate.group == 64 && up.group == 64 &&
                    down.group == 64 && gate.pw && up.pw && down.pw,
                "路由专家需要 G64 的 4 位 affine 权重");
        require((gate_s.bits == 4 || gate_s.bits == 8) && up_s.bits == gate_s.bits &&
                    down_s.bits == gate_s.bits && (router.bits == 8 || router.bits == 16) &&
                    shared_gate.bits == 8,
                "CUDA 专家门控或共享权重精度有误");
    }

    void run(Device &gpu, int n, const float *x, float *out, float *logits, u32 *ids, float *probs,
             float *inner, float *routed, float *shared, float *activation, float *gate_weight,
             Groups groups, float *streams, const float *gains, float *split_part, uint4 *xp,
             float4 *gsum, bool x_ready = false, bool defer_merge = false) const {
        if (n <= DraftWidth) {
            if (!x_ready)
                prepare_x_k16<<<Hidden / 64, 128, 0, gpu.stream>>>(x, xp, gsum, Hidden, n);
            if (router.pw && shared_gate.pw && router.bits == 8 && shared_gate.bits == 8) {
                launch_pdl(dim3(17, 4), 256, gpu.stream, router_shared_splitk<4, 8>, router, shared_gate,
                           (const uint4 *)xp, (const float4 *)gsum, split_part, n);
                launch_pdl(1, 256, gpu.stream, top_experts_group_splitk<4>, (const float *)split_part, ids,
                           probs, gate_weight, groups, n);
            } else if (!router.pw && !shared_gate.pw) {
                expert_router<<<dim3(n, 257), 256, 0, gpu.stream>>>(router, shared_gate, x, logits,
                                                                    gate_weight);
                top_experts<<<(n + 3) / 4, 128, 0, gpu.stream>>>(logits, ids, probs, n);
                if (n > 1)
                    group_small_experts<<<1, 256, 0, gpu.stream>>>(ids, n, groups);
            } else {
                linear(gpu, router, x, logits, n, xp, gsum, true);
                linear(gpu, shared_gate, x, gate_weight, n, xp, gsum, true);
                top_experts<<<(n + 3) / 4, 128, 0, gpu.stream>>>(logits, ids, probs, n);
                if (n > 1)
                    group_small_experts<<<1, 256, 0, gpu.stream>>>(ids, n, groups);
            }
            if (gate_s.pw && up_s.pw && down_s.pw && gate_s.bits == 4) {
                launch_pdl(dim3(512 / 16, n * 8 + 1), 256, gpu.stream, moe_up_k16<8, true>, gate, up,
                           gate_s, up_s, (const uint4 *)xp, (const float4 *)gsum, (const u32 *)ids, groups,
                           inner, shared, n);
                launch_pdl(dim3(Hidden / 16, n * 8 + 1), 128, gpu.stream, moe_down_k16<4, true>, down,
                           down_s, (const float *)inner, (const float *)shared, (const u32 *)ids, groups,
                           routed, out, n);
            } else {
                launch_pdl(dim3(512 / 16, n * 8), 256, gpu.stream, moe_up_k16<8, false>, gate, up, gate_s,
                           up_s, (const uint4 *)xp, (const float4 *)gsum, (const u32 *)ids, groups, inner,
                           shared, n);
                launch_pdl(dim3(Hidden / 16, n * 8), 128, gpu.stream, moe_down_k16<4, false>, down, down_s,
                           (const float *)inner, (const float *)shared, (const u32 *)ids, groups, routed,
                           out, n);
                if (gate_s.pw && up_s.pw && down_s.pw && gate_s.bits == 8) {
                    launch_pdl(512 / 16, 256, gpu.stream, shared_up_k16_8bit<8>, gate_s, up_s,
                               (const uint4 *)xp, (const float4 *)gsum, shared, n);
                    linear(gpu, down_s, shared, out, n, xp, gsum);
                } else {
                    linear(gpu, gate_s, x, shared, n, xp, gsum, true);
                    linear(gpu, up_s, x, activation, n, xp, gsum, true);
                    swiglu<<<n * 512 / 256, 256, 0, gpu.stream>>>(shared, activation);
                    linear(gpu, down_s, shared, out, n, xp, gsum);
                }
            }
        } else {
            bool r_cb = linear_uses_cublas(gpu, router, n);
            bool sg_cb = linear_uses_cublas(gpu, shared_gate, n);
            linear(gpu, router, x, logits, n, xp, gsum, false);
            bool r_xp = !r_cb && router.pw != nullptr && xp && gsum;
            bool sg_ready = sg_cb ? r_cb : r_xp;
            linear(gpu, shared_gate, x, gate_weight, n, xp, gsum, sg_ready);
            bool xp_ready = r_xp || (!sg_cb && shared_gate.pw != nullptr && xp && gsum);
            bool f16_ready = r_cb || sg_cb;
            if (!xp_ready) {
                prepare_x_k16_batch<<<dim3(Hidden / 64, (n + 7) / 8), 128, 0, gpu.stream>>>(x, xp, gsum,
                                                                                           Hidden, n);
                xp_ready = true;
            }
            top_experts<<<(n + 3) / 4, 128, 0, gpu.stream>>>(logits, ids, probs, n);
            check(cudaMemsetAsync(groups.sizes, 0, 256 * sizeof(u32), gpu.stream));
            gather_slots<<<(n * 8 + 255) / 256, 256, 0, gpu.stream>>>(ids, n, groups);
            if (n <= 128) {
                make_tiles<8><<<1, 256, 0, gpu.stream>>>(n, groups);
                int max_tiles = std::min(n * 8, 256 + (n * 8) / 8);
                if (gpu.fast_moe_f16) {
                    moe_up_prefill_k16<8, 1, true><<<dim3(512 / 16, max_tiles), 256, 0, gpu.stream>>>(
                        gate, up, xp, gsum, groups, inner);
                    moe_down_prefill_k16<4, 1, true><<<dim3(Hidden / 16, max_tiles), 128, 0, gpu.stream>>>(
                        down, inner, groups, routed);
                } else {
                    moe_up_prefill_k16<8, 1, false><<<dim3(512 / 16, max_tiles), 256, 0, gpu.stream>>>(
                        gate, up, xp, gsum, groups, inner);
                    moe_down_prefill_k16<4, 1, false><<<dim3(Hidden / 16, max_tiles), 128, 0, gpu.stream>>>(
                        down, inner, groups, routed);
                }
            } else {
                make_tiles<16><<<1, 256, 0, gpu.stream>>>(n, groups);
                int max_tiles = std::min(n * 8, 256 + (n * 8) / 16);
                if (gpu.fast_moe_f16) {
                    moe_up_prefill_k16<4, 2, true><<<dim3(512 / 16, max_tiles), 128, 0, gpu.stream>>>(
                        gate, up, xp, gsum, groups, inner);
                    moe_down_prefill_k16<4, 2, true><<<dim3(Hidden / 16, max_tiles), 128, 0, gpu.stream>>>(
                        down, inner, groups, routed);
                } else {
                    moe_up_prefill_k16<4, 2, false><<<dim3(512 / 16, max_tiles), 128, 0, gpu.stream>>>(
                        gate, up, xp, gsum, groups, inner);
                    moe_down_prefill_k16<4, 2, false><<<dim3(Hidden / 16, max_tiles), 128, 0, gpu.stream>>>(
                        down, inner, groups, routed);
                }
            }
            bool gs_cb = linear_uses_cublas(gpu, gate_s, n);
            bool us_cb = linear_uses_cublas(gpu, up_s, n);
            linear(gpu, gate_s, x, shared, n, xp, gsum, gs_cb ? f16_ready : xp_ready);
            f16_ready = f16_ready || gs_cb;
            linear(gpu, up_s, x, activation, n, xp, gsum, us_cb ? f16_ready : xp_ready);
            swiglu<<<n * 512 / 256, 256, 0, gpu.stream>>>(shared, activation);
            linear(gpu, down_s, shared, out, n, xp, gsum);
        }
        if (!defer_merge) {
            merge_experts<<<n * (Hidden / 4) / 256, 256, 0, gpu.stream>>>(out, routed, probs, gate_weight,
                                                                          streams, gains);
        }
    }
};
}
