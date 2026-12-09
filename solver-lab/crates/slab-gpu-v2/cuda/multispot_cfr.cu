#include "v2_types.cuh"
#include "fold_fp32.cuh"
#include "showdown_fp32.cuh"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <thread>

template <typename CF>
__device__ __forceinline__ void down_node_train_fp32(
    const NodeV2& nd,
    uint32_t nid,
    uint32_t h,
    CF* cfreach,
    uint32_t stride,
    const float* policy_regrets,
    uint32_t reg_stride,
    int pass_player
) {
    if (nd.flags & NODE_FLAG_TERMINAL) {
        return;
    }
    const uint32_t cs = nd.children_start;
    const uint32_t na = nd.num_actions;
    const float my = cf_load<CF>(cfreach, (size_t)nid * stride + h);

    // Check is_chance BEFORE na == 1 (chance node can have 1 representative action).
    if (nd.flags & NODE_FLAG_CHANCE) {
        const float scaled = my / (float)nd.cf;
        for (uint32_t a = 0; a < na; a++) {
            cf_store<CF>(cfreach, (size_t)(cs + a) * stride + h, scaled);
        }
        return;
    }

    if (na == 1u) {
        cf_store<CF>(cfreach, (size_t)cs * stride + h, my);
        return;
    }

    if ((int)(nd.player & 3u) != pass_player) {
        const uint32_t off = nd.strat_offset;

        if (na == 2u) {
            float p0 = policy_regrets[off + h];
            float p1 = policy_regrets[off + reg_stride + h];
            p0 = (p0 > 0.0f) ? p0 : 0.0f;
            p1 = (p1 > 0.0f) ? p1 : 0.0f;
            const float denom = p0 + p1;
            float s0, s1;
            if (denom > 0.0f) {
                s0 = p0 / denom;
                s1 = p1 / denom;
            } else {
                s0 = 0.5f;
                s1 = 0.5f;
            }
            cf_store<CF>(cfreach, (size_t)cs * stride + h, my * s0);
            cf_store<CF>(cfreach, (size_t)(cs + 1u) * stride + h, my * s1);
            return;
        }

        if (na == 3u) {
            float p0 = policy_regrets[off + h];
            float p1 = policy_regrets[off + reg_stride + h];
            float p2 = policy_regrets[off + 2u * reg_stride + h];
            p0 = (p0 > 0.0f) ? p0 : 0.0f;
            p1 = (p1 > 0.0f) ? p1 : 0.0f;
            p2 = (p2 > 0.0f) ? p2 : 0.0f;
            const float denom = p0 + p1 + p2;
            float s0, s1, s2;
            if (denom > 0.0f) {
                s0 = p0 / denom;
                s1 = p1 / denom;
                s2 = p2 / denom;
            } else {
                const float u = 1.0f / 3.0f;
                s0 = u;
                s1 = u;
                s2 = u;
            }
            cf_store<CF>(cfreach, (size_t)cs * stride + h, my * s0);
            cf_store<CF>(cfreach, (size_t)(cs + 1u) * stride + h, my * s1);
            cf_store<CF>(cfreach, (size_t)(cs + 2u) * stride + h, my * s2);
            return;
        }

        float sig[V2_MAX_ACTIONS];
        float denom = 0.0f;
        for (uint32_t a = 0; a < na; a++) {
            float v = policy_regrets[off + (size_t)a * reg_stride + h];
            if (v < 0.0f) {
                v = 0.0f;
            }
            sig[a] = v;
            denom += v;
        }
        if (denom > 0.0f) {
            for (uint32_t a = 0; a < na; a++) {
                cf_store<CF>(cfreach, (size_t)(cs + a) * stride + h, my * (sig[a] / denom));
            }
        } else {
            const float u = my / (float)na;
            for (uint32_t a = 0; a < na; a++) {
                cf_store<CF>(cfreach, (size_t)(cs + a) * stride + h, u);
            }
        }
    } else {
        for (uint32_t a = 0; a < na; a++) {
            cf_store<CF>(cfreach, (size_t)(cs + a) * stride + h, my);
        }
    }
}

__device__ __forceinline__ void down_hero_reach_fp32(
    const NodeV2& nd,
    uint32_t nid,
    uint32_t h,
    float* hero_reach,
    uint32_t stride,
    const float* pred_regrets,
    uint32_t reg_stride,
    int pass_player,
    const NodeV2* s_nodes
) {
    if (nd.flags & NODE_FLAG_TERMINAL) {
        return;
    }
    const uint32_t cs = nd.children_start;
    const uint32_t na = nd.num_actions;
    const float my = hero_reach[(size_t)nid * stride + h];

    // Check is_chance BEFORE na == 1 (chance branches pass hero reach unchanged).
    if (nd.flags & NODE_FLAG_CHANCE) {
        for (uint32_t a = 0; a < na; a++) {
            const uint32_t cid = cs + a;
            if (!(s_nodes[cid].flags & NODE_FLAG_TERMINAL)) {
                hero_reach[(size_t)cid * stride + h] = my;
            }
        }
        return;
    }

    if (na == 1u) {
        if (!(s_nodes[cs].flags & NODE_FLAG_TERMINAL)) {
            hero_reach[(size_t)cs * stride + h] = my;
        }
        return;
    }

    if ((int)(nd.player & 3u) == pass_player) {
        const uint32_t off = nd.strat_offset;

        if (na == 2u) {
            float p0 = pred_regrets[off + h];
            float p1 = pred_regrets[off + reg_stride + h];
            p0 = (p0 > 0.0f) ? p0 : 0.0f;
            p1 = (p1 > 0.0f) ? p1 : 0.0f;
            const float denom = p0 + p1;
            float s0, s1;
            if (denom > 0.0f) {
                s0 = p0 / denom;
                s1 = p1 / denom;
            } else {
                s0 = 0.5f;
                s1 = 0.5f;
            }
            if (!(s_nodes[cs].flags & NODE_FLAG_TERMINAL)) {
                hero_reach[(size_t)cs * stride + h] = my * s0;
            }
            if (!(s_nodes[cs + 1u].flags & NODE_FLAG_TERMINAL)) {
                hero_reach[(size_t)(cs + 1u) * stride + h] = my * s1;
            }
            return;
        }

        if (na == 3u) {
            float p0 = pred_regrets[off + h];
            float p1 = pred_regrets[off + reg_stride + h];
            float p2 = pred_regrets[off + 2u * reg_stride + h];
            p0 = (p0 > 0.0f) ? p0 : 0.0f;
            p1 = (p1 > 0.0f) ? p1 : 0.0f;
            p2 = (p2 > 0.0f) ? p2 : 0.0f;
            const float denom = p0 + p1 + p2;
            float s0, s1, s2;
            if (denom > 0.0f) {
                s0 = p0 / denom;
                s1 = p1 / denom;
                s2 = p2 / denom;
            } else {
                const float u = 1.0f / 3.0f;
                s0 = u;
                s1 = u;
                s2 = u;
            }
            if (!(s_nodes[cs].flags & NODE_FLAG_TERMINAL)) {
                hero_reach[(size_t)cs * stride + h] = my * s0;
            }
            if (!(s_nodes[cs + 1u].flags & NODE_FLAG_TERMINAL)) {
                hero_reach[(size_t)(cs + 1u) * stride + h] = my * s1;
            }
            if (!(s_nodes[cs + 2u].flags & NODE_FLAG_TERMINAL)) {
                hero_reach[(size_t)(cs + 2u) * stride + h] = my * s2;
            }
            return;
        }

        float sig[V2_MAX_ACTIONS];
        float denom = 0.0f;
        for (uint32_t a = 0; a < na; a++) {
            float v = pred_regrets[off + (size_t)a * reg_stride + h];
            if (v < 0.0f) {
                v = 0.0f;
            }
            sig[a] = v;
            denom += v;
        }
        if (denom > 0.0f) {
            for (uint32_t a = 0; a < na; a++) {
                const uint32_t cid = cs + a;
                if (!(s_nodes[cid].flags & NODE_FLAG_TERMINAL)) {
                    hero_reach[(size_t)cid * stride + h] = my * (sig[a] / denom);
                }
            }
        } else {
            const float u = my / (float)na;
            for (uint32_t a = 0; a < na; a++) {
                const uint32_t cid = cs + a;
                if (!(s_nodes[cid].flags & NODE_FLAG_TERMINAL)) {
                    hero_reach[(size_t)cid * stride + h] = u;
                }
            }
        }
    } else {
        for (uint32_t a = 0; a < na; a++) {
            const uint32_t cid = cs + a;
            if (!(s_nodes[cid].flags & NODE_FLAG_TERMINAL)) {
                hero_reach[(size_t)cid * stride + h] = my;
            }
        }
    }
}

template <typename CF, uint8_t ALGO>
__device__ __forceinline__ void up_node_train_fp32(
    const NodeV2& nd,
    uint32_t nid,
    uint32_t h,
    CF* cfv,
    uint32_t stride,
    float* regrets,
    float* pred_regrets,
    float* strategy,
    const float* hero_reach,
    uint32_t reg_stride,
    float alpha,
    float beta,
    float gamma,
    int pass_player,
    const SpotDescV2& sd,
    const uint16_t* iso_rep,
    const uint16_t* iso_perm
) {
    if (nd.flags & NODE_FLAG_TERMINAL) {
        return;
    }
    const uint32_t cs = nd.children_start;
    const uint32_t na = nd.num_actions;

    // Check is_chance BEFORE na == 1.
    if (nd.flags & NODE_FLAG_CHANCE) {
        double acc = 0.0;
        for (uint32_t a = 0; a < na; a++) {
            acc += (double)cf_load<CF>(cfv, (size_t)(cs + a) * stride + h);
        }
        for (uint32_t e = 0; e < sd.iso_len; e++) {
            const uint32_t rep = iso_rep[sd.iso_rep_off + e];
            const uint32_t src = iso_perm[sd.iso_perm_off + (size_t)(e * 2u + (uint32_t)pass_player) * stride + h];
            acc += (double)cf_load<CF>(cfv, (size_t)(cs + rep) * stride + src);
        }
        cf_store<CF>(cfv, (size_t)nid * stride + h, (float)acc);
        return;
    }

    if (na == 1u) {
        cf_store<CF>(cfv, (size_t)nid * stride + h, cf_load<CF>(cfv, (size_t)cs * stride + h));
        return;
    }

    if ((int)(nd.player & 3u) == pass_player) {
        const uint32_t off = nd.strat_offset;
        const float* policy = (ALGO == ALGO_DCFR_PLUS) ? regrets : pred_regrets;
        const float pi = (ALGO == ALGO_PDCFR_PLUS_REACH) ? hero_reach[(size_t)nid * stride + h] : 1.0f;

        if (na == 2u) {
            const float cv0 = cf_load<CF>(cfv, (size_t)cs * stride + h);
            const float cv1 = cf_load<CF>(cfv, (size_t)(cs + 1u) * stride + h);
            const uint32_t idx0 = off + h;
            const uint32_t idx1 = off + reg_stride + h;

            float p0 = policy[idx0];
            float p1 = policy[idx1];
            p0 = (p0 > 0.0f) ? p0 : 0.0f;
            p1 = (p1 > 0.0f) ? p1 : 0.0f;
            const float denom = p0 + p1;
            float s0, s1;
            if (denom > 0.0f) {
                s0 = p0 / denom;
                s1 = p1 / denom;
            } else {
                s0 = 0.5f;
                s1 = 0.5f;
            }
            const float ncfv = s0 * cv0 + s1 * cv1;
            cf_store<CF>(cfv, (size_t)nid * stride + h, ncfv);

            if constexpr (ALGO == ALGO_DCFR_PLUS) {
                strategy[idx0] = strategy[idx0] * gamma + s0;
                strategy[idx1] = strategy[idx1] * gamma + s1;
                const float r0 = regrets[idx0];
                const float r1 = regrets[idx1];
                regrets[idx0] = r0 * ((r0 >= 0.0f) ? alpha : beta) + (cv0 - ncfv);
                regrets[idx1] = r1 * ((r1 >= 0.0f) ? alpha : beta) + (cv1 - ncfv);
            } else {
                strategy[idx0] = strategy[idx0] * gamma + pi * s0;
                strategy[idx1] = strategy[idx1] * gamma + pi * s1;
                const float d0 = cv0 - ncfv;
                const float d1 = cv1 - ncfv;
                const float rn0 = fmaxf(regrets[idx0] * alpha + d0, 0.0f);
                const float rn1 = fmaxf(regrets[idx1] * alpha + d1, 0.0f);
                regrets[idx0] = rn0;
                regrets[idx1] = rn1;
                pred_regrets[idx0] = fmaxf(rn0 * beta + d0, 0.0f);
                pred_regrets[idx1] = fmaxf(rn1 * beta + d1, 0.0f);
            }
            return;
        }

        if (na == 3u) {
            const float cv0 = cf_load<CF>(cfv, (size_t)cs * stride + h);
            const float cv1 = cf_load<CF>(cfv, (size_t)(cs + 1u) * stride + h);
            const float cv2 = cf_load<CF>(cfv, (size_t)(cs + 2u) * stride + h);
            const uint32_t idx0 = off + h;
            const uint32_t idx1 = off + reg_stride + h;
            const uint32_t idx2 = off + 2u * reg_stride + h;

            float p0 = policy[idx0];
            float p1 = policy[idx1];
            float p2 = policy[idx2];
            p0 = (p0 > 0.0f) ? p0 : 0.0f;
            p1 = (p1 > 0.0f) ? p1 : 0.0f;
            p2 = (p2 > 0.0f) ? p2 : 0.0f;
            const float denom = p0 + p1 + p2;
            float s0, s1, s2;
            if (denom > 0.0f) {
                s0 = p0 / denom;
                s1 = p1 / denom;
                s2 = p2 / denom;
            } else {
                const float u = 1.0f / 3.0f;
                s0 = u;
                s1 = u;
                s2 = u;
            }
            const float ncfv = s0 * cv0 + s1 * cv1 + s2 * cv2;
            cf_store<CF>(cfv, (size_t)nid * stride + h, ncfv);

            if constexpr (ALGO == ALGO_DCFR_PLUS) {
                strategy[idx0] = strategy[idx0] * gamma + s0;
                strategy[idx1] = strategy[idx1] * gamma + s1;
                strategy[idx2] = strategy[idx2] * gamma + s2;
                const float r0 = regrets[idx0];
                const float r1 = regrets[idx1];
                const float r2 = regrets[idx2];
                regrets[idx0] = r0 * ((r0 >= 0.0f) ? alpha : beta) + (cv0 - ncfv);
                regrets[idx1] = r1 * ((r1 >= 0.0f) ? alpha : beta) + (cv1 - ncfv);
                regrets[idx2] = r2 * ((r2 >= 0.0f) ? alpha : beta) + (cv2 - ncfv);
            } else {
                strategy[idx0] = strategy[idx0] * gamma + pi * s0;
                strategy[idx1] = strategy[idx1] * gamma + pi * s1;
                strategy[idx2] = strategy[idx2] * gamma + pi * s2;
                const float d0 = cv0 - ncfv;
                const float d1 = cv1 - ncfv;
                const float d2 = cv2 - ncfv;
                const float rn0 = fmaxf(regrets[idx0] * alpha + d0, 0.0f);
                const float rn1 = fmaxf(regrets[idx1] * alpha + d1, 0.0f);
                const float rn2 = fmaxf(regrets[idx2] * alpha + d2, 0.0f);
                regrets[idx0] = rn0;
                regrets[idx1] = rn1;
                regrets[idx2] = rn2;
                pred_regrets[idx0] = fmaxf(rn0 * beta + d0, 0.0f);
                pred_regrets[idx1] = fmaxf(rn1 * beta + d1, 0.0f);
                pred_regrets[idx2] = fmaxf(rn2 * beta + d2, 0.0f);
            }
            return;
        }

        float cv[V2_MAX_ACTIONS];
        float sig[V2_MAX_ACTIONS];
        float denom = 0.0f;
        for (uint32_t a = 0; a < na; a++) {
            cv[a] = cf_load<CF>(cfv, (size_t)(cs + a) * stride + h);
            float v = policy[off + (size_t)a * reg_stride + h];
            if (v < 0.0f) {
                v = 0.0f;
            }
            sig[a] = v;
            denom += v;
        }
        if (denom > 0.0f) {
            for (uint32_t a = 0; a < na; a++) {
                sig[a] /= denom;
            }
        } else {
            const float u = 1.0f / (float)na;
            for (uint32_t a = 0; a < na; a++) {
                sig[a] = u;
            }
        }
        float ncfv = 0.0f;
        for (uint32_t a = 0; a < na; a++) {
            ncfv += sig[a] * cv[a];
        }
        cf_store<CF>(cfv, (size_t)nid * stride + h, ncfv);

        if constexpr (ALGO == ALGO_DCFR_PLUS) {
            for (uint32_t a = 0; a < na; a++) {
                const uint32_t idx = off + (size_t)a * reg_stride + h;
                strategy[idx] = strategy[idx] * gamma + sig[a];
                const float r = regrets[idx];
                regrets[idx] = r * ((r >= 0.0f) ? alpha : beta) + (cv[a] - ncfv);
            }
        } else {
            for (uint32_t a = 0; a < na; a++) {
                const uint32_t idx = off + (size_t)a * reg_stride + h;
                strategy[idx] = strategy[idx] * gamma + pi * sig[a];
                const float delta = cv[a] - ncfv;
                const float r_new = fmaxf(regrets[idx] * alpha + delta, 0.0f);
                regrets[idx] = r_new;
                pred_regrets[idx] = fmaxf(r_new * beta + delta, 0.0f);
            }
        }
    } else {
        float s = 0.0f;
        for (uint32_t a = 0; a < na; a++) {
            s += cf_load<CF>(cfv, (size_t)(cs + a) * stride + h);
        }
        cf_store<CF>(cfv, (size_t)nid * stride + h, s);
    }
}

template <typename CF, int BLOCK_THREADS, bool WARP_TERM, uint8_t ALGO>
__device__ __forceinline__ void run_one_train_pass(
    const SpotDescV2& sd,
    const NodeV2* s_nodes,
    const uint32_t* s_topo,
    const uint32_t* s_levels,
    const uint32_t* s_terms,
    CF* cfreach,
    CF* cfv,
    float* regrets,
    float* pred_regrets,
    float* strategy,
    float* hero_reach,
    const float* iw,
    const uint8_t* river_slots,
    const uint32_t* river_valid_hdr,
    const uint16_t* river_valid,
    const uint16_t* turn_valid,
    const uint32_t* sr_hdr,
    const StrengthItemV2* sr,
    const HeroBoundV2* hero_bounds,
    const uint32_t* bucket_hdr,
    const uint16_t* bucket_opp_hand,
    const uint32_t* turn_bucket_hdr,
    const uint16_t* turn_bucket_opp_hand,
    const uint8_t* cards,
    const uint16_t* same_hand,
    const uint16_t* iso_rep,
    const uint16_t* iso_perm,
    int pass_player,
    float alpha,
    float beta,
    float gamma,
    uint32_t smem_m,
    float* dyn_smem,
    float* s_sum,
    float* s_minus,
    float* s_warp
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_id = tid >> 5;
    constexpr uint32_t NUM_WARPS = (uint32_t)BLOCK_THREADS >> 5;

    const int opp = pass_player ^ 1;
    const uint32_t H_opp  = (opp == 0) ? sd.h0 : sd.h1;
    const uint32_t H_hero = (pass_player == 0) ? sd.h0 : sd.h1;
    const uint32_t stride = sd.stride;
    const float* iw_opp = iw + ((opp == 0) ? sd.iw0_off : sd.iw1_off);
    const float* policy_regrets = (ALGO == ALGO_DCFR_PLUS) ? regrets : pred_regrets;

    // 1. Root reach init
    for (uint32_t h = tid; h < H_opp; h += (uint32_t)BLOCK_THREADS) {
        cf_store<CF>(cfreach, (size_t)sd.root_index * stride + h, iw_opp[h]);
    }
    if constexpr (ALGO == ALGO_PDCFR_PLUS_REACH) {
        for (uint32_t h = tid; h < H_hero; h += (uint32_t)BLOCK_THREADS) {
            hero_reach[(size_t)sd.root_index * stride + h] = 1.0f;
        }
    }
    __syncthreads();

    // 2. Down-sweep level by level (warp-per-node when ln >= NUM_WARPS)
    for (uint32_t lvl = 0; lvl < sd.num_levels; lvl++) {
        const uint32_t l0 = s_levels[lvl];
        const uint32_t l1 = s_levels[lvl + 1u];
        const uint32_t ln = l1 - l0;
        if (ln >= NUM_WARPS) {
            for (uint32_t ni = l0 + warp_id; ni < l1; ni += NUM_WARPS) {
                const uint32_t nid = s_topo[ni];
                const NodeV2 nd = s_nodes[nid];
                for (uint32_t h = lane; h < H_opp; h += 32u) {
                    down_node_train_fp32<CF>(
                        nd, nid, h, cfreach, stride, policy_regrets, H_opp, pass_player
                    );
                }
                if constexpr (ALGO == ALGO_PDCFR_PLUS_REACH) {
                    for (uint32_t h = lane; h < H_hero; h += 32u) {
                        down_hero_reach_fp32(
                            nd, nid, h, hero_reach, stride, pred_regrets, H_hero, pass_player, s_nodes
                        );
                    }
                }
            }
        } else {
            for (uint32_t ni = l0; ni < l1; ni++) {
                const uint32_t nid = s_topo[ni];
                const NodeV2 nd = s_nodes[nid];
                for (uint32_t h = tid; h < H_opp; h += (uint32_t)BLOCK_THREADS) {
                    down_node_train_fp32<CF>(
                        nd, nid, h, cfreach, stride, policy_regrets, H_opp, pass_player
                    );
                }
                if constexpr (ALGO == ALGO_PDCFR_PLUS_REACH) {
                    for (uint32_t h = tid; h < H_hero; h += (uint32_t)BLOCK_THREADS) {
                        down_hero_reach_fp32(
                            nd, nid, h, hero_reach, stride, pred_regrets, H_hero, pass_player, s_nodes
                        );
                    }
                }
            }
        }
        __syncthreads();
    }

    // 3. Terminal pass (each terminal zeroes its own cfv_row[0..H_hero))
    if constexpr (WARP_TERM) {
        const uint32_t warp_stride = 52u + 3u * smem_m;
        float* w_minus    = dyn_smem + warp_id * warp_stride;
        float* w_pref     = w_minus + 52u;
        float* w_card_cfr = w_pref + smem_m;
        for (uint32_t ti = warp_id; ti < sd.num_terminals; ti += NUM_WARPS) {
            const uint32_t nid = s_terms[ti];
            const NodeV2 nd = s_nodes[nid];
            const CF* cfr_row = cfreach + (size_t)nid * stride;
            CF* cfv_row = cfv + (size_t)nid * stride;
            if (nd.flags & NODE_FLAG_FOLD) {
                fold_warp<CF, float>(
                    nd, cfr_row, cfv_row, sd, river_slots, river_valid_hdr, river_valid,
                    turn_valid, bucket_hdr, bucket_opp_hand, turn_bucket_hdr, turn_bucket_opp_hand,
                    cards, same_hand, pass_player, w_minus
                );
            } else {
                showdown_warp<CF, float>(
                    nd, cfr_row, cfv_row, sd, river_slots, sr_hdr, sr, hero_bounds,
                    bucket_hdr, bucket_opp_hand, cards, pass_player, w_pref, w_card_cfr
                );
            }
        }
        __syncthreads();
    } else {
        float* s_pref     = dyn_smem;
        float* s_card_cfr = dyn_smem + smem_m;
        for (uint32_t ti = 0; ti < sd.num_terminals; ti++) {
            const uint32_t nid = s_terms[ti];
            const NodeV2 nd = s_nodes[nid];
            const CF* cfr_row = cfreach + (size_t)nid * stride;
            CF* cfv_row = cfv + (size_t)nid * stride;
            if (nd.flags & NODE_FLAG_FOLD) {
                fold_block<CF, float, BLOCK_THREADS>(
                    nd, cfr_row, cfv_row, sd, river_slots, river_valid_hdr, river_valid,
                    turn_valid, bucket_hdr, bucket_opp_hand, turn_bucket_hdr, turn_bucket_opp_hand,
                    cards, same_hand, pass_player, s_sum, s_minus
                );
            } else {
                showdown_block<CF, float, BLOCK_THREADS>(
                    nd, cfr_row, cfv_row, sd, river_slots, sr_hdr, sr, hero_bounds,
                    bucket_hdr, bucket_opp_hand, cards, pass_player, s_pref, s_card_cfr, s_warp
                );
            }
        }
    }

    // 4. Up-sweep level by level (reverse, warp-per-node when ln >= NUM_WARPS)
    for (int lvl = (int)sd.num_levels - 1; lvl >= 0; lvl--) {
        const uint32_t l0 = s_levels[lvl];
        const uint32_t l1 = s_levels[lvl + 1u];
        const uint32_t ln = l1 - l0;
        if (ln >= NUM_WARPS) {
            for (uint32_t ni = l0 + warp_id; ni < l1; ni += NUM_WARPS) {
                const uint32_t nid = s_topo[ni];
                const NodeV2 nd = s_nodes[nid];
                for (uint32_t h = lane; h < H_hero; h += 32u) {
                    up_node_train_fp32<CF, ALGO>(
                        nd, nid, h, cfv, stride, regrets, pred_regrets, strategy, hero_reach, H_hero,
                        alpha, beta, gamma, pass_player, sd, iso_rep, iso_perm
                    );
                }
            }
        } else {
            for (uint32_t ni = l0; ni < l1; ni++) {
                const uint32_t nid = s_topo[ni];
                const NodeV2 nd = s_nodes[nid];
                for (uint32_t h = tid; h < H_hero; h += (uint32_t)BLOCK_THREADS) {
                    up_node_train_fp32<CF, ALGO>(
                        nd, nid, h, cfv, stride, regrets, pred_regrets, strategy, hero_reach, H_hero,
                        alpha, beta, gamma, pass_player, sd, iso_rep, iso_perm
                    );
                }
            }
        }
        __syncthreads();
    }
}

template <typename CF, int BLOCK_THREADS, bool WARP_TERM, uint8_t ALGO>
__global__ void multispot_cfr_kernel(
    const SpotDescV2* __restrict__ descs,
    uint32_t num_spots,
    const NodeV2* __restrict__ all_nodes,
    const uint32_t* __restrict__ all_topo,
    const uint32_t* __restrict__ all_levels,
    const uint32_t* __restrict__ all_terms,
    CF* __restrict__ all_cfreach,
    CF* __restrict__ all_cfv,
    float* __restrict__ all_regrets,
    float* __restrict__ all_pred_regrets,
    float* __restrict__ all_strategy,
    float* __restrict__ all_hero_reach,
    const float* __restrict__ all_iw,
    const uint8_t* __restrict__ all_river_slots,
    const uint32_t* __restrict__ all_river_valid_hdr,
    const uint16_t* __restrict__ all_river_valid,
    const uint16_t* __restrict__ all_turn_valid,
    const uint32_t* __restrict__ all_sr_hdr,
    const StrengthItemV2* __restrict__ all_sr,
    const HeroBoundV2* __restrict__ all_hero_bounds,
    const uint32_t* __restrict__ all_bucket_hdr,
    const uint16_t* __restrict__ all_bucket_opp_hand,
    const uint32_t* __restrict__ all_turn_bucket_hdr,
    const uint16_t* __restrict__ all_turn_bucket_opp_hand,
    const uint8_t* __restrict__ all_cards,
    const uint16_t* __restrict__ all_same_hand,
    const uint16_t* __restrict__ all_iso_rep,
    const uint16_t* __restrict__ all_iso_perm,
    const float* __restrict__ discount,
    uint32_t iter_start,
    uint32_t iter_end,
    uint32_t smem_m
) {
    const uint32_t spot_idx = blockIdx.x;
    if (spot_idx >= num_spots) {
        return;
    }

    const SpotDescV2 sd = descs[spot_idx];
    const NodeV2* s_nodes   = all_nodes  + sd.node_off;
    const uint32_t* s_topo  = all_topo   + sd.topo_off;
    const uint32_t* s_lvls  = all_levels + sd.level_off;
    const uint32_t* s_terms = all_terms  + sd.term_off;

    CF* cfreach         = all_cfreach + sd.scratch_off;
    CF* cfv             = all_cfv     + sd.scratch_off;
    float* regrets      = all_regrets + sd.strat_off;
    float* pred_regrets = (ALGO == ALGO_DCFR_PLUS) ? nullptr : (all_pred_regrets + sd.strat_off);
    float* strategy     = all_strategy + sd.strat_off;
    float* hero_reach   = (ALGO == ALGO_PDCFR_PLUS_REACH) ? (all_hero_reach + sd.scratch_off) : nullptr;

    extern __shared__ uint64_t dyn_smem_raw[];
    float* dyn_smem = reinterpret_cast<float*>(dyn_smem_raw);

    __shared__ float s_sum;
    __shared__ float s_minus[52];
    __shared__ float s_warp[8];

    // CFR iteration chunk [iter_start, iter_end)
    for (uint32_t it = iter_start; it < iter_end; it++) {
        const float alpha = discount[it * 3u + 0u];
        const float beta  = discount[it * 3u + 1u];
        const float gamma = discount[it * 3u + 2u];
        for (int player = 0; player < 2; player++) {
            run_one_train_pass<CF, BLOCK_THREADS, WARP_TERM, ALGO>(
                sd, s_nodes, s_topo, s_lvls, s_terms,
                cfreach, cfv, regrets, pred_regrets, strategy, hero_reach,
                all_iw, all_river_slots, all_river_valid_hdr, all_river_valid, all_turn_valid,
                all_sr_hdr, all_sr, all_hero_bounds, all_bucket_hdr, all_bucket_opp_hand,
                all_turn_bucket_hdr, all_turn_bucket_opp_hand,
                all_cards, all_same_hand, all_iso_rep, all_iso_perm,
                player, alpha, beta, gamma,
                smem_m, dyn_smem, &s_sum, s_minus, s_warp
            );
        }
    }
}

template <typename CF>
__device__ __forceinline__ void down_node_eval_fp64(
    const NodeV2& nd,
    uint32_t nid,
    uint32_t h,
    CF* cfreach,
    uint32_t stride,
    const float* strategy,
    uint32_t reg_stride,
    int pass_player
) {
    if (nd.flags & NODE_FLAG_TERMINAL) {
        return;
    }
    const uint32_t cs = nd.children_start;
    const uint32_t na = nd.num_actions;
    const double my = (double)cf_load<CF>(cfreach, (size_t)nid * stride + h);

    // Check is_chance BEFORE na == 1.
    if (nd.flags & NODE_FLAG_CHANCE) {
        const float scaled = (float)(my / (double)nd.cf);
        for (uint32_t a = 0; a < na; a++) {
            cf_store<CF>(cfreach, (size_t)(cs + a) * stride + h, scaled);
        }
        return;
    }

    if (na == 1u) {
        cf_store<CF>(cfreach, (size_t)cs * stride + h, (float)my);
        return;
    }

    if ((int)(nd.player & 3u) != pass_player) {
        const uint32_t off = nd.strat_offset;
        double p[V2_MAX_ACTIONS];
        double denom = 0.0;
        for (uint32_t a = 0; a < na; a++) {
            const double v = (double)strategy[off + (size_t)a * reg_stride + h];
            p[a] = v;
            denom += v;
        }
        if (denom > 0.0) {
            for (uint32_t a = 0; a < na; a++) {
                cf_store<CF>(cfreach, (size_t)(cs + a) * stride + h, (float)(my * (p[a] / denom)));
            }
        } else {
            const float u = (float)(my / (double)na);
            for (uint32_t a = 0; a < na; a++) {
                cf_store<CF>(cfreach, (size_t)(cs + a) * stride + h, u);
            }
        }
    } else {
        for (uint32_t a = 0; a < na; a++) {
            cf_store<CF>(cfreach, (size_t)(cs + a) * stride + h, (float)my);
        }
    }
}

template <typename CF>
__device__ __forceinline__ void up_node_eval_fp64(
    const NodeV2& nd,
    uint32_t nid,
    uint32_t h,
    CF* cfv,
    uint32_t stride,
    const float* strategy,
    uint32_t reg_stride,
    int pass_player,
    const SpotDescV2& sd,
    const uint16_t* iso_rep,
    const uint16_t* iso_perm
) {
    if (nd.flags & NODE_FLAG_TERMINAL) {
        return;
    }
    const uint32_t cs = nd.children_start;
    const uint32_t na = nd.num_actions;

    // Check is_chance BEFORE na == 1.
    if (nd.flags & NODE_FLAG_CHANCE) {
        double acc = 0.0;
        for (uint32_t a = 0; a < na; a++) {
            acc += (double)cf_load<CF>(cfv, (size_t)(cs + a) * stride + h);
        }
        for (uint32_t e = 0; e < sd.iso_len; e++) {
            const uint32_t rep = iso_rep[sd.iso_rep_off + e];
            const uint32_t src = iso_perm[sd.iso_perm_off + (size_t)(e * 2u + (uint32_t)pass_player) * stride + h];
            acc += (double)cf_load<CF>(cfv, (size_t)(cs + rep) * stride + src);
        }
        cf_store<CF>(cfv, (size_t)nid * stride + h, (float)acc);
        return;
    }

    if (na == 1u) {
        cf_store<CF>(cfv, (size_t)nid * stride + h, cf_load<CF>(cfv, (size_t)cs * stride + h));
        return;
    }

    if ((int)(nd.player & 3u) == pass_player) {
        const uint32_t off = nd.strat_offset;
        double cv[V2_MAX_ACTIONS];
        double sig[V2_MAX_ACTIONS];
        double denom = 0.0;
        for (uint32_t a = 0; a < na; a++) {
            cv[a] = (double)cf_load<CF>(cfv, (size_t)(cs + a) * stride + h);
            const double v = (double)strategy[off + (size_t)a * reg_stride + h];
            sig[a] = v;
            denom += v;
        }
        double ncfv = 0.0;
        if (denom > 0.0) {
            for (uint32_t a = 0; a < na; a++) {
                ncfv += (sig[a] / denom) * cv[a];
            }
        } else {
            const double u = 1.0 / (double)na;
            for (uint32_t a = 0; a < na; a++) {
                ncfv += u * cv[a];
            }
        }
        cf_store<CF>(cfv, (size_t)nid * stride + h, (float)ncfv);
    } else {
        double s = 0.0;
        for (uint32_t a = 0; a < na; a++) {
            s += (double)cf_load<CF>(cfv, (size_t)(cs + a) * stride + h);
        }
        cf_store<CF>(cfv, (size_t)nid * stride + h, (float)s);
    }
}

template <typename CF, int BLOCK_THREADS, bool WARP_TERM>
__global__ void multispot_eval_fp64_kernel(
    const SpotDescV2* __restrict__ descs,
    uint32_t num_spots,
    const NodeV2* __restrict__ all_nodes,
    const uint32_t* __restrict__ all_topo,
    const uint32_t* __restrict__ all_levels,
    const uint32_t* __restrict__ all_terms,
    CF* __restrict__ all_cfreach,
    CF* __restrict__ all_cfv,
    const float* __restrict__ all_strategy,
    const float* __restrict__ all_iw,
    const uint8_t* __restrict__ all_river_slots,
    const uint32_t* __restrict__ all_river_valid_hdr,
    const uint16_t* __restrict__ all_river_valid,
    const uint16_t* __restrict__ all_turn_valid,
    const uint32_t* __restrict__ all_sr_hdr,
    const StrengthItemV2* __restrict__ all_sr,
    const HeroBoundV2* __restrict__ all_hero_bounds,
    const uint32_t* __restrict__ all_bucket_hdr,
    const uint16_t* __restrict__ all_bucket_opp_hand,
    const uint32_t* __restrict__ all_turn_bucket_hdr,
    const uint16_t* __restrict__ all_turn_bucket_opp_hand,
    const uint8_t* __restrict__ all_cards,
    const uint16_t* __restrict__ all_same_hand,
    const uint16_t* __restrict__ all_iso_rep,
    const uint16_t* __restrict__ all_iso_perm,
    uint32_t smem_m,
    float* __restrict__ out_root_cfv
) {
    const uint32_t spot_idx = blockIdx.x;
    if (spot_idx >= num_spots) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_id = tid >> 5;
    constexpr uint32_t NUM_WARPS = (uint32_t)BLOCK_THREADS >> 5;

    const SpotDescV2 sd = descs[spot_idx];
    const NodeV2* s_nodes   = all_nodes  + sd.node_off;
    const uint32_t* s_topo  = all_topo   + sd.topo_off;
    const uint32_t* s_lvls  = all_levels + sd.level_off;
    const uint32_t* s_terms = all_terms  + sd.term_off;

    CF* cfreach           = all_cfreach  + sd.scratch_off;
    CF* cfv               = all_cfv      + sd.scratch_off;
    const float* strategy = all_strategy + sd.strat_off;

    extern __shared__ uint64_t dyn_smem_raw[];
    double* dyn_smem = reinterpret_cast<double*>(dyn_smem_raw);

    __shared__ double s_sum;
    __shared__ double s_minus[52];
    __shared__ double s_warp[8];

    for (int pass_player = 0; pass_player < 2; pass_player++) {
        const int opp = pass_player ^ 1;
        const uint32_t H_opp  = (opp == 0) ? sd.h0 : sd.h1;
        const uint32_t H_hero = (pass_player == 0) ? sd.h0 : sd.h1;
        const uint32_t stride = sd.stride;
        const float* iw_opp = all_iw + ((opp == 0) ? sd.iw0_off : sd.iw1_off);

        for (uint32_t h = tid; h < H_opp; h += (uint32_t)BLOCK_THREADS) {
            cf_store<CF>(cfreach, (size_t)sd.root_index * stride + h, iw_opp[h]);
        }
        __syncthreads();

        for (uint32_t lvl = 0; lvl < sd.num_levels; lvl++) {
            const uint32_t l0 = s_lvls[lvl];
            const uint32_t l1 = s_lvls[lvl + 1u];
            const uint32_t ln = l1 - l0;
            if (ln >= NUM_WARPS) {
                for (uint32_t ni = l0 + warp_id; ni < l1; ni += NUM_WARPS) {
                    const uint32_t nid = s_topo[ni];
                    const NodeV2 nd = s_nodes[nid];
                    for (uint32_t h = lane; h < H_opp; h += 32u) {
                        down_node_eval_fp64<CF>(nd, nid, h, cfreach, stride, strategy, H_opp, pass_player);
                    }
                }
            } else {
                for (uint32_t ni = l0; ni < l1; ni++) {
                    const uint32_t nid = s_topo[ni];
                    const NodeV2 nd = s_nodes[nid];
                    for (uint32_t h = tid; h < H_opp; h += (uint32_t)BLOCK_THREADS) {
                        down_node_eval_fp64<CF>(nd, nid, h, cfreach, stride, strategy, H_opp, pass_player);
                    }
                }
            }
            __syncthreads();
        }

        if constexpr (WARP_TERM) {
            const uint32_t warp_stride = 52u + 3u * smem_m;
            double* w_minus    = dyn_smem + warp_id * warp_stride;
            double* w_pref     = w_minus + 52u;
            double* w_card_cfr = w_pref + smem_m;
            for (uint32_t ti = warp_id; ti < sd.num_terminals; ti += NUM_WARPS) {
                const uint32_t nid = s_terms[ti];
                const NodeV2 nd = s_nodes[nid];
                const CF* cfr_row = cfreach + (size_t)nid * stride;
                CF* cfv_row = cfv + (size_t)nid * stride;
                if (nd.flags & NODE_FLAG_FOLD) {
                    fold_warp<CF, double>(
                        nd, cfr_row, cfv_row, sd, all_river_slots, all_river_valid_hdr, all_river_valid,
                        all_turn_valid, all_bucket_hdr, all_bucket_opp_hand,
                        all_turn_bucket_hdr, all_turn_bucket_opp_hand,
                        all_cards, all_same_hand, pass_player, w_minus
                    );
                } else {
                    showdown_warp<CF, double>(
                        nd, cfr_row, cfv_row, sd, all_river_slots, all_sr_hdr, all_sr, all_hero_bounds,
                        all_bucket_hdr, all_bucket_opp_hand, all_cards, pass_player, w_pref, w_card_cfr
                    );
                }
            }
            __syncthreads();
        } else {
            double* s_pref     = dyn_smem;
            double* s_card_cfr = dyn_smem + smem_m;
            for (uint32_t ti = 0; ti < sd.num_terminals; ti++) {
                const uint32_t nid = s_terms[ti];
                const NodeV2 nd = s_nodes[nid];
                const CF* cfr_row = cfreach + (size_t)nid * stride;
                CF* cfv_row = cfv + (size_t)nid * stride;
                if (nd.flags & NODE_FLAG_FOLD) {
                    fold_block<CF, double, BLOCK_THREADS>(
                        nd, cfr_row, cfv_row, sd, all_river_slots, all_river_valid_hdr, all_river_valid,
                        all_turn_valid, all_bucket_hdr, all_bucket_opp_hand,
                        all_turn_bucket_hdr, all_turn_bucket_opp_hand,
                        all_cards, all_same_hand, pass_player, &s_sum, s_minus
                    );
                } else {
                    showdown_block<CF, double, BLOCK_THREADS>(
                        nd, cfr_row, cfv_row, sd, all_river_slots, all_sr_hdr, all_sr, all_hero_bounds,
                        all_bucket_hdr, all_bucket_opp_hand, all_cards, pass_player, s_pref, s_card_cfr, s_warp
                    );
                }
            }
        }

        for (int lvl = (int)sd.num_levels - 1; lvl >= 0; lvl--) {
            const uint32_t l0 = s_lvls[lvl];
            const uint32_t l1 = s_lvls[lvl + 1u];
            const uint32_t ln = l1 - l0;
            if (ln >= NUM_WARPS) {
                for (uint32_t ni = l0 + warp_id; ni < l1; ni += NUM_WARPS) {
                    const uint32_t nid = s_topo[ni];
                    const NodeV2 nd = s_nodes[nid];
                    for (uint32_t h = lane; h < H_hero; h += 32u) {
                        up_node_eval_fp64<CF>(
                            nd, nid, h, cfv, stride, strategy, H_hero, pass_player,
                            sd, all_iso_rep, all_iso_perm
                        );
                    }
                }
            } else {
                for (uint32_t ni = l0; ni < l1; ni++) {
                    const uint32_t nid = s_topo[ni];
                    const NodeV2 nd = s_nodes[nid];
                    for (uint32_t h = tid; h < H_hero; h += (uint32_t)BLOCK_THREADS) {
                        up_node_eval_fp64<CF>(
                            nd, nid, h, cfv, stride, strategy, H_hero, pass_player,
                            sd, all_iso_rep, all_iso_perm
                        );
                    }
                }
            }
            __syncthreads();
        }

        const uint32_t out_off = (pass_player == 0) ? sd.out_cfv0_off : sd.out_cfv1_off;
        for (uint32_t h = tid; h < H_hero; h += (uint32_t)BLOCK_THREADS) {
            out_root_cfv[out_off + h] = cf_load<CF>(cfv, (size_t)sd.root_index * stride + h);
        }
        __syncthreads();
    }
}

namespace {

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t cap = 0;

    cudaError_t ensure(size_t n) {
        if (n <= cap) {
            return cudaSuccess;
        }
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            cap = 0;
        }
        size_t alloc_n = (n == 0) ? 1 : n;
        cudaError_t e = cudaMalloc(&ptr, alloc_n * sizeof(T));
        if (e != cudaSuccess) {
            return e;
        }
        cap = alloc_n;
        return cudaSuccess;
    }

    void free_buf() {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            cap = 0;
        }
    }
};

struct GpuV2Context {
    int32_t device_id = 0;
    int32_t cc_major = 0;
    int32_t max_smem_per_block_optin = 48 * 1024;

    cudaStream_t stream = nullptr;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_h2d = nullptr;
    cudaEvent_t ev_chunk_start = nullptr;
    cudaEvent_t ev_chunk_end = nullptr;
    cudaEvent_t ev_d2h_start = nullptr;
    cudaEvent_t ev_d2h_end = nullptr;

    DevBuf<SpotDescV2>     descs;
    DevBuf<NodeV2>         nodes;
    DevBuf<uint32_t>       topo;
    DevBuf<uint32_t>       levels;
    DevBuf<uint32_t>       terms;
    DevBuf<uint8_t>        cfreach_bytes;
    DevBuf<uint8_t>        cfv_bytes;
    DevBuf<float>          regrets;
    DevBuf<float>          pred_regrets;
    DevBuf<float>          strategy;
    DevBuf<float>          hero_reach;
    DevBuf<float>          iw;
    DevBuf<uint8_t>        cards;
    DevBuf<uint16_t>       same_hand;
    DevBuf<uint16_t>       turn_valid;
    DevBuf<uint8_t>        river_slots;
    DevBuf<uint32_t>       river_valid_hdr;
    DevBuf<uint16_t>       river_valid;
    DevBuf<uint32_t>       sr_hdr;
    DevBuf<StrengthItemV2> sr;
    DevBuf<HeroBoundV2>    hero_bounds;
    DevBuf<uint32_t>       bucket_hdr;
    DevBuf<uint16_t>       bucket_opp_hand;
    DevBuf<uint32_t>       turn_bucket_hdr;
    DevBuf<uint16_t>       turn_bucket_opp_hand;
    DevBuf<uint16_t>       iso_rep;
    DevBuf<uint16_t>       iso_perm;
    DevBuf<float>          discount;
    DevBuf<float>          out_cfv;

    ~GpuV2Context() {
        descs.free_buf();
        nodes.free_buf();
        topo.free_buf();
        levels.free_buf();
        terms.free_buf();
        cfreach_bytes.free_buf();
        cfv_bytes.free_buf();
        regrets.free_buf();
        pred_regrets.free_buf();
        strategy.free_buf();
        hero_reach.free_buf();
        iw.free_buf();
        cards.free_buf();
        same_hand.free_buf();
        turn_valid.free_buf();
        river_slots.free_buf();
        river_valid_hdr.free_buf();
        river_valid.free_buf();
        sr_hdr.free_buf();
        sr.free_buf();
        hero_bounds.free_buf();
        bucket_hdr.free_buf();
        bucket_opp_hand.free_buf();
        turn_bucket_hdr.free_buf();
        turn_bucket_opp_hand.free_buf();
        iso_rep.free_buf();
        iso_perm.free_buf();
        discount.free_buf();
        out_cfv.free_buf();

        if (ev_start)       cudaEventDestroy(ev_start);
        if (ev_h2d)         cudaEventDestroy(ev_h2d);
        if (ev_chunk_start) cudaEventDestroy(ev_chunk_start);
        if (ev_chunk_end)   cudaEventDestroy(ev_chunk_end);
        if (ev_d2h_start)   cudaEventDestroy(ev_d2h_start);
        if (ev_d2h_end)     cudaEventDestroy(ev_d2h_end);
        if (stream)         cudaStreamDestroy(stream);
    }
};

template <typename CF, int BLOCK_THREADS, bool WARP_TERM, uint8_t ALGO>
cudaError_t launch_train_typed(
    GpuV2Context* ctx,
    const BatchBuffersV2* b,
    size_t dyn_smem_bytes,
    uint32_t iter_start,
    uint32_t iter_end,
    uint32_t smem_m
) {
    if (dyn_smem_bytes > 48u * 1024u) {
        cudaError_t attr_e = cudaFuncSetAttribute(
            multispot_cfr_kernel<CF, BLOCK_THREADS, WARP_TERM, ALGO>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)dyn_smem_bytes
        );
        if (attr_e != cudaSuccess) {
            return attr_e;
        }
    }
    multispot_cfr_kernel<CF, BLOCK_THREADS, WARP_TERM, ALGO><<<b->num_spots, BLOCK_THREADS, dyn_smem_bytes, ctx->stream>>>(
        ctx->descs.ptr,
        b->num_spots,
        ctx->nodes.ptr,
        ctx->topo.ptr,
        ctx->levels.ptr,
        ctx->terms.ptr,
        (CF*)ctx->cfreach_bytes.ptr,
        (CF*)ctx->cfv_bytes.ptr,
        ctx->regrets.ptr,
        ctx->pred_regrets.ptr,
        ctx->strategy.ptr,
        ctx->hero_reach.ptr,
        ctx->iw.ptr,
        ctx->river_slots.ptr,
        ctx->river_valid_hdr.ptr,
        ctx->river_valid.ptr,
        ctx->turn_valid.ptr,
        ctx->sr_hdr.ptr,
        ctx->sr.ptr,
        ctx->hero_bounds.ptr,
        ctx->bucket_hdr.ptr,
        ctx->bucket_opp_hand.ptr,
        ctx->turn_bucket_hdr.ptr,
        ctx->turn_bucket_opp_hand.ptr,
        ctx->cards.ptr,
        ctx->same_hand.ptr,
        ctx->iso_rep.ptr,
        ctx->iso_perm.ptr,
        ctx->discount.ptr,
        iter_start,
        iter_end,
        smem_m
    );
    return cudaGetLastError();
}

template <typename CF, uint8_t ALGO>
cudaError_t launch_train_algo(
    GpuV2Context* ctx,
    const BatchBuffersV2* b,
    uint32_t smem_m,
    size_t dyn_smem_bytes,
    bool warp_term,
    uint32_t iter_start,
    uint32_t iter_end
) {
    if (warp_term) {
        switch (b->block_threads) {
            case 64:  return launch_train_typed<CF, 64,  true, ALGO>(ctx, b, dyn_smem_bytes, iter_start, iter_end, smem_m);
            case 128: return launch_train_typed<CF, 128, true, ALGO>(ctx, b, dyn_smem_bytes, iter_start, iter_end, smem_m);
            case 256: return launch_train_typed<CF, 256, true, ALGO>(ctx, b, dyn_smem_bytes, iter_start, iter_end, smem_m);
            default:  return (cudaError_t)996;
        }
    } else {
        switch (b->block_threads) {
            case 64:  return launch_train_typed<CF, 64,  false, ALGO>(ctx, b, dyn_smem_bytes, iter_start, iter_end, smem_m);
            case 128: return launch_train_typed<CF, 128, false, ALGO>(ctx, b, dyn_smem_bytes, iter_start, iter_end, smem_m);
            case 256: return launch_train_typed<CF, 256, false, ALGO>(ctx, b, dyn_smem_bytes, iter_start, iter_end, smem_m);
            default:  return (cudaError_t)996;
        }
    }
}

cudaError_t launch_train_dispatch(
    GpuV2Context* ctx,
    const BatchBuffersV2* b,
    uint32_t smem_m,
    size_t dyn_smem_bytes,
    bool warp_term,
    uint32_t iter_start,
    uint32_t iter_end
) {
    if (b->algo == ALGO_DCFR_PLUS) {
        if (b->use_bf16_cf) {
            return launch_train_algo<__nv_bfloat16, ALGO_DCFR_PLUS>(ctx, b, smem_m, dyn_smem_bytes, warp_term, iter_start, iter_end);
        } else {
            return launch_train_algo<float, ALGO_DCFR_PLUS>(ctx, b, smem_m, dyn_smem_bytes, warp_term, iter_start, iter_end);
        }
    } else if (b->algo == ALGO_PDCFR_PLUS) {
        return launch_train_algo<float, ALGO_PDCFR_PLUS>(ctx, b, smem_m, dyn_smem_bytes, warp_term, iter_start, iter_end);
    } else if (b->algo == ALGO_PDCFR_PLUS_REACH) {
        return launch_train_algo<float, ALGO_PDCFR_PLUS_REACH>(ctx, b, smem_m, dyn_smem_bytes, warp_term, iter_start, iter_end);
    } else {
        return (cudaError_t)994;
    }
}

template <typename CF, int BLOCK_THREADS, bool WARP_TERM>
cudaError_t launch_eval_typed(
    GpuV2Context* ctx,
    const BatchBuffersV2* b,
    size_t dyn_smem_bytes,
    uint32_t smem_m
) {
    if (dyn_smem_bytes > 48u * 1024u) {
        cudaError_t attr_e = cudaFuncSetAttribute(
            multispot_eval_fp64_kernel<CF, BLOCK_THREADS, WARP_TERM>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)dyn_smem_bytes
        );
        if (attr_e != cudaSuccess) {
            return attr_e;
        }
    }
    multispot_eval_fp64_kernel<CF, BLOCK_THREADS, WARP_TERM><<<b->num_spots, BLOCK_THREADS, dyn_smem_bytes, ctx->stream>>>(
        ctx->descs.ptr,
        b->num_spots,
        ctx->nodes.ptr,
        ctx->topo.ptr,
        ctx->levels.ptr,
        ctx->terms.ptr,
        (CF*)ctx->cfreach_bytes.ptr,
        (CF*)ctx->cfv_bytes.ptr,
        ctx->strategy.ptr,
        ctx->iw.ptr,
        ctx->river_slots.ptr,
        ctx->river_valid_hdr.ptr,
        ctx->river_valid.ptr,
        ctx->turn_valid.ptr,
        ctx->sr_hdr.ptr,
        ctx->sr.ptr,
        ctx->hero_bounds.ptr,
        ctx->bucket_hdr.ptr,
        ctx->bucket_opp_hand.ptr,
        ctx->turn_bucket_hdr.ptr,
        ctx->turn_bucket_opp_hand.ptr,
        ctx->cards.ptr,
        ctx->same_hand.ptr,
        ctx->iso_rep.ptr,
        ctx->iso_perm.ptr,
        smem_m,
        ctx->out_cfv.ptr
    );
    return cudaGetLastError();
}

cudaError_t launch_eval_dispatch(
    GpuV2Context* ctx,
    const BatchBuffersV2* b,
    uint32_t smem_m,
    size_t dyn_smem_bytes,
    bool warp_term
) {
    if (b->use_bf16_cf) {
        if (warp_term) {
            switch (b->block_threads) {
                case 64:  return launch_eval_typed<__nv_bfloat16, 64,  true>(ctx, b, dyn_smem_bytes, smem_m);
                case 128: return launch_eval_typed<__nv_bfloat16, 128, true>(ctx, b, dyn_smem_bytes, smem_m);
                case 256: return launch_eval_typed<__nv_bfloat16, 256, true>(ctx, b, dyn_smem_bytes, smem_m);
                default:  return (cudaError_t)996;
            }
        } else {
            switch (b->block_threads) {
                case 64:  return launch_eval_typed<__nv_bfloat16, 64,  false>(ctx, b, dyn_smem_bytes, smem_m);
                case 128: return launch_eval_typed<__nv_bfloat16, 128, false>(ctx, b, dyn_smem_bytes, smem_m);
                case 256: return launch_eval_typed<__nv_bfloat16, 256, false>(ctx, b, dyn_smem_bytes, smem_m);
                default:  return (cudaError_t)996;
            }
        }
    } else {
        if (warp_term) {
            switch (b->block_threads) {
                case 64:  return launch_eval_typed<float, 64,  true>(ctx, b, dyn_smem_bytes, smem_m);
                case 128: return launch_eval_typed<float, 128, true>(ctx, b, dyn_smem_bytes, smem_m);
                case 256: return launch_eval_typed<float, 256, true>(ctx, b, dyn_smem_bytes, smem_m);
                default:  return (cudaError_t)996;
            }
        } else {
            switch (b->block_threads) {
                case 64:  return launch_eval_typed<float, 64,  false>(ctx, b, dyn_smem_bytes, smem_m);
                case 128: return launch_eval_typed<float, 128, false>(ctx, b, dyn_smem_bytes, smem_m);
                case 256: return launch_eval_typed<float, 256, false>(ctx, b, dyn_smem_bytes, smem_m);
                default:  return (cudaError_t)996;
            }
        }
    }
}

} // namespace

extern "C" void* slab_gpu_v2_create() {
    auto* ctx = new GpuV2Context();
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) {
        delete ctx;
        return nullptr;
    }
    ctx->device_id = dev_id;
    if (cudaDeviceGetAttribute(&ctx->cc_major, cudaDevAttrComputeCapabilityMajor, dev_id) != cudaSuccess) {
        ctx->cc_major = 0;
    }
    int optin = 0;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_id) == cudaSuccess && optin > 0) {
        ctx->max_smem_per_block_optin = optin;
    }
    if (cudaStreamCreate(&ctx->stream) != cudaSuccess ||
        cudaEventCreate(&ctx->ev_start) != cudaSuccess ||
        cudaEventCreate(&ctx->ev_h2d) != cudaSuccess ||
        cudaEventCreate(&ctx->ev_chunk_start) != cudaSuccess ||
        cudaEventCreate(&ctx->ev_chunk_end) != cudaSuccess ||
        cudaEventCreate(&ctx->ev_d2h_start) != cudaSuccess ||
        cudaEventCreate(&ctx->ev_d2h_end) != cudaSuccess) {
        delete ctx;
        return nullptr;
    }
    return ctx;
}

extern "C" int slab_gpu_v2_query_device(void* raw_ctx, GpuV2DeviceInfo* out) {
    if (!out) {
        return 997;
    }
    std::memset(out, 0, sizeof(GpuV2DeviceInfo));
    int dev_id = 0;
    if (raw_ctx) {
        dev_id = static_cast<GpuV2Context*>(raw_ctx)->device_id;
        cudaSetDevice(dev_id);
    } else {
        cudaError_t ge = cudaGetDevice(&dev_id);
        if (ge != cudaSuccess) {
            return (int)ge;
        }
    }
    out->device_id = dev_id;

    cudaDeviceProp prop{};
    cudaError_t pe = cudaGetDeviceProperties(&prop, dev_id);
    if (pe != cudaSuccess) {
        return (int)pe;
    }
    std::strncpy(out->name, prop.name, sizeof(out->name) - 1);
    out->name[sizeof(out->name) - 1] = '\0';

    auto attr = [dev_id](cudaDeviceAttr a, int fallback) -> int32_t {
        int val = 0;
        return (cudaDeviceGetAttribute(&val, a, dev_id) == cudaSuccess) ? (int32_t)val : (int32_t)fallback;
    };
    out->cc_major = attr(cudaDevAttrComputeCapabilityMajor, prop.major);
    out->cc_minor = attr(cudaDevAttrComputeCapabilityMinor, prop.minor);
    out->sm_count = attr(cudaDevAttrMultiProcessorCount, prop.multiProcessorCount);
    out->max_threads_per_sm = attr(cudaDevAttrMaxThreadsPerMultiProcessor, prop.maxThreadsPerMultiProcessor);
    out->regs_per_sm = attr(cudaDevAttrMaxRegistersPerMultiprocessor, prop.regsPerMultiprocessor);
    out->max_smem_per_block = attr(cudaDevAttrMaxSharedMemoryPerBlock, (int)prop.sharedMemPerBlock);
    out->max_smem_per_block_optin = attr(cudaDevAttrMaxSharedMemoryPerBlockOptin, (int)prop.sharedMemPerBlockOptin);
    out->l2_cache_bytes = attr(cudaDevAttrL2CacheSize, prop.l2CacheSize);
    out->kernel_exec_timeout_enabled = attr(cudaDevAttrKernelExecTimeout, 0);
    out->tcc_driver = attr(cudaDevAttrTccDriver, prop.tccDriver);

    int drv = 0, rt = 0;
    if (cudaDriverGetVersion(&drv) == cudaSuccess) {
        out->driver_version = (int32_t)drv;
    }
    if (cudaRuntimeGetVersion(&rt) == cudaSuccess) {
        out->runtime_version = (int32_t)rt;
    }

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        out->free_vram_bytes = (uint64_t)free_b;
        out->total_vram_bytes = (uint64_t)total_b;
    } else {
        out->total_vram_bytes = (uint64_t)prop.totalGlobalMem;
        out->free_vram_bytes = (uint64_t)prop.totalGlobalMem;
    }
    return 0;
}

extern "C" void slab_gpu_v2_destroy(void* raw_ctx) {
    if (raw_ctx) {
        delete static_cast<GpuV2Context*>(raw_ctx);
    }
}

extern "C" int slab_gpu_v2_solve_batch(
    void* raw_ctx,
    const BatchBuffersV2* b,
    float* out_root_cfv_host,
    BatchTimingV2* timing_out
) {
    if (!raw_ctx || !b || !out_root_cfv_host) {
        return 997;
    }
    if (b->num_spots == 0) {
        if (timing_out) {
            timing_out->h2d_ms = 0.0f;
            timing_out->kernel_ms = 0.0f;
            timing_out->d2h_ms = 0.0f;
        }
        return 0;
    }
    if (b->algo > ALGO_PDCFR_PLUS_REACH) {
        return 994;
    }
    if (b->algo != ALGO_DCFR_PLUS && b->use_bf16_cf != 0) {
        return 995;
    }
    auto* ctx = static_cast<GpuV2Context*>(raw_ctx);
    if (b->use_bf16_cf != 0 && ctx->cc_major > 0 && ctx->cc_major < 8) {
        return 993;
    }
    const size_t cf_elem_size = b->use_bf16_cf ? sizeof(__nv_bfloat16) : sizeof(float);

    #define CHECK_CUDA(expr) do { cudaError_t _e = (expr); if (_e != cudaSuccess) return (int)_e; } while (0)

    CHECK_CUDA(ctx->descs.ensure(b->num_spots));
    CHECK_CUDA(ctx->nodes.ensure(b->total_nodes));
    CHECK_CUDA(ctx->topo.ensure(b->total_topo));
    CHECK_CUDA(ctx->levels.ensure(b->total_levels));
    CHECK_CUDA(ctx->terms.ensure(b->total_terms));
    CHECK_CUDA(ctx->cfreach_bytes.ensure((size_t)b->total_scratch_elems * cf_elem_size));
    CHECK_CUDA(ctx->cfv_bytes.ensure((size_t)b->total_scratch_elems * cf_elem_size));
    CHECK_CUDA(ctx->regrets.ensure((size_t)b->total_strat_elems));
    CHECK_CUDA(ctx->strategy.ensure((size_t)b->total_strat_elems));
    if (b->algo != ALGO_DCFR_PLUS) {
        CHECK_CUDA(ctx->pred_regrets.ensure((size_t)b->total_strat_elems));
    }
    if (b->algo == ALGO_PDCFR_PLUS_REACH) {
        CHECK_CUDA(ctx->hero_reach.ensure((size_t)b->total_scratch_elems));
    }
    CHECK_CUDA(ctx->iw.ensure(b->total_iw));
    CHECK_CUDA(ctx->cards.ensure(b->total_cards));
    CHECK_CUDA(ctx->same_hand.ensure(b->total_same_hand));
    CHECK_CUDA(ctx->turn_valid.ensure(b->total_turn_valid));
    CHECK_CUDA(ctx->river_slots.ensure(b->total_river_slots));
    CHECK_CUDA(ctx->river_valid_hdr.ensure(b->total_river_valid_hdr));
    CHECK_CUDA(ctx->river_valid.ensure(b->total_river_valid));
    CHECK_CUDA(ctx->sr_hdr.ensure(b->total_sr_hdr));
    CHECK_CUDA(ctx->sr.ensure(b->total_sr));
    CHECK_CUDA(ctx->hero_bounds.ensure(b->total_hero_bounds));
    CHECK_CUDA(ctx->bucket_hdr.ensure(b->total_bucket_hdr));
    CHECK_CUDA(ctx->bucket_opp_hand.ensure(b->total_bucket_opp_hand));
    CHECK_CUDA(ctx->turn_bucket_hdr.ensure(b->total_turn_bucket_hdr));
    CHECK_CUDA(ctx->turn_bucket_opp_hand.ensure(b->total_turn_bucket_opp_hand));
    CHECK_CUDA(ctx->iso_rep.ensure(b->total_iso_rep));
    CHECK_CUDA(ctx->iso_perm.ensure(b->total_iso_perm));
    CHECK_CUDA(ctx->discount.ensure((size_t)b->n_iters * 3u));
    CHECK_CUDA(ctx->out_cfv.ensure(b->total_out_cfv));

    CHECK_CUDA(cudaEventRecord(ctx->ev_start, ctx->stream));

    CHECK_CUDA(cudaMemcpyAsync(ctx->descs.ptr, b->descs, sizeof(SpotDescV2) * b->num_spots, cudaMemcpyHostToDevice, ctx->stream));
    CHECK_CUDA(cudaMemcpyAsync(ctx->nodes.ptr, b->nodes, sizeof(NodeV2) * b->total_nodes, cudaMemcpyHostToDevice, ctx->stream));
    CHECK_CUDA(cudaMemcpyAsync(ctx->topo.ptr, b->topo, sizeof(uint32_t) * b->total_topo, cudaMemcpyHostToDevice, ctx->stream));
    CHECK_CUDA(cudaMemcpyAsync(ctx->levels.ptr, b->level_start, sizeof(uint32_t) * b->total_levels, cudaMemcpyHostToDevice, ctx->stream));
    if (b->total_terms > 0)
        CHECK_CUDA(cudaMemcpyAsync(ctx->terms.ptr, b->term_ids, sizeof(uint32_t) * b->total_terms, cudaMemcpyHostToDevice, ctx->stream));
    if (b->total_iw > 0)
        CHECK_CUDA(cudaMemcpyAsync(ctx->iw.ptr, b->iw, sizeof(float) * b->total_iw, cudaMemcpyHostToDevice, ctx->stream));
    if (b->total_cards > 0)
        CHECK_CUDA(cudaMemcpyAsync(ctx->cards.ptr, b->cards, sizeof(uint8_t) * b->total_cards, cudaMemcpyHostToDevice, ctx->stream));
    if (b->total_same_hand > 0)
        CHECK_CUDA(cudaMemcpyAsync(ctx->same_hand.ptr, b->same_hand, sizeof(uint16_t) * b->total_same_hand, cudaMemcpyHostToDevice, ctx->stream));
    if (b->total_turn_valid > 0)
        CHECK_CUDA(cudaMemcpyAsync(ctx->turn_valid.ptr, b->turn_valid, sizeof(uint16_t) * b->total_turn_valid, cudaMemcpyHostToDevice, ctx->stream));
    if (b->total_river_slots > 0)
        CHECK_CUDA(cudaMemcpyAsync(ctx->river_slots.ptr, b->river_slots, sizeof(uint8_t) * b->total_river_slots, cudaMemcpyHostToDevice, ctx->stream));
    if (b->total_river_valid_hdr > 0)
        CHECK_CUDA(cudaMemcpyAsync(ctx->river_valid_hdr.ptr, b->river_valid_hdr, sizeof(uint32_t) * b->total_river_valid_hdr, cudaMemcpyHostToDevice, ctx->stream));
    if (b->total_river_valid > 0)
        CHECK_CUDA(cudaMemcpyAsync(ctx->river_valid.ptr, b->river_valid, sizeof(uint16_t) * b->total_river_valid, cudaMemcpyHostToDevice, ctx->stream));
    if (b->total_sr_hdr > 0)
        CHECK_CUDA(cudaMemcpyAsync(ctx->sr_hdr.ptr, b->sr_hdr, sizeof(uint32_t) * b->total_sr_hdr, cudaMemcpyHostToDevice, ctx->stream));
    if (b->total_sr > 0)
        CHECK_CUDA(cudaMemcpyAsync(ctx->sr.ptr, b->sr, sizeof(StrengthItemV2) * b->total_sr, cudaMemcpyHostToDevice, ctx->stream));
    if (b->total_hero_bounds > 0)
        CHECK_CUDA(cudaMemcpyAsync(ctx->hero_bounds.ptr, b->hero_bounds, sizeof(HeroBoundV2) * b->total_hero_bounds, cudaMemcpyHostToDevice, ctx->stream));
    if (b->total_bucket_hdr > 0)
        CHECK_CUDA(cudaMemcpyAsync(ctx->bucket_hdr.ptr, b->bucket_hdr, sizeof(uint32_t) * b->total_bucket_hdr, cudaMemcpyHostToDevice, ctx->stream));
    if (b->total_bucket_opp_hand > 0)
        CHECK_CUDA(cudaMemcpyAsync(ctx->bucket_opp_hand.ptr, b->bucket_opp_hand, sizeof(uint16_t) * b->total_bucket_opp_hand, cudaMemcpyHostToDevice, ctx->stream));
    if (b->total_turn_bucket_hdr > 0)
        CHECK_CUDA(cudaMemcpyAsync(ctx->turn_bucket_hdr.ptr, b->turn_bucket_hdr, sizeof(uint32_t) * b->total_turn_bucket_hdr, cudaMemcpyHostToDevice, ctx->stream));
    if (b->total_turn_bucket_opp_hand > 0)
        CHECK_CUDA(cudaMemcpyAsync(ctx->turn_bucket_opp_hand.ptr, b->turn_bucket_opp_hand, sizeof(uint16_t) * b->total_turn_bucket_opp_hand, cudaMemcpyHostToDevice, ctx->stream));
    if (b->total_iso_rep > 0)
        CHECK_CUDA(cudaMemcpyAsync(ctx->iso_rep.ptr, b->iso_rep, sizeof(uint16_t) * b->total_iso_rep, cudaMemcpyHostToDevice, ctx->stream));
    if (b->total_iso_perm > 0)
        CHECK_CUDA(cudaMemcpyAsync(ctx->iso_perm.ptr, b->iso_perm, sizeof(uint16_t) * b->total_iso_perm, cudaMemcpyHostToDevice, ctx->stream));
    if (b->n_iters > 0)
        CHECK_CUDA(cudaMemcpyAsync(ctx->discount.ptr, b->discount, sizeof(float) * 3u * b->n_iters, cudaMemcpyHostToDevice, ctx->stream));

    if (b->total_strat_elems > 0) {
        CHECK_CUDA(cudaMemsetAsync(ctx->regrets.ptr, 0, sizeof(float) * (size_t)b->total_strat_elems, ctx->stream));
        CHECK_CUDA(cudaMemsetAsync(ctx->strategy.ptr, 0, sizeof(float) * (size_t)b->total_strat_elems, ctx->stream));
        if (b->algo != ALGO_DCFR_PLUS) {
            CHECK_CUDA(cudaMemsetAsync(ctx->pred_regrets.ptr, 0, sizeof(float) * (size_t)b->total_strat_elems, ctx->stream));
        }
    }

    CHECK_CUDA(cudaEventRecord(ctx->ev_h2d, ctx->stream));
    CHECK_CUDA(cudaStreamSynchronize(ctx->stream));

    float h2d_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&h2d_ms, ctx->ev_start, ctx->ev_h2d));

    const uint32_t smem_m = (b->max_m > 0u) ? b->max_m : 1u;
    const uint32_t num_warps = b->block_threads >> 5;
    if (num_warps == 0u || (b->block_threads & 31u) != 0u) {
        return 996;
    }
    const size_t optin_limit = (ctx->max_smem_per_block_optin > 2048)
        ? (size_t)(ctx->max_smem_per_block_optin - 2048)
        : (size_t)(48u * 1024u);
    const size_t train_warp_smem = (size_t)num_warps * (size_t)(52u + 3u * smem_m) * sizeof(float);
    const bool warp_term = (b->max_m <= 256u) && (train_warp_smem <= optin_limit);
    const size_t dyn_smem_bytes = warp_term
        ? train_warp_smem
        : ((size_t)3u * smem_m * sizeof(float));

    float total_kernel_ms = 0.0f;

    if (b->n_iters > 0u) {
        uint32_t it = 0u;
        uint32_t chunk_iters = (b->target_chunk_ms > 0u) ? 1u : b->n_iters;
        while (it < b->n_iters) {
            uint32_t it_next = it + chunk_iters;
            if (it_next > b->n_iters) {
                it_next = b->n_iters;
            }

            CHECK_CUDA(cudaEventRecord(ctx->ev_chunk_start, ctx->stream));
            CHECK_CUDA(launch_train_dispatch(ctx, b, smem_m, dyn_smem_bytes, warp_term, it, it_next));
            CHECK_CUDA(cudaEventRecord(ctx->ev_chunk_end, ctx->stream));
            CHECK_CUDA(cudaStreamSynchronize(ctx->stream));

            float chunk_ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&chunk_ms, ctx->ev_chunk_start, ctx->ev_chunk_end));
            total_kernel_ms += chunk_ms;

            it = it_next;
            if (it < b->n_iters) {
                if (b->target_chunk_ms > 0u) {
                    const uint32_t max_growth = (chunk_iters < 32u) ? (chunk_iters * 2u) : 64u;
                    if (chunk_ms > 0.5f) {
                        const float ratio = (float)b->target_chunk_ms / chunk_ms;
                        uint32_t next = (uint32_t)((float)chunk_iters * ratio);
                        if (next < 1u) next = 1u;
                        if (next > max_growth) next = max_growth;
                        if (next > 64u) next = 64u;
                        chunk_iters = next;
                    } else {
                        chunk_iters = max_growth;
                    }
                }
                if (b->yield_ms > 0u) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(b->yield_ms));
                }
            }
        }
    }

    // Dedicated FP64-accumulated final average-strategy evaluation pass.
    const size_t eval_warp_smem = (size_t)num_warps * (size_t)(52u + 3u * smem_m) * sizeof(double);
    const bool eval_warp_term = (b->max_m <= 256u) && (eval_warp_smem <= optin_limit);
    const size_t eval_smem_bytes = eval_warp_term
        ? eval_warp_smem
        : ((size_t)3u * smem_m * sizeof(double));
    CHECK_CUDA(cudaEventRecord(ctx->ev_chunk_start, ctx->stream));
    CHECK_CUDA(launch_eval_dispatch(ctx, b, smem_m, eval_smem_bytes, eval_warp_term));
    CHECK_CUDA(cudaEventRecord(ctx->ev_chunk_end, ctx->stream));
    CHECK_CUDA(cudaStreamSynchronize(ctx->stream));
    {
        float eval_ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&eval_ms, ctx->ev_chunk_start, ctx->ev_chunk_end));
        total_kernel_ms += eval_ms;
    }

    CHECK_CUDA(cudaEventRecord(ctx->ev_d2h_start, ctx->stream));
    if (b->total_out_cfv > 0) {
        CHECK_CUDA(cudaMemcpyAsync(
            out_root_cfv_host, ctx->out_cfv.ptr, sizeof(float) * b->total_out_cfv,
            cudaMemcpyDeviceToHost, ctx->stream
        ));
    }
    CHECK_CUDA(cudaEventRecord(ctx->ev_d2h_end, ctx->stream));
    CHECK_CUDA(cudaStreamSynchronize(ctx->stream));

    float d2h_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&d2h_ms, ctx->ev_d2h_start, ctx->ev_d2h_end));

    if (timing_out) {
        timing_out->h2d_ms = h2d_ms;
        timing_out->kernel_ms = total_kernel_ms;
        timing_out->d2h_ms = d2h_ms;
    }

    #undef CHECK_CUDA
    return 0;
}
