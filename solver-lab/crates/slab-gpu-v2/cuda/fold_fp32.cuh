#pragma once

#include "v2_types.cuh"

// Zero-atomic deterministic fold evaluation (1 warp per terminal, for max_m <= 256).
template <typename CF, typename ACC>
__device__ __forceinline__ void fold_warp(
    const NodeV2& nd,
    const CF* cfr_row,
    CF* cfv_row,
    const SpotDescV2& sd,
    const uint8_t* river_slots,
    const uint32_t* river_valid_hdr,
    const uint16_t* river_valid,
    const uint16_t* turn_valid,
    const uint32_t* bucket_hdr,
    const uint16_t* bucket_opp_hand,
    const uint32_t* turn_bucket_hdr,
    const uint16_t* turn_bucket_opp_hand,
    const uint8_t* cards,
    const uint16_t* same_hand,
    int pass_player,
    ACC* w_minus /* [52] per-warp smem */
) {
    const int hero = pass_player;
    const int opp  = pass_player ^ 1;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t H_hero = (hero == 0) ? sd.h0 : sd.h1;

    for (uint32_t h = lane; h < H_hero; h += 32u) {
        cf_store<CF>(cfv_row, h, 0.0f);
    }

    const uint16_t* vh = nullptr;
    uint32_t vhl = 0;
    const uint32_t* b_off = nullptr;
    uint32_t base_off = 0;
    const uint16_t* opp_bucket_hands = nullptr;

    if (nd.river_card != 0xFF) {
        const uint8_t slot = river_slots[sd.river_slot_off + nd.river_card];
        if (slot == 0xFF) {
            __syncwarp();
            return;
        }
        const uint32_t h_off = sd.river_valid_hdr_off[hero] + slot;
        const uint32_t h0_off = river_valid_hdr[h_off];
        const uint32_t h1_off = river_valid_hdr[h_off + 1u];
        vh = river_valid + sd.river_valid_base[hero] + h0_off;
        vhl = h1_off - h0_off;

        b_off = bucket_hdr + sd.bucket_hdr_off[opp] + (uint32_t)slot * 53u;
        base_off = b_off[0];
        opp_bucket_hands = bucket_opp_hand + sd.bucket_opp_base[opp] + base_off;
    } else {
        vh = turn_valid + sd.turn_valid_off[hero];
        vhl = sd.turn_valid_len[hero];
        b_off = turn_bucket_hdr + sd.turn_bucket_hdr_off[opp];
        base_off = 0u;
        opp_bucket_hands = turn_bucket_opp_hand + sd.turn_bucket_opp_base[opp];
    }

    if (vhl == 0u) {
        __syncwarp();
        return;
    }

    ACC lane_sum = (ACC)0.0;
    for (uint32_t c = lane; c < 52u; c += 32u) {
        const uint32_t begin = b_off[c] - base_off;
        const uint32_t end   = b_off[c + 1u] - base_off;
        ACC cs = (ACC)0.0;
        for (uint32_t k = begin; k < end; k++) {
            cs += (ACC)cf_load<CF>(cfr_row, opp_bucket_hands[k]);
        }
        w_minus[c] = cs;
        lane_sum += cs;
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        lane_sum += __shfl_xor_sync(0xFFFFFFFFu, lane_sum, off);
    }
    const ACC sum = (ACC)0.5 * lane_sum;
    __syncwarp();

    const ACC half_pot = (ACC)0.5 * ((ACC)sd.starting_pot + (ACC)2.0 * (ACC)nd.amount);
    const ACC amount_win = half_pot / (ACC)sd.num_combinations;
    const int folded = nd.player & 3;
    const ACC payoff = (folded != pass_player) ? amount_win : -amount_win;

    const uint8_t* cards_hero = cards + ((hero == 0) ? sd.cards0_off : sd.cards1_off);
    const uint16_t* same_hero = same_hand + ((hero == 0) ? sd.same0_off : sd.same1_off);

    for (uint32_t t = lane; t < vhl; t += 32u) {
        const uint16_t hh = vh[t];
        const uint8_t hc1 = cards_hero[2u * hh];
        const uint8_t hc2 = cards_hero[2u * hh + 1u];
        const uint16_t same_i = same_hero[hh];
        const ACC same = (same_i == 0xFFFFu) ? (ACC)0.0 : (ACC)cf_load<CF>(cfr_row, same_i);
        const ACC reach = sum + same - w_minus[hc1] - w_minus[hc2];
        cf_store<CF>(cfv_row, hh, (float)(payoff * reach));
    }
    __syncwarp();
}

// Zero-atomic deterministic fold evaluation (full block per terminal, for max_m > 256).
template <typename CF, typename ACC, int BLOCK_THREADS>
__device__ __forceinline__ void fold_block(
    const NodeV2& nd,
    const CF* cfr_row,
    CF* cfv_row,
    const SpotDescV2& sd,
    const uint8_t* river_slots,
    const uint32_t* river_valid_hdr,
    const uint16_t* river_valid,
    const uint16_t* turn_valid,
    const uint32_t* bucket_hdr,
    const uint16_t* bucket_opp_hand,
    const uint32_t* turn_bucket_hdr,
    const uint16_t* turn_bucket_opp_hand,
    const uint8_t* cards,
    const uint16_t* same_hand,
    int pass_player,
    ACC* s_sum,
    ACC* s_minus /* [52] */
) {
    const int hero = pass_player;
    const int opp  = pass_player ^ 1;
    const uint32_t tid = threadIdx.x;
    const uint32_t H_hero = (hero == 0) ? sd.h0 : sd.h1;

    for (uint32_t h = tid; h < H_hero; h += (uint32_t)BLOCK_THREADS) {
        cf_store<CF>(cfv_row, h, 0.0f);
    }

    const uint16_t* vh = nullptr;
    uint32_t vhl = 0;
    const uint32_t* b_off = nullptr;
    uint32_t base_off = 0;
    const uint16_t* opp_bucket_hands = nullptr;

    if (nd.river_card != 0xFF) {
        const uint8_t slot = river_slots[sd.river_slot_off + nd.river_card];
        if (slot == 0xFF) {
            __syncthreads();
            return;
        }
        const uint32_t h_off = sd.river_valid_hdr_off[hero] + slot;
        const uint32_t h0_off = river_valid_hdr[h_off];
        const uint32_t h1_off = river_valid_hdr[h_off + 1u];
        vh = river_valid + sd.river_valid_base[hero] + h0_off;
        vhl = h1_off - h0_off;

        b_off = bucket_hdr + sd.bucket_hdr_off[opp] + (uint32_t)slot * 53u;
        base_off = b_off[0];
        opp_bucket_hands = bucket_opp_hand + sd.bucket_opp_base[opp] + base_off;
    } else {
        vh  = turn_valid + sd.turn_valid_off[hero];
        vhl = sd.turn_valid_len[hero];
        b_off = turn_bucket_hdr + sd.turn_bucket_hdr_off[opp];
        base_off = 0u;
        opp_bucket_hands = turn_bucket_opp_hand + sd.turn_bucket_opp_base[opp];
    }

    if (vhl == 0u) {
        __syncthreads();
        return;
    }

    ACC bucket_val = (ACC)0.0;
    if (tid < 52u) {
        const uint32_t begin = b_off[tid] - base_off;
        const uint32_t end   = b_off[tid + 1u] - base_off;
        for (uint32_t k = begin; k < end; k++) {
            bucket_val += (ACC)cf_load<CF>(cfr_row, opp_bucket_hands[k]);
        }
        s_minus[tid] = bucket_val;
    }
    __syncthreads();

    if (tid == 0u) {
        ACC total = (ACC)0.0;
        for (int c = 0; c < 52; c++) {
            total += s_minus[c];
        }
        *s_sum = (ACC)0.5 * total;
    }
    __syncthreads();

    const ACC sum = *s_sum;
    const ACC half_pot = (ACC)0.5 * ((ACC)sd.starting_pot + (ACC)2.0 * (ACC)nd.amount);
    const ACC amount_win = half_pot / (ACC)sd.num_combinations;
    const int folded = nd.player & 3;
    const ACC payoff = (folded != pass_player) ? amount_win : -amount_win;

    const uint8_t* cards_hero = cards + ((hero == 0) ? sd.cards0_off : sd.cards1_off);
    const uint16_t* same_hero = same_hand + ((hero == 0) ? sd.same0_off : sd.same1_off);

    for (uint32_t t = tid; t < vhl; t += (uint32_t)BLOCK_THREADS) {
        const uint16_t hh = vh[t];
        const uint8_t hc1 = cards_hero[2u * hh];
        const uint8_t hc2 = cards_hero[2u * hh + 1u];
        const uint16_t same_i = same_hero[hh];
        const ACC same = (same_i == 0xFFFFu) ? (ACC)0.0 : (ACC)cf_load<CF>(cfr_row, same_i);
        const ACC reach = sum + same - s_minus[hc1] - s_minus[hc2];
        cf_store<CF>(cfv_row, hh, (float)(payoff * reach));
    }
    __syncthreads();
}
