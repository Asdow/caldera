// include/basalt/kernels/mxfp4_col.hpp - column layout for MXFP4 expert down matrices (ported from syntstar/krater).
// An expert's down matrix [rows][cols] in MXFP4 laid out by columns for activations that are mostly zeros
// (e.g. squared ReLU leaves roughly one value in six): columns whose activation is zero are skipped.
// Uses the same byte count as the row layout (17 bytes per 32-value block), grouped into stripes of 128 rows:
// each 32-column cell holds 128 UE8M0 scales (rows 0..63 then 64..127), followed by 32 columns of 64 bytes where
// byte j packs row j in its low nibble and row j + 64 in its high nibble.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

inline constexpr int kColStripe = 128;                    ///< rows per stripe
inline constexpr size_t kColCell = kColStripe * 17;       ///< bytes of a stripe's 32 columns

/// Converts the row form at `src` into the column form at `dst` (rows a multiple of kColStripe; non-overlapping).
inline void mxfp4_rows_to_cols(const uint8_t* src, int rows, int cols, uint8_t* dst) {
    const size_t row = (size_t) (cols / 32) * 17;
    for (int s = 0; s < rows / kColStripe; ++s, src += kColStripe * row)
        for (int b = 0; b < cols / 32; ++b, dst += kColCell)
            for (int j = 0; j < 64; ++j) {
                const uint8_t* lo = src + (size_t) j * row + (size_t) b * 17;
                const uint8_t* hi = lo + 64 * row;
                dst[j] = lo[0];
                dst[64 + j] = hi[0];
                uint8_t* o = dst + 128 + j;
                for (int c = 0; c < 16; ++c, o += 64) {
                    o[0] = (uint8_t) ((lo[1 + c] & 15) | (hi[1 + c] << 4));
                    o[1024] = (uint8_t) ((lo[1 + c] >> 4) | (hi[1 + c] & 0xf0));
                }
            }
}

/// Whether the active GPU has the column-layout down kernel for [rows][cols] (RDNA 3 / RDNA 4).
bool mxfp4_down_col_fits(int64_t rows, int64_t cols);

/// out[ent_dst[e]][r] = down_r . h[e] for the entries of the groups (native_expert_grouped's plan and its q8_1
/// activation `hq`, with non-negative codes), with each expert's down matrix at grp_ptr[g] + down_off in column form.
void mxfp4_down_col(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                    const int32_t* ent_dst, const void* hq, size_t down_off, int64_t cap_groups, float* out,
                    void* stream);

}  // namespace basalt::kernels
