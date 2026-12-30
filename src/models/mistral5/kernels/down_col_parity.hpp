// src/models/mistral5/kernels/down_col_parity.hpp - parity and microbench for column-layout MXFP4 down projection
// (CPU AVX-512, GPU decode mxfp4_down_col, and GPU prefill mxfp8::run w_by_cols vs row-layout reference).
#pragma once

#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/mxfp4_col.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace basalt::models::mistral5 {

inline bool test_down_col(bool bench) {
    namespace bk = basalt::kernels;
    namespace mx = basalt::prefill::mxfp8;
    const int H = 768, F = 4096, NG = 50;
    bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, H, F);
    bk::native_expert_gateless(L, 16.f);
    std::mt19937 rng(5);
    std::vector<uint8_t> rows(L.bytes * NG);
    for (size_t o = 0; o < rows.size(); o += 17) {
        rows[o] = (uint8_t) (rng() % 200 == 0 ? rng() % 3 : 119 + rng() % 6);   // include smallest scales
        for (int j = 1; j < 17; ++j) rows[o + (size_t) j] = (uint8_t) rng();
    }
    std::vector<uint8_t> cols = rows;
    for (int e = 0; e < NG; ++e)
        bk::mxfp4_rows_to_cols(rows.data() + (size_t) e * L.bytes + L.down_off, H, F,
                               cols.data() + (size_t) e * L.bytes + L.down_off);

    // 1. CPU AVX-512 column kernel vs row kernel (1..6 tokens)
    double cpu_worst = 0;
    if (bk::cpu::cpu_avx512_ok()) {
        struct Q8 { uint16_t d; int8_t q[32]; };
        const int T = 6;
        std::vector<Q8> a((size_t) T * (F / 32));
        for (size_t i = 0; i < a.size(); ++i) {
            a[i].d = (uint16_t) (0x2000 + rng() % 0x1000);
            for (int8_t& q : a[i].q) q = (int8_t) (rng() % 100 < (i < (size_t) (F / 32) ? 100u : 17u) ? rng() % 128 : 0);
        }
        for (int nt = 1; nt <= T; ++nt) {
            std::vector<float> x((size_t) nt * H), y((size_t) nt * H);
            const void* act[T];
            float *ox[T], *oy[T];
            for (int t = 0; t < nt; ++t) act[t] = &a[(size_t) t * (F / 32)], ox[t] = &x[(size_t) t * H], oy[t] = &y[(size_t) t * H];
            bk::cpu::mxfp4_512_down_rows(rows.data() + L.down_off, L.d_row, F, act, nt, ox, 0, H);
            for (int r = 0; r < H; r += 256) bk::cpu::mxfp4_512_down_cols(cols.data() + L.down_off, F, act, nt, oy, r, r + 256);
            for (int t = 0; t < nt; ++t) {
                double top = 0, off = 0;
                for (int r = 0; r < H; ++r)
                    top = std::max(top, (double) std::fabs(ox[t][r])), off = std::max(off, (double) std::fabs(ox[t][r] - oy[t][r]));
                cpu_worst = std::max(cpu_worst, std::isfinite(off) && top > 0 ? off / top : 1.0);
            }
        }
    }

    cudaStream_t st = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) throw std::runtime_error("down col: no stream");
    std::vector<void*> own;
    auto dev = [&](size_t n, const void* from) {
        void* p = nullptr;
        if (cudaMalloc(&p, n) != cudaSuccess) throw std::runtime_error("down col: no memory");
        own.push_back(p);
        if (from) cudaMemcpy(p, from, n, cudaMemcpyHostToDevice);
        else cudaMemset(p, 0, n);
        return p;
    };
    auto* dw_rows = (uint8_t*) dev(rows.size(), rows.data());
    auto* dw_cols = (uint8_t*) dev(cols.size(), cols.data());

    // 2. GPU decode kernel (mxfp4_down_col) on RDNA 3 / RDNA 4 vs exact double reference
    double worst = 0;
    bool finite = true;
    if (bk::mxfp4_down_col_fits(H, F)) {
        static const float val[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};
        const std::vector<int> fills[] = {{1, 2, 3, 1, 5, 2, 1}, std::vector<int>(10, 1), std::vector<int>(20, 1),
                                          std::vector<int>(30, 1), std::vector<int>(50, 1)};
        for (const std::vector<int>& fill : fills) {
            const int G = (int) fill.size();
            std::vector<int32_t> start(1, 0);
            std::vector<unsigned long long> ptr;
            for (int g = 0; g < G; ++g) {
                start.push_back(start.back() + fill[(size_t) g]);
                ptr.push_back((unsigned long long) (uintptr_t) (dw_cols + (size_t) g * L.bytes));
            }
            const int P = start.back();
            std::vector<int32_t> dst((size_t) P);
            for (int i = 0; i < P; ++i) dst[(size_t) i] = i;
            std::shuffle(dst.begin(), dst.end(), rng);
            std::vector<float> h((size_t) P * F, 0.f);
            for (size_t i = 0; i < h.size(); ++i)
                if (rng() % 100 < (i / F == 0 ? 100u : i / F == 1 ? 1u : 17u)) h[i] = (float) (rng() % 1000) * 1e-2f;
            auto* hq = (uint8_t*) dev((size_t) P * (F / 32) * 36, nullptr);
            bk::native_quantize_q8_1((float*) dev(h.size() * 4, h.data()), hq, F, P, st);
            auto* out = (float*) dev((size_t) P * H * 4, nullptr);
            auto* dp = (unsigned long long*) dev(ptr.size() * 8, ptr.data());
            auto* ds = (int32_t*) dev(start.size() * 4, start.data());
            auto* dg = (int32_t*) dev(4, &G);
            auto* dd = (int32_t*) dev(dst.size() * 4, dst.data());
            auto run = [&](int n) {
                for (int i = 0; i < n; ++i) bk::mxfp4_down_col(dp, ds, dg, dd, hq, L.down_off, P, out, st);
                if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("down col: launch failed");
            };
            run(bench ? 3000 : 1);
            const auto t0 = std::chrono::steady_clock::now();
            run(bench ? 2000 : 1);
            if (bench)
                std::printf("bench mxfp4_down_col %d experts, %d pairs: %.1f us\n", G, P,
                            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 2000);
            std::vector<float> got((size_t) P * H);
            std::vector<uint8_t> q((size_t) P * (F / 32) * 36);
            cudaMemcpy(got.data(), out, got.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(q.data(), hq, q.size(), cudaMemcpyDeviceToHost);
            for (int g = 0; g < std::min(G, 8); ++g)
                for (int e = start[(size_t) g]; e < start[(size_t) g + 1]; ++e) {
                    double top = 0, off = 0;
                    for (int r = 0; r < H; ++r) {
                        double y = 0;
                        const uint8_t* w = rows.data() + (size_t) g * L.bytes + L.down_off + (size_t) r * L.d_row;
                        for (int b = 0; b < F / 32; ++b, w += 17) {
                            const uint8_t* a = q.data() + ((size_t) e * (F / 32) + (size_t) b) * 36;
                            uint16_t half;
                            std::memcpy(&half, a, 2);
                            const int ex = (half >> 10) & 31;
                            const double sa = std::ldexp((double) ((half & 1023) | (ex ? 1024 : 0)), std::max(ex, 1) - 25);
                            double sum = 0;
                            for (int c = 0; c < 32; ++c)
                                sum += (double) val[c < 16 ? (w[1 + c] & 15) : (w[1 + c - 16] >> 4)] * (double) (int8_t) a[4 + c];
                            y += sum * sa * std::ldexp(1.0, (int) w[0] - 127);
                        }
                        const float v = got[(size_t) dst[(size_t) e] * H + (size_t) r];
                        finite = finite && std::isfinite(v);
                        top = std::max(top, std::fabs(y));
                        off = std::max(off, std::fabs(y - (double) v));
                    }
                    worst = std::max(worst, top > 0 ? off / top : off > 0 ? 1.0 : 0.0);
                }
            while (own.size() > 2) cudaFree(own.back()), own.pop_back();
        }
    }

    // 3. GPU prefill path: mxfp8::run with w_by_cols=true vs w_by_cols=false (both WMMA and scalar fallback)
    double prefill_worst = 0;
    {
        const int E = 4;
        const std::vector<int32_t> bounds = {0, 17, 65, 162, 200};
        const int P = bounds.back();
        std::vector<float> act_f32((size_t) P * F, 0.f);
        for (size_t i = 0; i < act_f32.size(); ++i)
            if (rng() % 100 < 20) act_f32[i] = (float) (rng() % 1000) * 1e-2f;
        std::vector<unsigned long long> p_row((size_t) E), p_col((size_t) E);
        for (int e = 0; e < E; ++e) {
            p_row[(size_t) e] = (unsigned long long) (uintptr_t) (dw_rows + (size_t) e * L.bytes + L.down_off);
            p_col[(size_t) e] = (unsigned long long) (uintptr_t) (dw_cols + (size_t) e * L.bytes + L.down_off);
        }
        auto* d_act_f32 = (float*) dev(act_f32.size() * 4, act_f32.data());
        auto* d_act = dev(mx::act_bytes(P, F), nullptr);
        mx::quantize_tokens(d_act_f32, P, F, F, d_act, st);
        auto* d_bounds = (int32_t*) dev(bounds.size() * 4, bounds.data());
        auto* d_blk = (int32_t*) dev(bounds.size() * 4, nullptr);
        const bool use_tile16 = mx::tile16_here();
        if (use_tile16) mx::plan_blocks(d_bounds, E, d_blk, st);
        else mx::plan_blocks_w4(d_bounds, E, d_blk, st);
        auto* d_prow = (unsigned long long*) dev(p_row.size() * 8, p_row.data());
        auto* d_pcol = (unsigned long long*) dev(p_col.size() * 8, p_col.data());
        auto* d_ref = (float*) dev((size_t) P * H * 4, nullptr);
        auto* d_got = (float*) dev((size_t) P * H * 4, nullptr);

        mx::Product pr{};
        pr.n = E;
        pr.w_rows = H;
        pr.w_cols = F;
        pr.act = d_act;
        pr.act_rows = P;
        pr.bounds = d_bounds;
        pr.blk_off = d_blk;
        pr.blocks = use_tile16 ? mx::max_blocks(P, E) : mx::max_blocks_w4(P, E);
        pr.w_mxfp4 = true;
        pr.prefer_w4_wmma = true;
        pr.f16 = use_tile16;
        pr.ld_dst = H;

        // Compare row vs col on the active fast path (gfx12 WMMA / gfx11 tile16) and scalar fallback
        for (int mode = 0; mode < 2; ++mode) {
            mx::Product a = pr, b = pr;
            if (mode == 1) {
                a.prefer_w4_wmma = b.prefer_w4_wmma = false;
                a.f16 = b.f16 = false;
                mx::plan_blocks_w4(d_bounds, E, d_blk, st);
                a.blocks = b.blocks = mx::max_blocks_w4(P, E);
            }
            a.blobs = d_prow;
            a.w_by_cols = false;
            a.dst = d_ref;
            b.blobs = d_pcol;
            b.w_by_cols = true;
            b.dst = d_got;
            mx::run(a, st);
            mx::run(b, st);
            if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("down col prefill: launch failed");
            std::vector<float> h_ref((size_t) P * H), h_got((size_t) P * H);
            cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_got.data(), d_got, h_got.size() * 4, cudaMemcpyDeviceToHost);
            for (int r = 0; r < P; ++r) {
                double top = 0, off = 0;
                for (int c = 0; c < H; ++c) {
                    const float rv = h_ref[(size_t) r * H + c], gv = h_got[(size_t) r * H + c];
                    finite = finite && std::isfinite(gv);
                    top = std::max(top, (double) std::fabs(rv));
                    off = std::max(off, (double) std::fabs(rv - gv));
                }
                prefill_worst = std::max(prefill_worst, top > 0 ? off / top : off > 0 ? 1.0 : 0.0);
            }
        }
    }

    std::printf("down col: decode %.2e, CPU %.2e, prefill %.2e\n", worst, cpu_worst, prefill_worst);
    for (void* p : own) cudaFree(p);
    cudaStreamDestroy(st);
    return finite && worst < 2e-6 && cpu_worst < 2e-6 && prefill_worst < 1e-5;
}

}  // namespace basalt::models::mistral5
