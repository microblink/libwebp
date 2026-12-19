// Copyright 2015 Google Inc. All Rights Reserved.
//
// Use of this source code is governed by a BSD-style license
// that can be found in the COPYING file in the root of the source
// tree. An additional intellectual property rights grant can be found
// in the file PATENTS. All contributing project authors may
// be found in the AUTHORS file in the root of the source tree.
// -----------------------------------------------------------------------------
//
// NEON variant of methods for lossless encoder
//
// Author: Skal (pascal.massimino@gmail.com)

#include "src/dsp/dsp.h"

#if defined(WEBP_USE_NEON)

#include <arm_neon.h>

#include "src/dsp/lossless.h"
#include "src/dsp/neon.h"

//------------------------------------------------------------------------------
// Subtract-Green Transform

// vtbl?_u8 are marked unavailable for iOS arm64 with Xcode < 6.3, use
// non-standard versions there.
#if defined(__APPLE__) && WEBP_AARCH64 && \
    defined(__apple_build_version__) && (__apple_build_version__< 6020037)
#define USE_VTBLQ
#endif

#ifdef USE_VTBLQ
// 255 = byte will be zeroed
static const uint8_t kGreenShuffle[16] = {
  1, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13, 255
};

static WEBP_INLINE uint8x16_t DoGreenShuffle_NEON(const uint8x16_t argb,
                                                  const uint8x16_t shuffle) {
  return vcombine_u8(vtbl1q_u8(argb, vget_low_u8(shuffle)),
                     vtbl1q_u8(argb, vget_high_u8(shuffle)));
}
#else  // !USE_VTBLQ
// 255 = byte will be zeroed
static const uint8_t kGreenShuffle[8] = { 1, 255, 1, 255, 5, 255, 5, 255  };

static WEBP_INLINE uint8x16_t DoGreenShuffle_NEON(const uint8x16_t argb,
                                                  const uint8x8_t shuffle) {
  return vcombine_u8(vtbl1_u8(vget_low_u8(argb), shuffle),
                     vtbl1_u8(vget_high_u8(argb), shuffle));
}
#endif  // USE_VTBLQ

static void SubtractGreenFromBlueAndRed_NEON(uint32_t* argb_data,
                                             int num_pixels) {
  const uint32_t* const end = argb_data + (num_pixels & ~3);
#ifdef USE_VTBLQ
  const uint8x16_t shuffle = vld1q_u8(kGreenShuffle);
#else
  const uint8x8_t shuffle = vld1_u8(kGreenShuffle);
#endif
  for (; argb_data < end; argb_data += 4) {
    const uint8x16_t argb = vld1q_u8((uint8_t*)argb_data);
    const uint8x16_t greens = DoGreenShuffle_NEON(argb, shuffle);
    vst1q_u8((uint8_t*)argb_data, vsubq_u8(argb, greens));
  }
  // fallthrough and finish off with plain-C
  VP8LSubtractGreenFromBlueAndRed_C(argb_data, num_pixels & 3);
}

//------------------------------------------------------------------------------
// Color Transform

static void TransformColor_NEON(const VP8LMultipliers* WEBP_RESTRICT const m,
                                uint32_t* WEBP_RESTRICT argb_data,
                                int num_pixels) {
  // sign-extended multiplying constants, pre-shifted by 6.
#define CST(X)  (((int16_t)(m->X << 8)) >> 6)
  const int16_t rb[8] = {
    CST(green_to_blue), CST(green_to_red),
    CST(green_to_blue), CST(green_to_red),
    CST(green_to_blue), CST(green_to_red),
    CST(green_to_blue), CST(green_to_red)
  };
  const int16x8_t mults_rb = vld1q_s16(rb);
  const int16_t b2[8] = {
    0, CST(red_to_blue), 0, CST(red_to_blue),
    0, CST(red_to_blue), 0, CST(red_to_blue),
  };
  const int16x8_t mults_b2 = vld1q_s16(b2);
#undef CST
#ifdef USE_VTBLQ
  static const uint8_t kg0g0[16] = {
    255, 1, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13
  };
  const uint8x16_t shuffle = vld1q_u8(kg0g0);
#else
  static const uint8_t k0g0g[8] = { 255, 1, 255, 1, 255, 5, 255, 5 };
  const uint8x8_t shuffle = vld1_u8(k0g0g);
#endif
  const uint32x4_t mask_rb = vdupq_n_u32(0x00ff00ffu);  // red-blue masks
  int i;
  for (i = 0; i + 4 <= num_pixels; i += 4) {
    const uint8x16_t in = vld1q_u8((uint8_t*)(argb_data + i));
    // 0 g 0 g
    const uint8x16_t greens = DoGreenShuffle_NEON(in, shuffle);
    // x dr  x db1
    const int16x8_t A = vqdmulhq_s16(vreinterpretq_s16_u8(greens), mults_rb);
    // r 0   b   0
    const int16x8_t B = vshlq_n_s16(vreinterpretq_s16_u8(in), 8);
    // x db2 0   0
    const int16x8_t C = vqdmulhq_s16(B, mults_b2);
    // 0 0   x db2
    const uint32x4_t D = vshrq_n_u32(vreinterpretq_u32_s16(C), 16);
    // x dr  x  db
    const int8x16_t E = vaddq_s8(vreinterpretq_s8_u32(D),
                                 vreinterpretq_s8_s16(A));
    // 0 dr  0  db
    const uint32x4_t F = vandq_u32(vreinterpretq_u32_s8(E), mask_rb);
    const int8x16_t out = vsubq_s8(vreinterpretq_s8_u8(in),
                                   vreinterpretq_s8_u32(F));
    vst1q_s8((int8_t*)(argb_data + i), out);
  }
  // fallthrough and finish off with plain-C
  VP8LTransformColor_C(m, argb_data + i, num_pixels - i);
}

#undef USE_VTBLQ

static void CollectColorBlueTransforms_NEON(const uint32_t* WEBP_RESTRICT argb,
                                            int stride,
                                            int tile_width, int tile_height,
                                            int green_to_blue, int red_to_blue,
                                            uint32_t histo[]) {
  const int8x8_t mult_g = vdup_n_s8((int8_t)green_to_blue);
  const int8x8_t mult_r = vdup_n_s8((int8_t)red_to_blue);
  const int width8 = tile_width & ~7;
  int y;
  for (y = 0; y < tile_height; ++y) {
    const uint32_t* const src = argb + y * stride;
    int x;
    for (x = 0; x < width8; x += 8) {
      uint8_t values[8];
      const uint8x8x4_t in = vld4_u8((const uint8_t*)(src + x));
      const int16x8_t dg =
          vshrq_n_s16(vmull_s8(mult_g, vreinterpret_s8_u8(in.val[1])), 5);
      const int16x8_t dr =
          vshrq_n_s16(vmull_s8(mult_r, vreinterpret_s8_u8(in.val[2])), 5);
      const int16x8_t b = vreinterpretq_s16_u16(vmovl_u8(in.val[0]));
      const int16x8_t nb = vsubq_s16(vsubq_s16(b, dg), dr);
      vst1_u8(values, vmovn_u16(vreinterpretq_u16_s16(nb)));
      ++histo[values[0]];
      ++histo[values[1]];
      ++histo[values[2]];
      ++histo[values[3]];
      ++histo[values[4]];
      ++histo[values[5]];
      ++histo[values[6]];
      ++histo[values[7]];
    }
  }
  if (width8 < tile_width) {
    VP8LCollectColorBlueTransforms_C(argb + width8, stride,
                                     tile_width - width8, tile_height,
                                     green_to_blue, red_to_blue, histo);
  }
}

static void CollectColorRedTransforms_NEON(const uint32_t* WEBP_RESTRICT argb,
                                           int stride,
                                           int tile_width, int tile_height,
                                           int green_to_red, uint32_t histo[]) {
  const int8x8_t mult_g = vdup_n_s8((int8_t)green_to_red);
  const int width8 = tile_width & ~7;
  int y;
  for (y = 0; y < tile_height; ++y) {
    const uint32_t* const src = argb + y * stride;
    int x;
    for (x = 0; x < width8; x += 8) {
      uint8_t values[8];
      const uint8x8x4_t in = vld4_u8((const uint8_t*)(src + x));
      const int16x8_t dg =
          vshrq_n_s16(vmull_s8(mult_g, vreinterpret_s8_u8(in.val[1])), 5);
      const int16x8_t r = vreinterpretq_s16_u16(vmovl_u8(in.val[2]));
      vst1_u8(values, vmovn_u16(vreinterpretq_u16_s16(vsubq_s16(r, dg))));
      ++histo[values[0]];
      ++histo[values[1]];
      ++histo[values[2]];
      ++histo[values[3]];
      ++histo[values[4]];
      ++histo[values[5]];
      ++histo[values[6]];
      ++histo[values[7]];
    }
  }
  if (width8 < tile_width) {
    VP8LCollectColorRedTransforms_C(argb + width8, stride,
                                    tile_width - width8, tile_height,
                                    green_to_red, histo);
  }
}

static void PredictorSub11_NEON(const uint32_t* in, const uint32_t* upper,
                                int num_pixels, uint32_t* WEBP_RESTRICT out) {
  int i;
  for (i = 0; i + 4 <= num_pixels; i += 4) {
    const uint8x16_t L = vreinterpretq_u8_u32(vld1q_u32(in + i - 1));
    const uint8x16_t T = vreinterpretq_u8_u32(vld1q_u32(upper + i));
    const uint8x16_t TL = vreinterpretq_u8_u32(vld1q_u32(upper + i - 1));
    const uint8x16_t src = vreinterpretq_u8_u32(vld1q_u32(in + i));
    const uint32x4_t sum_l = vpaddlq_u16(vpaddlq_u8(vabdq_u8(L, TL)));
    const uint32x4_t sum_t = vpaddlq_u16(vpaddlq_u8(vabdq_u8(T, TL)));
    const uint32x4_t use_top = vcleq_u32(sum_l, sum_t);
    const uint8x16_t pred = vbslq_u8(vreinterpretq_u8_u32(use_top), T, L);
    vst1q_u32(out + i, vreinterpretq_u32_u8(vsubq_u8(src, pred)));
  }
  if (i != num_pixels) {
    VP8LPredictorsSub_C[11](in + i, upper + i, num_pixels - i, out + i);
  }
}

static void PredictorSub12_NEON(const uint32_t* in, const uint32_t* upper,
                                int num_pixels, uint32_t* WEBP_RESTRICT out) {
  int i;
  for (i = 0; i + 4 <= num_pixels; i += 4) {
    const uint8x16_t L = vreinterpretq_u8_u32(vld1q_u32(in + i - 1));
    const uint8x16_t T = vreinterpretq_u8_u32(vld1q_u32(upper + i));
    const uint8x16_t TL = vreinterpretq_u8_u32(vld1q_u32(upper + i - 1));
    const uint8x16_t src = vreinterpretq_u8_u32(vld1q_u32(in + i));
    const int16x8_t lo = vreinterpretq_s16_u16(
        vsubw_u8(vaddl_u8(vget_low_u8(L), vget_low_u8(T)), vget_low_u8(TL)));
    const int16x8_t hi = vreinterpretq_s16_u16(
        vsubw_u8(vaddl_u8(vget_high_u8(L), vget_high_u8(T)), vget_high_u8(TL)));
    const uint8x16_t pred = vcombine_u8(vqmovun_s16(lo), vqmovun_s16(hi));
    vst1q_u32(out + i, vreinterpretq_u32_u8(vsubq_u8(src, pred)));
  }
  if (i != num_pixels) {
    VP8LPredictorsSub_C[12](in + i, upper + i, num_pixels - i, out + i);
  }
}

static WEBP_INLINE int16x8_t AddHalfDiff_NEON(const uint8x8_t a,
                                              const uint8x8_t b) {
  const int16x8_t d = vreinterpretq_s16_u16(vsubl_u8(a, b));
  const int16x8_t neg = vreinterpretq_s16_u16(
      vshrq_n_u16(vreinterpretq_u16_s16(d), 15));
  const int16x8_t half = vshrq_n_s16(vaddq_s16(d, neg), 1);
  return vaddq_s16(vreinterpretq_s16_u16(vmovl_u8(a)), half);
}

static void PredictorSub13_NEON(const uint32_t* in, const uint32_t* upper,
                                int num_pixels, uint32_t* WEBP_RESTRICT out) {
  int i;
  for (i = 0; i + 4 <= num_pixels; i += 4) {
    const uint8x16_t L = vreinterpretq_u8_u32(vld1q_u32(in + i - 1));
    const uint8x16_t T = vreinterpretq_u8_u32(vld1q_u32(upper + i));
    const uint8x16_t TL = vreinterpretq_u8_u32(vld1q_u32(upper + i - 1));
    const uint8x16_t src = vreinterpretq_u8_u32(vld1q_u32(in + i));
    const uint8x16_t ave = vhaddq_u8(L, T);
    const int16x8_t lo = AddHalfDiff_NEON(vget_low_u8(ave), vget_low_u8(TL));
    const int16x8_t hi = AddHalfDiff_NEON(vget_high_u8(ave), vget_high_u8(TL));
    const uint8x16_t pred = vcombine_u8(vqmovun_s16(lo), vqmovun_s16(hi));
    vst1q_u32(out + i, vreinterpretq_u32_u8(vsubq_u8(src, pred)));
  }
  if (i != num_pixels) {
    VP8LPredictorsSub_C[13](in + i, upper + i, num_pixels - i, out + i);
  }
}

//------------------------------------------------------------------------------
// Entry point

extern void VP8LEncDspInitNEON(void);

WEBP_TSAN_IGNORE_FUNCTION void VP8LEncDspInitNEON(void) {
  VP8LSubtractGreenFromBlueAndRed = SubtractGreenFromBlueAndRed_NEON;
  VP8LTransformColor = TransformColor_NEON;
  VP8LCollectColorBlueTransforms = CollectColorBlueTransforms_NEON;
  VP8LCollectColorRedTransforms = CollectColorRedTransforms_NEON;
  VP8LPredictorsSub[11] = PredictorSub11_NEON;
  VP8LPredictorsSub[12] = PredictorSub12_NEON;
  VP8LPredictorsSub[13] = PredictorSub13_NEON;
}

#else  // !WEBP_USE_NEON

WEBP_DSP_INIT_STUB(VP8LEncDspInitNEON)

#endif  // WEBP_USE_NEON
