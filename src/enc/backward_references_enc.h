// Copyright 2012 Google Inc. All Rights Reserved.
//
// Use of this source code is governed by a BSD-style license
// that can be found in the COPYING file in the root of the source
// tree. An additional intellectual property rights grant can be found
// in the file PATENTS. All contributing project authors may
// be found in the AUTHORS file in the root of the source tree.
// -----------------------------------------------------------------------------
//
// Author: Jyrki Alakuijala (jyrki@google.com)
//

#ifndef WEBP_ENC_BACKWARD_REFERENCES_ENC_H_
#define WEBP_ENC_BACKWARD_REFERENCES_ENC_H_

#include <assert.h>
#include <stdlib.h>

#include "src/utils/thread_utils.h"
#include "src/webp/encode.h"
#include "src/webp/format_constants.h"
#include "src/webp/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// Worker threads for the striped predictor and cross-colour searches: started on first use, kept until the encoder
// is deleted, taking stripes from a shared queue. Which thread runs a stripe never changes the output.
// MB_MAX_STRIPES and MB_STRIPE_TILE_ROWS can be set by the build (e.g. smaller stripes where the cores differ in
// speed); the output depends on them, never on the thread count.
#ifndef MB_MAX_STRIPES
#define MB_MAX_STRIPES 8
#endif
// Tile rows per stripe of the predictor and cross-colour searches.
#ifndef MB_STRIPE_TILE_ROWS
#define MB_STRIPE_TILE_ROWS 8
#endif

typedef struct {
  WebPWorker workers[MB_MAX_STRIPES];  // [0] unused: the calling thread works too
  int num_started;                     // workers[1..num_started] have a thread
  int max_threads;                     // incl. the calling thread; 0 = not set
  // Current job, set before the workers are launched.
  WebPWorkerHook hook;
  uint8_t* stripes;
  size_t stripe_size;
  int num_stripes;
  int next_stripe;                     // queue head
#if defined(MB_WORKER_QOS) && defined(__APPLE__) && defined(WEBP_USE_THREAD)
  int qos;                             // QoS class of the calling thread, given to the workers
#endif
} MBStripeRunner;

#if defined(MB_PHASE_TIMING)
// Optional per-step wall time of the lossless encoder (see vp8l_enc.c).
enum {
  MB_PH_ANALYZE, MB_PH_INIT, MB_PH_COPY, MB_PH_SUBGREEN, MB_PH_PREDICT,
  MB_PH_CROSS, MB_PH_HASHCHAIN, MB_PH_REFS, MB_PH_HISTO, MB_PH_HUFFMAN,
  MB_PH_STORE, MB_PH_IMAGE, MB_PH_STREAM,
  MB_PH_REFS_RLE, MB_PH_REFS_LZ77, MB_PH_REFS_CACHE, MB_PH_REFS_LOCALCACHE,
  MB_PH_REFS_COST, MB_PH_REFS_TRACE, MB_PH_REFS_LOCALITY, MB_PH_REFS_CLONE,
  MB_PH_HISTO_ALLOC, MB_PH_HISTO_BUILD, MB_PH_HISTO_ENTROPYBIN,
  MB_PH_HISTO_STOCHASTIC, MB_PH_HISTO_GREEDY, MB_PH_HISTO_SMALLMERGE,
  MB_PH_HISTO_COPY, MB_PH_HISTO_REMAP,
  MB_PH_REMAP_ROWBUILD, MB_PH_REMAP_SEARCH, MB_PH_REMAP_ADD,
  MB_PH_CNT_TILES_X, MB_PH_CNT_ROWS, MB_PH_CNT_CLUSTERS,
  MB_PH_CPU_PREDICT, MB_PH_CPU_CROSS, MB_PH_CPU_CACHE, MB_PH_CPU_REMAP,
  MB_PH_NUM
};
uint64_t MBNowNs(void);
void MBPhaseAdd(int phase, uint64_t start);
void MBPhaseCount(int phase, uint64_t n);
uint64_t MBCpuNs(void);
#define MB_TIMED_CPU(ph, cph, expr)            \
  ({                                           \
    const uint64_t mb_c0_ = MBCpuNs();         \
    const __typeof__(expr) mb_rc_ = MB_TIMED(ph, expr); \
    MBPhaseCount((cph), MBCpuNs() - mb_c0_);   \
    mb_rc_;                                    \
  })
#define MB_TIMED(ph, expr)                     \
  ({                                           \
    const uint64_t mb_t0_ = MBNowNs();         \
    const __typeof__(expr) mb_r_ = (expr);     \
    MBPhaseAdd((ph), mb_t0_);                  \
    mb_r_;                                     \
  })
#define MB_TIMED_VOID(ph, stmt)                \
  do {                                         \
    const uint64_t mb_t0_ = MBNowNs();         \
    stmt;                                      \
    MBPhaseAdd((ph), mb_t0_);                  \
  } while (0)
#else
#define MB_TIMED_CPU(ph, cph, expr) (expr)
#define MB_TIMED(ph, expr) (expr)
#define MB_TIMED_VOID(ph, stmt) stmt
#endif

// Ends the worker threads of a runner.
void MBStripeRunnerEnd(MBStripeRunner* const runner);

// Runs hook on each of the num_stripes (<= MB_MAX_STRIPES) elements of
// 'stripes' (stride stripe_size), on the calling thread and the runner's
// threads. Returns false if a hook did.
int MBRunStripes(MBStripeRunner* const runner, WebPWorkerHook hook,
                 void* const stripes, size_t stripe_size, int num_stripes);


// The maximum allowed limit is 11.
#define MAX_COLOR_CACHE_BITS 10

// -----------------------------------------------------------------------------
// PixOrCopy

enum Mode { kLiteral, kCacheIdx, kCopy };

typedef struct {
  // mode as uint8_t to make the memory layout to be exactly 8 bytes.
  uint8_t mode;
  uint16_t len;
  uint32_t argb_or_distance;
} PixOrCopy;

static WEBP_INLINE PixOrCopy PixOrCopyCreateCopy(uint32_t distance,
                                                 uint16_t len) {
  PixOrCopy retval;
  retval.mode = kCopy;
  retval.argb_or_distance = distance;
  retval.len = len;
  return retval;
}

static WEBP_INLINE PixOrCopy PixOrCopyCreateCacheIdx(int idx) {
  PixOrCopy retval;
  assert(idx >= 0);
  assert(idx < (1 << MAX_COLOR_CACHE_BITS));
  retval.mode = kCacheIdx;
  retval.argb_or_distance = idx;
  retval.len = 1;
  return retval;
}

static WEBP_INLINE PixOrCopy PixOrCopyCreateLiteral(uint32_t argb) {
  PixOrCopy retval;
  retval.mode = kLiteral;
  retval.argb_or_distance = argb;
  retval.len = 1;
  return retval;
}

static WEBP_INLINE int PixOrCopyIsLiteral(const PixOrCopy* const p) {
  return (p->mode == kLiteral);
}

static WEBP_INLINE int PixOrCopyIsCacheIdx(const PixOrCopy* const p) {
  return (p->mode == kCacheIdx);
}

static WEBP_INLINE int PixOrCopyIsCopy(const PixOrCopy* const p) {
  return (p->mode == kCopy);
}

static WEBP_INLINE uint32_t PixOrCopyLiteral(const PixOrCopy* const p,
                                             int component) {
  assert(p->mode == kLiteral);
  return (p->argb_or_distance >> (component * 8)) & 0xff;
}

static WEBP_INLINE uint32_t PixOrCopyLength(const PixOrCopy* const p) {
  return p->len;
}

static WEBP_INLINE uint32_t PixOrCopyCacheIdx(const PixOrCopy* const p) {
  assert(p->mode == kCacheIdx);
  assert(p->argb_or_distance < (1U << MAX_COLOR_CACHE_BITS));
  return p->argb_or_distance;
}

static WEBP_INLINE uint32_t PixOrCopyDistance(const PixOrCopy* const p) {
  assert(p->mode == kCopy);
  return p->argb_or_distance;
}

// -----------------------------------------------------------------------------
// VP8LHashChain

#define HASH_BITS 18
#define HASH_SIZE (1 << HASH_BITS)

// If you change this, you need MAX_LENGTH_BITS + LZ77_WINDOW_SIZE_BITS <= 32 as
// it is used in VP8LHashChain.
#if MAX_LENGTH_BITS + LZ77_WINDOW_SIZE_BITS > 32
#error "MAX_LENGTH_BITS + LZ77_WINDOW_SIZE_BITS > 32"
#endif

typedef struct VP8LHashChain VP8LHashChain;
struct VP8LHashChain {
  // The 20 most significant bits contain the offset at which the best match
  // is found. These 20 bits are the limit defined by GetWindowSizeForHashChain
  // (through LZ77_WINDOW_SIZE = 1<<20).
  // The lower 12 bits contain the length of the match. The 12 bit limit is
  // defined in MaxFindCopyLength with MAX_LENGTH=4096.
  uint32_t* offset_length;
  // This is the maximum size of the hash_chain that can be constructed.
  // Typically this is the pixel count (width x height) for a given image.
  int size;
};

// Must be called first, to set size.
WEBP_NODISCARD int VP8LHashChainInit(VP8LHashChain* const p, int size);
// Pre-compute the best matches for argb. pic and percent are for progress.
WEBP_NODISCARD int VP8LHashChainFill(VP8LHashChain* const p, int quality,
                                     const uint32_t* const argb, int xsize,
                                     int ysize, int low_effort,
                                     const WebPPicture* const pic,
                                     int percent_range, int* const percent);
void VP8LHashChainClear(VP8LHashChain* const p);  // release memory

static WEBP_INLINE int VP8LHashChainFindOffset(const VP8LHashChain* const p,
                                               const int base_position) {
  return p->offset_length[base_position] >> MAX_LENGTH_BITS;
}

static WEBP_INLINE int VP8LHashChainFindLength(const VP8LHashChain* const p,
                                               const int base_position) {
  return p->offset_length[base_position] & ((1U << MAX_LENGTH_BITS) - 1);
}

static WEBP_INLINE void VP8LHashChainFindCopy(const VP8LHashChain* const p,
                                              int base_position,
                                              int* const offset_ptr,
                                              int* const length_ptr) {
  *offset_ptr = VP8LHashChainFindOffset(p, base_position);
  *length_ptr = VP8LHashChainFindLength(p, base_position);
}

// -----------------------------------------------------------------------------
// VP8LBackwardRefs (block-based backward-references storage)

// maximum number of reference blocks the image will be segmented into
#define MAX_REFS_BLOCK_PER_IMAGE 16

typedef struct PixOrCopyBlock PixOrCopyBlock;  // forward declaration
typedef struct VP8LBackwardRefs VP8LBackwardRefs;

// Container for blocks chain
struct VP8LBackwardRefs {
  int block_size;               // common block-size
  int error;                    // set to true if some memory error occurred
  PixOrCopyBlock* refs;         // list of currently used blocks
  PixOrCopyBlock** tail;        // for list recycling
  PixOrCopyBlock* free_blocks;  // free-list
  PixOrCopyBlock* last_block;   // used for adding new refs (internal)
};

// Initialize the object. 'block_size' is the common block size to store
// references (typically, width * height / MAX_REFS_BLOCK_PER_IMAGE).
void VP8LBackwardRefsInit(VP8LBackwardRefs* const refs, int block_size);
// Release memory for backward references.
void VP8LBackwardRefsClear(VP8LBackwardRefs* const refs);

// Cursor for iterating on references content
typedef struct {
  // public:
  PixOrCopy* cur_pos;  // current position
  // private:
  PixOrCopyBlock* cur_block;  // current block in the refs list
  const PixOrCopy* last_pos;  // sentinel for switching to next block
} VP8LRefsCursor;

// Returns a cursor positioned at the beginning of the references list.
VP8LRefsCursor VP8LRefsCursorInit(const VP8LBackwardRefs* const refs);
// Returns true if cursor is pointing at a valid position.
static WEBP_INLINE int VP8LRefsCursorOk(const VP8LRefsCursor* const c) {
  return (c->cur_pos != NULL);
}
// Move to next block of references. Internal, not to be called directly.
void VP8LRefsCursorNextBlock(VP8LRefsCursor* const c);
// Move to next position, or NULL. Should not be called if !VP8LRefsCursorOk().
static WEBP_INLINE void VP8LRefsCursorNext(VP8LRefsCursor* const c) {
  assert(c != NULL);
  assert(VP8LRefsCursorOk(c));
  if (++c->cur_pos == c->last_pos) VP8LRefsCursorNextBlock(c);
}

// -----------------------------------------------------------------------------
// Main entry points

enum VP8LLZ77Type {
  kLZ77Standard = 1,
  kLZ77RLE = 2,
  kLZ77Box = 4,
  // With kLZ77None, LZ77 is not even tried. For now, this is only used for
  // 1-color images.
  kLZ77None = 8
};

// Evaluates best possible backward references for specified quality.
// The input cache_bits to 'VP8LGetBackwardReferences' sets the maximum cache
// bits to use (passing 0 implies disabling the local color cache).
// The optimal cache bits is evaluated and set for the *cache_bits_best
// parameter with the matching refs_best.
// If do_no_cache == 0, refs is an array of 2 values and the best
// VP8LBackwardRefs is put in the first element.
// If do_no_cache != 0, refs is an array of 3 values and the best
// VP8LBackwardRefs is put in the first element, the best value with no-cache in
// the second element.
// In both cases, the last element is used as temporary internally.
// pic and percent are for progress.
// Returns false in case of error (stored in pic->error_code).
WEBP_NODISCARD int VP8LGetBackwardReferences(
    int width, int height, const uint32_t* const argb, int quality,
    int low_effort, int lz77_types_to_try, int cache_bits_max, int do_no_cache,
    const VP8LHashChain* const hash_chain, VP8LBackwardRefs* const refs,
    int* const cache_bits_best, const WebPPicture* const pic, int percent_range,
    int* const percent, MBStripeRunner* const runner);

#ifdef __cplusplus
}
#endif

#endif  // WEBP_ENC_BACKWARD_REFERENCES_ENC_H_
