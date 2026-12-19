#pragma once

// Host emulation of the VE vector intrinsics (velintrin.h) that the kernels use, to test the kernels without the hardware.
// Semantics follow the SX-Aurora TSUBASA Architecture Guide. In the guide bit 0 is the most significant bit, here "upper" is bits 32..63.
// Lanes at and above the vector length are filled with NaN patterns to catch a wrong vector length.

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "the VE is little endian, the emulation needs a little endian host"
#endif

#define VE_EMU_MVL    256
#define VE_EMU_POISON 0x7ff8dead7ff8deadULL

typedef struct {
    uint64_t e[VE_EMU_MVL];
} __vr;

// not assert(): the checks must also run in release builds
static inline void ve_emu_check(int ok, const char * what) {
    if (!ok) {
        fprintf(stderr, "velintrin-emu: %s\n", what);
        abort();
    }
}

static inline __vr ve_emu_new(unsigned int vl) {
    ve_emu_check(vl <= VE_EMU_MVL, "vector length above 256");
    __vr r;
    for (unsigned int i = 0; i < VE_EMU_MVL; i++) {
        r.e[i] = VE_EMU_POISON;
    }
    return r;
}

static inline float ve_emu_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint32_t ve_emu_u32(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float    ve_emu_lo(uint64_t e) { return ve_emu_f32((uint32_t) e); }
static inline float    ve_emu_hi(uint64_t e) { return ve_emu_f32((uint32_t) (e >> 32)); }
static inline uint64_t ve_emu_pack(float lo, float hi) { return (uint64_t) ve_emu_u32(hi) << 32 | ve_emu_u32(lo); }

// the VE raises a memory access exception when address or stride is not aligned
static inline void ve_emu_check_addr(const void * p, unsigned long stride, unsigned int vl, unsigned int align) {
    ve_emu_check(vl <= VE_EMU_MVL, "vector length above 256");
    ve_emu_check((uintptr_t) p % align == 0 && stride % align == 0, "unaligned vector memory access");
}

// load and store

static inline __vr _vel_vld_vssl(unsigned long stride, const void * p, unsigned int vl) {
    ve_emu_check_addr(p, stride, vl, 8);
    __vr r = ve_emu_new(vl);
    for (unsigned int i = 0; i < vl; i++) {
        memcpy(&r.e[i], (const uint8_t *) p + stride * i, 8);
    }
    return r;
}

static inline __vr _vel_vldu_vssl(unsigned long stride, const void * p, unsigned int vl) {
    ve_emu_check_addr(p, stride, vl, 4);
    __vr r = ve_emu_new(vl);
    for (unsigned int i = 0; i < vl; i++) {
        uint32_t u;
        memcpy(&u, (const uint8_t *) p + stride * i, 4);
        r.e[i] = (uint64_t) u << 32;
    }
    return r;
}

static inline void _vel_vstu_vssl(__vr v, unsigned long stride, void * p, unsigned int vl) {
    ve_emu_check_addr(p, stride, vl, 4);
    for (unsigned int i = 0; i < vl; i++) {
        const uint32_t u = (uint32_t) (v.e[i] >> 32);
        memcpy((uint8_t *) p + stride * i, &u, 4);
    }
}

static inline void _vel_vstl_vssl(__vr v, unsigned long stride, void * p, unsigned int vl) {
    ve_emu_check_addr(p, stride, vl, 4);
    for (unsigned int i = 0; i < vl; i++) {
        const uint32_t u = (uint32_t) v.e[i];
        memcpy((uint8_t *) p + stride * i, &u, 4);
    }
}

static inline __vr _vel_vbrdl_vsl(long s, unsigned int vl) {
    __vr r = ve_emu_new(vl);
    for (unsigned int i = 0; i < vl; i++) {
        r.e[i] = (uint64_t) s;
    }
    return r;
}

// logical and shift

static inline __vr _vel_vand_vvvl(__vr a, __vr b, unsigned int vl) {
    __vr r = ve_emu_new(vl);
    for (unsigned int i = 0; i < vl; i++) {
        r.e[i] = a.e[i] & b.e[i];
    }
    return r;
}

static inline __vr _vel_vor_vvvl(__vr a, __vr b, unsigned int vl) {
    __vr r = ve_emu_new(vl);
    for (unsigned int i = 0; i < vl; i++) {
        r.e[i] = a.e[i] | b.e[i];
    }
    return r;
}

// 64 bit shift, the count is the low 6 bits
static inline __vr _vel_vsrl_vvsl(__vr v, unsigned long s, unsigned int vl) {
    __vr r = ve_emu_new(vl);
    for (unsigned int i = 0; i < vl; i++) {
        r.e[i] = v.e[i] >> (s & 63);
    }
    return r;
}

// packed shifts: each half is shifted by the low 5 bits of the same half of the count
static inline __vr _vel_pvsll_vvsl(__vr v, unsigned long s, unsigned int vl) {
    __vr r = ve_emu_new(vl);
    for (unsigned int i = 0; i < vl; i++) {
        const uint32_t lo = (uint32_t) v.e[i] << (s & 31);
        const uint32_t hi = (uint32_t) (v.e[i] >> 32) << ((s >> 32) & 31);
        r.e[i] = (uint64_t) hi << 32 | lo;
    }
    return r;
}

static inline __vr _vel_pvsra_vvsl(__vr v, unsigned long s, unsigned int vl) {
    __vr r = ve_emu_new(vl);
    for (unsigned int i = 0; i < vl; i++) {
        const int32_t lo = (int32_t) (uint32_t) v.e[i] >> (s & 31);
        const int32_t hi = (int32_t) (uint32_t) (v.e[i] >> 32) >> ((s >> 32) & 31);
        r.e[i] = (uint64_t) (uint32_t) hi << 32 | (uint32_t) lo;
    }
    return r;
}

// packed f32

// int32 to f32 in both halves
static inline __vr _vel_pvcvtsw_vvl(__vr v, unsigned int vl) {
    __vr r = ve_emu_new(vl);
    for (unsigned int i = 0; i < vl; i++) {
        r.e[i] = ve_emu_pack((float) (int32_t) (uint32_t) v.e[i], (float) (int32_t) (uint32_t) (v.e[i] >> 32));
    }
    return r;
}

static inline __vr _vel_pvfadd_vvvl(__vr a, __vr b, unsigned int vl) {
    __vr r = ve_emu_new(vl);
    for (unsigned int i = 0; i < vl; i++) {
        r.e[i] = ve_emu_pack(ve_emu_lo(a.e[i]) + ve_emu_lo(b.e[i]), ve_emu_hi(a.e[i]) + ve_emu_hi(b.e[i]));
    }
    return r;
}

static inline __vr _vel_pvfmul_vvvl(__vr a, __vr b, unsigned int vl) {
    __vr r = ve_emu_new(vl);
    for (unsigned int i = 0; i < vl; i++) {
        r.e[i] = ve_emu_pack(ve_emu_lo(a.e[i]) * ve_emu_lo(b.e[i]), ve_emu_hi(a.e[i]) * ve_emu_hi(b.e[i]));
    }
    return r;
}

// the scalar operand is a packed pair
static inline __vr _vel_pvfmul_vsvl(unsigned long s, __vr b, unsigned int vl) {
    __vr r = ve_emu_new(vl);
    for (unsigned int i = 0; i < vl; i++) {
        r.e[i] = ve_emu_pack(ve_emu_lo(s) * ve_emu_lo(b.e[i]), ve_emu_hi(s) * ve_emu_hi(b.e[i]));
    }
    return r;
}

// y + z * w
static inline __vr _vel_pvfmad_vvvvl(__vr y, __vr z, __vr w, unsigned int vl) {
    __vr r = ve_emu_new(vl);
    for (unsigned int i = 0; i < vl; i++) {
        r.e[i] = ve_emu_pack(fmaf(ve_emu_lo(z.e[i]), ve_emu_lo(w.e[i]), ve_emu_lo(y.e[i])),
                             fmaf(ve_emu_hi(z.e[i]), ve_emu_hi(w.e[i]), ve_emu_hi(y.e[i])));
    }
    return r;
}

// y + s * w
static inline __vr _vel_pvfmad_vvsvl(__vr y, unsigned long s, __vr w, unsigned int vl) {
    __vr r = ve_emu_new(vl);
    for (unsigned int i = 0; i < vl; i++) {
        r.e[i] = ve_emu_pack(fmaf(ve_emu_lo(s), ve_emu_lo(w.e[i]), ve_emu_lo(y.e[i])),
                             fmaf(ve_emu_hi(s), ve_emu_hi(w.e[i]), ve_emu_hi(y.e[i])));
    }
    return r;
}
