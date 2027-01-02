/*
    harness.cpp — reference harness for the verbatim old Border kernel.

    Includes ref/Border_legacy.cpp (unmodified old render kernel) against the
    minimal AE stubs in ref/stub/, then:
      - `contract` : dumps the registered contract (params, disk ids, flags,
                    version, dispatch table) as JSON
      - `golden`  : generates fixed inputs + expected outputs (raw dump) and
                    verify/golden/manifest.json
      - `bench`   : renders one case from a raw input file (bench helper)

    The old kernel runs single-threaded unless BORDER_THREADS is set in the
    environment (kernel default); golden values are generated with the default.
*/
#define BORDER_STUB_IMPLEMENTATION 1
#include "Border_legacy.cpp"  /* verbatim old kernel (see provenance header) */
#include "Border_Strings.cpp"  /* real product strings */

#include "ac_abi.h"

#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cstdint>
#include <string>
#include <vector>

#ifndef BORDER_REF_BASELINE_SHA
#define BORDER_REF_BASELINE_SHA "unknown"
#endif
#ifndef BORDER_REF_SOURCE_SHA256
#define BORDER_REF_SOURCE_SHA256 "unknown"
#endif

/* ============================================================================
 * SHA-256 (compact, self-contained; FIPS 180-4)
 * ==========================================================================*/
namespace {

struct Sha256 {
    uint32_t h[8];
    uint64_t len = 0;
    uint8_t buf[64];
    size_t buflen = 0;

    static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }
    Sha256() {
        static const uint32_t init[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u,
                                          0xa54ff53au, 0x510e527fu, 0x9b05688cu,
                                          0x1f83d9abu, 0x5be0cd19u};
        memcpy(h, init, sizeof(h));
    }
    void block(const uint8_t* p) {
        static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
            0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
            0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
            0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
            0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
            0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
            0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
            0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
            0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
            0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = ((uint32_t)p[i * 4] << 24) | ((uint32_t)p[i * 4 + 1] << 16) |
                   ((uint32_t)p[i * 4 + 2] << 8) | (uint32_t)p[i * 4 + 3];
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ (~e & g);
            uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    void update(const void* data, size_t n) {
        const uint8_t* p = (const uint8_t*)data;
        len += n;
        while (n > 0) {
            size_t take = 64 - buflen;
            if (take > n) take = n;
            memcpy(buf + buflen, p, take);
            buflen += take;
            p += take;
            n -= take;
            if (buflen == 64) {
                block(buf);
                buflen = 0;
            }
        }
    }
    std::string final_hex() {
        uint64_t bitlen = len * 8;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t zero = 0;
        while (buflen != 56) update(&zero, 1);
        uint8_t lenb[8];
        for (int i = 0; i < 8; ++i) lenb[i] = (uint8_t)(bitlen >> (56 - i * 8));
        update(lenb, 8);
        char out[65];
        for (int i = 0; i < 8; ++i)
            snprintf(out + i * 8, 9, "%08x", h[i]);
        out[64] = 0;
        return std::string(out);
    }
};

std::string sha256_hex(const void* data, size_t n)
{
    Sha256 s;
    s.update(data, n);
    return s.final_hex();
}

/* ============================================================================
 * Case inputs (deterministic, geometric; no PRNG)
 * ==========================================================================*/

enum InputGen {
    GEN_EMPTY,
    GEN_FULL,
    GEN_LINE1PX,
    GEN_HOLE,
    GEN_DIAG_SEMI,
    GEN_THRESH_STEPS,
    GEN_AA_EDGE,
    GEN_RAMP_INSIDE,
    GEN_BIG_CHECKER,
    GEN_RECT_OFF,        /* B-1: solid away from top/left (roi_top != 0) */
    GEN_RECT_RB,         /* B-1/M-2: solid against right/bottom edges */
    GEN_ISLANDS,          /* M-2: multiple separated islands */
    GEN_LINE1PX_PARTIAL,  /* M-2: 1px vertical segment, roi inside frame */
};

struct CaseSpec {
    const char* name;
    int width, height;
    InputGen gen;
    int pad_in;   /* extra bytes per input row  beyond width * pixel_size */
    int pad_out;  /* extra bytes per output row beyond width * pixel_size */
    double thickness;
    uint8_t color_r, color_g, color_b;
    int threshold;
    int direction;
    int show_line_only;
    int dsx_num, dsx_den, dsy_num, dsy_den;
};

/* Normalized-alpha + straight color generator: writes premultiplied pixels. */
static void GeneratePixel(InputGen gen, int x, int y, int w, int h,
                          float* alpha /* 0..255 */, int* r, int* g, int* b)
{
    *alpha = 0.0f;
    *r = *g = *b = 0;
    switch (gen) {
        case GEN_EMPTY:
            return;
        case GEN_FULL:
            *alpha = 255.0f;
            *r = (x * 4) % 256;
            *g = (y * 5) % 256;
            *b = (x + y) % 256;
            return;
        case GEN_LINE1PX:
            if (x == w / 2) {
                *alpha = 255.0f;
                *r = 200; *g = 120; *b = 30;
            }
            return;
        case GEN_HOLE: {
            const int l = 8, rgt = w - 9, t = 6, bt = h - 7;
            const int hl = w / 2 - 8, hr = w / 2 + 7, ht = h / 2 - 6, hb = h / 2 + 5;
            if (x >= l && x <= rgt && y >= t && y <= bt &&
                !(x >= hl && x <= hr && y >= ht && y <= hb)) {
                *alpha = 255.0f;
                *r = 60; *g = 140; *b = 200;
            }
            return;
        }
        case GEN_DIAG_SEMI: {
            float d = (float)x - (float)y * (float)w / (float)h;
            float a = 255.0f * (1.0f - fabsf(d) / 6.0f);
            if (a < 0.0f) a = 0.0f;
            if (a > 255.0f) a = 255.0f;
            *alpha = a;
            *r = 255; *g = 80; *b = 40;
            return;
        }
        case GEN_THRESH_STEPS: {
            static const int table[8] = {0, 1, 2, 127, 128, 129, 254, 255};
            int strip = (x / 8) % 8;
            *alpha = (float)table[strip];
            *r = 180; *g = 180; *b = 60;
            return;
        }
        case GEN_AA_EDGE: {
            float f = ((float)x + 0.5f - ((float)y + 0.5f) * (float)w / (float)h) / 2.0f + 0.5f;
            float a = f * 255.0f;
            if (a < 0.0f) a = 0.0f;
            if (a > 255.0f) a = 255.0f;
            *alpha = a;
            *r = 30; *g = 200; *b = 90;
            return;
        }
        case GEN_RAMP_INSIDE: {
            if (x >= 4 && x <= w - 5 && y >= 4 && y <= h - 5) {
                *alpha = (float)(64 + (x * 3) % 192);
                *r = (x * 2) % 256;
                *g = (y * 7) % 256;
                *b = 120;
            }
            return;
        }
        case GEN_RECT_OFF: {
            /* Reviewer counterexample: 48x48, rect (20,20)-(27,27),
             * thickness 2 -> pad 6 -> roi_top = 14 (nonzero ROI origin). */
            if (x >= 20 && x <= 27 && y >= 20 && y <= 27) {
                *alpha = 255.0f;
                *r = 60; *g = 140; *b = 200;
            }
            return;
        }
        case GEN_RECT_RB: {
            int l = w - 14, rgt = w - 7, t = h - 14, bt = h - 7;
            if (x >= l && x <= rgt && y >= t && y <= bt) {
                *alpha = 255.0f;
                *r = 200; *g = 120; *b = 30;
            }
            return;
        }
        case GEN_ISLANDS: {
            if ((x >= 10 && x <= 15 && y >= 12 && y <= 17) ||
                (x >= 30 && x <= 37 && y >= 28 && y <= 33)) {
                *alpha = 255.0f;
                *r = 90; *g = 90; *b = 220;
            }
            return;
        }
        case GEN_LINE1PX_PARTIAL: {
            if (x == w / 2 && y >= 20 && y <= 31) {
                *alpha = 255.0f;
                *r = 200; *g = 120; *b = 30;
            }
            return;
        }
        case GEN_BIG_CHECKER: {
            int cell = 32;
            if (((x / cell) + (y / cell)) % 2 == 0) {
                *alpha = 255.0f;
                *r = 220; *g = 40; *b = 40;
            } else if (((x / cell) + (y / cell)) % 4 == 1) {
                *alpha = 128.0f; /* semi-transparent checker cells */
                *r = 40; *g = 40; *b = 220;
            }
            return;
        }
    }
}

static int PixelSizeForDepth(int depth)
{
    if (depth == 8) return 4;
    if (depth == 16) return 8;
    return 16;
}

/* Builds a raw input buffer (with row padding) for the given case/depth. */
static std::vector<uint8_t> BuildInputRaw(const CaseSpec& c, int depth)
{
    const int px = PixelSizeForDepth(depth);
    const int stride = c.width * px + c.pad_in;
    std::vector<uint8_t> raw((size_t)stride * c.height, 0xAB);
    for (int y = 0; y < c.height; ++y) {
        uint8_t* row = raw.data() + (size_t)y * stride;
        for (int x = 0; x < c.width; ++x) {
            float a;
            int r, g, b;
            GeneratePixel(c.gen, x, y, c.width, c.height, &a, &r, &g, &b);
            float af = a / 255.0f;
            /* AE native order: alpha, red, green, blue (premultiplied). */
            uint8_t* p = row + (size_t)x * px;
            if (depth == 8) {
                p[0] = (uint8_t)(a + 0.5f);
                p[1] = (uint8_t)(r * af + 0.5f);
                p[2] = (uint8_t)(g * af + 0.5f);
                p[3] = (uint8_t)(b * af + 0.5f);
            } else if (depth == 16) {
                uint16_t* q = (uint16_t*)p;
                q[0] = (uint16_t)floorf(a * 32768.0f / 255.0f + 0.5f);
                q[1] = (uint16_t)floorf((float)r * af * 32768.0f / 255.0f + 0.5f);
                q[2] = (uint16_t)floorf((float)g * af * 32768.0f / 255.0f + 0.5f);
                q[3] = (uint16_t)floorf((float)b * af * 32768.0f / 255.0f + 0.5f);
            } else {
                float* q = (float*)p;
                q[0] = af;
                q[1] = (float)r * af / 255.0f;
                q[2] = (float)g * af / 255.0f;
                q[3] = (float)b * af / 255.0f;
            }
        }
    }
    return raw;
}

static PF_WorldType WorldTypeForDepth(int depth)
{
    if (depth == 8) return PF_WorldType_8;
    if (depth == 16) return PF_WorldType_16;
    return PF_WorldType_32;
}

/* ============================================================================
 * Old-kernel driving (host-side pieces reproduced: params, FRAME_SETUP, RENDER)
 * ==========================================================================*/

struct RefRunResult {
    PF_Err err_frame_setup;
    PF_Err err_render;
    int out_width, out_height;
    int origin_x, origin_y;
};

static RefRunResult RunOldKernel(const CaseSpec& c, int depth,
                                 const std::vector<uint8_t>& inRaw,
                                 std::vector<uint8_t>& outRaw)
{
    const int px = PixelSizeForDepth(depth);
    const int inStride = c.width * px + c.pad_in;

    PF_InData in_data;
    memset(&in_data, 0, sizeof(in_data));
    in_data.width = c.width;
    in_data.height = c.height;
    in_data.downsample_x.num = c.dsx_num;
    in_data.downsample_x.den = c.dsx_den;
    in_data.downsample_y.num = c.dsy_num;
    in_data.downsample_y.den = c.dsy_den;
    in_data.current_time = 0;
    in_data.time_step = 0;
    in_data.time_scale.num = 1;
    in_data.time_scale.den = 1;

    PF_EffectWorld inWorld;
    memset(&inWorld, 0, sizeof(inWorld));
    inWorld.data = (void*)inRaw.data();
    inWorld.rowbytes = inStride;
    inWorld.width = c.width;
    inWorld.height = c.height;
    inWorld.world_type = WorldTypeForDepth(depth);

    PF_ParamDef params[BORDER_NUM_PARAMS];
    memset(params, 0, sizeof(params));
    params[BORDER_INPUT].u.ld = inWorld;
    params[BORDER_THICKNESS].u.fs_d.value = c.thickness;
    params[BORDER_COLOR].u.cd.value.blue = c.color_g == 0 ? 0 : 0; /* set below */
    params[BORDER_COLOR].u.cd.value.red = c.color_r;
    params[BORDER_COLOR].u.cd.value.green = c.color_g;
    params[BORDER_COLOR].u.cd.value.blue = c.color_b;
    params[BORDER_COLOR].u.cd.value.alpha = 255;
    params[BORDER_THRESHOLD].u.sd.value = c.threshold;
    params[BORDER_DIRECTION].u.pd.value = c.direction;
    params[BORDER_SHOW_LINE_ONLY].u.bd.value = (PF_Boolean)c.show_line_only;

    PF_ParamDef* paramPtrs[BORDER_NUM_PARAMS];
    for (int i = 0; i < BORDER_NUM_PARAMS; ++i) paramPtrs[i] = &params[i];

    PF_OutData out_data;
    memset(&out_data, 0, sizeof(out_data));

    RefRunResult res;
    memset(&res, 0, sizeof(res));

    res.err_frame_setup = EffectMain(PF_Cmd_FRAME_SETUP, &in_data, &out_data,
                                     paramPtrs, &inWorld, NULL);
    res.out_width = (int)out_data.width;
    res.out_height = (int)out_data.height;
    res.origin_x = (int)out_data.origin.x;
    res.origin_y = (int)out_data.origin.y;

    const int outStride = res.out_width * px + c.pad_out;
    outRaw.assign((size_t)outStride * res.out_height, 0);
    /* Padding marker: the old kernel must not touch bytes beyond outW*px. */
    for (int y = 0; y < res.out_height; ++y)
        memset(outRaw.data() + (size_t)y * outStride + (size_t)res.out_width * px,
               0xCD, (size_t)c.pad_out);

    PF_EffectWorld outWorld;
    memset(&outWorld, 0, sizeof(outWorld));
    outWorld.data = outRaw.data();
    outWorld.rowbytes = outStride;
    outWorld.width = res.out_width;
    outWorld.height = res.out_height;
    outWorld.world_type = WorldTypeForDepth(depth);

    res.err_render = EffectMain(PF_Cmd_RENDER, &in_data, &out_data,
                                paramPtrs, &outWorld, NULL);
    return res;
}

/* ============================================================================
 * JSON output helpers
 * ==========================================================================*/

static std::string JsonEscape(const char* s)
{
    std::string out;
    for (const char* p = s; *p; ++p) {
        unsigned char ch = (unsigned char)*p;
        if (ch == '"' || ch == '\\') {
            out += '\\';
            out += (char)ch;
        } else if (ch < 0x20) {
            char buf[8];
            snprintf(buf, sizeof(buf), "\\u%04x", ch);
            out += buf;
        } else {
            out += (char)ch;
        }
    }
    return out;
}

static void WriteAllText(const char* path, const std::string& text)
{
    FILE* f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "harness: cannot open %s\n", path);
        exit(1);
    }
    fwrite(text.data(), 1, text.size(), f);
    fclose(f);
}

static void WriteAllBinary(const char* path, const void* data, size_t n)
{
    FILE* f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "harness: cannot open %s\n", path);
        exit(1);
    }
    fwrite(data, 1, n, f);
    fclose(f);
}

static bool MkDir(const char* path)
{
    std::string cmd = std::string("mkdir -p '") + path + "'";
    return system(cmd.c_str()) == 0;
}

/* ============================================================================
 * Case table
 * ==========================================================================*/

static std::vector<CaseSpec> BuildCases()
{
    std::vector<CaseSpec> cases;
    CaseSpec c;
    auto add = [&](const char* name, int w, int h, InputGen gen) -> CaseSpec& {
        memset(&c, 0, sizeof(c));
        c.name = name;
        c.width = w;
        c.height = h;
        c.gen = gen;
        c.pad_in = 0;
        c.pad_out = 0;
        c.thickness = 2.0;      /* BORDER default used by most cases */
        c.color_r = 255;        /* red, ParamsSetup default color */
        c.color_g = 0;
        c.color_b = 0;
        c.threshold = 0;        /* ParamsSetup default (0 = auto) */
        c.direction = DIRECTION_BOTH;
        c.show_line_only = 0;
        c.dsx_num = 1; c.dsx_den = 1;
        c.dsy_num = 1; c.dsy_den = 1;
        cases.push_back(c);
        return cases.back();
    };

    /* Empty (空) */
    add("empty_dflt", 64, 48, GEN_EMPTY);
    add("empty_lineonly", 64, 48, GEN_EMPTY).show_line_only = 1;
    /* Full opaque (全面) */
    add("full_dflt", 64, 48, GEN_FULL);
    add("full_lineonly", 64, 48, GEN_FULL).show_line_only = 1;
    /* Counterexample: threshold == alpha -> strictly-greater means nothing solid */
    add("full_thr255", 64, 48, GEN_FULL).threshold = 255;
    /* 1px line (1px線) */
    add("line1px_dflt", 64, 48, GEN_LINE1PX);
    add("line1px_t05", 64, 48, GEN_LINE1PX).thickness = 0.5;
    add("line1px_t10", 64, 48, GEN_LINE1PX).thickness = 10.0;
    add("line1px_t100", 64, 48, GEN_LINE1PX).thickness = 100.0;
    add("line1px_t0", 64, 48, GEN_LINE1PX).thickness = 0.0;
    add("line1px_inside", 64, 48, GEN_LINE1PX).direction = DIRECTION_INSIDE;
    add("line1px_outside", 64, 48, GEN_LINE1PX).direction = DIRECTION_OUTSIDE;
    /* Hole (穴) */
    add("hole_dflt", 64, 48, GEN_HOLE);
    add("hole_inside", 64, 48, GEN_HOLE).direction = DIRECTION_INSIDE;
    add("hole_outside", 64, 48, GEN_HOLE).direction = DIRECTION_OUTSIDE;
    /* Semi-transparent diagonal (半透明斜線) */
    add("diag_semi_dflt", 64, 48, GEN_DIAG_SEMI);
    add("diag_semi_thr1", 64, 48, GEN_DIAG_SEMI).threshold = 1;
    add("diag_semi_thr255", 64, 48, GEN_DIAG_SEMI).threshold = 255;
    /* Threshold boundary (閾値前後) */
    add("thresh_steps_thr1", 64, 48, GEN_THRESH_STEPS).threshold = 1;
    add("thresh_steps_thr2", 64, 48, GEN_THRESH_STEPS).threshold = 2;
    add("thresh_steps_thr128", 64, 48, GEN_THRESH_STEPS).threshold = 128;
    /* Subpixel contour + AA + dither exercise */
    add("aa_edge_dflt", 64, 48, GEN_AA_EDGE);
    /* Varying destination alpha under the stroke (compositing math) */
    add("ramp_inside_dflt", 64, 48, GEN_RAMP_INSIDE);
    /* Downsampled render (縮小時の太さ): buffer covers 2x comp pixels */
    {
        CaseSpec& d = add("downsample_half", 64, 48, GEN_DIAG_SEMI);
        d.dsx_num = 2;
        d.dsy_num = 2;
    }
    /* Row padding (余白stride): kernel must honor rowbytes and not touch padding */
    {
        CaseSpec& s = add("stride_pad_d8d16", 64, 48, GEN_LINE1PX);
        s.pad_in = 8;
        s.pad_out = 8;
    }
    /* B-1 regression family: solid content AWAY from the frame origin so
     * the ROI origin is nonzero (the stroke row map was once wrong there). */
    add("rect_off_t2", 48, 48, GEN_RECT_OFF);
    add("rect_off_lineonly", 48, 48, GEN_RECT_OFF).show_line_only = 1;
    add("rect_rb_t2", 48, 48, GEN_RECT_RB);
    add("rect_rb_outside", 48, 48, GEN_RECT_RB).direction = DIRECTION_OUTSIDE;
    add("islands_t2", 48, 48, GEN_ISLANDS);
    add("line1px_partial_t2", 48, 48, GEN_LINE1PX_PARTIAL);
    /* Larger checkerboard (EDT stress, semi-transparent cells) */
    add("big_checker_dflt", 256, 192, GEN_BIG_CHECKER);
    return cases;
}

/* ============================================================================
 * Modes
 * ==========================================================================*/

static const char* GenName(InputGen g)
{
    switch (g) {
        case GEN_EMPTY: return "empty";
        case GEN_FULL: return "full_opaque";
        case GEN_LINE1PX: return "line_1px";
        case GEN_HOLE: return "hole";
        case GEN_DIAG_SEMI: return "diagonal_semitransparent";
        case GEN_THRESH_STEPS: return "threshold_steps";
        case GEN_AA_EDGE: return "aa_edge";
        case GEN_RAMP_INSIDE: return "ramp_inside";
        case GEN_BIG_CHECKER: return "big_checker";
        case GEN_RECT_OFF: return "rect_offset";
        case GEN_RECT_RB: return "rect_right_bottom";
        case GEN_ISLANDS: return "islands";
        case GEN_LINE1PX_PARTIAL: return "line_1px_partial";
    }
    return "?";
}

static void DumpContract(const char* outDir)
{
    MkDir(outDir);
    /* Registration strings (via the real PluginDataEntryFunction2). */
    PluginDataEntryFunction2(NULL, NULL, NULL, NULL, NULL);
    /* Global setup: version + out flags. */
    PF_InData in_data;
    memset(&in_data, 0, sizeof(in_data));
    in_data.downsample_x.num = 1; in_data.downsample_x.den = 1;
    in_data.downsample_y.num = 1; in_data.downsample_y.den = 1;
    in_data.time_scale.num = 1; in_data.time_scale.den = 1;
    PF_OutData out_data;
    memset(&out_data, 0, sizeof(out_data));
    PF_ParamDef* noParams[BORDER_NUM_PARAMS] = {0};
    PF_LayerDef noLayer;
    memset(&noLayer, 0, sizeof(noLayer));
    EffectMain(PF_Cmd_GLOBAL_SETUP, &in_data, &out_data, noParams, &noLayer, NULL);
    PF_OutData out_data2;
    memset(&out_data2, 0, sizeof(out_data2));
    EffectMain(PF_Cmd_PARAMS_SETUP, &in_data, &out_data2, noParams, &noLayer, NULL);

    /* Snapshot the registered params (the dispatch-table probes below run
     * ParamsSetup again; the registration is idempotent). */
    std::vector<BorderStubParamRecord> records(
        g_border_stub_records, g_border_stub_records + g_border_stub_record_count);

    /* Dispatch table (SMART_* must be rejected by the old EffectMain). */
    PF_ParamDef dummyParams[BORDER_NUM_PARAMS];
    memset(dummyParams, 0, sizeof(dummyParams));
    dummyParams[BORDER_THICKNESS].u.fs_d.value = 2.0;
    dummyParams[BORDER_THRESHOLD].u.sd.value = 0;
    dummyParams[BORDER_DIRECTION].u.pd.value = DIRECTION_BOTH;
    dummyParams[BORDER_SHOW_LINE_ONLY].u.bd.value = FALSE;
    in_data.width = 4;
    in_data.height = 4;
    std::vector<uint8_t> tiny(4 * 4 * 4, 0);
    PF_EffectWorld tinyWorld;
    memset(&tinyWorld, 0, sizeof(tinyWorld));
    tinyWorld.data = tiny.data();
    tinyWorld.rowbytes = 4 * 4;
    tinyWorld.width = 4;
    tinyWorld.height = 4;
    tinyWorld.world_type = PF_WorldType_8;
    dummyParams[BORDER_INPUT].u.ld = tinyWorld;
    PF_ParamDef* tinyPtrs[BORDER_NUM_PARAMS];
    for (int i = 0; i < BORDER_NUM_PARAMS; ++i) tinyPtrs[i] = &dummyParams[i];

    auto cmdErr = [&](PF_Cmd cmd) -> int {
        PF_OutData od;
        memset(&od, 0, sizeof(od));
        return (int)EffectMain(cmd, &in_data, &od, tinyPtrs, &tinyWorld, NULL);
    };

    std::string j;
    j += "{\n";
    j += "  \"product\": \"Border\",\n";
    j += "  \"register_name\": \"" + JsonEscape(g_border_stub_reg_name ? g_border_stub_reg_name : "?") + "\",\n";
    j += "  \"match_name\": \"" + JsonEscape(g_border_stub_reg_match_name ? g_border_stub_reg_match_name : "?") + "\",\n";
    j += "  \"category\": \"" + JsonEscape(g_border_stub_reg_category ? g_border_stub_reg_category : "?") + "\",\n";
    j += "  \"entry_point\": \"" + JsonEscape(g_border_stub_reg_entry ? g_border_stub_reg_entry : "?") + "\",\n";
    j += "  \"support_url\": \"" + JsonEscape(g_border_stub_reg_support_url ? g_border_stub_reg_support_url : "?") + "\",\n";
    char buf[256];
    snprintf(buf, sizeof(buf), "%ld", (long)out_data.my_version);
    j += "  \"effect_version\": " + std::string(buf) + ",\n";
    snprintf(buf, sizeof(buf), "0x%08lx", (unsigned long)out_data.out_flags);
    j += "  \"out_flags\": \"" + std::string(buf) + "\",\n";
    snprintf(buf, sizeof(buf), "0x%08lx", (unsigned long)out_data.out_flags2);
    j += "  \"out_flags2\": \"" + std::string(buf) + "\",\n";
    snprintf(buf, sizeof(buf), "%d", (int)out_data2.num_params);
    j += "  \"num_params\": " + std::string(buf) + ",\n";
    j += "  \"dispatch\": {\n";
    snprintf(buf, sizeof(buf), "%d", cmdErr(PF_Cmd_ABOUT));
    j += "    \"about\": " + std::string(buf) + ",\n";
    snprintf(buf, sizeof(buf), "%d", cmdErr(PF_Cmd_GLOBAL_SETUP));
    j += "    \"global_setup\": " + std::string(buf) + ",\n";
    snprintf(buf, sizeof(buf), "%d", cmdErr(PF_Cmd_PARAMS_SETUP));
    j += "    \"params_setup\": " + std::string(buf) + ",\n";
    snprintf(buf, sizeof(buf), "%d", cmdErr(PF_Cmd_FRAME_SETUP));
    j += "    \"frame_setup\": " + std::string(buf) + ",\n";
    snprintf(buf, sizeof(buf), "%d", cmdErr(PF_Cmd_RENDER));
    j += "    \"render\": " + std::string(buf) + ",\n";
    snprintf(buf, sizeof(buf), "%d", cmdErr(PF_Cmd_SMART_PRE_RENDER));
    j += "    \"smart_pre_render\": " + std::string(buf) + ",\n";
    snprintf(buf, sizeof(buf), "%d", cmdErr(PF_Cmd_SMART_RENDER));
    j += "    \"smart_render\": " + std::string(buf) + "\n";
    j += "  },\n";
    j += "  \"params\": [\n";
    for (size_t i = 0; i < records.size(); ++i) {
        const BorderStubParamRecord& r = records[i];
        snprintf(buf, sizeof(buf),
                 "    {\"index\": %d, \"macro\": \"%s\", \"type\": \"%s\", \"name\": \"%s\", "
                 "\"str_arg\": \"%s\", \"token_arg\": \"%s\", \"args\": [",
                 r.order, r.macro, r.type, JsonEscape(r.name).c_str(),
                 r.str_arg ? JsonEscape(r.str_arg).c_str() : "",
                 r.token_arg ? JsonEscape(r.token_arg).c_str() : "");
        j += buf;
        for (int a = 0; a < r.nargs; ++a) {
            snprintf(buf, sizeof(buf), "%s%g", a ? ", " : "", r.arg[a]);
            j += buf;
        }
        j += "]}";
        if (i + 1 < records.size()) j += ",";
        j += "\n";
    }
    j += "  ],\n";
    j += "  \"kernel_source_sha256\": \"" BORDER_REF_SOURCE_SHA256 "\",\n";
    j += "  \"baseline_sha\": \"" BORDER_REF_BASELINE_SHA "\",\n";
    j += "  \"generated_by\": \"ref/harness.cpp (contract mode)\"\n";
    j += "}\n";

    std::string path = std::string(outDir) + "/contract-ref.json";
    WriteAllText(path.c_str(), j);
    printf("wrote %s\n", path.c_str());
}

static void DumpGolden(const char* outDir)
{
    MkDir((std::string(outDir) + "/cases").c_str());
    std::vector<CaseSpec> cases = BuildCases();
    std::string manifest;
    manifest += "{\n";
    manifest += "  \"product\": \"Border\",\n";
    manifest += "  \"pixel_formats\": {\"8\": \"logical 4ch premultiplied, "
                "AE native ARGB (u8x4)\", "
                "\"16\": \"logical 4ch premultiplied, AE native ARGB "
                "(u16x4, 0..32768)\", "
                "\"32\": \"logical 4ch premultiplied, AE native ARGB "
                "(f32x4, 0..1)\"},\n";
    manifest += "  \"policy\": {\"depth8\": \"exact match (byte-for-byte)\", "
                "\"depth16\": \"exact match (byte-for-byte)\", "
                "\"depth32\": \"NOT_COMPARABLE: old kernel has no 32bpp path "
                "(see docs/render-core-contract.md)\"},\n";
    manifest += "  \"tolerance\": {\"max_abs_err\": 0, \"diff_pixels\": 0, \"nonfinite\": 0},\n";
    manifest += "  \"kernel_source_sha256\": \"" BORDER_REF_SOURCE_SHA256 "\",\n";
    manifest += "  \"baseline_sha\": \"" BORDER_REF_BASELINE_SHA "\",\n";
    manifest += "  \"generated_by\": \"make -C ref golden (ref/harness.cpp, -O2, single-threaded default)\",\n";
    manifest += "  \"cases\": [\n";

    bool first = true;
    for (const CaseSpec& c : cases) {
        for (int depth = 8; depth <= 16; depth += 8) {
            const int px = PixelSizeForDepth(depth);
            std::vector<uint8_t> inRaw = BuildInputRaw(c, depth);
            std::vector<uint8_t> outRaw;
            RefRunResult res = RunOldKernel(c, depth, inRaw, outRaw);
            if (res.err_frame_setup != PF_Err_NONE || res.err_render != PF_Err_NONE) {
                fprintf(stderr, "harness: case %s depth %d failed (setup=%d render=%d)\n",
                        c.name, depth, (int)res.err_frame_setup, (int)res.err_render);
                exit(1);
            }
            /* Per-case subdirectory keeps cases/ under the repository
             * file-count limit; file names carry only depth+kind so they do
             * not repeat the case directory's tokens. Manifest paths stay
             * relative to cases/. */
            MkDir((std::string(outDir) + "/cases/" + c.name).c_str());
            char inPath[512], expPath[512];
            snprintf(inPath, sizeof(inPath), "%s/cases/%s/depth%d_in.bin", outDir, c.name, depth);
            snprintf(expPath, sizeof(expPath), "%s/cases/%s/depth%d_expected.bin", outDir, c.name, depth);
            WriteAllBinary(inPath, inRaw.data(), inRaw.size());
            WriteAllBinary(expPath, outRaw.data(), outRaw.size());

            char buf[1024];
            char thick[32];
            snprintf(thick, sizeof(thick), "%.6g", c.thickness);
            std::string inSha = sha256_hex(inRaw.data(), inRaw.size());
            std::string expSha = sha256_hex(outRaw.data(), outRaw.size());
            if (!first) manifest += ",\n";
            first = false;
            /* Manifest paths are relative to cases/ and include the
             * per-case subdirectory. */
            char inRel[600], expRel[600];
            snprintf(inRel, sizeof(inRel), "%s/depth%d_in.bin", c.name, depth);
            snprintf(expRel, sizeof(expRel), "%s/depth%d_expected.bin", c.name, depth);
            snprintf(buf, sizeof(buf),
                     "    {\"case\": \"%s\", \"depth\": %d, \"input_gen\": \"%s\", "
                     "\"width\": %d, \"height\": %d, "
                     "\"in_stride\": %d, \"out_stride\": %d, "
                     "\"out_width\": %d, \"out_height\": %d, "
                     "\"origin\": [%d, %d], "
                     "\"params\": {\"thickness\": %s, \"color\": [%d, %d, %d], "
                     "\"threshold\": %d, \"direction\": %d, \"show_line_only\": %d, "
                     "\"downsample\": [%d, %d, %d, %d]}, "
                     "\"input_file\": \"%s\", \"expected_file\": \"%s\", "
                     "\"sha256_input\": \"%s\", \"sha256_expected\": \"%s\", "
                     "\"max_abs_err\": 0, \"diff_pixels\": 0, \"nonfinite\": 0}",
                     c.name, depth, GenName(c.gen), c.width, c.height,
                     c.width * px + c.pad_in, res.out_width * px + c.pad_out,
                     res.out_width, res.out_height, res.origin_x, res.origin_y,
                     thick,
                     (int)c.color_r, (int)c.color_g, (int)c.color_b,
                     c.threshold, c.direction, c.show_line_only,
                     c.dsx_num, c.dsx_den, c.dsy_num, c.dsy_den,
                     inRel, expRel,
                     inSha.c_str(), expSha.c_str());
            manifest += buf;
        }
    }
    manifest += "\n  ]\n}\n";

    std::string mpath = std::string(outDir) + "/manifest.json";
    WriteAllText(mpath.c_str(), manifest);
    printf("wrote %s (%zu cases)\n", mpath.c_str(), cases.size() * 2);
}

/* ============================================================================
 * FFI wrapper entry (used by the benchmark; same code path as golden)
 * ==========================================================================*/

int BorderRefRenderFFI(const AcBorderParams* params, const AcBuffer* input,
                       AcBuffer* output, int* err)
{
    if (!params || !input || !output || !input->ptr || !output->ptr) {
        if (err) *err = AcStatus_NullArgument;
        return AcStatus_NullArgument;
    }
    if (input->depth != 8 && input->depth != 16) {
        if (err) *err = AcStatus_UnsupportedDepth;
        return AcStatus_UnsupportedDepth;
    }
    if (output->depth != input->depth) {
        if (err) *err = AcStatus_UnsupportedDepth;
        return AcStatus_UnsupportedDepth;
    }
    const int px = PixelSizeForDepth(input->depth);
    if ((size_t)input->geom.width * px > input->geom.row_bytes ||
        (size_t)output->geom.width * px > output->geom.row_bytes) {
        if (err) *err = AcStatus_BufferTooSmall;
        return AcStatus_BufferTooSmall;
    }

    CaseSpec c;
    memset(&c, 0, sizeof(c));
    c.name = "ffi";
    c.width = (int)input->geom.width;
    c.height = (int)input->geom.height;
    c.gen = GEN_FULL; /* unused: worlds are provided directly */
    c.pad_in = (int)(input->geom.row_bytes - (size_t)input->geom.width * px);
    c.pad_out = (int)(output->geom.row_bytes - (size_t)output->geom.width * px);
    c.thickness = params->thickness;
    c.color_r = params->color_r;
    c.color_g = params->color_g;
    c.color_b = params->color_b;
    c.threshold = params->threshold;
    c.direction = params->direction;
    c.show_line_only = params->show_line_only;
    c.dsx_num = (int)params->dsx_num;
    c.dsx_den = (int)params->dsx_den;
    c.dsy_num = (int)params->dsy_num;
    c.dsy_den = (int)params->dsy_den;

    /* Build the worlds directly on the caller buffers. */
    PF_InData in_data;
    memset(&in_data, 0, sizeof(in_data));
    in_data.width = c.width;
    in_data.height = c.height;
    in_data.downsample_x.num = c.dsx_num;
    in_data.downsample_x.den = c.dsx_den;
    in_data.downsample_y.num = c.dsy_num;
    in_data.downsample_y.den = c.dsy_den;
    in_data.time_scale.num = 1;
    in_data.time_scale.den = 1;

    PF_EffectWorld inWorld;
    memset(&inWorld, 0, sizeof(inWorld));
    inWorld.data = input->ptr;
    inWorld.rowbytes = (A_long)input->geom.row_bytes;
    inWorld.width = (A_long)input->geom.width;
    inWorld.height = (A_long)input->geom.height;
    inWorld.world_type = WorldTypeForDepth(input->depth);

    PF_EffectWorld outWorld;
    memset(&outWorld, 0, sizeof(outWorld));
    outWorld.data = output->ptr;
    outWorld.rowbytes = (A_long)output->geom.row_bytes;
    outWorld.width = (A_long)output->geom.width;
    outWorld.height = (A_long)output->geom.height;
    outWorld.world_type = WorldTypeForDepth(output->depth);

    PF_ParamDef params2[BORDER_NUM_PARAMS];
    memset(params2, 0, sizeof(params2));
    params2[BORDER_INPUT].u.ld = inWorld;
    params2[BORDER_THICKNESS].u.fs_d.value = c.thickness;
    params2[BORDER_COLOR].u.cd.value.red = c.color_r;
    params2[BORDER_COLOR].u.cd.value.green = c.color_g;
    params2[BORDER_COLOR].u.cd.value.blue = c.color_b;
    params2[BORDER_COLOR].u.cd.value.alpha = 255;
    params2[BORDER_THRESHOLD].u.sd.value = c.threshold;
    params2[BORDER_DIRECTION].u.pd.value = c.direction;
    params2[BORDER_SHOW_LINE_ONLY].u.bd.value = (PF_Boolean)c.show_line_only;

    PF_ParamDef* paramPtrs[BORDER_NUM_PARAMS];
    for (int i = 0; i < BORDER_NUM_PARAMS; ++i) paramPtrs[i] = &params2[i];

    PF_OutData out_data;
    memset(&out_data, 0, sizeof(out_data));

    PF_Err e = EffectMain(PF_Cmd_RENDER, &in_data, &out_data, paramPtrs, &outWorld, NULL);
    if (e == PF_Err_NONE) {
        if (err) *err = AcStatus_Ok;
        return AcStatus_Ok;
    }
    if (err) *err = AcStatus_Internal;
    return AcStatus_Internal;
}

} /* anonymous namespace */

/* Exported for ref/ffi.cpp (separate TU). */
extern "C" int BorderRefRenderFFIExported(const AcBorderParams* params,
                                          const AcBuffer* input, AcBuffer* output,
                                          int* err)
{
    return BorderRefRenderFFI(params, input, output, err);
}

#ifndef BORDER_REF_NO_MAIN
int main(int argc, char** argv)
{
    if (argc < 2) {
        fprintf(stderr,
                "usage: ref_harness <contract|golden> [outdir]\n"
                "       ref_harness contract ../verify/golden\n");
        return 1;
    }
    const char* mode = argv[1];
    const char* outDir = (argc >= 3) ? argv[2] : "../verify/golden";
    if (strcmp(mode, "contract") == 0) {
        DumpContract(outDir);
    } else if (strcmp(mode, "golden") == 0) {
        DumpGolden(outDir);
    } else {
        fprintf(stderr, "harness: unknown mode %s\n", mode);
        return 1;
    }
    return 0;
}
#endif /* BORDER_REF_NO_MAIN */
