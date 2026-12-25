/*
 * _fast_core.c — Pure-C ultra-fast Mahjong lookup tables & exact DP engine.
 *
 * Compiles with zero third-party dependencies:
 *   clang -O3 -shared -fPIC algo/eval/_fast_core.c -o algo/eval/_fast_core.so
 *
 * Provides:
 *   1. Sub-microsecond 5^9 (suited) & 5^7 (honor) lookup tables built in ~60ms:
 *      - Bit-exact eval0 / eval2 (matching _fast_eval0.pyx) + capped/7p ablations
 *      - Exact is_win(counts, n_melds, allow_7p)
 *      - Exact general shanten (tracking has_pair separately, fixing 5-taatsu bug)
 *      - Exact 7-pairs, Toitoi (碰碰胡), and Chinitsu (清一色) shanten
 *   2. Exact ukeire & wait-set calculation (used-aware + ron-supply weighted)
 *   3. Fast True-Discard-After-Draw Survival-Win-Rate DP (1-ply / 2-ply hybrid)
 *      for both discard selection and exact-EV peng/gang decisions.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define SUIT_N 1953125   /* 5^9 */
#define HONOR_N 78125    /* 5^7 */

static const int P5_9[9] = {1, 5, 25, 125, 625, 3125, 15625, 78125, 390625};
static const int P5_7[7] = {1, 5, 25, 125, 625, 3125, 15625};

static int g_initialized = 0;

/* Lookup tables (allocated once in fc_init, ~27 MB total) */
static int8_t  *g_suit_a   = NULL;  /* [SUIT_N] max melds (unrestricted, up to 5) */
static int8_t  *g_suit_b   = NULL;  /* [SUIT_N] max melds with >=1 pair (-1 if none) */
static uint16_t *g_suit_win = NULL; /* [SUIT_N] bitmask (g*2+p) for exact full partition */
static int8_t  *g_suit_s0  = NULL;  /* [SUIT_N * 5] max taatsu with g melds, 0 pairs */
static int8_t  *g_suit_s1  = NULL;  /* [SUIT_N * 5] max (taatsu+pairs) with g melds, >=1 pair */

static int8_t  *g_hon_a    = NULL;  /* [HONOR_N] */
static int8_t  *g_hon_b    = NULL;  /* [HONOR_N] */
static uint16_t *g_hon_win = NULL;  /* [HONOR_N] */
static int8_t  *g_hon_s0   = NULL;  /* [HONOR_N * 5] */
static int8_t  *g_hon_s1   = NULL;  /* [HONOR_N * 5] */

static inline int min_i(int a, int b) { return a < b ? a : b; }

static void build_tables_for(int k, int suited, int total,
                             int8_t *ta, int8_t *tb, uint16_t *twin,
                             int8_t *ts0, int8_t *ts1) {
    const int *p5 = suited ? P5_9 : P5_7;
    memset(ts0, -1, (size_t)total * 5);
    memset(ts1, -1, (size_t)total * 5);
    memset(twin, 0, (size_t)total * sizeof(uint16_t));

    ta[0] = 0;
    tb[0] = -1;
    twin[0] = 1; /* (g=0, p=0) */
    ts0[0] = 0;

    int ds[9];
    for (int idx = 1; idx < total; idx++) {
        int tmp = idx;
        int first = -1;
        for (int j = 0; j < k; j++) {
            int d = tmp % 5;
            ds[j] = d;
            if (d > 0 && first < 0) first = j;
            tmp /= 5;
        }
        int i = first;
        int d_i = ds[i];

        /* 1) Skip 1 copy of tile i (isolated) */
        int idx1 = idx - p5[i];
        int best_a = ta[idx1];
        int best_b = tb[idx1];

        int8_t s0[5], s1[5];
        const int8_t *src0 = ts0 + idx1 * 5;
        const int8_t *src1 = ts1 + idx1 * 5;
        for (int g = 0; g < 5; g++) {
            s0[g] = src0[g];
            s1[g] = src1[g];
        }

        uint16_t w = 0;

        /* 2) Pair of tile i */
        if (d_i >= 2) {
            int idx2 = idx - 2 * p5[i];
            if (ta[idx2] > best_b) best_b = ta[idx2];
            /* win: (g, 0) -> (g, 1) */
            w |= (uint16_t)((twin[idx2] & 0x0155u) << 1);
            const int8_t *p0 = ts0 + idx2 * 5;
            const int8_t *p1 = ts1 + idx2 * 5;
            for (int g = 0; g < 5; g++) {
                if (p0[g] >= 0 && p0[g] + 1 > s1[g]) s1[g] = (int8_t)(p0[g] + 1);
                if (p1[g] >= 0 && p1[g] + 1 > s1[g]) s1[g] = (int8_t)(p1[g] + 1);
            }
        }

        /* 3) Triplet of tile i */
        if (d_i >= 3) {
            int idx3 = idx - 3 * p5[i];
            if (ta[idx3] + 1 > best_a) best_a = ta[idx3] + 1;
            if (tb[idx3] >= 0 && tb[idx3] + 1 > best_b) best_b = tb[idx3] + 1;
            w |= (uint16_t)((twin[idx3] << 2) & 0x03FFu);
            const int8_t *p0 = ts0 + idx3 * 5;
            const int8_t *p1 = ts1 + idx3 * 5;
            for (int g = 0; g < 4; g++) {
                if (p0[g] >= 0 && p0[g] > s0[g + 1]) s0[g + 1] = p0[g];
                if (p1[g] >= 0 && p1[g] > s1[g + 1]) s1[g + 1] = p1[g];
            }
        }

        if (suited) {
            /* 4) Sequence (i, i+1, i+2) */
            if (i <= 6 && ds[i + 1] > 0 && ds[i + 2] > 0) {
                int idxs = idx - p5[i] - p5[i + 1] - p5[i + 2];
                if (ta[idxs] + 1 > best_a) best_a = ta[idxs] + 1;
                if (tb[idxs] >= 0 && tb[idxs] + 1 > best_b) best_b = tb[idxs] + 1;
                w |= (uint16_t)((twin[idxs] << 2) & 0x03FFu);
                const int8_t *p0 = ts0 + idxs * 5;
                const int8_t *p1 = ts1 + idxs * 5;
                for (int g = 0; g < 4; g++) {
                    if (p0[g] >= 0 && p0[g] > s0[g + 1]) s0[g + 1] = p0[g];
                    if (p1[g] >= 0 && p1[g] > s1[g + 1]) s1[g + 1] = p1[g];
                }
            }
            /* 5) Adjacent taatsu (i, i+1) */
            if (i <= 7 && ds[i + 1] > 0) {
                int idxt = idx - p5[i] - p5[i + 1];
                const int8_t *p0 = ts0 + idxt * 5;
                const int8_t *p1 = ts1 + idxt * 5;
                for (int g = 0; g < 5; g++) {
                    if (p0[g] >= 0 && p0[g] + 1 > s0[g]) s0[g] = (int8_t)(p0[g] + 1);
                    if (p1[g] >= 0 && p1[g] + 1 > s1[g]) s1[g] = (int8_t)(p1[g] + 1);
                }
            }
            /* 6) Kanchan taatsu (i, i+2) */
            if (i <= 6 && ds[i + 2] > 0) {
                int idxk = idx - p5[i] - p5[i + 2];
                const int8_t *p0 = ts0 + idxk * 5;
                const int8_t *p1 = ts1 + idxk * 5;
                for (int g = 0; g < 5; g++) {
                    if (p0[g] >= 0 && p0[g] + 1 > s0[g]) s0[g] = (int8_t)(p0[g] + 1);
                    if (p1[g] >= 0 && p1[g] + 1 > s1[g]) s1[g] = (int8_t)(p1[g] + 1);
                }
            }
        }

        ta[idx] = (int8_t)best_a;
        tb[idx] = (int8_t)best_b;
        twin[idx] = w;
        int8_t *dst0 = ts0 + idx * 5;
        int8_t *dst1 = ts1 + idx * 5;
        for (int g = 0; g < 5; g++) {
            dst0[g] = s0[g];
            dst1[g] = s1[g];
        }
    }
}

int fc_init(void) {
    if (g_initialized) return 0;

    g_suit_a   = (int8_t *)malloc((size_t)SUIT_N);
    g_suit_b   = (int8_t *)malloc((size_t)SUIT_N);
    g_suit_win = (uint16_t *)malloc((size_t)SUIT_N * sizeof(uint16_t));
    g_suit_s0  = (int8_t *)malloc((size_t)SUIT_N * 5);
    g_suit_s1  = (int8_t *)malloc((size_t)SUIT_N * 5);

    g_hon_a    = (int8_t *)malloc((size_t)HONOR_N);
    g_hon_b    = (int8_t *)malloc((size_t)HONOR_N);
    g_hon_win  = (uint16_t *)malloc((size_t)HONOR_N * sizeof(uint16_t));
    g_hon_s0   = (int8_t *)malloc((size_t)HONOR_N * 5);
    g_hon_s1   = (int8_t *)malloc((size_t)HONOR_N * 5);

    if (!g_suit_a || !g_suit_b || !g_suit_win || !g_suit_s0 || !g_suit_s1 ||
        !g_hon_a  || !g_hon_b  || !g_hon_win  || !g_hon_s0  || !g_hon_s1) {
        return -1;
    }

    build_tables_for(9, 1, SUIT_N, g_suit_a, g_suit_b, g_suit_win, g_suit_s0, g_suit_s1);
    build_tables_for(7, 0, HONOR_N, g_hon_a, g_hon_b, g_hon_win, g_hon_s0, g_hon_s1);

    g_initialized = 1;
    return 0;
}

/* ---- Index helpers ---- */
static inline int suit_idx(const int *c, int off) {
    return c[off+0]*1 + c[off+1]*5 + c[off+2]*25 + c[off+3]*125 + c[off+4]*625
         + c[off+5]*3125 + c[off+6]*15625 + c[off+7]*78125 + c[off+8]*390625;
}

static inline int honor_idx(const int *c) {
    return c[27]*1 + c[28]*5 + c[29]*25 + c[30]*125
         + c[31]*625 + c[32]*3125 + c[33]*15625;
}

/* ---- 1. eval0 / eval2 (bit-exact with _fast_eval0.pyx + ablations) ---- */

static inline double eval0_from_idxs(int i0, int i1, int i2, int ih,
                                     double pair_coef, int cap_melds_4) {
    int a0 = g_suit_a[i0], b0 = g_suit_b[i0];
    int a1 = g_suit_a[i1], b1 = g_suit_b[i1];
    int a2 = g_suit_a[i2], b2 = g_suit_b[i2];
    int a3 = g_hon_a[ih],  b3 = g_hon_b[ih];

    int sum_a = a0 + a1 + a2 + a3;
    int min_drop = 99;
    if (b0 >= 0 && a0 - b0 < min_drop) min_drop = a0 - b0;
    if (b1 >= 0 && a1 - b1 < min_drop) min_drop = a1 - b1;
    if (b2 >= 0 && a2 - b2 < min_drop) min_drop = a2 - b2;
    if (b3 >= 0 && a3 - b3 < min_drop) min_drop = a3 - b3;

    int m_no = cap_melds_4 ? min_i(sum_a, 4) : sum_a;
    double best = (double)m_no;
    if (min_drop < 99) {
        int mp = sum_a - min_drop;
        if (cap_melds_4 && mp > 4) mp = 4;
        double with_p = (double)mp + pair_coef;
        if (with_p > best) best = with_p;
    }
    return best;
}

double fc_eval0(const int *counts, double pair_coef, int cap_melds_4) {
    if (!g_initialized) fc_init();
    return eval0_from_idxs(
        suit_idx(counts, 0), suit_idx(counts, 9),
        suit_idx(counts, 18), honor_idx(counts),
        pair_coef, cap_melds_4);
}

/* Optional 7-pairs contribution in eval0 scale (when 7p_coef > 0) */
static inline double eval0_with_7p(const int *counts, int i0, int i1, int i2, int ih,
                                   double pair_coef, int cap_melds_4, int include_7p) {
    double v = eval0_from_idxs(i0, i1, i2, ih, pair_coef, cap_melds_4);
    if (include_7p) {
        int pairs = 0;
        for (int t = 0; t < 34; t++) {
            if (counts[t] >= 2) pairs++;
        }
        /* Map 7 pairs to 4+pair_coef (=win), 6 pairs to 4.0, 5 pairs to 3.0, etc. */
        double v7 = 0.0;
        if (pairs >= 7) v7 = 4.0 + pair_coef;
        else if (pairs >= 4) v7 = (double)(pairs - 2);
        if (v7 > v) v = v7;
    }
    return v;
}

double fc_eval2(const int *counts, const int *used, double pair_coef,
                int cap_melds_4, int include_7p) {
    if (!g_initialized) fc_init();
    int c[34];
    int rem[34];
    int rem_sum = 0;
    for (int k = 0; k < 34; k++) {
        c[k] = counts[k];
        int r = 4 - (used ? used[k] : 0) - c[k];
        if (r < 0) r = 0;
        rem[k] = r;
        rem_sum += r;
    }
    int base_idx[4] = {
        suit_idx(c, 0), suit_idx(c, 9), suit_idx(c, 18), honor_idx(c)
    };
    if (rem_sum <= 0) {
        return eval0_with_7p(c, base_idx[0], base_idx[1], base_idx[2], base_idx[3],
                             pair_coef, cap_melds_4, include_7p);
    }

    static int tile_group[34];
    static int tile_delta[34];
    static int map_ready = 0;
    if (!map_ready) {
        for (int t = 0; t < 27; t++) {
            tile_group[t] = t / 9;
            tile_delta[t] = P5_9[t % 9];
        }
        for (int t = 27; t < 34; t++) {
            tile_group[t] = 3;
            tile_delta[t] = P5_7[t - 27];
        }
        map_ready = 1;
    }

    double total = 0.0;
    double inv_rem1 = 1.0 / (double)rem_sum;
    for (int k = 0; k < 34; k++) {
        int rk = rem[k];
        if (rk <= 0) continue;
        double pk = (double)rk * inv_rem1;
        c[k]++;
        int gk = tile_group[k];
        base_idx[gk] += tile_delta[k];

        int rem_sum2 = rem_sum - 1;
        if (rem_sum2 <= 0) {
            total += pk * eval0_with_7p(c, base_idx[0], base_idx[1], base_idx[2], base_idx[3],
                                        pair_coef, cap_melds_4, include_7p);
        } else {
            double inner = 0.0;
            double inv_rem2 = 1.0 / (double)rem_sum2;
            for (int j = 0; j < 34; j++) {
                int rj = rem[j] - (j == k ? 1 : 0);
                if (rj <= 0) continue;
                double pj = (double)rj * inv_rem2;
                c[j]++;
                int gj = tile_group[j];
                base_idx[gj] += tile_delta[j];
                inner += pj * eval0_with_7p(c, base_idx[0], base_idx[1], base_idx[2], base_idx[3],
                                            pair_coef, cap_melds_4, include_7p);
                base_idx[gj] -= tile_delta[j];
                c[j]--;
            }
            total += pk * inner;
        }
        base_idx[gk] -= tile_delta[k];
        c[k]--;
    }
    return total;
}

/* ---- 2. Exact is_win & exact shanten ---- */

static inline int is_win_idxs(const int *c, int i0, int i1, int i2, int ih,
                              int n_melds, int allow_7p) {
    /* Merge 4 win bitmasks: bit g*2+p */
    uint16_t wm[4] = {
        g_suit_win[i0], g_suit_win[i1], g_suit_win[i2], g_hon_win[ih]
    };
    unsigned a0 = 1u, a1 = 0u; /* bit g = reachable (g, p=0) / (g, p=1) */
    for (int s = 0; s < 4; s++) {
        uint16_t m = wm[s];
        unsigned b0 = 0u, b1 = 0u;
        for (int g = 0; g < 5; g++) {
            if (m & (1u << (2 * g)))     b0 |= (1u << g);
            if (m & (1u << (2 * g + 1))) b1 |= (1u << g);
        }
        unsigned n0 = 0u, n1 = 0u;
        for (int g = 0; g < 5; g++) {
            if (a0 & (1u << g)) {
                n0 |= (b0 << g);
                n1 |= (b1 << g);
            }
            if (a1 & (1u << g)) {
                n1 |= (b0 << g);
            }
        }
        a0 = n0 & 0x1Fu;
        a1 = n1 & 0x1Fu;
    }
    int need = 4 - n_melds;
    if (need >= 0 && need <= 4 && ((a1 >> need) & 1u)) return 1;

    if (allow_7p && n_melds == 0) {
        int pairs = 0, total = 0;
        for (int t = 0; t < 34; t++) {
            total += c[t];
            if (c[t] == 2) pairs++;
            else if (c[t] != 0) return 0;
        }
        if (total == 14 && pairs == 7) return 1;
    }
    return 0;
}

int fc_is_win(const int *counts, int n_melds, int allow_7p) {
    if (!g_initialized) fc_init();
    return is_win_idxs(counts,
                       suit_idx(counts, 0), suit_idx(counts, 9),
                       suit_idx(counts, 18), honor_idx(counts),
                       n_melds, allow_7p);
}

static inline int shanten_general_idxs(int i0, int i1, int i2, int ih, int n_melds) {
    const int8_t *s0[4] = {
        g_suit_s0 + i0 * 5, g_suit_s0 + i1 * 5, g_suit_s0 + i2 * 5, g_hon_s0 + ih * 5
    };
    const int8_t *s1[4] = {
        g_suit_s1 + i0 * 5, g_suit_s1 + i1 * 5, g_suit_s1 + i2 * 5, g_hon_s1 + ih * 5
    };

    int8_t d0[5], d1[5];
    for (int g = 0; g < 5; g++) {
        d0[g] = s0[0][g];
        d1[g] = s1[0][g];
    }

    int max_g = 4 - n_melds;
    if (max_g < 0) max_g = 0;

    for (int grp = 1; grp < 4; grp++) {
        int8_t n0[5] = {-1, -1, -1, -1, -1};
        int8_t n1[5] = {-1, -1, -1, -1, -1};
        const int8_t *b0 = s0[grp];
        const int8_t *b1 = s1[grp];
        for (int g1 = 0; g1 <= max_g; g1++) {
            int a0v = d0[g1];
            int a1v = d1[g1];
            if (a0v < 0 && a1v < 0) continue;
            for (int g2 = 0; g1 + g2 <= max_g; g2++) {
                int gg = g1 + g2;
                int b0v = b0[g2];
                int b1v = b1[g2];
                if (a0v >= 0) {
                    if (b0v >= 0 && a0v + b0v > n0[gg]) n0[gg] = (int8_t)(a0v + b0v);
                    if (b1v >= 0 && a0v + b1v > n1[gg]) n1[gg] = (int8_t)(a0v + b1v);
                }
                if (a1v >= 0) {
                    if (b0v >= 0 && a1v + b0v > n1[gg]) n1[gg] = (int8_t)(a1v + b0v);
                    if (b1v >= 0 && a1v + b1v > n1[gg]) n1[gg] = (int8_t)(a1v + b1v);
                }
            }
        }
        for (int g = 0; g <= max_g; g++) {
            d0[g] = n0[g];
            d1[g] = n1[g];
        }
    }

    int best = 99;
    for (int g = 0; g <= max_g; g++) {
        int G = g + n_melds;
        int miss = 4 - G;
        if (d0[g] >= 0) {
            int sh = 8 - 2 * G - min_i(d0[g], miss);
            if (sh < best) best = sh;
        }
        if (d1[g] >= 0) {
            /* Reserve 1 pair as head; remaining (d1[g] - 1) blocks fill up to miss slots */
            int sh = 7 - 2 * G - min_i(d1[g] - 1, miss);
            if (sh < best) best = sh;
        }
    }
    return best;
}

static inline int shanten_7p_counts(const int *c, int n_melds) {
    if (n_melds > 0) return 99;
    int pairs = 0, kinds = 0;
    for (int t = 0; t < 34; t++) {
        if (c[t] > 0) {
            kinds++;
            if (c[t] >= 2) pairs++;
        }
    }
    int sh = 6 - pairs;
    if (kinds < 7) sh += (7 - kinds);
    return sh;
}

int fc_shanten_general(const int *counts, int n_melds) {
    if (!g_initialized) fc_init();
    return shanten_general_idxs(
        suit_idx(counts, 0), suit_idx(counts, 9),
        suit_idx(counts, 18), honor_idx(counts), n_melds);
}

int fc_shanten_7p(const int *counts, int n_melds) {
    return shanten_7p_counts(counts, n_melds);
}

int fc_shanten(const int *counts, int n_melds, int allow_7p) {
    if (!g_initialized) fc_init();
    int sg = shanten_general_idxs(
        suit_idx(counts, 0), suit_idx(counts, 9),
        suit_idx(counts, 18), honor_idx(counts), n_melds);
    if (!allow_7p || n_melds > 0) return sg;
    int s7 = shanten_7p_counts(counts, n_melds);
    return sg < s7 ? sg : s7;
}

/* Shanten for 碰碰胡 (Toitoi) */
int fc_shanten_toitoi(const int *counts, int n_melds) {
    int trips = 0, pairs = 0;
    for (int t = 0; t < 34; t++) {
        if (counts[t] >= 3) trips++;
        else if (counts[t] == 2) pairs++;
    }
    int G = n_melds + trips;
    if (G > 4) G = 4;
    int miss = 4 - G;
    if (pairs > 0) {
        return 7 - 2 * G - min_i(pairs - 1, miss);
    }
    return 8 - 2 * G;
}

/* ---- 3. Fast True-Discard-After-Draw Survival-Win-Rate DP ---- */

/* Tile ron-supply multiplier: opponents discard honors & terminals more often than 4-6. */
static double tile_ron_supply(int t, int seen_count) {
    double base;
    if (t >= 27) {
        base = 1.75; /* honors */
    } else {
        int r = t % 9; /* 0..8 -> 1..9 */
        if (r == 0 || r == 8) base = 1.45;      /* 1, 9 */
        else if (r == 1 || r == 7) base = 1.12; /* 2, 8 */
        else if (r == 2 || r == 6) base = 0.94; /* 3, 7 */
        else base = 0.78;                        /* 4, 5, 6 */
    }
    /* Already-seen tiles are slightly more likely to be discarded safely by others */
    if (seen_count >= 1) base *= 1.15;
    if (seen_count >= 2) base *= 1.10;
    return base;
}

typedef struct {
    double gamma;          /* per-round survival probability (e.g. 0.88) */
    double ron_mult;       /* effective opponent ron supply multiplier (0 = tsumo-only, ~1.2..2.2 realistic) */
    double used_alpha;     /* blending toward empty-context for shanten>=1 (0.0 = strict used, 1.0 = ignore used) */
    int    allow_7p;       /* 1 = include seven pairs */
    double pair_peng_bonus;/* small bonus per extra pair at 1-2 shanten when peng is enabled */
    double v_tenpai_avg;   /* expected value upon reaching 0-shanten (used in leaf chain for s>=2) */
    double u_avg_step;     /* average effective ukeire per step in tail absorption chain */
    int    expand_improve; /* 1 = also expand shape-improving draws at s==0/1 */
} DPParams;

static inline double ipow_d(double base, int exp_n) {
    double res = 1.0;
    int e = exp_n > 0 ? exp_n : 1;
    while (e > 0) {
        if (e & 1) res *= base;
        base *= base;
        e >>= 1;
    }
    return res;
}

static inline double survival_hit_prob(double p_round, double gamma, int rounds) {
    if (p_round <= 0.0) return 0.0;
    if (p_round >= 1.0) return 1.0;
    double q = 1.0 - p_round;
    double denom = p_round + q * (1.0 - gamma);
    double steady = p_round / denom;
    double decay = ipow_d(gamma * q, rounds > 0 ? rounds : 1);
    return steady * (1.0 - decay);
}

/* Compute 0-ply calibrated win probability V_0(H13) for a 13-tile hand.
 * rem_real[t] = exact remaining unseen copies (4 - hand - used).
 * rem_eff[t]  = blended remaining for shanten>=1.
 * seen[t]     = used[t] (for ron supply heuristic).
 */
static double leaf_value_13(int *c, int i0, int i1, int i2, int ih,
                            const int *rem_real, const double *rem_eff, const int *seen,
                            double rem_sum_real, double rem_sum_eff,
                            int n_melds, int rounds, const DPParams *P,
                            int *out_sh) {
    int sg = shanten_general_idxs(i0, i1, i2, ih, n_melds);
    int s7 = P->allow_7p ? shanten_7p_counts(c, n_melds) : 99;
    int sh = sg < s7 ? sg : s7;
    if (out_sh) *out_sh = sh;

    if (rem_sum_real <= 0.0) return 0.0;

    static const int tg[34] = {
        0,0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3
    };
    static const int td[34] = {
        1,5,25,125,625,3125,15625,78125,390625,
        1,5,25,125,625,3125,15625,78125,390625,
        1,5,25,125,625,3125,15625,78125,390625,
        1,5,25,125,625,3125,15625
    };

    int idxs[4] = {i0, i1, i2, ih};

    if (sh == 0) {
        /* Exact wait enumeration with real remaining + opponent ron supply */
        double wait_draw = 0.0;
        double wait_ron  = 0.0;
        for (int t = 0; t < 34; t++) {
            int r = rem_real[t];
            if (r <= 0 || c[t] >= 4) continue;
            c[t]++;
            idxs[tg[t]] += td[t];
            int w = is_win_idxs(c, idxs[0], idxs[1], idxs[2], idxs[3], n_melds, P->allow_7p);
            idxs[tg[t]] -= td[t];
            c[t]--;
            if (w) {
                wait_draw += (double)r;
                if (P->ron_mult > 0.0) {
                    wait_ron += (double)r * tile_ron_supply(t, seen ? seen[t] : 0);
                }
            }
        }
        if (wait_draw <= 0.0) return 0.0; /* dead wait = 0! */
        double p_draw = wait_draw / rem_sum_real;
        double p_ron  = (P->ron_mult * wait_ron) / rem_sum_real;
        double p_round = 1.0 - (1.0 - (p_draw < 1.0 ? p_draw : 1.0)) * exp(-p_ron);
        return survival_hit_prob(p_round, P->gamma, rounds);
    }

    /* sh >= 1: compute exact ukeire (general + 7p unified!) */
    double u_gen = 0.0;
    double u_7p  = 0.0;
    double u_any = 0.0;
    int pairs_for_peng = 0;
    if (P->pair_peng_bonus > 0.0) {
        for (int t = 0; t < 34; t++) {
            if (c[t] == 2 && rem_real[t] > 0) pairs_for_peng++;
        }
    }

    for (int t = 0; t < 34; t++) {
        double re = rem_eff[t];
        if (re <= 0.0 || c[t] >= 4) continue;
        c[t]++;
        idxs[tg[t]] += td[t];
        int adv_g = (shanten_general_idxs(idxs[0], idxs[1], idxs[2], idxs[3], n_melds) < sh);
        int adv_7 = (P->allow_7p && n_melds == 0 && shanten_7p_counts(c, 0) < sh);
        idxs[tg[t]] -= td[t];
        c[t]--;
        if (adv_g) u_gen += re;
        if (adv_7) u_7p  += re;
        if (adv_g || adv_7) u_any += re;
    }

    if (u_any <= 0.0) return 0.0;

    /* If peng is enabled, having >=2 pairs lets opponents' discards advance shanten too! */
    double u_eff = u_any;
    if (P->pair_peng_bonus > 0.0 && pairs_for_peng >= 2 && sh <= 2) {
        u_eff += P->pair_peng_bonus * (double)(pairs_for_peng - 1);
    }

    double p_step = u_eff / (rem_sum_eff > 1.0 ? rem_sum_eff : 1.0);
    if (p_step > 0.95) p_step = 0.95;

    /* Discounted hitting prob for current step s -> s-1 */
    double hit_cur = survival_hit_prob(p_step, P->gamma, rounds);

    /* Remaining (sh - 1) steps to tenpai + expected tenpai win value.
     * Calibrate v_tenpai_avg automatically to the (gamma, ron_mult, rounds) scale
     * so 1-shanten NEVER falsely dominates a healthy 0-shanten wait! */
    double v_tp_ref = P->v_tenpai_avg;
    if (v_tp_ref <= 0.0) {
        double p_draw_ref = 4.0 / (rem_sum_real > 20.0 ? rem_sum_real : 20.0);
        double p_ron_ref  = (P->ron_mult * 4.0) / (rem_sum_real > 20.0 ? rem_sum_real : 20.0);
        double p_ref = 1.0 - (1.0 - p_draw_ref) * exp(-p_ron_ref);
        v_tp_ref = survival_hit_prob(p_ref, P->gamma, rounds > 1 ? rounds - 1 : 1) * 0.85;
    }
    double tail = v_tp_ref;
    if (sh > 1) {
        double p_tail = P->u_avg_step / (rem_sum_eff > 20.0 ? rem_sum_eff : 20.0);
        if (p_tail > 0.70) p_tail = 0.70;
        double hit_tail = p_tail / (p_tail + (1.0 - p_tail) * (1.0 - P->gamma));
        for (int step = 1; step < sh; step++) {
            tail *= hit_tail;
        }
    }
    /* Slight synergy bonus when BOTH general and 7-pairs are live at same shanten */
    double synergy = (u_gen > 0.0 && u_7p > 0.0 && sg == s7) ? 1.03 : 1.0;
    return hit_cur * tail * synergy;
}

/* True 1-ply discard-after-draw Bellman value for a 13-tile candidate hand.
 * Captures:
 *   - Immediate win on next draw (value = 1.0)
 *   - Immediate opponent ron hazard when tenpai (sh == 0)
 *   - Exact best discard after every advancing draw k (and optionally shape-improving draws)
 *   - Zero 15-tile hallucination, zero 5-meld hallucination, full 7-pairs & used awareness!
 */
double fc_dp_eval13(const int *counts13, const int *used, int n_melds,
                    int wall_rem,
                    double gamma, double ron_mult, double used_alpha,
                    int allow_7p, double pair_peng_bonus,
                    double v_tenpai_avg, double u_avg_step,
                    int expand_improve) {
    if (!g_initialized) fc_init();

    DPParams P;
    P.gamma           = gamma;
    P.ron_mult        = ron_mult;
    P.used_alpha      = used_alpha;
    P.allow_7p        = allow_7p;
    P.pair_peng_bonus = pair_peng_bonus;
    P.v_tenpai_avg    = v_tenpai_avg;
    P.u_avg_step      = u_avg_step;
    P.expand_improve  = expand_improve;

    int c[34];
    int rem_real[34];
    double rem_eff[34];
    double rem_sum_real = 0.0;
    double rem_sum_eff  = 0.0;

    for (int t = 0; t < 34; t++) {
        c[t] = counts13[t];
        int rr = 4 - (used ? used[t] : 0) - c[t];
        if (rr < 0) rr = 0;
        int r0 = 4 - c[t];
        if (r0 < 0) r0 = 0;
        rem_real[t] = rr;
        rem_eff[t]  = (1.0 - used_alpha) * (double)rr + used_alpha * (double)r0;
        rem_sum_real += (double)rr;
        rem_sum_eff  += rem_eff[t];
    }

    int rounds = wall_rem / 4;
    if (rounds < 1) rounds = 1;

    int idxs[4] = {
        suit_idx(c, 0), suit_idx(c, 9), suit_idx(c, 18), honor_idx(c)
    };

    int sh0 = 99;
    double base_v = leaf_value_13(c, idxs[0], idxs[1], idxs[2], idxs[3],
                                  rem_real, rem_eff, used,
                                  rem_sum_real, rem_sum_eff,
                                  n_melds, rounds, &P, &sh0);
    if (rem_sum_real <= 0.0 || wall_rem <= 0) return base_v;

    /* For sh >= 4 (very far hands), 0-ply ukeire leaf is already accurate & ultra-fast */
    if (sh0 >= 4) return base_v;

    static const int tg[34] = {
        0,0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3
    };
    static const int td[34] = {
        1,5,25,125,625,3125,15625,78125,390625,
        1,5,25,125,625,3125,15625,78125,390625,
        1,5,25,125,625,3125,15625,78125,390625,
        1,5,25,125,625,3125,15625
    };

    /* Compute 1-round opponent ron probability BEFORE our next draw (if tenpai now) */
    double p_ron_now = 0.0;
    if (sh0 == 0 && ron_mult > 0.0) {
        double wr = 0.0;
        for (int t = 0; t < 34; t++) {
            int r = rem_real[t];
            if (r <= 0 || c[t] >= 4) continue;
            c[t]++;
            idxs[tg[t]] += td[t];
            int w = is_win_idxs(c, idxs[0], idxs[1], idxs[2], idxs[3], n_melds, allow_7p);
            idxs[tg[t]] -= td[t];
            c[t]--;
            if (w) wr += (double)r * tile_ron_supply(t, used ? used[t] : 0);
        }
        p_ron_now = 1.0 - exp(-(ron_mult * wr) / rem_sum_real);
    }

    /* Precompute which tiles are "near" current hand (within +-2 in same suit, or already held)
     * so we only expand shape-improving draws when expand_improve == 1. */
    int near_hand[34];
    if (expand_improve) {
        memset(near_hand, 0, sizeof(near_hand));
        for (int t = 0; t < 34; t++) {
            if (c[t] <= 0) continue;
            near_hand[t] = 1;
            if (t < 27) {
                int r = t % 9;
                if (r >= 1) near_hand[t - 1] = 1;
                if (r >= 2) near_hand[t - 2] = 1;
                if (r <= 7) near_hand[t + 1] = 1;
                if (r <= 6) near_hand[t + 2] = 1;
            }
        }
    }

    /* Bellman 1-ply expectation over next draw k */
    double ev_after_draw = 0.0;
    int next_rounds = rounds > 1 ? rounds - 1 : 1;

    /* Probability distribution for next draw: use rem_real for sh0==0, rem_eff for sh0>=1 */
    double denom_draw = (sh0 == 0) ? rem_sum_real : rem_sum_eff;
    if (denom_draw <= 0.0) return base_v;
    double inv_denom = 1.0 / denom_draw;

    for (int k = 0; k < 34; k++) {
        double wk = (sh0 == 0) ? (double)rem_real[k] : rem_eff[k];
        if (wk <= 0.0 || c[k] >= 4) continue;
        double pk = wk * inv_denom;

        c[k]++;
        idxs[tg[k]] += td[k];

        /* Immediate tsumo win! */
        if (sh0 == 0 && is_win_idxs(c, idxs[0], idxs[1], idxs[2], idxs[3], n_melds, allow_7p)) {
            ev_after_draw += pk * 1.0;
            idxs[tg[k]] -= td[k];
            c[k]--;
            continue;
        }

        int sg14 = shanten_general_idxs(idxs[0], idxs[1], idxs[2], idxs[3], n_melds);
        int s714 = allow_7p ? shanten_7p_counts(c, n_melds) : 99;
        int sh14 = sg14 < s714 ? sg14 : s714;

        int should_expand = (sh14 < sh0) || (expand_improve && sh0 <= 1 && near_hand[k]);
        if (!should_expand) {
            /* Useless draw -> discard k immediately -> keep base_v */
            ev_after_draw += pk * base_v;
        } else {
            /* Adjust remaining counts for having drawn k */
            int old_rr = rem_real[k];
            double old_re = rem_eff[k];
            if (rem_real[k] > 0) rem_real[k]--;
            double new_re = rem_eff[k] - 1.0;
            if (new_re < 0.0) new_re = 0.0;
            rem_eff[k] = new_re;
            double rs_real = rem_sum_real - (old_rr > 0 ? 1.0 : 0.0);
            double rs_eff  = rem_sum_eff  - (old_re - new_re);

            /* Baseline option: tsumogiri (discard k) */
            double best_v = base_v;
            int target_sh = sh14;

            for (int x = 0; x < 34; x++) {
                if (c[x] <= 0 || x == k) continue;
                c[x]--;
                idxs[tg[x]] -= td[x];

                /* Fast pre-filter: only evaluate discards that maintain target_sh */
                int sgx = shanten_general_idxs(idxs[0], idxs[1], idxs[2], idxs[3], n_melds);
                int s7x = allow_7p ? shanten_7p_counts(c, n_melds) : 99;
                int shx = sgx < s7x ? sgx : s7x;
                if (shx <= target_sh) {
                    /* Note: x is discarded, so it doesn't return to wall; rem_real[x] unchanged */
                    double vx = leaf_value_13(c, idxs[0], idxs[1], idxs[2], idxs[3],
                                              rem_real, rem_eff, used,
                                              rs_real, rs_eff,
                                              n_melds, next_rounds, &P, NULL);
                    if (vx > best_v) best_v = vx;
                }

                idxs[tg[x]] += td[x];
                c[x]++;
            }

            rem_real[k] = old_rr;
            rem_eff[k]  = old_re;
            ev_after_draw += pk * best_v;
        }

        idxs[tg[k]] -= td[k];
        c[k]--;
    }

    /* Combine immediate ron (if tenpai) + surviving 1 round to draw k */
    double val = p_ron_now + (1.0 - p_ron_now) * gamma * ev_after_draw;
    return val;
}

/* Batch evaluate all unique legal discards of a 14-tile (or 14-3*n_melds) hand.
 * Writes score for each tile t in 0..33 (-1.0 if counts14[t] == 0).
 */
void fc_dp_score_discards(const int *counts14, const int *used, int n_melds,
                          int wall_rem,
                          double gamma, double ron_mult, double used_alpha,
                          int allow_7p, double pair_peng_bonus,
                          double v_tenpai_avg, double u_avg_step,
                          int expand_improve,
                          double *out_scores) {
    if (!g_initialized) fc_init();
    int c[34];
    int u[34];
    for (int t = 0; t < 34; t++) {
        c[t] = counts14[t];
        u[t] = used ? used[t] : 0;
        out_scores[t] = -1.0;
    }
    /* Precompute min shanten across discards to skip clearly dominated (+2 shanten) expansions */
    int min_sh = 99;
    int disc_sh[34];
    for (int d = 0; d < 34; d++) {
        if (c[d] <= 0) { disc_sh[d] = 99; continue; }
        c[d]--;
        int sg = shanten_general_idxs(suit_idx(c, 0), suit_idx(c, 9), suit_idx(c, 18), honor_idx(c), n_melds);
        int s7 = (allow_7p && n_melds == 0) ? shanten_7p_counts(c, 0) : 99;
        int sh = sg < s7 ? sg : s7;
        disc_sh[d] = sh;
        if (sh < min_sh) min_sh = sh;
        c[d]++;
    }

    for (int d = 0; d < 34; d++) {
        if (c[d] <= 0) continue;
        c[d]--;
        u[d]++; /* Deduct self-discard d from remaining wall! */
        if (disc_sh[d] > min_sh + 1) {
            /* Strictly dominated discard: skip 1-ply expansion */
            out_scores[d] = 0.0;
        } else {
            out_scores[d] = fc_dp_eval13(c, u, n_melds, wall_rem,
                                         gamma, ron_mult, used_alpha,
                                         allow_7p, pair_peng_bonus,
                                         v_tenpai_avg, u_avg_step,
                                         expand_improve && (disc_sh[d] == min_sh));
        }
        u[d]--;
        c[d]++;
    }
}

/* Batch eval2 discard scoring (for blazing-fast Baseline & clean ablations). */
void fc_eval2_score_discards(const int *counts14, const int *used,
                             double pair_coef, int cap_melds_4,
                             int include_7p, int deduct_self_discard,
                             double *out_scores) {
    if (!g_initialized) fc_init();
    int c[34];
    int u[34];
    for (int t = 0; t < 34; t++) {
        c[t] = counts14[t];
        u[t] = used ? used[t] : 0;
        out_scores[t] = -1.0;
    }
    for (int d = 0; d < 34; d++) {
        if (c[d] <= 0) continue;
        c[d]--;
        if (deduct_self_discard) u[d]++;
        out_scores[d] = fc_eval2(c, u, pair_coef, cap_melds_4, include_7p);
        if (deduct_self_discard) u[d]--;
        c[d]++;
    }
}

/* ---- 4. Eval2Plus: Ultra-fast (~0.2ms) upgraded eval2 ----
 * Same O(34*34) complexity as eval2, fixing all structural blind spots:
 *   - Supports n_melds in 0..4 natively
 *   - Caps melds at 4 (eliminates 5-meld = winning hand hallucination)
 *   - Exact 7-pairs integration (when n_melds == 0)
 *   - Exact visible-tile `used` + self-discard deduction
 *   - Explicit 1st-draw win value (win1_val > 2nd-draw win) + opponent ron-supply
 *     weighting so immediate wins & high-ron-rate waits dominate 2-draw progress!
 */
static inline double eval0_melds(const int *c, int i0, int i1, int i2, int ih,
                                 int n_melds, double pair_coef, int allow_7p) {
    int a0 = g_suit_a[i0], b0 = g_suit_b[i0];
    int a1 = g_suit_a[i1], b1 = g_suit_b[i1];
    int a2 = g_suit_a[i2], b2 = g_suit_b[i2];
    int a3 = g_hon_a[ih],  b3 = g_hon_b[ih];

    int sum_a = a0 + a1 + a2 + a3 + n_melds;
    int min_drop = 99;
    if (b0 >= 0 && a0 - b0 < min_drop) min_drop = a0 - b0;
    if (b1 >= 0 && a1 - b1 < min_drop) min_drop = a1 - b1;
    if (b2 >= 0 && a2 - b2 < min_drop) min_drop = a2 - b2;
    if (b3 >= 0 && a3 - b3 < min_drop) min_drop = a3 - b3;

    double best = (double)min_i(sum_a, 4);
    if (min_drop < 99) {
        int mp = min_i(sum_a - min_drop, 4);
        double wp = (double)mp + pair_coef;
        if (wp > best) best = wp;
    }
    if (allow_7p && n_melds == 0) {
        int pairs = 0;
        for (int t = 0; t < 34; t++) {
            if (c[t] >= 2) pairs++;
        }
        double v7 = 0.0;
        if (pairs >= 7) v7 = 4.0 + pair_coef;
        else if (pairs >= 4) v7 = (double)(pairs - 2);
        if (v7 > best) best = v7;
    }
    return best;
}

double fc_eval2_plus(const int *counts13, const int *used, int n_melds,
                     double pair_coef, int allow_7p,
                     double win1_bonus, double ron_bonus) {
    if (!g_initialized) fc_init();

    static const int tg[34] = {
        0,0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3
    };
    static const int td[34] = {
        1,5,25,125,625,3125,15625,78125,390625,
        1,5,25,125,625,3125,15625,78125,390625,
        1,5,25,125,625,3125,15625,78125,390625,
        1,5,25,125,625,3125,15625
    };

    int c[34];
    int rem[34];
    int rem_sum = 0;
    for (int k = 0; k < 34; k++) {
        c[k] = counts13[k];
        int r = 4 - (used ? used[k] : 0) - c[k];
        if (r < 0) r = 0;
        rem[k] = r;
        rem_sum += r;
    }
    int idxs[4] = {
        suit_idx(c, 0), suit_idx(c, 9), suit_idx(c, 18), honor_idx(c)
    };
    if (rem_sum <= 0) {
        return eval0_melds(c, idxs[0], idxs[1], idxs[2], idxs[3], n_melds, pair_coef, allow_7p);
    }

    int is_tenpai = (shanten_general_idxs(idxs[0], idxs[1], idxs[2], idxs[3], n_melds) == 0)
                 || (allow_7p && n_melds == 0 && shanten_7p_counts(c, 0) == 0);

    double total = 0.0;
    double inv_rem1 = 1.0 / (double)rem_sum;
    double win_base = 4.0 + pair_coef + win1_bonus;

    for (int k = 0; k < 34; k++) {
        int rk = rem[k];
        if (rk <= 0 || c[k] >= 4) continue;
        double pk = (double)rk * inv_rem1;
        c[k]++;
        idxs[tg[k]] += td[k];

        if (is_tenpai && is_win_idxs(c, idxs[0], idxs[1], idxs[2], idxs[3], n_melds, allow_7p)) {
            /* Immediate 1st-draw win (plus opponent ron-supply value!) */
            double sup = ron_bonus > 0.0 ? ron_bonus * tile_ron_supply(k, used ? used[k] : 0) : 0.0;
            total += pk * (win_base + sup);
            idxs[tg[k]] -= td[k];
            c[k]--;
            continue;
        }

        int rem_sum2 = rem_sum - 1;
        if (rem_sum2 <= 0) {
            total += pk * eval0_melds(c, idxs[0], idxs[1], idxs[2], idxs[3],
                                      n_melds, pair_coef, allow_7p);
        } else {
            double inner = 0.0;
            double inv_rem2 = 1.0 / (double)rem_sum2;
            for (int j = 0; j < 34; j++) {
                int rj = rem[j] - (j == k ? 1 : 0);
                if (rj <= 0 || c[j] >= 4) continue;
                double pj = (double)rj * inv_rem2;
                c[j]++;
                idxs[tg[j]] += td[j];
                inner += pj * eval0_melds(c, idxs[0], idxs[1], idxs[2], idxs[3],
                                          n_melds, pair_coef, allow_7p);
                idxs[tg[j]] -= td[j];
                c[j]--;
            }
            total += pk * inner;
        }

        idxs[tg[k]] -= td[k];
        c[k]--;
    }
    return total;
}

void fc_eval2_plus_score_discards(const int *counts14, const int *used, int n_melds,
                                  double pair_coef, int allow_7p,
                                  double win1_bonus, double ron_bonus,
                                  double *out_scores) {
    if (!g_initialized) fc_init();
    int c[34];
    int u[34];
    for (int t = 0; t < 34; t++) {
        c[t] = counts14[t];
        u[t] = used ? used[t] : 0;
        out_scores[t] = -1.0;
    }
    for (int d = 0; d < 34; d++) {
        if (c[d] <= 0) continue;
        c[d]--;
        u[d]++;
        out_scores[d] = fc_eval2_plus(c, u, n_melds, pair_coef, allow_7p, win1_bonus, ron_bonus);
        u[d]--;
        c[d]++;
    }
}

/* ============================================================================
 * 5. v2 Zero-Sum Rule-Aware Core (136-tile & 108-tile, Yaku Multipliers, DP)
 * ============================================================================ */

static const int V2_TG[34] = {
    0,0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3
};
static const int V2_TD[34] = {
    1,5,25,125,625,3125,15625,78125,390625,
    1,5,25,125,625,3125,15625,78125,390625,
    1,5,25,125,625,3125,15625,78125,390625,
    1,5,25,125,625,3125,15625
};

typedef struct {
    int    n_tiles;              /* 34 for standard_136, 27 for no_honors_108 / datong_108 */
    int    wall_rem;             /* remaining drawable wall tiles */
    int    opp_hidden_ankans;    /* total hidden opponent ankans */
    int    allow_7p;             /* 1 = allow seven pairs */
    int    strict_7p;            /* 1 = strict 7 distinct pairs; 0 = allow 4-of-a-kind */
    int    forbid_false_tenpai;  /* 1 = forbid wait t if counts13[t] + own_meld_counts[t] >= 4 */
    int    mandatory_tenpai;     /* 1 = Option A (jinbei_v2); 0 = Option B (riichi_lite) */
    int    yibaosan_enabled;     /* 1 = unlocked dealer pays 3*F to locked winner */
    int    allow_peng;           /* 1 = opponent discards can complete triplets */
    int    has_chi;              /* 1 = player has a chi meld (disables Toitoi) */
    int    base_win_unit;        /* U (default 1) */
    int    mult_7p;              /* yaku_seven_pairs_mult (default 2) */
    int    mult_toitoi;          /* yaku_toitoi_mult (default 2) */
    int    mult_qingyise;        /* yaku_qingyise_mult (default 2) */
    int    mult_tenpai;          /* tenpai_win_mult (Option A=1, Option B=2) */
    int    max_mult;             /* max_multiplier (<=0 means uncapped) */
    int    assume_locked;        /* 1 = evaluate tenpai assuming locked; 0 = damaten */
    int    enable_yaku_branches; /* 1 = evaluate 7p/Toitoi/Chinitsu branches; 0 = general only */
    int    expand_improve;       /* -1 = 0-ply leaf; 0 = adv draws; 1 = +near_hand at sh<=1 */
    double gamma;                /* per-round survival probability (e.g. 0.88) */
    double ron_mult_unl;         /* total effective ron supply mult from unlocked opponents */
    double ron_mult_lck;         /* total effective ron supply mult from locked opponents */
    double used_alpha;           /* blend toward empty-context for sh>=1 (0.0 = strict used) */
    double pair_peng_bonus;      /* extra ukeire per live pair at sh<=2 when allow_peng */
    double toitoi_peng_mult;     /* opp peng supply mult for Toitoi pairs when allow_peng */
    double u_avg_step;           /* average effective ukeire per step in tail chain */
    double branch_opt_beta;      /* anti-double-counting option-value beta */
    double ankan_ev_val;         /* direct ankan score EV (e.g. 3*ankan_score_each if allow_ankan else 0) */
    double daiminkan_ev_val;     /* direct daiminkan score EV (e.g. daiminkan_score if allow_daiminkan else 0) */
} V2Params;

typedef struct {
    int    has_legal_wait;       /* 1 if >=1 legal wait exists (even if live_copies == 0) */
    int    n_wait_types;         /* distinct legal wait tile types */
    int    live_copies;          /* sum of rem_real[t] over legal waits */
    int    min_mult;             /* min F_base(t) over legal waits (0 if none) */
    int    max_mult;             /* max F_base(t) over legal waits (0 if none) */
    double ron_supply_sum;       /* sum of rem_real[t] * tile_ron_supply(t, used[t]) */
    double weighted_mult_draw;   /* rem_real-weighted avg F_base(t), 0 if live_copies == 0 */
    double weighted_mult_ron;    /* ron_supply-weighted avg F_base(t), 0 if ron_supply_sum == 0 */
    int    wait_mult[34];        /* F_base(t) for each legal wait t (0 otherwise) */
} V2WaitInfo;

static inline int clamp_ntiles(int n_tiles) {
    if (n_tiles < 1) return 1;
    if (n_tiles > 34) return 34;
    return n_tiles;
}

static inline int cap_mult_i(int mult, int max_mult) {
    if (max_mult > 0 && mult > max_mult) return max_mult;
    return mult;
}

/* Fast general shanten using only suit `suit` (g_suit_s0 / g_suit_s1) */
static inline int shanten_general_suit_only(int isuit, int n_melds) {
    const int8_t *s0 = g_suit_s0 + isuit * 5;
    const int8_t *s1 = g_suit_s1 + isuit * 5;
    int max_g = 4 - n_melds;
    if (max_g < 0) max_g = 0;
    int best = 99;
    for (int g = 0; g <= max_g; g++) {
        int G = g + n_melds;
        int miss = 4 - G;
        if (s0[g] >= 0) {
            int sh = 8 - 2 * G - min_i(s0[g], miss);
            if (sh < best) best = sh;
        }
        if (s1[g] >= 0) {
            int sh = 7 - 2 * G - min_i(s1[g] - 1, miss);
            if (sh < best) best = sh;
        }
    }
    return best;
}

/* Strict or non-strict 7-pairs shanten restricted to 0..n_tiles-1 */
static inline int shanten_7p_v2(const int *c, int n_melds, int strict_7p, int n_tiles) {
    if (n_melds > 0) return 99;
    if (strict_7p) {
        int pairs = 0, kinds = 0;
        for (int t = 0; t < n_tiles; t++) {
            if (c[t] > 0) {
                kinds++;
                if (c[t] >= 2) pairs++;
            }
        }
        int sh = 6 - pairs;
        if (kinds < 7) sh += (7 - kinds);
        return sh;
    } else {
        int pairs = 0;
        for (int t = 0; t < n_tiles; t++) {
            pairs += c[t] / 2;
        }
        return 6 - pairs;
    }
}

/* Exact Chinitsu shanten for suit in 0..2 (checks own_meld_suits_mask). */
int fc_shanten_chinitsu(const int *counts, int n_melds, int own_meld_suits_mask,
                        int suit, int allow_7p) {
    if (!g_initialized) fc_init();
    if (suit < 0 || suit > 2) return 99;
    if ((own_meld_suits_mask & ~(1 << suit)) != 0) return 99;
    if (n_melds < 0 || n_melds > 4) return 99;

    int off = suit * 9;
    int k_s = 0;
    for (int j = 0; j < 9; j++) k_s += counts[off + j];

    int isuit = suit_idx(counts, off);
    int sg_only = shanten_general_suit_only(isuit, n_melds);
    int need_tiles = 3 * (4 - n_melds) + 1;
    int min_swaps = need_tiles - k_s;
    int sh_gen = sg_only > min_swaps ? sg_only : min_swaps;

    if (allow_7p && n_melds == 0) {
        int pairs_s = 0, kinds_s = 0;
        for (int j = 0; j < 9; j++) {
            int cj = counts[off + j];
            if (cj > 0) {
                kinds_s++;
                if (cj >= 2) pairs_s++;
            }
        }
        int sh_7p_s = (6 - pairs_s) + (kinds_s < 7 ? (7 - kinds_s) : 0);
        if (sh_7p_s < sh_gen) return sh_7p_s;
    }
    return sh_gen;
}

/* Exact Toitoi shanten fixing the 4-copy false-tenpai bug. */
static inline int toitoi_shanten_from_stats(int trips, int pairs, int useful, int n_melds) {
    int G = n_melds + trips;
    if (G > 4) G = 4;
    int miss = 4 - G;
    int sh_struct = (pairs > 0) ? (7 - 2 * G - min_i(pairs - 1, miss)) : (8 - 2 * G);
    int min_need = (3 * (4 - n_melds) + 1) - useful;
    return sh_struct > min_need ? sh_struct : min_need;
}

int fc_shanten_toitoi_v2(const int *counts, int n_melds, int has_chi, int n_tiles) {
    if (has_chi || n_melds < 0 || n_melds > 4) return 99;
    int nt = clamp_ntiles(n_tiles);
    int trips = 0, pairs = 0, useful = 0;
    for (int t = 0; t < nt; t++) {
        int ct = counts[t];
        if (ct >= 3) {
            trips++;
            useful += 3;
        } else if (ct == 2) {
            pairs++;
            useful += 2;
        } else if (ct == 1) {
            useful += 1;
        }
    }
    return toitoi_shanten_from_stats(trips, pairs, useful, n_melds);
}

/* Helper: merge two shanten DP arrays (a0,a1) and (b0,b1) into (o0,o1) up to max_g */
static inline void merge_sh_dp(const int8_t *a0, const int8_t *a1,
                               const int8_t *b0, const int8_t *b1,
                               int max_g, int8_t *o0, int8_t *o1) {
    for (int g = 0; g <= max_g; g++) {
        o0[g] = -1;
        o1[g] = -1;
    }
    for (int g1 = 0; g1 <= max_g; g1++) {
        int a0v = a0[g1], a1v = a1[g1];
        if (a0v < 0 && a1v < 0) continue;
        for (int g2 = 0; g1 + g2 <= max_g; g2++) {
            int gg = g1 + g2;
            int b0v = b0[g2], b1v = b1[g2];
            if (a0v >= 0) {
                if (b0v >= 0 && a0v + b0v > o0[gg]) o0[gg] = (int8_t)(a0v + b0v);
                if (b1v >= 0 && a0v + b1v > o1[gg]) o1[gg] = (int8_t)(a0v + b1v);
            }
            if (a1v >= 0) {
                if (b0v >= 0 && a1v + b0v > o1[gg]) o1[gg] = (int8_t)(a1v + b0v);
                if (b1v >= 0 && a1v + b1v > o1[gg]) o1[gg] = (int8_t)(a1v + b1v);
            }
        }
    }
}

/* Precompute leave-one-group-out merged shanten DP arrays AND return exact general shanten. */
static inline int build_excl_sh_dp_and_sh(int i0, int i1, int i2, int ih,
                                          int n_melds, int max_g, int n_tiles,
                                          int8_t excl0[4][5], int8_t excl1[4][5]) {
    const int8_t *s0[4] = {
        g_suit_s0 + i0 * 5, g_suit_s0 + i1 * 5, g_suit_s0 + i2 * 5, g_hon_s0 + ih * 5
    };
    const int8_t *s1[4] = {
        g_suit_s1 + i0 * 5, g_suit_s1 + i1 * 5, g_suit_s1 + i2 * 5, g_hon_s1 + ih * 5
    };
    int8_t m01_0[5], m01_1[5], m23_0[5], m23_1[5];
    merge_sh_dp(s0[0], s1[0], s0[1], s1[1], max_g, m01_0, m01_1);
    if (n_tiles <= 27) {
        /* Honor group is always empty (ih == 0): m23 == s[2]! */
        for (int g = 0; g <= max_g; g++) {
            m23_0[g] = s0[2][g];
            m23_1[g] = s1[2][g];
        }
        merge_sh_dp(s0[1], s1[1], m23_0, m23_1, max_g, excl0[0], excl1[0]);
        merge_sh_dp(s0[0], s1[0], m23_0, m23_1, max_g, excl0[1], excl1[1]);
        for (int g = 0; g <= max_g; g++) {
            excl0[2][g] = m01_0[g];
            excl1[2][g] = m01_1[g];
            excl0[3][g] = -1;
            excl1[3][g] = -1;
        }
    } else {
        merge_sh_dp(s0[2], s1[2], s0[3], s1[3], max_g, m23_0, m23_1);
        merge_sh_dp(s0[1], s1[1], m23_0, m23_1, max_g, excl0[0], excl1[0]);
        merge_sh_dp(s0[0], s1[0], m23_0, m23_1, max_g, excl0[1], excl1[1]);
        merge_sh_dp(m01_0, m01_1, s0[3], s1[3], max_g, excl0[2], excl1[2]);
        merge_sh_dp(m01_0, m01_1, s0[2], s1[2], max_g, excl0[3], excl1[3]);
    }
    /* Compute exact general shanten directly from m01 + m23 (zero extra merges!) */
    int best = 99;
    for (int g1 = 0; g1 <= max_g; g1++) {
        int a0v = m01_0[g1], a1v = m01_1[g1];
        if (a0v < 0 && a1v < 0) continue;
        for (int g2 = 0; g1 + g2 <= max_g; g2++) {
            int G = g1 + g2 + n_melds;
            int miss = 4 - G;
            int b0v = m23_0[g2], b1v = m23_1[g2];
            if (a0v >= 0) {
                if (b0v >= 0) {
                    int sh = 8 - 2 * G - min_i(a0v + b0v, miss);
                    if (sh < best) best = sh;
                }
                if (b1v >= 0) {
                    int sh = 7 - 2 * G - min_i(a0v + b1v - 1, miss);
                    if (sh < best) best = sh;
                }
            }
            if (a1v >= 0) {
                if (b0v >= 0) {
                    int sh = 7 - 2 * G - min_i(a1v + b0v - 1, miss);
                    if (sh < best) best = sh;
                }
                if (b1v >= 0) {
                    int sh = 7 - 2 * G - min_i(a1v + b1v - 1, miss);
                    if (sh < best) best = sh;
                }
            }
        }
    }
    return best;
}

static inline void build_excl_sh_dp(int i0, int i1, int i2, int ih, int max_g,
                                    int8_t excl0[4][5], int8_t excl1[4][5]) {
    const int8_t *s0[4] = {
        g_suit_s0 + i0 * 5, g_suit_s0 + i1 * 5, g_suit_s0 + i2 * 5, g_hon_s0 + ih * 5
    };
    const int8_t *s1[4] = {
        g_suit_s1 + i0 * 5, g_suit_s1 + i1 * 5, g_suit_s1 + i2 * 5, g_hon_s1 + ih * 5
    };
    int8_t m01_0[5], m01_1[5], m23_0[5], m23_1[5];
    merge_sh_dp(s0[0], s1[0], s0[1], s1[1], max_g, m01_0, m01_1);
    merge_sh_dp(s0[2], s1[2], s0[3], s1[3], max_g, m23_0, m23_1);
    merge_sh_dp(s0[1], s1[1], m23_0, m23_1, max_g, excl0[0], excl1[0]);
    merge_sh_dp(s0[0], s1[0], m23_0, m23_1, max_g, excl0[1], excl1[1]);
    merge_sh_dp(m01_0, m01_1, s0[3], s1[3], max_g, excl0[2], excl1[2]);
    merge_sh_dp(m01_0, m01_1, s0[2], s1[2], max_g, excl0[3], excl1[3]);
}

/* Evaluate general shanten by merging precomputed excl[grp] with new (b0,b1) of grp */
static inline int shanten_from_excl(const int8_t *e0, const int8_t *e1,
                                    const int8_t *b0, const int8_t *b1,
                                    int n_melds, int max_g) {
    int best = 99;
    for (int g1 = 0; g1 <= max_g; g1++) {
        int a0v = e0[g1], a1v = e1[g1];
        if (a0v < 0 && a1v < 0) continue;
        for (int g2 = 0; g1 + g2 <= max_g; g2++) {
            int G = g1 + g2 + n_melds;
            int miss = 4 - G;
            int b0v = b0[g2], b1v = b1[g2];
            if (a0v >= 0) {
                if (b0v >= 0) {
                    int sh = 8 - 2 * G - min_i(a0v + b0v, miss);
                    if (sh < best) best = sh;
                }
                if (b1v >= 0) {
                    int sh = 7 - 2 * G - min_i(a0v + b1v - 1, miss);
                    if (sh < best) best = sh;
                }
            }
            if (a1v >= 0) {
                if (b0v >= 0) {
                    int sh = 7 - 2 * G - min_i(a1v + b0v - 1, miss);
                    if (sh < best) best = sh;
                }
                if (b1v >= 0) {
                    int sh = 7 - 2 * G - min_i(a1v + b1v - 1, miss);
                    if (sh < best) best = sh;
                }
            }
        }
    }
    return best;
}

/* Early-exit check: returns 1 iff merging precomputed excl[grp] with new (b0,b1) yields sh < target_sh */
static inline int shanten_improves_excl(const int8_t *e0, const int8_t *e1,
                                        const int8_t *b0, const int8_t *b1,
                                        int n_melds, int max_g, int target_sh) {
    for (int g1 = 0; g1 <= max_g; g1++) {
        int a0v = e0[g1], a1v = e1[g1];
        if (a0v < 0 && a1v < 0) continue;
        for (int g2 = 0; g1 + g2 <= max_g; g2++) {
            int G = g1 + g2 + n_melds;
            int miss = 4 - G;
            int b0v = b0[g2], b1v = b1[g2];
            if (a0v >= 0) {
                if (b0v >= 0 && (8 - 2 * G - min_i(a0v + b0v, miss)) < target_sh) return 1;
                if (b1v >= 0 && (7 - 2 * G - min_i(a0v + b1v - 1, miss)) < target_sh) return 1;
            }
            if (a1v >= 0) {
                if (b0v >= 0 && (7 - 2 * G - min_i(a1v + b0v - 1, miss)) < target_sh) return 1;
                if (b1v >= 0 && (7 - 2 * G - min_i(a1v + b1v - 1, miss)) < target_sh) return 1;
            }
        }
    }
    return 0;
}

/* Calibrated per-branch reference tenpai wait, ron supply, and shanten-indexed tail ukeire. */
static const double V2_W_REF[6]   = {5.2, 2.2, 3.2, 5.5, 2.0, 3.0};
static const double V2_SUP_REF[6] = {1.05, 1.25, 1.25, 1.05, 1.20, 1.20};
static const double V2_U_TAIL[6][5] = {
    {0.0, 15.0, 24.5, 36.0, 50.0}, /* 0: Gen */
    {0.0,  8.8, 13.0, 18.0, 23.5}, /* 1: 7p */
    {0.0, 13.5, 19.5, 24.5, 29.0}, /* 2: TT (allow_peng; else x0.55) */
    {0.0, 13.5, 20.5, 24.5, 26.5}, /* 3: QYS-Gen */
    {0.0,  7.0, 11.0, 14.5, 18.0}, /* 4: QYS+7p */
    {0.0,  9.5, 14.0, 17.5, 21.0}  /* 5: QYS+TT (allow_peng; else x0.55) */
};

static inline double v2_u_tail(int b, int sh_step, const V2Params *P) {
    int idx = sh_step;
    if (idx < 1) idx = 1;
    if (idx > 4) idx = 4;
    double base = V2_U_TAIL[b][idx];
    if (!P->allow_peng && (b == 2 || b == 5)) {
        base *= 0.55;
    }
    double scale = (P->u_avg_step / 14.0) * ((double)clamp_ntiles(P->n_tiles) / 34.0);
    return base * scale;
}

/* Precomputed branch reference table for fixed (rem_sum_real, rem_sum_eff, rounds, P)
 * Eliminates all redundant exp() / ipow_d() calls inside 1-ply leaf loops (100% exact!). */
typedef struct {
    double e_tp[6][6];      /* [branch 0..5][sh 1..5] */
    double p_tp[6][6];      /* [branch 0..5][sh 1..5] */
    double tail_prob[6][6]; /* [branch 0..5][sh 1..5] */
    int    valid;
} V2RefCache;

static void v2_build_ref_cache(V2RefCache *C, double rem_sum_real, double rem_sum_eff,
                               int rounds, const V2Params *P) {
    int lock_mult = (!P->mandatory_tenpai && P->assume_locked && P->mult_tenpai > 1)
                    ? P->mult_tenpai : 1;
    double F_b[6] = {
        (double)cap_mult_i(1 * lock_mult, P->max_mult),
        (double)cap_mult_i(P->mult_7p * lock_mult, P->max_mult),
        (double)cap_mult_i(P->mult_toitoi * lock_mult, P->max_mult),
        (double)cap_mult_i(P->mult_qingyise * lock_mult, P->max_mult),
        (double)cap_mult_i(P->mult_qingyise * P->mult_7p * lock_mult, P->max_mult),
        (double)cap_mult_i(P->mult_qingyise * P->mult_toitoi * lock_mult, P->max_mult)
    };

    double denom_r = rem_sum_real > 20.0 ? rem_sum_real : 20.0;
    double denom_e = rem_sum_eff  > 20.0 ? rem_sum_eff  : 20.0;
    double U = (double)(P->base_win_unit > 0 ? P->base_win_unit : 1);
    double ybs = (P->yibaosan_enabled && P->assume_locked) ? 3.0 : 1.0;

    for (int b = 0; b < 6; b++) {
        double w_ref = V2_W_REF[b];
        double s_ref = V2_SUP_REF[b];
        double p_d = w_ref / denom_r;
        if (p_d > 0.95) p_d = 0.95;
        double lam_ru = (P->ron_mult_unl > 0.0) ? (P->ron_mult_unl * w_ref * s_ref / denom_r) : 0.0;
        double lam_rl = (P->ron_mult_lck > 0.0) ? (P->ron_mult_lck * w_ref / denom_r) : 0.0;
        double lam_tot = lam_ru + lam_rl;
        double p_ron = (lam_tot > 0.0) ? (1.0 - exp(-lam_tot)) : 0.0;

        double p_win_ru = (lam_tot > 0.0) ? (p_ron * (lam_ru / lam_tot)) : 0.0;
        double p_win_rl = (lam_tot > 0.0) ? (p_ron * (lam_rl / lam_tot)) : 0.0;
        double p_win_d  = (1.0 - p_ron) * p_d;
        double p_round  = p_ron + p_win_d;

        double pay_d  = 3.0 * U * F_b[b];
        double pay_ru = ybs * U * F_b[b];
        double pay_rl = 1.0 * U * F_b[b];
        double e_pay  = (p_round > 1e-15)
                        ? ((p_win_d * pay_d + p_win_ru * pay_ru + p_win_rl * pay_rl) / p_round)
                        : (3.0 * U * F_b[b]);

        C->e_tp[b][0] = 0.0;
        C->p_tp[b][0] = 0.0;
        C->tail_prob[b][0] = 1.0;

        double tp_acc = 1.0;
        for (int sh = 1; sh <= 5; sh++) {
            if (sh > 1) {
                int step = sh - 1;
                double p_tail = v2_u_tail(b, step, P) / denom_e;
                if (p_tail > 0.85) p_tail = 0.85;
                int r_left = rounds - step;
                if (r_left < 1) r_left = 1;
                tp_acc *= P->gamma * survival_hit_prob(p_tail, P->gamma, r_left);
            }
            C->tail_prob[b][sh] = tp_acc;
            int r_tp = rounds - sh;
            if (r_tp < 1) r_tp = 1;
            double p_tp = survival_hit_prob(p_round, P->gamma, r_tp) * P->gamma;
            C->p_tp[b][sh] = p_tp;
            C->e_tp[b][sh] = p_tp * e_pay;
        }
    }
    C->valid = 1;
}

/* Exact per-wait analysis (matches docs/rules-v2.md §3.2 & §4.2). */
void fc_v2_waits(const int *counts13, const int *own_meld_counts, const int *used,
                 int n_melds, int own_meld_suits_mask,
                 const V2Params *P, V2WaitInfo *out) {
    if (!g_initialized) fc_init();
    memset(out, 0, sizeof(V2WaitInfo));
    if (n_melds < 0 || n_melds > 4) return;

    int nt = clamp_ntiles(P->n_tiles);
    int c[34];
    for (int t = 0; t < 34; t++) c[t] = (t < nt) ? counts13[t] : 0;

    int idxs[4] = {
        suit_idx(c, 0), suit_idx(c, 9), suit_idx(c, 18), honor_idx(c)
    };

    /* Precompute suit counts in closed hand for O(1) Qingyise check */
    int suit_cnt[4] = {0, 0, 0, 0};
    for (int t = 0; t < nt; t++) {
        suit_cnt[V2_TG[t]] += c[t];
    }

    /* Precompute win bitmasks leaving one group out for fast general-win test */
    uint16_t wm[4] = {
        g_suit_win[idxs[0]], g_suit_win[idxs[1]], g_suit_win[idxs[2]], g_hon_win[idxs[3]]
    };
    unsigned grp_b0[4], grp_b1[4];
    for (int s = 0; s < 4; s++) {
        uint16_t m = wm[s];
        unsigned b0 = 0u, b1 = 0u;
        for (int g = 0; g < 5; g++) {
            if (m & (1u << (2 * g)))     b0 |= (1u << g);
            if (m & (1u << (2 * g + 1))) b1 |= (1u << g);
        }
        grp_b0[s] = b0;
        grp_b1[s] = b1;
    }
    unsigned excl_a0[4], excl_a1[4];
    for (int skip = 0; skip < 4; skip++) {
        unsigned a0 = 1u, a1 = 0u;
        for (int s = 0; s < 4; s++) {
            if (s == skip) continue;
            unsigned n0 = 0u, n1 = 0u;
            unsigned b0 = grp_b0[s], b1 = grp_b1[s];
            for (int g = 0; g < 5; g++) {
                if (a0 & (1u << g)) {
                    n0 |= (b0 << g);
                    n1 |= (b1 << g);
                }
                if (a1 & (1u << g)) {
                    n1 |= (b0 << g);
                }
            }
            a0 = n0 & 0x1Fu;
            a1 = n1 & 0x1Fu;
        }
        excl_a0[skip] = a0;
        excl_a1[skip] = a1;
    }

    int need = 4 - n_melds;
    double sum_draw_f = 0.0;
    double sum_ron_f  = 0.0;

    for (int t = 0; t < nt; t++) {
        int ct = c[t];
        if (ct >= 4) continue;
        int own_m = own_meld_counts ? own_meld_counts[t] : 0;
        if (P->forbid_false_tenpai && (ct + own_m >= 4)) continue;

        int grp = V2_TG[t];
        c[t] = ct + 1;
        int new_idx = idxs[grp] + V2_TD[t];

        /* Check general physical win via precomputed leave-one-out win mask */
        uint16_t mw = (grp < 3) ? g_suit_win[new_idx] : g_hon_win[new_idx];
        unsigned b0 = 0u, b1 = 0u;
        for (int g = 0; g < 5; g++) {
            if (mw & (1u << (2 * g)))     b0 |= (1u << g);
            if (mw & (1u << (2 * g + 1))) b1 |= (1u << g);
        }
        unsigned a0 = excl_a0[grp], a1 = excl_a1[grp];
        unsigned fin1 = 0u;
        for (int g = 0; g < 5; g++) {
            if (a0 & (1u << g)) fin1 |= (b1 << g);
            if (a1 & (1u << g)) fin1 |= (b0 << g);
        }
        int win_gen = (int)((fin1 >> need) & 1u);

        /* Check seven pairs win */
        int is_7p = 0;
        if (P->allow_7p && n_melds == 0) {
            if (P->strict_7p) {
                int pairs = 0, ok = 1, tot = 0;
                for (int k = 0; k < nt; k++) {
                    int ck = c[k];
                    tot += ck;
                    if (ck == 2) pairs++;
                    else if (ck != 0) { ok = 0; break; }
                }
                is_7p = (ok && tot == 14 && pairs == 7);
            } else {
                int ok = 1, tot = 0;
                for (int k = 0; k < nt; k++) {
                    int ck = c[k];
                    tot += ck;
                    if (ck != 0 && ck != 2 && ck != 4) { ok = 0; break; }
                }
                is_7p = (ok && tot == 14);
            }
        }

        if (win_gen || is_7p) {
            int F = 1;
            if (is_7p) {
                if (P->mult_7p > 1) F *= P->mult_7p;
            } else if (!P->has_chi && P->mult_toitoi > 1) {
                int n_trips = 0, n_pairs = 0, n_others = 0;
                for (int k = 0; k < nt; k++) {
                    int ck = c[k];
                    if (ck == 0) continue;
                    else if (ck == 3) n_trips++;
                    else if (ck == 2) n_pairs++;
                    else n_others++;
                }
                if (n_trips == need && n_pairs == 1 && n_others == 0) {
                    F *= P->mult_toitoi;
                }
            }

            /* Qingyise: all closed + meld tiles in single numbered suit, zero honors */
            if (P->mult_qingyise > 1) {
                int mask = own_meld_suits_mask | (1 << grp);
                if (suit_cnt[0] > 0) mask |= 1;
                if (suit_cnt[1] > 0) mask |= 2;
                if (suit_cnt[2] > 0) mask |= 4;
                if (suit_cnt[3] > 0) mask |= 8;
                if (mask == 1 || mask == 2 || mask == 4) {
                    F *= P->mult_qingyise;
                }
            }

            F = cap_mult_i(F, P->max_mult);

            out->has_legal_wait = 1;
            out->n_wait_types++;
            out->wait_mult[t] = F;
            if (out->min_mult == 0 || F < out->min_mult) out->min_mult = F;
            if (F > out->max_mult) out->max_mult = F;

            int used_t = used ? used[t] : 0;
            int vis_ext = used_t > own_m ? used_t : own_m;
            int rem_real = 4 - vis_ext - ct;
            if (rem_real < 0) rem_real = 0;
            if (rem_real > 0) {
                out->live_copies += rem_real;
                double r_d = (double)rem_real;
                double sup = tile_ron_supply(t, used_t);
                double r_sup = r_d * sup;
                out->ron_supply_sum += r_sup;
                sum_draw_f += r_d * (double)F;
                sum_ron_f  += r_sup * (double)F;
            }
        }

        c[t] = ct;
    }

    if (out->live_copies > 0) {
        out->weighted_mult_draw = sum_draw_f / (double)out->live_copies;
    }
    if (out->ron_supply_sum > 0.0) {
        out->weighted_mult_ron = sum_ron_f / out->ron_supply_sum;
    }
}

/* Closed-form exact zero-sum tenpai EV given V2WaitInfo W and effective rem_sum_real. */
static double v2_locked_tenpai_ev(const int *counts13, const int *own_meld_counts,
                                  const int *used, const V2WaitInfo *W,
                                  double rem_sum_real, int rounds, const V2Params *P,
                                  double *out_p_win) {
    if (W->live_copies <= 0 || rem_sum_real <= 0.0) {
        if (out_p_win) *out_p_win = 0.0;
        return 0.0;
    }

    double denom = rem_sum_real;
    if (denom < (double)W->live_copies) denom = (double)W->live_copies;
    if (denom < 1.0) denom = 1.0;

    int lock_mult = (!P->mandatory_tenpai && P->assume_locked && P->mult_tenpai > 1)
                    ? P->mult_tenpai : 1;

    double F_draw = W->weighted_mult_draw;
    double F_ron  = W->weighted_mult_ron;
    if (lock_mult > 1) {
        if (P->max_mult <= 0) {
            F_draw *= (double)lock_mult;
            F_ron  *= (double)lock_mult;
        } else {
            /* Exact capped average over waits */
            int nt = clamp_ntiles(P->n_tiles);
            double sd = 0.0, sr = 0.0;
            for (int t = 0; t < nt; t++) {
                int fm = W->wait_mult[t];
                if (fm <= 0) continue;
                int used_t = used ? used[t] : 0;
                int own_m  = own_meld_counts ? own_meld_counts[t] : 0;
                int vis_ext = used_t > own_m ? used_t : own_m;
                int r = 4 - vis_ext - counts13[t];
                if (r <= 0) continue;
                int feff = cap_mult_i(fm * lock_mult, P->max_mult);
                sd += (double)r * (double)feff;
                sr += (double)r * tile_ron_supply(t, used_t) * (double)feff;
            }
            F_draw = sd / (double)W->live_copies;
            F_ron  = (W->ron_supply_sum > 0.0) ? (sr / W->ron_supply_sum) : F_draw;
        }
    }

    double U = (double)(P->base_win_unit > 0 ? P->base_win_unit : 1);
    double pay_d  = 3.0 * U * F_draw;
    double pay_ru = ((P->yibaosan_enabled && P->assume_locked) ? 3.0 : 1.0) * U * F_ron;
    double pay_rl = 1.0 * U * F_draw;

    double p_d = (double)W->live_copies / denom;
    if (p_d > 1.0) p_d = 1.0;
    double lam_ru = (P->ron_mult_unl > 0.0) ? (P->ron_mult_unl * W->ron_supply_sum / denom) : 0.0;
    double lam_rl = (P->ron_mult_lck > 0.0) ? (P->ron_mult_lck * (double)W->live_copies / denom) : 0.0;
    double lam_tot = lam_ru + lam_rl;
    double p_ron = (lam_tot > 0.0) ? (1.0 - exp(-lam_tot)) : 0.0;

    double p_win_ru = (lam_tot > 0.0) ? (p_ron * (lam_ru / lam_tot)) : 0.0;
    double p_win_rl = (lam_tot > 0.0) ? (p_ron * (lam_rl / lam_tot)) : 0.0;
    double p_win_d  = (1.0 - p_ron) * p_d;
    double p_round  = p_ron + p_win_d;

    if (p_round <= 1e-15) {
        if (out_p_win) *out_p_win = 0.0;
        return 0.0;
    }

    double e_pay = (p_win_d * pay_d + p_win_ru * pay_ru + p_win_rl * pay_rl) / p_round;
    double p_win = survival_hit_prob(p_round, P->gamma, rounds);
    if (out_p_win) *out_p_win = p_win;
    return p_win * e_pay;
}

/* Expected tenpai EV & win prob for reaching 0-shanten on branch b */
static inline void v2_branch_tp_ref(int branch_idx, int sh_b, double F_b,
                                    double rem_sum_real, int rounds, const V2Params *P,
                                    double *out_e_tp, double *out_p_tp) {
    double denom = rem_sum_real > 20.0 ? rem_sum_real : 20.0;
    double w_ref = V2_W_REF[branch_idx];
    double s_ref = V2_SUP_REF[branch_idx];

    double p_d = w_ref / denom;
    if (p_d > 0.95) p_d = 0.95;
    double lam_ru = (P->ron_mult_unl > 0.0) ? (P->ron_mult_unl * w_ref * s_ref / denom) : 0.0;
    double lam_rl = (P->ron_mult_lck > 0.0) ? (P->ron_mult_lck * w_ref / denom) : 0.0;
    double lam_tot = lam_ru + lam_rl;
    double p_ron = (lam_tot > 0.0) ? (1.0 - exp(-lam_tot)) : 0.0;

    double p_win_ru = (lam_tot > 0.0) ? (p_ron * (lam_ru / lam_tot)) : 0.0;
    double p_win_rl = (lam_tot > 0.0) ? (p_ron * (lam_rl / lam_tot)) : 0.0;
    double p_win_d  = (1.0 - p_ron) * p_d;
    double p_round  = p_ron + p_win_d;

    double U = (double)(P->base_win_unit > 0 ? P->base_win_unit : 1);
    double pay_d  = 3.0 * U * F_b;
    double pay_ru = ((P->yibaosan_enabled && P->assume_locked) ? 3.0 : 1.0) * U * F_b;
    double pay_rl = 1.0 * U * F_b;
    double e_pay  = (p_round > 1e-15)
                    ? ((p_win_d * pay_d + p_win_ru * pay_ru + p_win_rl * pay_rl) / p_round)
                    : (3.0 * U * F_b);

    int r_tp = rounds - sh_b;
    if (r_tp < 1) r_tp = 1;
    /* Factor P->gamma makes 0-ply leaf an exact algebraic fixed point of 1-ply Bellman */
    double p_tp = survival_hit_prob(p_round, P->gamma, r_tp) * P->gamma;
    *out_p_tp = p_tp;
    *out_e_tp = p_tp * e_pay;
}

/* Multi-target 0-ply leaf evaluating up to 6 branches in ONE single n_tiles pass:
 *   0: General
 *   1: Seven Pairs
 *   2: Toitoi (with opponent peng supply when allow_peng)
 *   3: Chinitsu-Gen (best eligible suit s*)
 *   4: Chinitsu+7p  (best eligible suit s*)
 *   5: Chinitsu+Toitoi (best eligible suit s*)
 */
static double v2_leaf_eval13(int *c, const int *own_meld_counts, const int *used,
                             int i0, int i1, int i2, int ih,
                             const int *rem_real, const double *rem_eff,
                             double rem_sum_real, double rem_sum_eff,
                             int n_melds, int own_meld_suits_mask, int rounds,
                             const V2Params *P, const V2RefCache *ref_cache,
                             double *out_p_win, int *out_sh_min) {
    int nt = clamp_ntiles(P->n_tiles);
    int max_g = 4 - n_melds;
    if (max_g < 0) max_g = 0;
    int8_t excl0[4][5], excl1[4][5];
    int sh_gen = build_excl_sh_dp_and_sh(i0, i1, i2, ih, n_melds, max_g, nt, excl0, excl1);

    /* Single fused pass over 0..nt-1 for 7p, Toitoi, live_pairs, near_gen_mask, and per-suit stats! */
    int kinds_7p = 0, pairs_7p = 0, p_ns_7p = 0;
    int tt_trips = 0, tt_pairs = 0, tt_useful = 0, live_pairs_total = 0;
    double live_pair_sup_sum = 0.0;
    uint64_t near_gen_mask = 0;
    int sk[3] = {0, 0, 0}, skinds[3] = {0, 0, 0}, spairs[3] = {0, 0, 0}, spns[3] = {0, 0, 0};
    int str[3] = {0, 0, 0}, spr[3] = {0, 0, 0}, sus[3] = {0, 0, 0};

    for (int t = 0; t < nt; t++) {
        int ct = c[t];
        if (ct <= 0) continue;
        near_gen_mask |= (1ULL << t);
        if (t < 27) {
            int s = t / 9;
            int r = t % 9;
            if (r >= 1) near_gen_mask |= (1ULL << (t - 1));
            if (r >= 2) near_gen_mask |= (1ULL << (t - 2));
            if (r <= 7) near_gen_mask |= (1ULL << (t + 1));
            if (r <= 6) near_gen_mask |= (1ULL << (t + 2));
            sk[s] += ct;
            skinds[s]++;
            if (ct >= 2) spairs[s]++;
            spns[s] += ct >> 1;
            if (ct >= 3) { str[s]++; sus[s] += 3; }
            else if (ct == 2) { spr[s]++; sus[s] += 2; }
            else { sus[s] += 1; }
        }
        kinds_7p++;
        if (ct >= 2) pairs_7p++;
        p_ns_7p += ct >> 1;
        if (ct >= 3) {
            tt_trips++;
            tt_useful += 3;
        } else if (ct == 2) {
            tt_pairs++;
            tt_useful += 2;
            if (rem_real[t] > 0) {
                live_pairs_total++;
                if (P->allow_peng && P->pair_peng_bonus > 0.0) {
                    live_pair_sup_sum += tile_ron_supply(t, used ? used[t] : 0);
                }
            }
        } else {
            tt_useful += 1;
        }
    }

    int sh_7p = 99;
    if (P->allow_7p && n_melds == 0) {
        sh_7p = P->strict_7p
                ? ((6 - pairs_7p) + (kinds_7p < 7 ? (7 - kinds_7p) : 0))
                : (6 - p_ns_7p);
    }
    int sh_min = sh_gen < sh_7p ? sh_gen : sh_7p;
    if (out_sh_min) *out_sh_min = sh_min;

    if (rem_sum_real <= 0.0) {
        if (out_p_win) *out_p_win = 0.0;
        return 0.0;
    }

    if (sh_min == 0) {
        V2WaitInfo W;
        fc_v2_waits(c, own_meld_counts, used, n_melds, own_meld_suits_mask, P, &W);
        return v2_locked_tenpai_ev(c, own_meld_counts, used, &W, rem_sum_real, rounds, P, out_p_win);
    }

    int lock_mult = (!P->mandatory_tenpai && P->assume_locked && P->mult_tenpai > 1)
                    ? P->mult_tenpai : 1;
    int max_sh_yaku = sh_min + 2;
    if (max_sh_yaku > 4) max_sh_yaku = 4;

    int active[6] = {1, 0, 0, 0, 0, 0};
    int sh_b[6]   = {sh_gen, 99, 99, 99, 99, 99};
    double F_b[6] = {(double)cap_mult_i(1 * lock_mult, P->max_mult), 1.0, 1.0, 1.0, 1.0, 1.0};

    if (P->enable_yaku_branches && P->allow_7p && n_melds == 0 && sh_7p <= max_sh_yaku) {
        active[1] = 1;
        sh_b[1]   = sh_7p;
        F_b[1]    = (double)cap_mult_i(P->mult_7p * lock_mult, P->max_mult);
    }

    if (P->enable_yaku_branches && !P->has_chi && P->mult_toitoi > 1) {
        int sh_tt = toitoi_shanten_from_stats(tt_trips, tt_pairs, tt_useful, n_melds);
        if (sh_tt <= max_sh_yaku) {
            active[2] = 1;
            sh_b[2]   = sh_tt;
            F_b[2]    = (double)cap_mult_i(P->mult_toitoi * lock_mult, P->max_mult);
        }
    }

    /* Select single best eligible Chinitsu suit s* (using already-fused suit stats!) */
    int best_s = -1;
    int best_s_sh = 99;
    int best_s_cnt = -1;
    int s_qg = 99, s_q7 = 99, s_qt = 99;
    int need_tiles = 3 * (4 - n_melds) + 1;
    int idxs[4] = {i0, i1, i2, ih};

    if (P->enable_yaku_branches && P->mult_qingyise > 1 && !(own_meld_suits_mask & 8)) {
        for (int s = 0; s < 3; s++) {
            if ((own_meld_suits_mask & ~(1 << s)) != 0) continue;
            int sw = need_tiles - sk[s];
            if (sw > max_sh_yaku && !(sw <= 4 && sk[s] >= 9) && best_s >= 0) continue;
            int sg_only = shanten_general_suit_only(idxs[s], n_melds);
            int qg = sg_only > sw ? sg_only : sw;
            int q7 = 99;
            if (P->allow_7p && n_melds == 0) {
                q7 = P->strict_7p
                     ? ((6 - spairs[s]) + (skinds[s] < 7 ? (7 - skinds[s]) : 0))
                     : ((6 - spns[s]) > sw ? (6 - spns[s]) : sw);
            }
            int qt = (!P->has_chi && P->mult_toitoi > 1)
                     ? toitoi_shanten_from_stats(str[s], spr[s], sus[s], n_melds) : 99;
            int qmin = qg < q7 ? qg : q7;
            if (qt < qmin) qmin = qt;
            if (qmin < best_s_sh || (qmin == best_s_sh && sk[s] > best_s_cnt)) {
                best_s = s; best_s_sh = qmin; best_s_cnt = sk[s];
                s_qg = qg; s_q7 = q7; s_qt = qt;
            }
        }
        int qg_ok = (best_s >= 0) && (s_qg <= max_sh_yaku || (s_qg <= 4 && sk[best_s] >= 9));
        if (best_s >= 0 && (best_s_sh <= max_sh_yaku || qg_ok)) {
            if (qg_ok) {
                active[3] = 1;
                sh_b[3]   = s_qg;
                F_b[3]    = (double)cap_mult_i(P->mult_qingyise * lock_mult, P->max_mult);
            }
            if (s_q7 <= max_sh_yaku) {
                active[4] = 1;
                sh_b[4]   = s_q7;
                F_b[4]    = (double)cap_mult_i(P->mult_qingyise * P->mult_7p * lock_mult, P->max_mult);
            }
            if (s_qt <= max_sh_yaku) {
                active[5] = 1;
                sh_b[5]   = s_qt;
                F_b[5]    = (double)cap_mult_i(P->mult_qingyise * P->mult_toitoi * lock_mult, P->max_mult);
            }
        }
    }

    int qs_ks = best_s >= 0 ? sk[best_s] : 0;
    int qs_kinds = best_s >= 0 ? skinds[best_s] : 0;
    int qs_p_ns = best_s >= 0 ? spns[best_s] : 0;
    int qs_trips = best_s >= 0 ? str[best_s] : 0;
    int qs_pairs = best_s >= 0 ? spr[best_s] : 0;
    int qs_useful = best_s >= 0 ? sus[best_s] : 0;

    const int8_t *cur_s0[4] = {
        g_suit_s0 + i0 * 5, g_suit_s0 + i1 * 5, g_suit_s0 + i2 * 5, g_hon_s0 + ih * 5
    };
    const int8_t *cur_s1[4] = {
        g_suit_s1 + i0 * 5, g_suit_s1 + i1 * 5, g_suit_s1 + i2 * 5, g_hon_s1 + ih * 5
    };

    double u_b[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double u_shape = 0.0;
    int qs_lo = best_s >= 0 ? best_s * 9 : -1;
    int qs_hi = best_s >= 0 ? qs_lo + 9 : -1;

    for (int t = 0; t < nt; t++) {
        double re = rem_eff[t];
        int ct = c[t];
        if (re <= 0.0 || ct >= 4) continue;

        int grp = V2_TG[t];
        int new_idx = idxs[grp] + V2_TD[t];

        /* Branch 0: General (skip isolated tiles + skip unchanged suit-table entries + early-exit!) */
        if ((near_gen_mask >> t) & 1ULL) {
            const int8_t *b0 = (grp < 3) ? (g_suit_s0 + new_idx * 5) : (g_hon_s0 + new_idx * 5);
            const int8_t *b1 = (grp < 3) ? (g_suit_s1 + new_idx * 5) : (g_hon_s1 + new_idx * 5);
            const int8_t *o0 = cur_s0[grp];
            const int8_t *o1 = cur_s1[grp];
            int changed = 0;
            for (int g = 0; g <= max_g; g++) {
                if (b0[g] > o0[g] || b1[g] > o1[g]) { changed = 1; break; }
            }
            if (changed) {
                int adv_g = shanten_improves_excl(excl0[grp], excl1[grp], b0, b1, n_melds, max_g, sh_b[0]);
                if (adv_g) {
                    u_b[0] += re;
                } else if (sh_b[0] >= 2) {
                    double w_shape;
                    if (t < 27) {
                        int r = t % 9;
                        if (r >= 1 && r <= 7 && (c[t - 1] > 0 || c[t + 1] > 0)) {
                            w_shape = 1.0;
                        } else {
                            w_shape = 0.45;
                        }
                    } else {
                        w_shape = 0.20;
                    }
                    u_shape += re * w_shape;
                }
            }
        }

        /* Branch 1: 7-Pairs (O(1) exact) */
        if (active[1]) {
            int adv7 = P->strict_7p ? (ct == 1 || (ct == 0 && kinds_7p < 7))
                                    : (ct == 1 || ct == 3);
            if (adv7) u_b[1] += re;
        }

        /* Branch 2: Toitoi (O(1) exact + opponent peng supply when allow_peng) */
        if (active[2]) {
            int nt_tr = tt_trips  + (ct == 2 ? 1 : 0);
            int nt_pr = tt_pairs  + (ct == 1 ? 1 : (ct == 2 ? -1 : 0));
            int nt_us = tt_useful + (ct < 3 ? 1 : 0);
            if (toitoi_shanten_from_stats(nt_tr, nt_pr, nt_us, n_melds) < sh_b[2]) {
                double mult = 1.0;
                if (ct == 2 && P->allow_peng && P->toitoi_peng_mult > 0.0) {
                    mult += P->toitoi_peng_mult * tile_ron_supply(t, used ? used[t] : 0);
                }
                u_b[2] += re * mult;
            }
        }

        /* Branches 3, 4, 5: Best Chinitsu suit s* (only 9 iterations!) */
        if (t >= qs_lo && t < qs_hi) {
            if (active[3]) {
                int sg_new = shanten_general_suit_only(new_idx, n_melds);
                int sw_new = need_tiles - (qs_ks + 1);
                int qg_new = sg_new > sw_new ? sg_new : sw_new;
                if (qg_new < sh_b[3]) {
                    u_b[3] += re;
                    if (P->allow_peng && ct == 2) {
                        u_b[3] += re * 0.65 * tile_ron_supply(t, used ? used[t] : 0);
                    }
                }
            }
            if (active[4]) {
                int adv_q7;
                if (P->strict_7p) {
                    adv_q7 = (ct == 1 || (ct == 0 && qs_kinds < 7));
                } else {
                    int sw_new = need_tiles - (qs_ks + 1);
                    int np_new = qs_p_ns + ((ct == 1 || ct == 3) ? 1 : 0);
                    int q7_new = (6 - np_new) > sw_new ? (6 - np_new) : sw_new;
                    adv_q7 = (q7_new < sh_b[4]);
                }
                if (adv_q7) u_b[4] += re;
            }
            if (active[5]) {
                int ntr = qs_trips  + (ct == 2 ? 1 : 0);
                int npr = qs_pairs  + (ct == 1 ? 1 : (ct == 2 ? -1 : 0));
                int nus = qs_useful + (ct < 3 ? 1 : 0);
                if (toitoi_shanten_from_stats(ntr, npr, nus, n_melds) < sh_b[5]) {
                    double mult = 1.0;
                    if (ct == 2 && P->allow_peng && P->toitoi_peng_mult > 0.0) {
                        mult += P->toitoi_peng_mult * tile_ron_supply(t, used ? used[t] : 0);
                    }
                    u_b[5] += re * mult;
                }
            }
        }
    }

    /* Zero-cost floating-tile shape bonus at sh >= 2 */
    if (sh_b[0] >= 2 && u_shape > 0.0 && u_b[0] > 0.0) {
        double shape_add = 0.12 * u_shape;
        double shape_cap = 0.35 * u_b[0];
        if (shape_add > shape_cap) shape_add = shape_cap;
        u_b[0] += shape_add;
    }

    /* Extra opponent-peng ukeire on General branch when allow_peng & >=2 live pairs (ron-supply weighted) */
    if (P->allow_peng && P->pair_peng_bonus > 0.0 && live_pairs_total >= 2 && sh_b[0] <= 2) {
        double avg_ps = live_pair_sup_sum / (double)live_pairs_total;
        u_b[0] += P->pair_peng_bonus * avg_ps * (double)(live_pairs_total - 1);
    }

    double denom_eff = rem_sum_eff > 1.0 ? rem_sum_eff : 1.0;
    double denom_tail = rem_sum_eff > 20.0 ? rem_sum_eff : 20.0;

    double E_b[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double P_b[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    int best_b = 0;
    double E_max = 0.0;

    for (int b = 0; b < 6; b++) {
        if (!active[b] || u_b[b] <= 0.0 || sh_b[b] >= 99) continue;
        double p_step = u_b[b] / denom_eff;
        if (p_step > 0.95) p_step = 0.95;
        double hit_cur = survival_hit_prob(p_step, P->gamma, rounds);

        double tail_prob, e_tp, p_tp;
        int sb = sh_b[b];
        if (ref_cache && ref_cache->valid && sb >= 1 && sb <= 5) {
            tail_prob = ref_cache->tail_prob[b][sb];
            e_tp      = ref_cache->e_tp[b][sb];
            p_tp      = ref_cache->p_tp[b][sb];
        } else {
            tail_prob = 1.0;
            if (sb > 1) {
                for (int step = 1; step < sb; step++) {
                    double p_tail = v2_u_tail(b, step, P) / denom_tail;
                    if (p_tail > 0.85) p_tail = 0.85;
                    int r_left = rounds - step;
                    if (r_left < 1) r_left = 1;
                    tail_prob *= P->gamma * survival_hit_prob(p_tail, P->gamma, r_left);
                }
            }
            v2_branch_tp_ref(b, sb, F_b[b], rem_sum_real, rounds, P, &e_tp, &p_tp);
        }
        E_b[b] = hit_cur * tail_prob * e_tp;
        P_b[b] = hit_cur * tail_prob * p_tp;
        if (E_b[b] > E_max) {
            E_max = E_b[b];
            best_b = b;
        }
    }

    /* Smooth non-clipping secondary branch option-value combination + General backup floor */
    double E_tot = E_max;
    double P_tot = P_b[best_b];
    if (E_max > 0.0) {
        for (int b = 0; b < 6; b++) {
            if (b == best_b || !active[b] || E_b[b] <= 0.0) continue;
            double w_sec = (P->branch_opt_beta > 0.0)
                           ? (P->branch_opt_beta * (E_b[b] / E_max))
                           : 0.0;
            if (b == 0 && w_sec < 0.08) {
                w_sec = 0.08;
            }
            if (w_sec > 0.0) {
                E_tot += w_sec * E_b[b];
                P_tot += w_sec * P_b[b];
            }
        }
    }

    /* Live-triplet direct gang option EV (added to final EV, NOT p_win) */
    if (P->wall_rem > 0 && (P->ankan_ev_val > 0.0 || P->daiminkan_ev_val > 0.0)) {
        for (int t = 0; t < nt; t++) {
            if (c[t] == 3 && rem_real[t] == 1) {
                if (P->ankan_ev_val > 0.0) {
                    E_tot += 0.40 * survival_hit_prob(1.0 / rem_sum_real, P->gamma, rounds) * P->ankan_ev_val;
                }
                if (P->daiminkan_ev_val > 0.0 && P->ron_mult_unl > 0.0) {
                    double p_dmk = 0.55 * P->ron_mult_unl * tile_ron_supply(t, used ? used[t] : 0) / rem_sum_real;
                    if (p_dmk > 0.5) p_dmk = 0.5;
                    E_tot += 0.30 * survival_hit_prob(p_dmk, P->gamma, rounds) * P->daiminkan_ev_val;
                }
            }
        }
    }

    if (P_tot > 0.99) P_tot = 0.99;
    if (out_p_win) *out_p_win = P_tot;
    return E_tot;
}

/* Helper to compute Chinitsu suit stats (s*, sh_qg, sh_q7, sh_qt) for active branch checks */
static inline int v2_best_qys_suit(const int *c, const int *idxs, int n_melds,
                                   int own_meld_suits_mask, const V2Params *P,
                                   int *out_qg, int *out_q7, int *out_qt) {
    int best_s = -1, best_sh = 99, best_ks = -1;
    int need_tiles = 3 * (4 - n_melds) + 1;
    *out_qg = 99; *out_q7 = 99; *out_qt = 99;
    if (!P->enable_yaku_branches || P->mult_qingyise <= 1) return -1;
    for (int s = 0; s < 3; s++) {
        if ((own_meld_suits_mask & ~(1 << s)) != 0) continue;
        int off = s * 9;
        int ks = 0, kinds_s = 0, pairs_s = 0, p_ns = 0, tr_s = 0, pr_s = 0, us_s = 0;
        for (int j = 0; j < 9; j++) {
            int cj = c[off + j];
            ks += cj;
            if (cj > 0) {
                kinds_s++;
                if (cj >= 2) pairs_s++;
                p_ns += cj / 2;
            }
            if (cj >= 3) { tr_s++; us_s += 3; }
            else if (cj == 2) { pr_s++; us_s += 2; }
            else if (cj == 1) { us_s += 1; }
        }
        int sg = shanten_general_suit_only(idxs[s], n_melds);
        int sw = need_tiles - ks;
        int qg = sg > sw ? sg : sw;
        int q7 = 99;
        if (P->allow_7p && n_melds == 0) {
            q7 = P->strict_7p
                 ? ((6 - pairs_s) + (kinds_s < 7 ? (7 - kinds_s) : 0))
                 : ((6 - p_ns) > sw ? (6 - p_ns) : sw);
        }
        int qt = (!P->has_chi && P->mult_toitoi > 1)
                 ? toitoi_shanten_from_stats(tr_s, pr_s, us_s, n_melds) : 99;
        int qm = qg < q7 ? qg : q7;
        if (qt < qm) qm = qt;
        if (qm < best_sh || (qm == best_sh && ks > best_ks)) {
            best_s = s; best_sh = qm; best_ks = ks;
            *out_qg = qg; *out_q7 = q7; *out_qt = qt;
        }
    }
    return best_s;
}

static inline int v2_suit_qys_shanten(const int *c, int isuit, int n_melds, int suit,
                                      const V2Params *P, int *out_qg, int *out_q7, int *out_qt) {
    int off = suit * 9;
    int ks = 0, kinds_s = 0, pairs_s = 0, p_ns = 0, tr_s = 0, pr_s = 0, us_s = 0;
    for (int j = 0; j < 9; j++) {
        int cj = c[off + j];
        ks += cj;
        if (cj > 0) {
            kinds_s++;
            if (cj >= 2) pairs_s++;
            p_ns += cj / 2;
        }
        if (cj >= 3) { tr_s++; us_s += 3; }
        else if (cj == 2) { pr_s++; us_s += 2; }
        else if (cj == 1) { us_s += 1; }
    }
    int need_tiles = 3 * (4 - n_melds) + 1;
    int sg = shanten_general_suit_only(isuit, n_melds);
    int sw = need_tiles - ks;
    int qg = sg > sw ? sg : sw;
    int q7 = 99;
    if (P->allow_7p && n_melds == 0) {
        q7 = P->strict_7p
             ? ((6 - pairs_s) + (kinds_s < 7 ? (7 - kinds_s) : 0))
             : ((6 - p_ns) > sw ? (6 - p_ns) : sw);
    }
    int qt = (!P->has_chi && P->mult_toitoi > 1)
             ? toitoi_shanten_from_stats(tr_s, pr_s, us_s, n_melds) : 99;
    if (out_qg) *out_qg = qg;
    if (out_q7) *out_q7 = q7;
    if (out_qt) *out_qt = qt;
    int qm = qg < q7 ? qg : q7;
    return qt < qm ? qt : qm;
}

/* Full v2 13-tile evaluator:
 *  - Exact closed-form locked tenpai zero-sum EV when sh_min == 0
 *  - Multi-target 0-ply leaf when expand_improve < 0 or sh0 >= 4 or wall_rem <= 0
 *  - 1-ply Bellman expansion when expand_improve >= 0 and 1 <= sh0 <= 3 and wall_rem > 0
 */
double fc_v2_eval13(const int *counts13, const int *own_meld_counts, const int *used,
                    int n_melds, int own_meld_suits_mask,
                    const V2Params *P, double *out_p_win) {
    if (!g_initialized) fc_init();
    if (n_melds < 0 || n_melds > 4) {
        if (out_p_win) *out_p_win = 0.0;
        return 0.0;
    }

    int nt = clamp_ntiles(P->n_tiles);
    int c[34];
    int u_loc[34];
    int rem_real[34];
    double rem_eff[34];
    double raw_sum_real = 0.0;
    double raw_sum_eff  = 0.0;

    for (int t = 0; t < 34; t++) {
        if (t < nt) {
            c[t] = counts13[t];
            u_loc[t] = used ? used[t] : 0;
            int own_m = own_meld_counts ? own_meld_counts[t] : 0;
            int vis_ext = u_loc[t] > own_m ? u_loc[t] : own_m;
            int rr = 4 - vis_ext - c[t];
            if (rr < 0) rr = 0;
            int r0 = 4 - own_m - c[t];
            if (r0 < 0) r0 = 0;
            rem_real[t] = rr;
            rem_eff[t]  = (1.0 - P->used_alpha) * (double)rr + P->used_alpha * (double)r0;
            raw_sum_real += (double)rr;
            raw_sum_eff  += rem_eff[t];
        } else {
            c[t] = 0;
            u_loc[t] = 4;
            rem_real[t] = 0;
            rem_eff[t]  = 0.0;
        }
    }

    if (raw_sum_real <= 0.0) {
        if (out_p_win) *out_p_win = 0.0;
        return 0.0;
    }

    double hidden_deduct = 4.0 * (double)(P->opp_hidden_ankans > 0 ? P->opp_hidden_ankans : 0);
    double rem_sum_real = raw_sum_real - hidden_deduct;
    if (rem_sum_real < 1.0) rem_sum_real = 1.0;
    double rem_sum_eff = raw_sum_eff - hidden_deduct;
    if (rem_sum_eff < 1.0) rem_sum_eff = 1.0;

    int rounds = P->wall_rem / 4;
    if (rounds < 1) rounds = 1;

    int idxs[4] = {
        suit_idx(c, 0), suit_idx(c, 9), suit_idx(c, 18), honor_idx(c)
    };

    int sh0 = 99;
    double base_pw = 0.0;
    double base_ev = v2_leaf_eval13(c, own_meld_counts, u_loc,
                                    idxs[0], idxs[1], idxs[2], idxs[3],
                                    rem_real, rem_eff, rem_sum_real, rem_sum_eff,
                                    n_melds, own_meld_suits_mask, rounds,
                                    P, NULL, &base_pw, &sh0);

    /* Closed-form at sh0 == 0, or 0-ply leaf when expand_improve < 0 / sh0 >= 3 / wall_rem <= 0 */
    if (sh0 == 0 || sh0 >= 3 || P->expand_improve < 0 || P->wall_rem <= 0) {
        if (out_p_win) *out_p_win = base_pw;
        return base_ev;
    }

    /* Active branch root shantens for 1-ply Bellman expansion (1 <= sh0 <= 2) */
    int max_sh_yaku = sh0 + 2;
    if (max_sh_yaku > 4) max_sh_yaku = 4;

    int sh0_gen = shanten_general_idxs(idxs[0], idxs[1], idxs[2], idxs[3], n_melds);
    int sh0_7p  = (P->enable_yaku_branches && P->allow_7p && n_melds == 0)
                  ? shanten_7p_v2(c, 0, P->strict_7p, nt) : 99;
    int act_7p  = (sh0_7p <= max_sh_yaku);

    int sh0_tt  = (P->enable_yaku_branches && !P->has_chi && P->mult_toitoi > 1)
                  ? fc_shanten_toitoi_v2(c, n_melds, P->has_chi, nt) : 99;
    int act_tt  = (sh0_tt <= max_sh_yaku);

    int sh0_qg = 99, sh0_q7 = 99, sh0_qt = 99;
    int best_s = v2_best_qys_suit(c, idxs, n_melds, own_meld_suits_mask, P,
                                  &sh0_qg, &sh0_q7, &sh0_qt);
    int qmin0 = sh0_qg < sh0_q7 ? sh0_qg : sh0_q7;
    if (sh0_qt < qmin0) qmin0 = sh0_qt;
    int sk_best = 0;
    if (best_s >= 0) {
        int off_b = best_s * 9;
        for (int j = 0; j < 9; j++) sk_best += c[off_b + j];
    }
    int act_qys = (best_s >= 0 && (qmin0 <= max_sh_yaku || (sh0_qg <= 4 && sk_best >= 9)));

    uint64_t near_hand_mask = 0;
    int hand_tiles[14];
    int n_uniq = 0;
    for (int t = 0; t < nt; t++) {
        if (c[t] <= 0) continue;
        hand_tiles[n_uniq++] = t;
        near_hand_mask |= (1ULL << t);
        if (t < 27) {
            int r = t % 9;
            if (r >= 1) near_hand_mask |= (1ULL << (t - 1));
            if (r >= 2) near_hand_mask |= (1ULL << (t - 2));
            if (r <= 7) near_hand_mask |= (1ULL << (t + 1));
            if (r <= 6) near_hand_mask |= (1ULL << (t + 2));
        }
    }

    int max_g = 4 - n_melds;
    if (max_g < 0) max_g = 0;
    int8_t root_e0[4][5], root_e1[4][5];
    build_excl_sh_dp_and_sh(idxs[0], idxs[1], idxs[2], idxs[3], n_melds, max_g, nt, root_e0, root_e1);

    int next_rounds = rounds > 1 ? rounds - 1 : 1;
    double rs_real_next = rem_sum_real - 1.0;
    if (rs_real_next < 1.0) rs_real_next = 1.0;
    double rs_eff_next = rem_sum_eff - 1.0;
    if (rs_eff_next < 1.0) rs_eff_next = 1.0;
    V2RefCache next_ref;
    v2_build_ref_cache(&next_ref, rs_real_next, rs_eff_next, next_rounds, P);

    double inv_denom = 1.0 / raw_sum_eff;
    double ev_after_draw = 0.0;
    double pw_after_draw = 0.0;

    for (int k = 0; k < nt; k++) {
        double wk = rem_eff[k];
        if (wk <= 0.0 || c[k] >= 4) continue;
        double pk = wk * inv_denom;

        int gk = V2_TG[k];
        int is_near = (int)((near_hand_mask >> k) & 1ULL);
        c[k]++;
        idxs[gk] += V2_TD[k];

        int sh14_gen = sh0_gen;
        if (is_near) {
            const int8_t *kb0 = (gk < 3) ? (g_suit_s0 + idxs[gk] * 5) : (g_hon_s0 + idxs[gk] * 5);
            const int8_t *kb1 = (gk < 3) ? (g_suit_s1 + idxs[gk] * 5) : (g_hon_s1 + idxs[gk] * 5);
            sh14_gen = shanten_from_excl(root_e0[gk], root_e1[gk], kb0, kb1, n_melds, max_g);
        }
        int sh14_7p  = act_7p ? shanten_7p_v2(c, 0, P->strict_7p, nt) : 99;
        int sh14_tt  = act_tt ? fc_shanten_toitoi_v2(c, n_melds, P->has_chi, nt) : 99;
        int sh14_qg = 99, sh14_q7 = 99, sh14_qt = 99;
        int adv_qys = 0;
        if (act_qys && gk == best_s) {
            v2_suit_qys_shanten(c, idxs[best_s], n_melds, best_s, P, &sh14_qg, &sh14_q7, &sh14_qt);
            adv_qys = (sh14_qg < sh0_qg) || (sh14_q7 < sh0_q7) || (sh14_qt < sh0_qt);
        } else if (act_qys) {
            sh14_qg = sh0_qg; sh14_q7 = sh0_q7; sh14_qt = sh0_qt;
        }

        int adv_any = (sh14_gen < sh0_gen)
                   || (act_7p && sh14_7p < sh0_7p)
                   || (act_tt && sh14_tt < sh0_tt)
                   || adv_qys;
        int should_expand = adv_any || (P->expand_improve >= 1 && sh0 <= 1 && is_near);

        if (!should_expand) {
            ev_after_draw += pk * base_ev;
            pw_after_draw += pk * base_pw;
        } else {
            int old_rr = rem_real[k];
            double old_re = rem_eff[k];
            if (rem_real[k] > 0) rem_real[k]--;
            double new_re = old_re - 1.0;
            if (new_re < 0.0) new_re = 0.0;
            rem_eff[k] = new_re;

            double rs_real = rem_sum_real - (old_rr > 0 ? 1.0 : 0.0);
            if (rs_real < 1.0) rs_real = 1.0;
            double rs_eff = rem_sum_eff - (old_re - new_re);
            if (rs_eff < 1.0) rs_eff = 1.0;
            const V2RefCache *use_ref = (old_rr > 0 && old_re >= 1.0) ? &next_ref : NULL;

            int8_t e14_0[4][5], e14_1[4][5];
            build_excl_sh_dp_and_sh(idxs[0], idxs[1], idxs[2], idxs[3], n_melds, max_g, nt, e14_0, e14_1);

            double best_v  = base_ev;
            double best_pw = base_pw;

            for (int hi = 0; hi < n_uniq; hi++) {
                int x = hand_tiles[hi];
                if (x == k) continue;
                int gx = V2_TG[x];
                c[x]--;
                idxs[gx] -= V2_TD[x];

                const int8_t *xb0 = (gx < 3) ? (g_suit_s0 + idxs[gx] * 5) : (g_hon_s0 + idxs[gx] * 5);
                const int8_t *xb1 = (gx < 3) ? (g_suit_s1 + idxs[gx] * 5) : (g_hon_s1 + idxs[gx] * 5);
                int keep = shanten_improves_excl(e14_0[gx], e14_1[gx], xb0, xb1, n_melds, max_g, sh14_gen + 1);
                if (!keep && act_7p) {
                    keep = (shanten_7p_v2(c, 0, P->strict_7p, nt) <= sh14_7p);
                }
                if (!keep && act_tt) {
                    keep = (fc_shanten_toitoi_v2(c, n_melds, P->has_chi, nt) <= sh14_tt);
                }
                if (!keep && act_qys) {
                    int xqg = 99, xq7 = 99, xqt = 99;
                    v2_suit_qys_shanten(c, idxs[best_s], n_melds, best_s, P, &xqg, &xq7, &xqt);
                    keep = (xqg <= sh14_qg) || (xq7 <= sh14_q7) || (xqt <= sh14_qt);
                }

                if (keep) {
                    u_loc[x]++;
                    double pwx = 0.0;
                    double vx = v2_leaf_eval13(c, own_meld_counts, u_loc,
                                               idxs[0], idxs[1], idxs[2], idxs[3],
                                               rem_real, rem_eff, rs_real, rs_eff,
                                               n_melds, own_meld_suits_mask, next_rounds,
                                               P, use_ref, &pwx, NULL);
                    u_loc[x]--;
                    if (vx > best_v) {
                        best_v  = vx;
                        best_pw = pwx;
                    }
                }

                idxs[gx] += V2_TD[x];
                c[x]++;
            }

            rem_real[k] = old_rr;
            rem_eff[k]  = old_re;
            ev_after_draw += pk * best_v;
            pw_after_draw += pk * best_pw;
        }

        idxs[gk] -= V2_TD[k];
        c[k]--;
    }

    double ev_total = P->gamma * ev_after_draw;
    double pw_total = P->gamma * pw_after_draw;

    /* 1-ply opponent-peng option at sh0 == 1 */
    if (P->allow_peng && sh0 == 1 && P->wall_rem > 0 && P->ron_mult_unl > 0.0 && n_melds < 4) {
        int pair_tiles[14];
        double pair_p[14];
        int n_pairs = 0;
        double p_peng_sum = 0.0;
        for (int k = 0; k < nt; k++) {
            if (c[k] == 2 && rem_real[k] > 0) {
                double lam_pk = (0.55 * P->ron_mult_unl * (double)rem_real[k]
                                 * tile_ron_supply(k, u_loc[k])) / rem_sum_real;
                double pk_peng = (lam_pk > 0.0) ? (1.0 - exp(-lam_pk)) : 0.0;
                if (pk_peng > 0.0) {
                    pair_tiles[n_pairs] = k;
                    pair_p[n_pairs] = pk_peng;
                    p_peng_sum += pk_peng;
                    n_pairs++;
                }
            }
        }
        if (n_pairs > 0) {
            if (p_peng_sum > 0.70) {
                double sc = 0.70 / p_peng_sum;
                for (int pi = 0; pi < n_pairs; pi++) pair_p[pi] *= sc;
                p_peng_sum = 0.70;
            }
            int om_loc[34];
            for (int t = 0; t < 34; t++) {
                om_loc[t] = own_meld_counts ? own_meld_counts[t] : 0;
            }
            V2Params P_peng = *P;
            P_peng.allow_7p = 0;
            V2RefCache peng_ref;
            v2_build_ref_cache(&peng_ref, rs_real_next, rs_eff_next, rounds, &P_peng);
            double flex_peng = 0.12 * (double)(P->base_win_unit > 0 ? P->base_win_unit : 1);
            int max_g_p = 4 - (n_melds + 1);
            if (max_g_p < 0) max_g_p = 0;

            double ev_draw_b = ev_total;
            double pw_draw_b = pw_total;
            ev_total = (1.0 - p_peng_sum) * ev_draw_b;
            pw_total = (1.0 - p_peng_sum) * pw_draw_b;

            for (int pi = 0; pi < n_pairs; pi++) {
                int k = pair_tiles[pi];
                int gk = V2_TG[k];
                int new_suits_mask = own_meld_suits_mask | (1 << gk);

                c[k] -= 2;
                idxs[gk] -= 2 * V2_TD[k];
                om_loc[k] += 3;
                u_loc[k] += 3;
                int old_rr = rem_real[k];
                double old_re = rem_eff[k];
                if (rem_real[k] > 0) rem_real[k]--;
                double new_re = old_re - 1.0;
                if (new_re < 0.0) new_re = 0.0;
                rem_eff[k] = new_re;
                double rs_real_p = rem_sum_real - (old_rr > 0 ? 1.0 : 0.0);
                if (rs_real_p < 1.0) rs_real_p = 1.0;
                double rs_eff_p = rem_sum_eff - (old_re - new_re);
                if (rs_eff_p < 1.0) rs_eff_p = 1.0;
                const V2RefCache *use_peng_ref = (old_rr > 0 && old_re >= 1.0) ? &peng_ref : NULL;

                int8_t ep0[4][5], ep1[4][5];
                build_excl_sh_dp_and_sh(idxs[0], idxs[1], idxs[2], idxs[3],
                                        n_melds + 1, max_g_p, nt, ep0, ep1);

                double best_vp = -1.0;
                double best_pwp = 0.0;
                for (int hi = 0; hi < n_uniq; hi++) {
                    int x = hand_tiles[hi];
                    if (x == k) continue;
                    int gx = V2_TG[x];
                    c[x]--;
                    idxs[gx] -= V2_TD[x];

                    const int8_t *xb0 = (gx < 3) ? (g_suit_s0 + idxs[gx] * 5) : (g_hon_s0 + idxs[gx] * 5);
                    const int8_t *xb1 = (gx < 3) ? (g_suit_s1 + idxs[gx] * 5) : (g_hon_s1 + idxs[gx] * 5);
                    int shx = shanten_from_excl(ep0[gx], ep1[gx], xb0, xb1, n_melds + 1, max_g_p);
                    if (shx <= 1 || (act_qys && gk == best_s && gx != best_s)) {
                        u_loc[x]++;
                        double pwx = 0.0;
                        double vx = v2_leaf_eval13(c, om_loc, u_loc,
                                                   idxs[0], idxs[1], idxs[2], idxs[3],
                                                   rem_real, rem_eff, rs_real_p, rs_eff_p,
                                                   n_melds + 1, new_suits_mask, rounds,
                                                   &P_peng, use_peng_ref, &pwx, NULL);
                        u_loc[x]--;
                        if (vx > best_vp) {
                            best_vp = vx;
                            best_pwp = pwx;
                        }
                    }

                    idxs[gx] += V2_TD[x];
                    c[x]++;
                }

                rem_real[k] = old_rr;
                rem_eff[k]  = old_re;
                u_loc[k] -= 3;
                om_loc[k] -= 3;
                idxs[gk] += 2 * V2_TD[k];
                c[k] += 2;

                double eff_vp = best_vp - flex_peng;
                if (best_vp >= 0.0 && eff_vp > ev_draw_b) {
                    ev_total += pair_p[pi] * eff_vp;
                    pw_total += pair_p[pi] * best_pwp;
                } else {
                    ev_total += pair_p[pi] * ev_draw_b;
                    pw_total += pair_p[pi] * pw_draw_b;
                }
            }
        }
    }

    if (out_p_win) *out_p_win = pw_total;
    return ev_total;
}

/* Batch evaluate all unique legal discards of a 14-tile (or 14-3*n_melds) hand. */
void fc_v2_score_discards(const int *counts14, const int *own_meld_counts, const int *used,
                          int n_melds, int own_meld_suits_mask,
                          const V2Params *P,
                          double *out_ev, int *out_has_legal_wait,
                          int *out_live_waits, double *out_p_win) {
    if (!g_initialized) fc_init();
    for (int t = 0; t < 34; t++) {
        out_ev[t] = -1.0;
        out_has_legal_wait[t] = 0;
        out_live_waits[t] = 0;
        out_p_win[t] = 0.0;
    }
    if (n_melds < 0 || n_melds > 4) return;

    int nt = clamp_ntiles(P->n_tiles);
    int c[34];
    int u[34];
    int sk14[3] = {0, 0, 0};
    for (int t = 0; t < 34; t++) {
        c[t] = (t < nt) ? counts14[t] : 0;
        u[t] = (t < nt && used) ? used[t] : (t < nt ? 0 : 4);
        if (t < 27) sk14[t / 9] += c[t];
    }

    int idxs[4] = {
        suit_idx(c, 0), suit_idx(c, 9), suit_idx(c, 18), honor_idx(c)
    };
    int max_g = 4 - n_melds;
    if (max_g < 0) max_g = 0;
    int8_t e14_0[4][5], e14_1[4][5];
    build_excl_sh_dp(idxs[0], idxs[1], idxs[2], idxs[3], max_g, e14_0, e14_1);

    int disc_sg[34], disc_s7[34], disc_st[34], disc_sq[34][3];
    int min_sg = 99, min_s7 = 99, min_st = 99;
    int min_sq[3] = {99, 99, 99};

    for (int d = 0; d < nt; d++) {
        disc_sg[d] = 99; disc_s7[d] = 99; disc_st[d] = 99;
        disc_sq[d][0] = 99; disc_sq[d][1] = 99; disc_sq[d][2] = 99;
        if (c[d] <= 0) continue;

        int gd = V2_TG[d];
        c[d]--;
        idxs[gd] -= V2_TD[d];

        const int8_t *db0 = (gd < 3) ? (g_suit_s0 + idxs[gd] * 5) : (g_hon_s0 + idxs[gd] * 5);
        const int8_t *db1 = (gd < 3) ? (g_suit_s1 + idxs[gd] * 5) : (g_hon_s1 + idxs[gd] * 5);
        int sg = shanten_from_excl(e14_0[gd], e14_1[gd], db0, db1, n_melds, max_g);
        int s7 = (P->allow_7p && n_melds == 0) ? shanten_7p_v2(c, 0, P->strict_7p, nt) : 99;
        int st = (P->enable_yaku_branches && !P->has_chi && P->mult_toitoi > 1)
                 ? fc_shanten_toitoi_v2(c, n_melds, P->has_chi, nt) : 99;

        disc_sg[d] = sg;
        disc_s7[d] = s7;
        disc_st[d] = st;
        if (sg < min_sg) min_sg = sg;
        if (s7 < min_s7) min_s7 = s7;
        if (st < min_st) min_st = st;

        if (P->enable_yaku_branches && P->mult_qingyise > 1) {
            for (int s = 0; s < 3; s++) {
                if ((own_meld_suits_mask & ~(1 << s)) != 0) continue;
                int qm = v2_suit_qys_shanten(c, idxs[s], n_melds, s, P, NULL, NULL, NULL);
                disc_sq[d][s] = qm;
                if (qm < min_sq[s]) min_sq[s] = qm;
            }
        }

        idxs[gd] += V2_TD[d];
        c[d]++;
    }

    int min_sh_all = min_sg < min_s7 ? min_sg : min_s7;
    int max_yaku_act = min_sh_all + 2;
    if (max_yaku_act > 4) max_yaku_act = 4;

    /* Identify best eligible Chinitsu suit s* for active branch pruning check */
    int act_7p = (P->enable_yaku_branches && P->allow_7p && n_melds == 0 && min_s7 <= max_yaku_act);
    int act_tt = (P->enable_yaku_branches && !P->has_chi && P->mult_toitoi > 1 && min_st <= max_yaku_act);
    int best_s = -1, best_sq = 99;
    if (P->enable_yaku_branches && P->mult_qingyise > 1) {
        for (int s = 0; s < 3; s++) {
            if (min_sq[s] < best_sq) {
                best_sq = min_sq[s];
                best_s = s;
            }
        }
    }
    int act_qys = (best_s >= 0 && (best_sq <= max_yaku_act || (best_sq <= 4 && sk14[best_s] >= 9)));

    for (int d = 0; d < nt; d++) {
        if (c[d] <= 0) continue;
        c[d]--;
        u[d]++; /* Deduct self-discard d from remaining wall */

        int sh_d = disc_sg[d] < disc_s7[d] ? disc_sg[d] : disc_s7[d];
        if (sh_d == 0) {
            V2WaitInfo W;
            fc_v2_waits(c, own_meld_counts, u, n_melds, own_meld_suits_mask, P, &W);
            out_has_legal_wait[d] = W.has_legal_wait;
            out_live_waits[d]     = W.live_copies;
        }

        int at_min = (disc_sg[d] == min_sg)
                  || (act_7p && disc_s7[d] == min_s7)
                  || (act_tt && disc_st[d] == min_st)
                  || (act_qys && disc_sq[d][best_s] == best_sq);

        int allow_expand;
        if (min_sg >= 2) {
            /* At min_sg >= 2, only expand discards at min_sh on >=1 active branch */
            allow_expand = at_min;
        } else {
            int keep_gen = (disc_sg[d] <= min_sg + 1);
            int keep_7p  = (act_7p && disc_s7[d] <= min_s7 + 1);
            int keep_tt  = (act_tt && disc_st[d] <= min_st + 1);
            int keep_qys = (act_qys && disc_sq[d][best_s] <= best_sq + 1);
            allow_expand = keep_gen || keep_7p || keep_tt || keep_qys;
        }

        V2Params P_d = *P;
        if (!allow_expand) {
            /* Strictly dominated on all active branches: fast 0-ply leaf (still accurate for Betaori!) */
            P_d.expand_improve = -1;
        } else if (P->expand_improve == 1 && !at_min) {
            P_d.expand_improve = 0;
        }

        double pw = 0.0;
        out_ev[d] = fc_v2_eval13(c, own_meld_counts, u, n_melds, own_meld_suits_mask, &P_d, &pw);
        out_p_win[d] = pw;

        u[d]--;
        c[d]++;
    }
}

/* 1-ply continuation EV for declining tenpai and trying to upgrade next turn
 * (with immediate ron & tsumo disabled).
 */
double fc_v2_tenpai_stay_eval13(const int *counts13, const int *own_meld_counts, const int *used,
                                int n_melds, int own_meld_suits_mask,
                                const V2Params *P) {
    if (!g_initialized) fc_init();
    if (n_melds < 0 || n_melds > 4 || P->wall_rem <= 0) return 0.0;

    int nt = clamp_ntiles(P->n_tiles);
    int c[34];
    int u_loc[34];
    int rem_real[34];
    double rem_eff[34];
    double raw_sum_real = 0.0;
    double raw_sum_eff  = 0.0;

    for (int t = 0; t < 34; t++) {
        if (t < nt) {
            c[t] = counts13[t];
            u_loc[t] = used ? used[t] : 0;
            int own_m = own_meld_counts ? own_meld_counts[t] : 0;
            int vis_ext = u_loc[t] > own_m ? u_loc[t] : own_m;
            int rr = 4 - vis_ext - c[t];
            if (rr < 0) rr = 0;
            int r0 = 4 - own_m - c[t];
            if (r0 < 0) r0 = 0;
            rem_real[t] = rr;
            rem_eff[t]  = (1.0 - P->used_alpha) * (double)rr + P->used_alpha * (double)r0;
            raw_sum_real += (double)rr;
            raw_sum_eff  += rem_eff[t];
        } else {
            c[t] = 0;
            u_loc[t] = 4;
            rem_real[t] = 0;
            rem_eff[t]  = 0.0;
        }
    }

    if (raw_sum_real <= 0.0) return 0.0;

    double hidden_deduct = 4.0 * (double)(P->opp_hidden_ankans > 0 ? P->opp_hidden_ankans : 0);
    double rem_sum_real = raw_sum_real - hidden_deduct;
    if (rem_sum_real < 1.0) rem_sum_real = 1.0;
    double rem_sum_eff = raw_sum_eff - hidden_deduct;
    if (rem_sum_eff < 1.0) rem_sum_eff = 1.0;

    int rounds = P->wall_rem / 4;
    int next_rounds = rounds > 1 ? rounds - 1 : 1;

    int idxs[4] = {
        suit_idx(c, 0), suit_idx(c, 9), suit_idx(c, 18), honor_idx(c)
    };

    /* Baseline: tsumogiri k and lock current hand next turn */
    V2WaitInfo W0;
    fc_v2_waits(c, own_meld_counts, u_loc, n_melds, own_meld_suits_mask, P, &W0);
    double base_ev_next = v2_locked_tenpai_ev(c, own_meld_counts, u_loc, &W0,
                                              rem_sum_real, next_rounds, P, NULL);

    int max_g = 4 - n_melds;
    if (max_g < 0) max_g = 0;
    double inv_denom = 1.0 / raw_sum_real;
    double ev_after_draw = 0.0;

    for (int k = 0; k < nt; k++) {
        int rk = rem_real[k];
        if (rk <= 0 || c[k] >= 4) continue;
        double pk = (double)rk * inv_denom;

        int gk = V2_TG[k];
        c[k]++;
        idxs[gk] += V2_TD[k];

        int old_rr = rem_real[k];
        double old_re = rem_eff[k];
        rem_real[k]--;
        double new_re = old_re - 1.0;
        if (new_re < 0.0) new_re = 0.0;
        rem_eff[k] = new_re;
        double rs_real = rem_sum_real - 1.0;
        if (rs_real < 1.0) rs_real = 1.0;
        double rs_eff = rem_sum_eff - (old_re - new_re);
        if (rs_eff < 1.0) rs_eff = 1.0;

        int8_t e14_0[4][5], e14_1[4][5];
        build_excl_sh_dp(idxs[0], idxs[1], idxs[2], idxs[3], max_g, e14_0, e14_1);

        /* Immediate tsumo is DISABLED: we must discard some x (including possibly k -> base_ev_next) */
        double best_v = base_ev_next;

        for (int x = 0; x < nt; x++) {
            if (c[x] <= 0 || x == k) continue;
            int gx = V2_TG[x];
            c[x]--;
            idxs[gx] -= V2_TD[x];

            const int8_t *xb0 = (gx < 3) ? (g_suit_s0 + idxs[gx] * 5) : (g_hon_s0 + idxs[gx] * 5);
            const int8_t *xb1 = (gx < 3) ? (g_suit_s1 + idxs[gx] * 5) : (g_hon_s1 + idxs[gx] * 5);
            int shx_gen = shanten_from_excl(e14_0[gx], e14_1[gx], xb0, xb1, n_melds, max_g);
            int shx_7p  = (P->allow_7p && n_melds == 0) ? shanten_7p_v2(c, 0, P->strict_7p, nt) : 99;
            int shx = shx_gen < shx_7p ? shx_gen : shx_7p;

            if (shx <= 1) {
                u_loc[x]++;
                double vx = v2_leaf_eval13(c, own_meld_counts, u_loc,
                                           idxs[0], idxs[1], idxs[2], idxs[3],
                                           rem_real, rem_eff, rs_real, rs_eff,
                                           n_melds, own_meld_suits_mask, next_rounds,
                                           P, NULL, NULL, NULL);
                u_loc[x]--;
                if (vx > best_v) best_v = vx;
            }

            idxs[gx] += V2_TD[x];
            c[x]++;
        }

        rem_real[k] = old_rr;
        rem_eff[k]  = old_re;
        idxs[gk] -= V2_TD[k];
        c[k]--;

        ev_after_draw += pk * best_v;
    }

    return P->gamma * ev_after_draw;
}
