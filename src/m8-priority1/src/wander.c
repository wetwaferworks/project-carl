/* wander.c - WANDER curiosity & stagnation module (Project Marine M5.2).
 * Replaces turn_only_streak with windowed spatial progress detection and
 * transient muzzle-flash/HUD masking so stationary rotation, TURN+WAIT
 * alternation, and stationary firing earn zero novelty reward. */
#include "wander.h"

#include <math.h>
#include <string.h>

#define WANDER_MIN_WINDOW_DISP 24.0   /* net map units over W=12 steps */
#define WANDER_MIN_STEP_DISP    4.0   /* immediate step displacement for early steps */
#define WANDER_MIN_FIRE_DISP    8.0   /* required displacement during fire cooldown */

static float w_clampf(float x, float lo, float hi)
{
    return x < lo ? lo : (x > hi ? hi : x);
}

/* Quantized 64-bit FNV-1a signature of the 8x4 observation grid.
 * Masks row 3 (indices 24..31: Doom status bar / HUD + lower weapon sprite)
 * and center-lower weapon/muzzle-flash cells (19, 20) so transient HUD or
 * weapon-flash changes do not generate spurious novel signatures. */
static uint64_t obs_signature(const int32_t obs[WANDER_OBS_LEN])
{
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < 24; i++) {
        if (i == 19 || i == 20) continue; /* weapon/muzzle-flash center region */
        uint8_t q = (uint8_t)((obs[i] < 0 ? 0 : (obs[i] > 127 ? 127 : obs[i])) >> 3);
        h ^= (uint64_t)q;
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

/* Bounded open-addressed lookup/insert with deterministic eviction of oldest slot if full. */
static uint16_t hist_touch(wander_ctx_t *w, uint64_t sig, uint16_t step)
{
    uint32_t mask = WANDER_HIST_SIZE - 1;
    uint32_t idx = (uint32_t)(sig ^ (sig >> 32)) & mask;
    int oldest = -1;
    uint16_t oldest_age = 0;
    for (uint32_t p = 0; p < 16; p++) {
        uint32_t s = (idx + p) & mask;
        if (w->hist[s].sig == sig) {
            uint16_t prev = w->hist[s].count;
            if (w->hist[s].count < 65535u) w->hist[s].count++;
            w->hist[s].last_step = step;
            return prev;
        }
        if (w->hist[s].sig == 0) {
            w->hist[s].sig = sig;
            w->hist[s].count = 1;
            w->hist[s].last_step = step;
            return 0;
        }
        uint16_t age = (uint16_t)(step - w->hist[s].last_step);
        if (oldest < 0 || age > oldest_age) { oldest = (int)s; oldest_age = age; }
    }
    w->hist[oldest].sig = sig;
    w->hist[oldest].count = 1;
    w->hist[oldest].last_step = step;
    return 0;
}

void wander_init(wander_ctx_t *w, wander_arm_t arm, float curiosity_weight)
{
    memset(w, 0, sizeof(*w));
    w->arm = arm;
    w->base_weight = (arm == WANDER_ARM_W0 || arm == WANDER_ARM_W1) ? 0.0f : w_clampf(curiosity_weight, 0.0f, 1.0f);
    w->episode_cap = 8.0f; /* strictly dominated by +50 level completion */
    wander_reset(w);
}

void wander_set_intrinsic_recal(wander_ctx_t *w, int enabled)
{
    w->intrinsic_recal = enabled ? 1 : 0;
}

float wander_last_legacy_step(const wander_ctx_t *w)
{
    return w->last_legacy_step;
}

/* M7 rational diminishing-returns curve: f(x) = A * x / (H + x).
 * Strictly increasing, concave, f(0) = 0, approaches A but never reaches it,
 * so there is no flat episode cap. A = 6.0 keeps intrinsic on the same scale as
 * the other reward sources; H = 4.0 is the raw intrinsic total at which the
 * recalibrated reward reaches A/2. */
#define M7_INTR_ASYMPTOTE 6.0f
#define M7_INTR_HALF      4.0f

static float m7_intrinsic_curve(float x)
{
    if (x <= 0.0f) return 0.0f;
    return M7_INTR_ASYMPTOTE * x / (M7_INTR_HALF + x);
}

void wander_reset(wander_ctx_t *w)
{
    wander_arm_t arm = w->arm;
    float bw = w->base_weight;
    float cap = w->episode_cap;
    int recal = w->intrinsic_recal;
    memset(w, 0, sizeof(*w));
    w->arm = arm;
    w->base_weight = bw;
    w->episode_cap = cap;
    w->intrinsic_recal = recal;
    w->st.mode = WANDER_IDLE;
    w->st.exploration_weight = bw;
    w->last_action = -1;
}

float wander_step(wander_ctx_t *w, const int32_t obs[WANDER_OBS_LEN], int action,
                  int action_is_turn, int action_is_move, int action_is_fire,
                  double player_x, double player_y, int unique_areas,
                  float goal_priority_suppress, int threat_active,
                  float *out_frame_diff)
{
    (void)action_is_turn;
    (void)action_is_move;

    uint64_t sig = obs_signature(obs);
    float frame_diff = 0.0f;
    if (w->have_last) {
        int sum_abs = 0;
        int n_cells = 0;
        /* Measure visual diff over the same non-HUD, non-weapon-flash cells */
        for (int i = 0; i < 24; i++) {
            if (i == 19 || i == 20) continue;
            int d = obs[i] - w->last_obs[i];
            sum_abs += d < 0 ? -d : d;
            n_cells++;
        }
        frame_diff = n_cells > 0 ? (float)sum_abs / (float)(n_cells * 127) : 0.0f;
    } else {
        frame_diff = 0.0f;
    }
    if (out_frame_diff) *out_frame_diff = frame_diff;

    w->st.observations_seen++;
    uint16_t step16 = (uint16_t)(w->st.observations_seen & 0xFFFFu);

    /* Action streaks & fire-flash cooldown */
    if (action == w->last_action) w->same_action_streak++;
    else w->same_action_streak = 1;
    w->last_action = action;

    if (action_is_fire) w->fire_cooldown = 2;
    else if (w->fire_cooldown > 0) w->fire_cooldown--;

    if (frame_diff < 0.025f) w->low_diff_streak++;
    else w->low_diff_streak = 0;

    /* M5.2: Windowed spatial progress detection over last W=12 decision steps */
    double step_disp = 0.0;
    if (w->have_last_pos) {
        double dx = player_x - w->last_x;
        double dy = player_y - w->last_y;
        step_disp = sqrt(dx * dx + dy * dy);
    }
    w->last_x = player_x;
    w->last_y = player_y;
    w->have_last_pos = 1;

    /* Oldest entry in the W=12 window */
    int oldest_idx = (w->win_fill < WANDER_PROG_WINDOW) ? 0 : w->win_pos;
    double net_disp = 0.0;
    int area_gained = 0;
    if (w->win_fill > 0) {
        double dx = player_x - w->win_x[oldest_idx];
        double dy = player_y - w->win_y[oldest_idx];
        net_disp = sqrt(dx * dx + dy * dy);
        area_gained = (unique_areas > w->win_areas[oldest_idx]) ? 1 : 0;
    }

    w->win_x[w->win_pos] = player_x;
    w->win_y[w->win_pos] = player_y;
    w->win_areas[w->win_pos] = unique_areas;
    w->win_pos = (w->win_pos + 1) % WANDER_PROG_WINDOW;
    if (w->win_fill < WANDER_PROG_WINDOW) w->win_fill++;

    /* Require real spatial progress: net displacement >= 24 units or new area cell
     * within the window (or immediate displacement >= 4 units during the initial fill
     * when the player has just started moving). Stationary actions (TURN_L, TURN+WAIT,
     * FIRE_ONLY) have step_disp == 0, net_disp == 0, area_gained == 0 -> suppressed. */
    int has_spatial_progress = 0;
    if (area_gained || net_disp >= WANDER_MIN_WINDOW_DISP) {
        has_spatial_progress = 1;
    } else if (w->win_fill < WANDER_PROG_WINDOW && step_disp >= WANDER_MIN_STEP_DISP) {
        has_spatial_progress = 1;
    }

    /* Suppress transient muzzle-flash/weapon-fire novelty while stationary */
    int fire_flash_suppressed = (w->fire_cooldown > 0 && step_disp < WANDER_MIN_FIRE_DISP) ? 1 : 0;

    if (has_spatial_progress) w->no_progress_streak = 0;
    else w->no_progress_streak++;

    /* Oscillation detection in recent ring */
    int osc = 0;
    if (w->recent_fill >= 3) {
        int i2 = (w->recent_pos + WANDER_RECENT_RING - 2) % WANDER_RECENT_RING;
        int i3 = (w->recent_pos + WANDER_RECENT_RING - 3) % WANDER_RECENT_RING;
        if (w->recent_sigs[i2] == sig || w->recent_sigs[i3] == sig) osc = 1;
    }
    if (osc) w->oscillation_hits++;
    else if (w->oscillation_hits > 0) w->oscillation_hits--;

    w->recent_sigs[w->recent_pos] = sig;
    w->recent_actions[w->recent_pos] = action;
    w->recent_pos = (w->recent_pos + 1) % WANDER_RECENT_RING;
    if (w->recent_fill < WANDER_RECENT_RING) w->recent_fill++;

    memcpy(w->last_obs, obs, sizeof(w->last_obs));
    w->have_last = 1;

    int gate_suppressed = (w->arm >= WANDER_ARM_W3) && (!has_spatial_progress || fire_flash_suppressed);

    uint16_t prev_count = 0;
    if (!gate_suppressed) {
        prev_count = hist_touch(w, sig, step16);
    }

    float raw_novelty = gate_suppressed ? 0.0f : (1.0f / sqrtf(1.0f + (float)prev_count));
    float revisit_supp = gate_suppressed ? 0.0f : (1.0f / (1.0f + 0.75f * (float)prev_count));
    float rep = gate_suppressed ? 1.0f : ((prev_count > 0) ? w_clampf((float)prev_count / ((float)prev_count + 2.0f), 0.0f, 1.0f) : 0.0f);

    float spatial_factor = has_spatial_progress
        ? w_clampf((float)(net_disp / 64.0) + (area_gained ? 0.5f : 0.0f) + (float)(step_disp / 24.0), 0.25f, 1.0f)
        : 0.0f;
    float meaningful_progress = gate_suppressed ? 0.0f : w_clampf(frame_diff * 4.5f * spatial_factor, 0.0f, 1.0f);
    if (!gate_suppressed && area_gained && meaningful_progress < 0.35f) {
        meaningful_progress = 0.35f;
    }

    if (gate_suppressed) {
        w->st.suppressed_observations++;
        w->st.repeated_observations++;
    } else if (prev_count == 0) {
        w->st.novel_observations++;
    } else {
        w->st.repeated_observations++;
    }

    /* Stagnation detection */
    int stagnating = (w->no_progress_streak >= 6)
                  || (w->same_action_streak >= 8)
                  || (w->low_diff_streak >= 5)
                  || (w->oscillation_hits >= 3);
    if (stagnating) w->st.stagnation_ticks++;
    else if (w->st.stagnation_ticks > 2) w->st.stagnation_ticks -= 2;
    else w->st.stagnation_ticks = 0;

    /* Curiosity formulation per arm */
    float curiosity = 0.0f;
    float eff_weight = w->base_weight;
    if (w->arm == WANDER_ARM_W0 || w->arm == WANDER_ARM_W1) {
        curiosity = 0.0f;
        eff_weight = 0.0f;
    } else if (w->arm == WANDER_ARM_W2) {
        curiosity = w_clampf(raw_novelty, 0.0f, 1.0f);
    } else if (w->arm == WANDER_ARM_W3) {
        curiosity = w_clampf(raw_novelty * meaningful_progress * revisit_supp, 0.0f, 1.0f);
    } else { /* WANDER_ARM_W4 */
        float supp = w_clampf(goal_priority_suppress, 0.0f, 0.85f);
        eff_weight = w->base_weight * (1.0f - supp);
        curiosity = w_clampf(raw_novelty * meaningful_progress * revisit_supp, 0.0f, 1.0f);
    }

    float step_rew = eff_weight * curiosity;
    if (w->episode_reward_sum + step_rew > w->episode_cap)
        step_rew = w_clampf(w->episode_cap - w->episode_reward_sum, 0.0f, w->episode_cap);
    w->episode_reward_sum += step_rew;

    if (w->intrinsic_recal) {
        /* M7: the legacy capped accounting is tracked separately (goal layer input,
         * so goal decisions stay identical to M6); the training reward uses the
         * smooth diminishing-returns curve of the uncapped total. */
        float raw_step = eff_weight * curiosity;
        float legacy_step = raw_step;
        float prev_curve;
        if (w->legacy_reward_sum + legacy_step > w->episode_cap)
            legacy_step = w_clampf(w->episode_cap - w->legacy_reward_sum, 0.0f, w->episode_cap);
        w->legacy_reward_sum += legacy_step;
        w->last_legacy_step = legacy_step;
        w->last_raw_step = raw_step;
        w->raw_reward_sum += raw_step;
        prev_curve = w->recal_reward_sum;
        w->recal_reward_sum = m7_intrinsic_curve(w->raw_reward_sum);
        step_rew = w->recal_reward_sum - prev_curve;
        if (step_rew < 0.0f) step_rew = 0.0f;
        w->episode_reward_sum = w->recal_reward_sum;
        w->st.exploration_reward = w->episode_reward_sum;
    } else {
        w->last_legacy_step = step_rew;
    }

    /* Behavioral mode transitions (context only, never overrides actions) */
    uint32_t next_mode = WANDER_EXPLORE;
    if (w->arm == WANDER_ARM_W0) {
        next_mode = WANDER_IDLE;
    } else if (threat_active && w->arm == WANDER_ARM_W4) {
        next_mode = WANDER_ENGAGE;
    } else if (w->st.stagnation_ticks >= 10) {
        next_mode = WANDER_RECOVER;
    } else if (raw_novelty > 0.65f && meaningful_progress > 0.20f) {
        next_mode = WANDER_INVESTIGATE;
    } else if (meaningful_progress > 0.10f) {
        next_mode = WANDER_EXPLORE;
    } else {
        next_mode = WANDER_NAVIGATE;
    }

    if (next_mode == w->st.mode) w->st.ticks_in_mode++;
    else { w->st.mode = next_mode; w->st.ticks_in_mode = 1; }

    w->st.novelty = raw_novelty;
    w->st.curiosity = curiosity;
    w->st.repetition = rep;
    w->st.progress = meaningful_progress;
    w->st.exploration_weight = eff_weight;
    w->st.exploration_reward = w->episode_reward_sum;
    return step_rew;
}

const char *wander_mode_name(uint32_t mode)
{
    static const char *const names[6] = {
        "IDLE", "EXPLORE", "INVESTIGATE", "NAVIGATE", "ENGAGE", "RECOVER"
    };
    return mode < 6 ? names[mode] : "?";
}

const char *wander_arm_name(wander_arm_t arm)
{
    static const char *const names[5] = { "w0", "w1", "w2", "w3", "w4" };
    return (arm >= 0 && arm < 5) ? names[arm] : "w0";
}
