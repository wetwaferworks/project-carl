/* Genesis miniature: the controlled task suite of
 * PROTOTYPE-CHARTER.md S3. All generators are fixed and seeded;
 * train/validation/test splits are disjoint by construction (distinct
 * seed streams); test data is never admitted to a learn() batch.
 * Generator version: GEN_TASK_GEN_VERSION. Changing a generator
 * invalidates comparisons and is prohibited mid-campaign.
 * MIT License, (c) 2026 Jaydee Wetwork / Wet Wafer Works. */
#ifndef GEN_TASKS_H
#define GEN_TASKS_H

#include "genesis/gen_genesis.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GEN_TASK_GEN_VERSION 1

enum gen_task { GEN_TASK_T1 = 1, GEN_TASK_T2 = 2, GEN_TASK_T3 = 3 };
enum gen_split { GEN_SPLIT_TRAIN = 0, GEN_SPLIT_VAL = 1,
                 GEN_SPLIT_TEST = 2 };

/* A generated dataset: caller-owned storage. Each example owns its
 * token arrays; free with gen_dataset_free. For T1/T3, xL and xR are
 * NULL (shared input). For T2, x is the shared filler sequence and
 * xL/xR are the per-side views (filler with p, resp. q, placed). */
typedef struct gen_dataset {
    gen_example *ex;
    int32_t *storage; /* one block backing all token arrays */
    size_t n;
    int T;
} gen_dataset;

int gen_dataset_generate(gen_dataset *ds, int task, int split,
                         size_t n, int T, uint64_t seed);
void gen_dataset_free(gen_dataset *ds);

/* Caller owned storage form of gen_dataset_generate (Power of
 * Ten Allocation Discipline, JD's amendment): the caller
 * allocates the example array (n elements) and the token storage
 * (n * arrays * T elements; arrays is 3 for GEN_TASK_T2, else 1)
 * once, at its own function declaration, passes both in for reuse
 * across calls, and keeps ownership of both on every path: this
 * form never frees them, and gen_dataset_free must not be called
 * on a dataset filled by it. On success ds points at the caller
 * storage. Validation failure returns -1 with ds untouched; a
 * rejected task returns -1 with ds->ex and ds->storage NULL and
 * n and T set, as the owning form leaves them. gen_dataset_
 * generate above is the owning convenience form: it allocates
 * and owns both buffers and is therefore not for use inside
 * loops. */
int gen_dataset_generate_into(gen_dataset *ds, int task, int split,
                              size_t n, int T, uint64_t seed,
                              gen_example *ex, int32_t *storage);

/* Mean loss and label accuracy of a model on a dataset. */
void gen_dataset_eval(const gen_model *m, const gen_config *cfg,
                      const gen_dataset *ds, float *loss_out,
                      float *acc_out);
/* Caller owned trace form of gen_dataset_eval, under the same
 * discipline as gen_forward_into: the caller allocates the trace
 * once at its function declaration through gen_trace_create and
 * passes it in for reuse across calls; the trace is neither
 * created nor released here. gen_dataset_eval above is the
 * owning convenience form: it creates and frees a trace per call
 * and is therefore not for use inside loops. */
void gen_dataset_eval_into(const gen_model *m, const gen_config *cfg,
                           const gen_dataset *ds, float *loss_out,
                           float *acc_out, gen_trace *tr);
/* The same for the Variant E control. For T2 the control's input is
 * the concatenation of the two views truncated to GEN_TMAX (it sees
 * everything in one stream). */
void gen_dataset_eval_e(const gen_model_e *m, const gen_dataset *ds,
                        int task, float *loss_out, float *acc_out);

#ifdef __cplusplus
}
#endif
#endif
