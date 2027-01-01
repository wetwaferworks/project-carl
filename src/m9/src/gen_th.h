/* gen_th.h - the Timing Handshake executor layer for Project
 * Carl (Timing Handshake design, TIMING-HANDSHAKE-CARL-DESIGN.md;
 * adopted by JD's word of 2027-01-01 13:21 EST).
 *
 * The handshake proper lives here, in Carl-side code: phase
 * sequencing, fixed job lists, boundary reductions, and the
 * WAIT / FREEZE policies. The vendored Mjolnir executor
 * (mj_par_for, unedited) runs the element-range jobs inside a
 * phase; its join is the phase boundary. Nothing crosses a
 * boundary except completed per-job slots, and no phase opens
 * until every job of the previous phase has rendezvoused:
 * deadline-skip does not exist in this layer.
 *
 * Determinism contract (design Section 5): partitions and
 * reduction orders are fixed by the protocol, never by thread
 * scheduling. Thread count is an execution parameter recorded
 * in run manifests (threads requested / effective); it must
 * not move any number. The partition rules R1 to R5 are
 * implemented by the callers of this layer (row-block and
 * element-range jobs at output granularity, boundary
 * reductions serial, per-job scratch and diagnostic slots,
 * the stateless draw untouched).
 *
 * Job-size floor: a parallel-for whose total work (units x
 * work per unit) falls below GEN_TH_WORK_FLOOR runs as one
 * job on the calling thread, inside the same phase, under the
 * same rules. The floor is an execution parameter; it cannot
 * move a number, only the wall clock. Set at implementation
 * time from the design's Section 8 reasoning (threading has a
 * price per rendezvous; nobody measured it at 512-element
 * granularity, so small operations stay serial).
 *
 * Allocation discipline: this layer allocates nothing, ever.
 * Job lists and per-job contexts are the caller's, acquired at
 * the caller's declaration scope.
 *
 * Rule 9 as amended by D1: the only function pointers in the
 * threaded build are the job functions in this layer's job
 * lists and mj_par's executor callback: dispatch tables filled
 * once at phase construction, never mutated during a phase.
 */
#ifndef GEN_TH_H
#define GEN_TH_H

#include <stdint.h>

#include "mjolnir/mj_par.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Total-work floor for a parallel-for, in work units (the
 * caller names the unit: MACs per row for a matvec, elements
 * for a batch operation). Below this, one serial job. */
#define GEN_TH_WORK_FLOOR 262144u

/* Thread configuration. Requested is what the caller asked
 * for (0 means the processor count, Mjolnir's rule); effective
 * is the clamped value the executor will use, in
 * [1, MJ_PAR_THREADS_MAX]. Both are recorded in manifests as
 * metadata. Default at process start: 1 (the serial record's
 * configuration), so an unconfigured process is the serial
 * implementation. */
void gen_th_set_threads(unsigned requested);
unsigned gen_th_threads_requested(void);
unsigned gen_th_threads_effective(void);

/* Phase trace: when on, every job's start and completion and
 * every phase boundary is written to stderr and flushed, so a
 * phase that never completes leaves a record naming the phase
 * and the job it is waiting on (the FREEZE diagnostic). Off by
 * default; failure diagnostics (gen_th_run_jobs) print either
 * way. Trace is reporting only; it is never data. */
void gen_th_set_trace(int on);
int gen_th_trace(void);

/* A parallel-for over [0, n) under the job-size floor: the
 * caller's job function computes each output in [lo, hi) by
 * the same arithmetic the serial code uses for that output
 * (design rule R1). With one effective thread, or below the
 * floor, the job runs once over the whole range on the
 * calling thread. */
void gen_th_par_for(uint32_t n, uint64_t work_per_unit,
		    mj_par_fn fn, void *ctx);

/* One explicit job in a phase's fixed job list. The list is a
 * function of the protocol and the phase, never of timing:
 * the same list, in the same order, at any thread count. A
 * job writes only its own slots and records its outcome in
 * its own status field (0 = success). */
typedef int (*gen_th_job_fn)(void *ctx);
typedef struct gen_th_job {
	const char *name;
	gen_th_job_fn run;
	void *ctx;
	int status;
} gen_th_job;

/* Run a phase's job list to its boundary and rendezvous.
 * Jobs are pulled from the fixed list by the executor's
 * workers; the call returns only when every job has
 * reported. Returns 0 when every job's status is 0. On the
 * first failed job (in list order, never completion order) a
 * FREEZE diagnostic naming the phase and the job is written
 * to stderr and the job's 1-based list index is returned:
 * the phase does not commit, and the failure surfaces to the
 * caller as an incident in kind. A job that never reports
 * never lets this call return: the run FREEZEs at the
 * boundary, with the trace naming the phase and the job. */
int gen_th_run_jobs(const char *phase, gen_th_job *jobs,
		    uint32_t njobs);

#ifdef __cplusplus
}
#endif
#endif
