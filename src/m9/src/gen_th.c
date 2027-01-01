/* gen_th.c - the Timing Handshake executor layer.
 * See gen_th.h for the contract. This layer allocates
 * nothing, calls no library arithmetic, and knows nothing
 * about the model: it sequences phases and rendezvouses
 * jobs through the vendored Mjolnir executor, unedited. */
#include "gen_th.h"

#include <stdio.h>

static unsigned th_requested = 1;
static unsigned th_effective = 1;
static int th_trace_on = 0;

void gen_th_set_threads(unsigned requested)
{
	unsigned eff = requested ? requested : mj_par_cpus();
	if(eff > MJ_PAR_THREADS_MAX) eff = MJ_PAR_THREADS_MAX;
	if(eff == 0) eff = 1;
	th_requested = requested;
	th_effective = eff;
}

unsigned gen_th_threads_requested(void)
{
	return th_requested;
}

unsigned gen_th_threads_effective(void)
{
	return th_effective;
}

void gen_th_set_trace(int on)
{
	th_trace_on = on ? 1 : 0;
}

int gen_th_trace(void)
{
	return th_trace_on;
}

void gen_th_par_for(uint32_t n, uint64_t work_per_unit,
		    mj_par_fn fn, void *ctx)
{
	if(n == 0) return;
	if(th_effective <= 1 ||
	   (uint64_t)n * work_per_unit < (uint64_t)GEN_TH_WORK_FLOOR)
	{
		fn(ctx, 0, n);
		return;
	}
	mj_par_for(n, th_effective, fn, ctx);
}

/* The job-list pull: each worker takes its contiguous share
 * of the fixed list (Mjolnir's static partition over the job
 * indices), runs each job whole, and records the outcome in
 * the job's own status slot. Assignment cannot affect any
 * result: jobs write disjoint slots, and the boundary scan
 * below reads the list in list order. */
typedef struct th_jobs_ctx {
	const char *phase;
	gen_th_job *jobs;
} th_jobs_ctx;

static void th_jobs_pull(void *vctx, uint32_t lo, uint32_t hi)
{
	th_jobs_ctx *c = (th_jobs_ctx *)vctx;
	for(uint32_t i = lo; i < hi; i++)
	{
		gen_th_job *j = &c->jobs[i];
		if(th_trace_on)
		{
			fprintf(stderr, "TH JOB START phase=%s job=%s\n",
				c->phase, j->name);
			fflush(stderr);
		}
		j->status = j->run(j->ctx);
		if(th_trace_on)
		{
			fprintf(stderr, "TH JOB DONE phase=%s job=%s "
					"status=%d\n",
				c->phase, j->name, j->status);
			fflush(stderr);
		}
	}
}

int gen_th_run_jobs(const char *phase, gen_th_job *jobs,
		    uint32_t njobs)
{
	th_jobs_ctx c;
	unsigned t;
	if(njobs == 0) return 0;
	c.phase = phase;
	c.jobs = jobs;
	t = th_effective;
	if(t > njobs) t = njobs;
	if(th_trace_on)
	{
		fprintf(stderr, "TH PHASE BEGIN phase=%s jobs=%u "
				"threads=%u\n",
			phase, njobs, t);
		fflush(stderr);
	}
	mj_par_for(njobs, t, th_jobs_pull, &c);
	for(uint32_t i = 0; i < njobs; i++)
	{
		if(jobs[i].status != 0)
		{
			fprintf(stderr, "TH FREEZE phase=%s job=%s "
					"status=%d\n",
				phase, jobs[i].name, jobs[i].status);
			fflush(stderr);
			return (int)i + 1;
		}
	}
	if(th_trace_on)
	{
		fprintf(stderr, "TH PHASE END phase=%s\n", phase);
		fflush(stderr);
	}
	return 0;
}
