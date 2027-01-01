/* test_th_phase.c - Timing Handshake qualification Q6:
 * policy behavior under negative testing of the run's own
 * machinery (design Section 10). Three modes, driven by
 * gates/run_th_phase_tests.sh:
 *
 *   ok    three jobs succeed; the phase commits (COMMITTED
 *         printed) and gen_th_run_jobs returns 0.
 *   fail  the second job in list order fails; the phase must
 *         not commit, the FREEZE diagnostic names the phase
 *         and the job, and the return is the job's 1-based
 *         list index (2) even if a later job would finish
 *         first: completion order is not data.
 *   hang  the second job never returns; the run must FREEZE
 *         at the boundary: the trace names the phase and the
 *         hung job, no PHASE END line appears, and the phase
 *         never commits. The driver runs this mode under a
 *         timeout and kills what is still frozen; the state
 *         file written before the phase must be byte-identical
 *         afterward (no partial phase commits).
 * The job functions here are test machinery only; nothing in
 * this file runs in a sealed run. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "gen_th.h"

static int slot_a = 0;
static int slot_b = 0;
static int slot_c = 0;

static int job_ok_a(void *ctx)
{
	*(int *)ctx = 1;
	return 0;
}

static int job_ok_c(void *ctx)
{
	*(int *)ctx = 3;
	return 0;
}

static int job_fail(void *ctx)
{
	*(int *)ctx = 2;
	return -7;
}

static int job_hang(void *ctx)
{
	(void)ctx;
	for(;;) sleep(60);
	return 0;
}

static void write_state(const char *path)
{
	FILE *f = fopen(path, "wb");
	if(!f) return;
	fprintf(f, "pre-freeze state\n");
	fclose(f);
}

int main(int argc, char **argv)
{
	gen_th_job jobs[3];
	const char *mode = argc > 1 ? argv[1] : "ok";
	const char *phase = "q6-ok-phase";
	gen_th_set_threads(4);
	gen_th_set_trace(1);
	jobs[0].name = "job-a";
	jobs[0].ctx = &slot_a;
	jobs[0].status = 0;
	jobs[1].name = "job-b";
	jobs[1].ctx = &slot_b;
	jobs[1].status = 0;
	jobs[2].name = "job-c";
	jobs[2].ctx = &slot_c;
	jobs[2].status = 0;
	if(!strcmp(mode, "ok"))
	{
		jobs[0].run = job_ok_a;
		jobs[1].run = job_ok_a;
		jobs[2].run = job_ok_c;
	}
	else if(!strcmp(mode, "fail"))
	{
		phase = "q6-fail-phase";
		jobs[0].run = job_ok_a;
		jobs[1].run = job_fail;
		jobs[2].run = job_ok_c;
	}
	else if(!strcmp(mode, "hang"))
	{
		phase = "q6-hang-phase";
		if(argc > 2) write_state(argv[2]);
		jobs[0].run = job_ok_a;
		jobs[1].run = job_hang;
		jobs[2].run = job_ok_c;
	}
	else
	{
		fprintf(stderr, "usage: test_th_phase ok|fail|hang "
				"[state_path]\n");
		return 2;
	}
	{
		int rc = gen_th_run_jobs(phase, jobs, 3);
		printf("RUN_JOBS_RC %d\n", rc);
		fflush(stdout);
		if(rc == 0)
		{
			printf("COMMITTED\n");
			return 0;
		}
		printf("NOT-COMMITTED\n");
		return 10;
	}
}
