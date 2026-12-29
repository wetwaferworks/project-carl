/* gnck_eval.c - Evaluate a Genesis checkpoint (GNCK1 or GNCK2;
 * gen_checkpoint_load accepts both) on the controlled task suite:
 * tasks T1, T2, T3 on the validation and test splits, fixed seeds,
 * through the shared gen_forward computation. Prints mean loss and
 * label accuracy per task and split.
 *
 * Usage: gnck_eval <checkpoint> [examples_per_dataset]
 * Defaults to 512 examples per dataset at T = 32. Datasets are
 * generated fresh from the fixed seed stream below; the same
 * stream is used for every checkpoint, so runs are comparable. */
#include "genesis/gen_genesis.h"
#include "genesis/gen_tasks.h"

#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>

/* State shared by the evaluation stages: the checkpoint buffer,
 * the loaded model, and its digest. */
struct eval_run {
	const char *path;
	int n;
	size_t cap;
	size_t extra_len;
	uint8_t *extra;
	gen_model *m;
	char digest[65];
};

/* Stage: size and allocate the checkpoint buffer, create the
 * model, and load the checkpoint into it. The buffer allocation
 * keeps its original shape: a plain assignment after the file
 * size is known, owned by the run and freed by main. Returns 0
 * on success. */
static int eval_load(struct eval_run *r)
{
	GEN_ASSERT(r != NULL && r->path != NULL);
	struct stat st;
	if(stat(r->path, &st))
	{
		fprintf(stderr, "cannot stat %s\n", r->path);
		return 1;
	}
	r->cap = (size_t)st.st_size;
	GEN_ASSERT(r->cap > 0);
	r->extra = (uint8_t *)malloc(r->cap);
	r->m = gen_model_create();
	if(!r->extra || !r->m)
	{
		fprintf(stderr, "out of memory\n");
		return 1;
	}
	r->extra_len = 0;
	if(gen_checkpoint_load(r->m, r->extra, r->cap, &r->extra_len, r->path))
	{
		fprintf(stderr, "checkpoint load failed for %s\n", r->path);
		return 1;
	}
	GEN_ASSERT(r->extra_len <= r->cap);
	gen_model_digest(r->m, -1, r->digest);
	return 0;
}

/* Stage: print the checkpoint header, then generate and evaluate
 * each task and split dataset in the original order, printing
 * mean loss and label accuracy per cell. The dataset generate
 * and eval calls stay inside this stage's task and split loops,
 * as before. Returns 0 on success. */
static int eval_run_tasks(struct eval_run *r)
{
	GEN_ASSERT(r != NULL && r->m != NULL);
	printf("checkpoint  %s\n", r->path);
	printf("digest      %s\n", r->digest);
	gen_config cfg;
	gen_config_init(&cfg);
	const int tasks[3] = {GEN_TASK_T1, GEN_TASK_T2, GEN_TASK_T3};
	const int splits[2] = {GEN_SPLIT_VAL, GEN_SPLIT_TEST};
	const char *split_name[2] = {"val", "test"};
	for(int ti = 0; ti < 3; ti++)
	{
		for(int si = 0; si < 2; si++)
		{
			GEN_ASSERT(r->n > 0);
			uint64_t seed = 0x5EED0000ull + (uint64_t)tasks[ti] * 1000ull + (uint64_t)splits[si] * 77ull;
			gen_dataset ds;
			if(gen_dataset_generate(&ds, tasks[ti], splits[si], (size_t)r->n, 32, seed))
			{
				fprintf(stderr, "dataset generate failed (task %d, split %d)\n", tasks[ti], splits[si]);
				return 1;
			}
			float loss = 0.f;
			float acc = 0.f;
			gen_dataset_eval(r->m, &cfg, &ds, &loss, &acc);
			printf("T%d %-4s n=%d loss %.6f acc %.4f\n", tasks[ti], split_name[si], r->n, (double)loss, (double)acc);
			gen_dataset_free(&ds);
		}
	}
	return 0;
}

int main(int argc, char **argv)
{
	if(argc < 2 || argc > 3)
	{
		fprintf(stderr, "usage: gnck_eval <checkpoint> [examples]\n");
		return 2;
	}
	struct eval_run r;
	r.path = argv[1];
	r.n = argc == 3 ? atoi(argv[2]) : 512;
	if(r.n <= 0)
	{
		fprintf(stderr, "examples must be positive\n");
		return 2;
	}
	if(eval_load(&r))
		return 1;
	GEN_ASSERT(r.m != NULL && r.extra != NULL);
	if(eval_run_tasks(&r))
		return 1;
	gen_model_free(r.m);
	free(r.extra);
	return 0;
}
