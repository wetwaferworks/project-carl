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

/* The checkpoint file's size in bytes, or -1 when it cannot be
 * stat'ed. Lets eval_load size its buffer in a declaration
 * initializer, before any statement runs. */
static long eval_file_size(const char *path)
{
	GEN_ASSERT(path != NULL);
	struct stat st;
	if(stat(path, &st))
		return -1;
	GEN_ASSERT(st.st_size > 0);
	return (long)st.st_size;
}

/* Stage: size and allocate the checkpoint buffer, create the
 * model, and load the checkpoint into it. The buffer is allocated
 * in this stage's leading declaration block, sized by the file
 * size helper, owned by the run and freed by main. Returns 0
 * on success. */
static int eval_load(struct eval_run *r)
{
	long size = eval_file_size(r->path);
	uint8_t *extra = (uint8_t *)malloc(size > 0 ? (size_t)size : 1);
	gen_model *m = gen_model_create();
	GEN_ASSERT(r != NULL && r->path != NULL);
	if(size < 0)
	{
		gen_model_free(m);
		free(extra);
		fprintf(stderr, "cannot stat %s\n", r->path);
		return 1;
	}
	r->cap = (size_t)size;
	GEN_ASSERT(r->cap > 0);
	r->extra = extra;
	r->m = m;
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
 * mean loss and label accuracy per cell. The dataset buffers and
 * the eval trace are allocated once in this stage's leading
 * declaration block, sized for the run's worst case (the run's n
 * is fixed, T is 32, and a task needs at most 3 token arrays per
 * example), and the loops call the caller owned into forms, so
 * no acquiring call is reachable from any loop here. Returns 0
 * on success. */
static int eval_run_tasks(struct eval_run *r)
{
	gen_example *ex = (gen_example *)calloc((size_t)(r->n > 0 ? r->n : 1), sizeof(gen_example));
	int32_t *storage = (int32_t *)calloc((size_t)(r->n > 0 ? r->n : 1) * 3u * 32u, sizeof(int32_t));
	gen_trace *tr = gen_trace_create();
	GEN_ASSERT(r != NULL && r->m != NULL);
	if(!ex || !storage || !tr)
	{
		fprintf(stderr, "out of memory\n");
		free(ex);
		free(storage);
		gen_trace_free(tr);
		return 1;
	}
	printf("checkpoint  %s\n", r->path);
	printf("digest      %s\n", r->digest);
	gen_config cfg;
	gen_config_init(&cfg);
	gen_dataset ds;
	const int tasks[3] = {GEN_TASK_T1, GEN_TASK_T2, GEN_TASK_T3};
	const int splits[2] = {GEN_SPLIT_VAL, GEN_SPLIT_TEST};
	const char *split_name[2] = {"val", "test"};
	for(int ti = 0; ti < 3; ti++)
	{
		for(int si = 0; si < 2; si++)
		{
			GEN_ASSERT(r->n > 0);
			uint64_t seed = 0x5EED0000ull + (uint64_t)tasks[ti] * 1000ull + (uint64_t)splits[si] * 77ull;
			if(gen_dataset_generate_into(&ds, tasks[ti], splits[si], (size_t)r->n, 32, seed, ex, storage))
			{
				fprintf(stderr, "dataset generate failed (task %d, split %d)\n", tasks[ti], splits[si]);
				free(ex);
				free(storage);
				gen_trace_free(tr);
				return 1;
			}
			float loss = 0.f;
			float acc = 0.f;
			gen_dataset_eval_into(r->m, &cfg, &ds, &loss, &acc, tr);
			printf("T%d %-4s n=%d loss %.6f acc %.4f\n", tasks[ti], split_name[si], r->n, (double)loss, (double)acc);
		}
	}
	free(ex);
	free(storage);
	gen_trace_free(tr);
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
