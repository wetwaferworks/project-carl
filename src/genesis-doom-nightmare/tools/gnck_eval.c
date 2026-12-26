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

int main(int argc, char **argv)
{
	if(argc < 2 || argc > 3)
	{
		fprintf(stderr, "usage: gnck_eval <checkpoint> [examples]\n");
		return 2;
	}
	const char *path = argv[1];
	int n = argc == 3 ? atoi(argv[2]) : 512;
	if(n <= 0)
	{
		fprintf(stderr, "examples must be positive\n");
		return 2;
	}
	struct stat st;
	if(stat(path, &st))
	{
		fprintf(stderr, "cannot stat %s\n", path);
		return 1;
	}
	size_t cap = (size_t)st.st_size;
	uint8_t *extra = (uint8_t *)malloc(cap);
	gen_model *m = gen_model_create();
	if(!extra || !m)
	{
		fprintf(stderr, "out of memory\n");
		return 1;
	}
	size_t extra_len = 0;
	if(gen_checkpoint_load(m, extra, cap, &extra_len, path))
	{
		fprintf(stderr, "checkpoint load failed for %s\n", path);
		return 1;
	}
	char digest[65];
	gen_model_digest(m, -1, digest);
	printf("checkpoint  %s\n", path);
	printf("digest      %s\n", digest);
	gen_config cfg;
	gen_config_init(&cfg);
	const int tasks[3] = {GEN_TASK_T1, GEN_TASK_T2, GEN_TASK_T3};
	const int splits[2] = {GEN_SPLIT_VAL, GEN_SPLIT_TEST};
	const char *split_name[2] = {"val", "test"};
	for(int ti = 0; ti < 3; ti++)
	{
		for(int si = 0; si < 2; si++)
		{
			uint64_t seed = 0x5EED0000ull + (uint64_t)tasks[ti] * 1000ull + (uint64_t)splits[si] * 77ull;
			gen_dataset ds;
			if(gen_dataset_generate(&ds, tasks[ti], splits[si], (size_t)n, 32, seed))
			{
				fprintf(stderr, "dataset generate failed (task %d, split %d)\n", tasks[ti], splits[si]);
				return 1;
			}
			float loss = 0.f;
			float acc = 0.f;
			gen_dataset_eval(m, &cfg, &ds, &loss, &acc);
			printf("T%d %-4s n=%d loss %.6f acc %.4f\n", tasks[ti], split_name[si], n, (double)loss, (double)acc);
			gen_dataset_free(&ds);
		}
	}
	gen_model_free(m);
	free(extra);
	return 0;
}
