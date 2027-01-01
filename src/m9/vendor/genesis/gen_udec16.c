/* UDEC16 with fp32 group scales. See gen_udec16.h for the format
 * contract and its canonical reference. The control flow follows
 * canonical udec16_quant_row / udec16_decode_row line for line; the
 * only change is that the stored scale is the fp32 ideal scale
 * instead of its binary16 rounding. */
#include "genesis/gen_udec16.h"
#include "genesis/gen_genesis.h"

#include <math.h>

static int gen_udec16_clamp_h(int h)
{
	if(h > GEN_UDEC16_HMAX)
		return GEN_UDEC16_HMAX;
	if(h < -GEN_UDEC16_HMAX)
		return -GEN_UDEC16_HMAX;
	return h;
}

static void gen_udec16_put(uint8_t *gp, int k, unsigned c)
{
	GEN_ASSERT(gp != NULL && k >= 0 && k < GEN_UDEC16_GROUP);
	GEN_ASSERT(c <= 2u * (unsigned)GEN_UDEC16_HMAX);
	gp[2 * k] = (uint8_t)(c & 0xffu);
	gp[2 * k + 1] = (uint8_t)(c >> 8);
}

static unsigned gen_udec16_get(const uint8_t *gp, int k)
{
	GEN_ASSERT(gp != NULL);
	GEN_ASSERT(k >= 0 && k < GEN_UDEC16_GROUP);
	return (unsigned)gp[2 * k] | ((unsigned)gp[2 * k + 1] << 8);
}

int gen_udec16_groups(int cols)
{
	GEN_ASSERT(cols >= 0);
	GEN_ASSERT((cols + GEN_UDEC16_GROUP - 1) / GEN_UDEC16_GROUP * GEN_UDEC16_GROUP >= cols);
	return (cols + GEN_UDEC16_GROUP - 1) / GEN_UDEC16_GROUP;
}

void gen_udec16_quant_row(const float *w, int cols, uint8_t *codes, float *scales)
{
	GEN_ASSERT(w != NULL && codes != NULL && scales != NULL);
	GEN_ASSERT(cols > 0);
	int ng = gen_udec16_groups(cols);
	for(int gi = 0; gi < ng; gi++)
	{
		const float *s0 = w + (size_t)gi * GEN_UDEC16_GROUP;
		int n = gi * GEN_UDEC16_GROUP + GEN_UDEC16_GROUP <= cols ? GEN_UDEC16_GROUP : cols - gi * GEN_UDEC16_GROUP;
		GEN_ASSERT(n >= 1 && n <= GEN_UDEC16_GROUP);
		float m = 0.f;
		for(int k = 0; k < n; k++)
		{
			float v = isfinite(s0[k]) ? s0[k] : 0.f;
			float a = fabsf(v);
			if(a > m)
				m = a;
		}
		float sd = (m > 0.f && isfinite(m)) ? m / 99.99f : 1.f;
		int zs = !(sd > 0.f && isfinite(sd));
		scales[gi] = zs ? 0.f : sd;
		GEN_ASSERT(scales[gi] == 0.f || scales[gi] > 0.f);
		uint8_t *gp = codes + (size_t)gi * (GEN_UDEC16_GROUP * 2);
		for(int k = 0; k < GEN_UDEC16_GROUP; k++)
		{
			int hv = 0;
			if(k < n && !zs && isfinite(s0[k]))
			{
				float scaled = (s0[k] / sd) * 100.f;
				if(scaled > (float)GEN_UDEC16_HMAX)
					hv = GEN_UDEC16_HMAX;
				else if(scaled < -(float)GEN_UDEC16_HMAX)
					hv = -GEN_UDEC16_HMAX;
				else
					hv = gen_udec16_clamp_h((int)rintf(scaled));
			}
			GEN_ASSERT(hv >= -GEN_UDEC16_HMAX && hv <= GEN_UDEC16_HMAX);
			gen_udec16_put(gp, k, (unsigned)(hv + GEN_UDEC16_HMAX));
		}
	}
}

void gen_udec16_decode_row(const uint8_t *codes, const float *scales, int cols, float *out)
{
	GEN_ASSERT(codes != NULL && scales != NULL && out != NULL);
	GEN_ASSERT(cols > 0);
	int ng = gen_udec16_groups(cols);
	for(int gi = 0; gi < ng; gi++)
	{
		float sd = scales[gi];
		float gm = sd / 100.f; /* the step folds into the group multiplier, as canon */
		const uint8_t *gp = codes + (size_t)gi * (GEN_UDEC16_GROUP * 2);
		int n = gi * GEN_UDEC16_GROUP + GEN_UDEC16_GROUP <= cols ? GEN_UDEC16_GROUP : cols - gi * GEN_UDEC16_GROUP;
		GEN_ASSERT(n >= 1 && n <= GEN_UDEC16_GROUP);
		for(int k = 0; k < n; k++)
			out[(size_t)gi * GEN_UDEC16_GROUP + k] = ((int)gen_udec16_get(gp, k) - GEN_UDEC16_HMAX) * gm;
	}
}
