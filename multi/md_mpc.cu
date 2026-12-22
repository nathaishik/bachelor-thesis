#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <time.h>
#include <limits.h>
#include <cuda.h>
#include "helper_cuda.h"
#include <curand_kernel.h>
#include <thrust/sort.h>
#include <thrust/device_ptr.h>

#include <cooperative_groups.h>

namespace cg = cooperative_groups;


#define  PI                     3.1415926535897932384626433832795028841971693993751
#define  TWOPI                  6.2831853071795864769252867665590057683943387987502

#define  my_max(x,y)		(((x) >= (y)) ? (x) : (y))
#define  my_min(x,y)		(((x) <= (y)) ? (x) : (y))

#define  LLx			64.0
#define  LLy			64.0

#define  n_bead			5

#define  n_cellx		((int)LLx)
#define  n_celly		((int)LLy)
#define  n_cell			(n_cellx*n_celly)

#define  threadsPerBlock	256
#define  nsave			10000

#define  cos_theta		-0.64278760968
#define  sin_theta		0.76604444311
#define  one_m_cos_theta	1.64278760968

#define  dtmpc			0.01
#define  half_dtmpc		(0.5*dtmpc)
#define  max_part		100
#define  dtmd			0.01
#define  n_time			((int)round(dtmpc/dtmd))

#define  sigmaP			1.0
#define  sigmaA			(4.8*sigmaP)
#define  sigmaALJ		(sigmaA + 0.2)
#define  radiusA		(0.5*sigmaA)
#define  radiusA2		(radiusA*radiusA)

#define  rshiftA		(sigmaALJ - sigmaP)
#define  Wrcut			(sigmaP*pow(2.0,(1.0/6.0)))
#define  Lrcut			(sigmaP*pow(2.0,(1.0/6.0)))
#define  maxneigh		10

#define  fdensity		20
#define  n_rfluid		(n_cell*fdensity)
#define  n_gbead		((int)(PI*radiusA2*fdensity))
#define  n_gfluid		(n_gbead*n_bead)
#define  n_fluid		(n_rfluid + n_gfluid)

#define  n_total		(n_fluid + n_bead)

#define  kBT			1.0   

#define  SMALL			0.0001


typedef struct{
	unsigned int neighP[maxneigh];
} PART;
	
typedef struct{

	float2 rshift, tmpshift;
	double2 msdp[n_bead];
	float2 Cpos[2];

} PARA;

typedef struct{

        float lx, ly;
        float lxby2, lyby2;
        float dt, dtby2m, dtby2;
	float mass, moI;
	double B1, beta;
	float epsi, Vgap2;
	float Arcut, Arverl2;
	int ranSEED;

} SYS;

PART Pverl[n_bead];
PARA Pa[1];
SYS S;

float2 Prr[n_bead];
double2 Pff[n_bead];
double2 Pvv[n_bead];
double Ptt[n_bead];
double Ptheta[n_bead];
double Pav[n_bead];
float2 PVrr[n_bead];
int PNverl[n_bead];
float2 FPrr[n_fluid];
double2 FPvv[n_fluid];
double2 FGmom[n_gfluid];
unsigned int GridParticleHash[n_fluid], GridParticleIndex[n_fluid];
unsigned int cellStart[n_cell], cellEnd[n_cell];
double2 cell_vv[n_cell];
int cell_nof[n_cell];

int niter, nskip, step, init_seed;
char name1_str[100],name2_str[100],name3_str[100];
double peclet, beta;
float2 Pov;

double gasdev(void);
void set_all(void);
void init(void);
void fluid_init(void);


__global__ void rnd_init( const unsigned int Cpcount, SYS S, curandState* fgseed) {

int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i >= Cpcount) { return;}

curand_init(S.ranSEED, i, 0, &fgseed[i]); //    Initialize CURAND

}


// Marsaglia-Tsang algorithm of gamma random number
__device__ double rgamma(curandState* fgseed, int i, int Nc) {
        double d = Nc - 1.333333333333333333333333333333333333333333333333333333333333333; // 2 (Nc - 1) / 2 - 1 / 3
        double c = 0.33333333333333333333333333333333333333333333333333333333 / sqrt(d); // (1.0 / 3.0) / sqrt(d);
        double x, v;

        for (; ;) {
                do {
                        x = curand_normal(&fgseed[i]);
                        v = 1.0 + c * x;
	        } while (v <= 0.0);
	        v = v * v * v;
        	double u = curand_uniform(&fgseed[i]), x2 = x * x, x4 = x2 * x2;
	        if (u < 1.0 - 0.0331 * x4) return d * v;
        	if (log (u) < 0.5 * x2 + d * (1.0 - v + log (v))) return d * v;
	}
}

__host__ __device__ __forceinline__
int my_sign(double x) {
    return (x >= 0.0) - (x < 0.0);
}


// calculate position in uniform grid
__device__ int3 calcGridPos(float2 p) {

int3 gridPos;

gridPos.x = floor(p.x);
gridPos.y = floor(p.y);
	
return gridPos;

}

// calculate cell no in grid from position
__device__ uint calcGridHash(int3 gridPos) {

gridPos.x = (n_cellx+gridPos.x) % n_cellx;
gridPos.y = (n_celly+gridPos.y) % n_celly;

return gridPos.y*n_cellx + gridPos.x;

}

__device__ double2 cross_product1(double ow, float2 rr) {

double2 vv;

vv.x = -ow*rr.y;
vv.y = ow*rr.x;

return vv;

}

__device__ double cross_product2(float2 ow, double2 rr) {

double vv;

vv = ow.x*rr.y - ow.y*rr.x;

return vv;

}


__global__ void MDyn1_first(float2* Prr, float2* PVrr, double2* Pvv, double2* Pff, double* Pav,
		double* Ptt, double* Ptheta, double2* FGmom, double* FGmomR, unsigned short* vflag,
		PARA* Pa, const unsigned int pcount, SYS S, curandState* fgseed) {

int i = blockIdx.x * blockDim.x + threadIdx.x;

if (i >= pcount) {return;}

float2 tmppos;
double2 tmpfor;
double2 tmpvel;
double tmpavel, tmptor;
double2 disp;

tmppos = Prr[i];
tmpfor = Pff[i];
tmptor = Ptt[i];

tmpvel.x = 0.0;
tmpvel.y = 0.0;

tmpavel = 0.0;
for (int j=0;j<n_gbead;j++) {
	int k = i*n_gbead + j;
	tmpvel.x += FGmom[k].x;
	tmpvel.y += FGmom[k].y;

	tmpavel += FGmomR[k];
}

tmpvel.x = tmpvel.x/S.mass + Pvv[i].x;
tmpvel.y = tmpvel.y/S.mass + Pvv[i].y;

tmpavel += Pav[i];

disp.x = S.dt*(tmpvel.x + tmpfor.x*S.dtby2m);
disp.y = S.dt*(tmpvel.y + tmpfor.y*S.dtby2m);

tmppos.x += disp.x;
tmppos.y += disp.y;

Pa[0].msdp[i].x += disp.x;
Pa[0].msdp[i].y += disp.y;

if (tmppos.x < 0) tmppos.x += S.lx;
if (tmppos.y < 0) tmppos.y += S.ly;

if (tmppos.x >= S.lx) tmppos.x -= S.lx;
if (tmppos.y >= S.ly) tmppos.y -= S.ly;

Prr[i] = tmppos;

Pvv[i].x = tmpvel.x + tmpfor.x*S.dtby2m;
Pvv[i].y = tmpvel.y + tmpfor.y*S.dtby2m;

tmpavel += tmptor*S.dtby2;
Pav[i] = tmpavel;

double omega;
omega = tmpavel/S.moI;
Ptheta[i] += omega*S.dt;


float dx, dy, dd2;

dx = tmppos.x - PVrr[i].x;
dy = tmppos.y - PVrr[i].y;

dx -= S.lx*round(dx/S.lx);
dy -= S.ly*round(dy/S.ly);

dd2=(dx*dx+ dy*dy);
if (dd2 > S.Vgap2) {vflag[0]=1;}


//Random Shift vector
if (i==0) {
	Pa[0].tmpshift.x = Pa[0].rshift.x;
	Pa[0].tmpshift.y = Pa[0].rshift.y;

	Pa[0].rshift.x = curand_uniform(&fgseed[i]) - 0.5;
	Pa[0].rshift.y = curand_uniform(&fgseed[i]) - 0.5;
}


}



__global__ void MDyn1(float2* Prr, float2* PVrr, double2* Pvv, double2* Pff, double* Pav, double* Ptt,
		double* Ptheta, unsigned short* vflag, PARA* Pa, const unsigned int pcount, SYS S) {

int i = blockIdx.x * blockDim.x + threadIdx.x;

if (i >= pcount) {return;}

float2 tmppos;
double2 tmpfor;
double2 tmpvel;
double tmpavel, tmptor;
double2 disp;

tmppos = Prr[i];
tmpvel = Pvv[i];
tmpfor = Pff[i];
tmptor = Ptt[i];
tmpavel = Pav[i];

disp.x = S.dt*(tmpvel.x + tmpfor.x*S.dtby2m);
disp.y = S.dt*(tmpvel.y + tmpfor.y*S.dtby2m);

tmppos.x += disp.x;
tmppos.y += disp.y;

Pa[0].msdp[i].x += disp.x;
Pa[0].msdp[i].y += disp.y;

if (tmppos.x < 0) tmppos.x += S.lx;
if (tmppos.y < 0) tmppos.y += S.ly;

if (tmppos.x >= S.lx) tmppos.x -= S.lx;
if (tmppos.y >= S.ly) tmppos.y -= S.ly;

Prr[i] = tmppos;

Pvv[i].x = tmpvel.x + tmpfor.x*S.dtby2m;
Pvv[i].y = tmpvel.y + tmpfor.y*S.dtby2m;

tmpavel = tmpavel + tmptor*S.dtby2;
Pav[i] = tmpavel;

double omega;
omega = tmpavel/S.moI;
Ptheta[i] += omega*S.dt;


float dx, dy, dd2;

dx = tmppos.x - PVrr[i].x;
dy = tmppos.y - PVrr[i].y;

dx -= S.lx*round(dx/S.lx);
dy -= S.ly*round(dy/S.ly);

dd2=(dx*dx+ dy*dy);
if (dd2 > S.Vgap2) {vflag[0]=1;}


}



__global__ void MDcell_list(float2* Prr, float2* PVrr, unsigned int* PNverl, PART* Pverl,
		PARA* Pa, const unsigned int pcount, SYS S) {

int i = blockIdx.x * blockDim.x + threadIdx.x;

if (i >= pcount) {return;}

float2 tmppos;

tmppos.x = Prr[i].x;
tmppos.y = Prr[i].y;

int j;
float dx, dy, dd2;

int tmpNverl=0;

PVrr[i].x=tmppos.x;
PVrr[i].y=tmppos.y;


for (j=0; j<pcount; j++) {
	if (j != i) {

		dx = Prr[j].x - tmppos.x;
		dy = Prr[j].y - tmppos.y;
	
		dx -= S.lx*round(dx/S.lx);
		dy -= S.ly*round(dy/S.ly);

		dd2 = (dx*dx + dy*dy);

		if (dd2 < S.Arverl2) {
			Pverl[i].neighP[tmpNverl]=j;
			tmpNverl++;
		}
	}
}

PNverl[i]=tmpNverl;


}



__global__ void MD_forces(float2* Prr, double* Pav, double2* Pff, unsigned int* PNverl, PART* Pverl,
		PARA* Pa, const unsigned int pcount, SYS S) {

int i = blockIdx.x * blockDim.x + threadIdx.x;

if (i >= pcount) {return;}

float2 tmppos;
double2 tmpfor;

tmppos.x = Prr[i].x;
tmppos.y = Prr[i].y;

tmpfor.x = 0.0;
tmpfor.y = 0.0;

int j, nn;
double dx, dy, dd, idd, idds;
double f1, f2;
double frac, frac1, frac2;

for (nn=0;nn<PNverl[i];nn++){
	j = Pverl[i].neighP[nn];

	dx = tmppos.x - Prr[j].x;
	dy = tmppos.y - Prr[j].y;

	dx -= S.lx*round(dx/S.lx);
	dy -= S.ly*round(dy/S.ly);

	dd = sqrt(dx*dx + dy*dy);

	if (dd < S.Arcut) {

		idd = 1.0/dd;
		idds = 1.0/(dd-rshiftA);
		frac = idds*idds;
		frac1 = frac*frac*frac;
		frac2 = S.epsi*frac1*(frac1-0.5)*idds*idd;

		f1 = frac2*dx;
		f2 = frac2*dy;

		tmpfor.x += f1;
		tmpfor.y += f2;
	}
}



Pff[i].x = tmpfor.x;
Pff[i].y = tmpfor.y;


}



__global__ void MDyn2(double2* Pvv, double2* Pff, double* Pav, double* Ptt, const unsigned int pcount, SYS S) {

int i = blockIdx.x * blockDim.x + threadIdx.x;

if (i >= pcount) { return;}

Pvv[i].x += Pff[i].x*S.dtby2m;
Pvv[i].y += Pff[i].y*S.dtby2m;

Pav[i] += Ptt[i]*S.dtby2;


}



__global__ void streaming(float2* Prr, double2* Pvv, double* Pav, double* Ptheta, float2* FPrr, double2* FPvv,
		double2* FPmom, double* FPmomR, PARA* Pa, unsigned int *GridParticleHash,
		unsigned int *GridParticleIndex, unsigned int *CollParticleHash, unsigned int *CollParticleIndex,
		const unsigned int pcount, const unsigned int Frcount, SYS S) {

int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i >= Frcount) { return;}

float2 tmppos, tmpposC;
double2 tmpvel, mom;
double omega, momR;
int colloid = pcount;
float2 dd; 
float dd2;

mom.x = 0;
mom.y = 0;

momR = 0;

tmppos.x = FPrr[i].x + Pa[0].tmpshift.x;
tmppos.y = FPrr[i].y + Pa[0].tmpshift.y;

if (tmppos.x < 0) tmppos.x += S.lx;
if (tmppos.y < 0) tmppos.y += S.ly;

if (tmppos.x >= S.lx) tmppos.x -= S.lx;
if (tmppos.y >= S.ly) tmppos.y -= S.ly;

tmpvel.x = FPvv[i].x;
tmpvel.y = FPvv[i].y;

tmppos.x += tmpvel.x*dtmpc;
tmppos.y += tmpvel.y*dtmpc;

for (int j=0;j<pcount;j++) {
	tmpposC.x = Prr[j].x;
	tmpposC.y = Prr[j].y;

	dd.x = tmppos.x - tmpposC.x;
	dd.y = tmppos.y - tmpposC.y;

	dd.x -= S.lx*round(dd.x/S.lx);
	dd.y -= S.ly*round(dd.y/S.ly);

	dd2 = dd.x*dd.x + dd.y*dd.y;

	if (dd2 < radiusA2) {
		tmppos.x -= tmpvel.x*half_dtmpc;
		tmppos.y -= tmpvel.y*half_dtmpc;

		tmpposC.x -= Pvv[j].x*half_dtmpc;
		tmpposC.y -= Pvv[j].y*half_dtmpc;

		dd.x = tmppos.x - tmpposC.x;
		dd.y = tmppos.y - tmpposC.y;

		dd.x -= S.lx*round(dd.x/S.lx);
		dd.y -= S.ly*round(dd.y/S.ly);

		double ddr = sqrt(dd.x*dd.x + dd.y*dd.y);
		if (ddr < 1e-12) {ddr = 1e-12;}
		dd2 = radiusA/ddr;

		dd.x *= dd2;
		dd.y *= dd2;

		tmppos.x = tmpposC.x + dd.x;
		tmppos.y = tmpposC.y + dd.y;

		omega = Pav[j]/S.moI;
		double2 momW = cross_product1(omega, dd);

		double theta = Ptheta[j] - omega*half_dtmpc;
		double2 ovv, tag;
		ovv.x = cos(theta);
		ovv.y = sin(theta);
		tag.x = dd.x/radiusA;
		tag.y = dd.y/radiusA;
		double cosA = ovv.x*tag.x + ovv.y*tag.y;
		double sinA = ovv.x*tag.y - ovv.y*tag.x;
		double u_sq = S.B1*sinA*(1+S.beta*cosA);

		double2 vL;
		vL.x = -u_sq*tag.y;
		vL.y = u_sq*tag.x;
		double2 momS = vL;

		mom.x = 2*(tmpvel.x - Pvv[j].x - momW.x - momS.x);
		mom.y = 2*(tmpvel.y - Pvv[j].y - momW.y - momS.y);

		momR = cross_product2(dd, mom);

		tmpvel.x -= mom.x;
		tmpvel.y -= mom.y;

		tmppos.x += tmpvel.x*half_dtmpc;
		tmppos.y += tmpvel.y*half_dtmpc;

		colloid = j;
		break;
	}
}

tmppos.x -= Pa[0].rshift.x;
tmppos.y -= Pa[0].rshift.y;

if (tmppos.x < 0) tmppos.x += S.lx;
if (tmppos.y < 0) tmppos.y += S.ly;

if (tmppos.x >= S.lx) tmppos.x -= S.lx;
if (tmppos.y >= S.ly) tmppos.y -= S.ly;


FPrr[i].x = tmppos.x;
FPrr[i].y = tmppos.y;

FPvv[i].x = tmpvel.x;
FPvv[i].y = tmpvel.y;

FPmom[i].x = mom.x;
FPmom[i].y = mom.y;

FPmomR[i] = momR;


int3 gridPos = calcGridPos(tmppos);
uint hash = calcGridHash(gridPos);

GridParticleHash[i] = hash;
GridParticleIndex[i] = i;

CollParticleHash[i] = colloid;
CollParticleIndex[i] = i;

}


__global__ void reorderDataColloid(unsigned int *CollParticleHash, unsigned int *CollParticleIndex, 
                unsigned int *cellStartColl, unsigned int *cellEndColl, const unsigned int Frcount) {

// Handle to thread block group
cg::thread_block cta = cg::this_thread_block();
extern __shared__ uint sharedHash[];    // blockSize + 1 elements
uint index = __umul24(blockIdx.x,blockDim.x) + threadIdx.x;

uint hash;

// handle case when no. of particles not multiple of block size
if (index < Frcount) {
	hash = CollParticleHash[index];

	// Load hash data into shared memory so that we can look
	// at neighboring particle's hash value without loading
	// two hash values per thread
	sharedHash[threadIdx.x+1] = hash;

	if (index > 0 && threadIdx.x == 0) {
		// first thread in block must load neighbor particle hash
		sharedHash[0] = CollParticleHash[index-1];
	}
}

cg::sync(cta);

if (index < Frcount) {
        // If this particle has a different cell index to the previous
        // particle then it must be the first particle in the cell,
        // so store the index of this particle in the cell.
        // As it isn't the first particle, it must also be the cell end of
        // the previous particle's cell

	if (index == 0 || hash != sharedHash[threadIdx.x]) {
		cellStartColl[hash] = index;

		if (index > 0) {cellEndColl[sharedHash[threadIdx.x]] = index;}
	}

	if (index == Frcount - 1) {
		cellEndColl[hash] = index + 1;
	}

}


}


__global__ void colloid_update(double2* Pvv, double* Pav, double2* FPmom, double* FPmomR, unsigned int *CollParticleIndex,
		unsigned int *cellStartColl, unsigned int *cellEndColl, const unsigned int pcount, SYS S) {

int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i >= pcount) return;

uint startIndex = cellStartColl[i];
if (startIndex == 0xffffffff) return;

uint endIndex = cellEndColl[i];
double2 tmpvel;
double tmpavel;

tmpvel.x = 0.0;
tmpvel.y = 0.0;

tmpavel = 0.0;

for (int j=startIndex; j<endIndex; j++) {
	int k = CollParticleIndex[j];

	tmpvel.x += FPmom[k].x;
	tmpvel.y += FPmom[k].y;

	tmpavel += FPmomR[k];
}

Pvv[i].x += tmpvel.x/S.mass;
Pvv[i].y += tmpvel.y/S.mass;

Pav[i] += tmpavel;


}


__global__ void ghost_sort(float2* Prr, double2* Pvv, double* Pav, double* Ptheta, float2* FPrr, double2* FPvv, double2* FGmom,
		double* FGmomR, PARA* Pa, unsigned int *GridParticleHash, unsigned int *GridParticleIndex,
		const unsigned int Fgcount, const unsigned int Frcount, SYS S, curandState* fgseed) {

int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i >= Fgcount) { return;}
int it = Frcount + i;
int ic = (i/n_gbead);

float2 tmppos, tmpposC;
double2 tmpvel;
double omega;
float dd2;

tmpposC.x = Prr[ic].x;
tmpposC.y = Prr[ic].y;

omega = Pav[ic]/S.moI;

tmppos.x = (2*curand_uniform(&fgseed[i])-1)*radiusA;
tmppos.y = (2*curand_uniform(&fgseed[i])-1)*radiusA;
dd2 = tmppos.x*tmppos.x + tmppos.y*tmppos.y;

while (dd2 >= radiusA2) {

	tmppos.x = (2*curand_uniform(&fgseed[i])-1)*radiusA;
	tmppos.y = (2*curand_uniform(&fgseed[i])-1)*radiusA;
	dd2 = tmppos.x*tmppos.x + tmppos.y*tmppos.y;
}

double2 momW = cross_product1(omega, tmppos);

double theta = Ptheta[ic];
double2 ovv, tag;
ovv.x = cos(theta);
ovv.y = sin(theta);
tag.x = tmppos.x/sqrt(dd2);
tag.y = tmppos.y/sqrt(dd2);
double cosA = ovv.x*tag.x + ovv.y*tag.y;
double sinA = ovv.x*tag.y - ovv.y*tag.x;
double u_sq = S.B1*sinA*(1+S.beta*cosA);

double2 vL;
vL.x = -u_sq*tag.y;
vL.y = u_sq*tag.x;
double2 momS = vL;

tmpvel.x = Pvv[ic].x + momW.x + curand_normal(&fgseed[i]) + momS.x;
tmpvel.y = Pvv[ic].y + momW.y + curand_normal(&fgseed[i]) + momS.y;

tmppos.x += tmpposC.x - Pa[0].rshift.x;
tmppos.y += tmpposC.y - Pa[0].rshift.y;

if (tmppos.x < 0) tmppos.x += S.lx;
if (tmppos.y < 0) tmppos.y += S.ly;

if (tmppos.x >= S.lx) tmppos.x -= S.lx;
if (tmppos.y >= S.ly) tmppos.y -= S.ly;


FPrr[it].x = tmppos.x;
FPrr[it].y = tmppos.y;

FPvv[it].x = tmpvel.x;
FPvv[it].y = tmpvel.y;

FGmom[i].x = 0.0;
FGmom[i].y = 0.0;

FGmomR[i] = 0.0;


int3 gridPos = calcGridPos(tmppos);
uint hash = calcGridHash(gridPos);

GridParticleHash[it] = hash;
GridParticleIndex[it] = it;


}


// rearrange particle data into sorted order, and find the start of each cell
// in the sorted hash array
__global__
void reorderDataAndFindCellStartD(unsigned int *GridParticleHash, unsigned int *GridParticleIndex, 
                unsigned int *cellStart, unsigned int *cellEnd, const unsigned int Fpcount) {

// Handle to thread block group
cg::thread_block cta = cg::this_thread_block();
extern __shared__ uint sharedHash[];    // blockSize + 1 elements
uint index = __umul24(blockIdx.x,blockDim.x) + threadIdx.x;

uint hash;

// handle case when no. of particles not multiple of block size
if (index < Fpcount) {
	hash = GridParticleHash[index];

	// Load hash data into shared memory so that we can look
	// at neighboring particle's hash value without loading
	// two hash values per thread
	sharedHash[threadIdx.x+1] = hash;

	if (index > 0 && threadIdx.x == 0) {
		// first thread in block must load neighbor particle hash
		sharedHash[0] = GridParticleHash[index-1];
	}
}

cg::sync(cta);

if (index < Fpcount) {
        // If this particle has a different cell index to the previous
        // particle then it must be the first particle in the cell,
        // so store the index of this particle in the cell.
        // As it isn't the first particle, it must also be the cell end of
        // the previous particle's cell

	if (index == 0 || hash != sharedHash[threadIdx.x]) {
		cellStart[hash] = index;

		if (index > 0) {cellEnd[sharedHash[threadIdx.x]] = index;}
	}

	if (index == Fpcount - 1) {
		cellEnd[hash] = index + 1;
	}

}


}



__global__ void collision(float2* Prr, float2* FPrr, double2* FPvv, double2* FGmom, double* FGmomR,
		unsigned int *GridParticleIndex, unsigned int *cellStart, unsigned int *cellEnd,
		PARA* Pa, const unsigned int Cpcount, const unsigned int Frcount, SYS S, curandState* fgseed) {

int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i >= Cpcount) return;

uint startIndex = cellStart[i];
if (startIndex == 0xffffffff) return;

// iterate over particles in this cell
uint endIndex = cellEnd[i];
int total_cpart = endIndex - startIndex;

double fkn_en = 0.0;
double cell_vx = 0.0, cell_vy = 0.0;
double2 tmppos[max_part];
double2 tmpvel[max_part], tmpvelf;
double total_mass = 0.0;

if (total_cpart > 1){ 

	for (int j=startIndex; j<endIndex; j++) {
		int tid = j - startIndex;
		int k = GridParticleIndex[j];

		total_mass++;

		tmppos[tid].x = FPrr[k].x;
		tmppos[tid].y = FPrr[k].y;

		tmpvel[tid].x = FPvv[k].x;
		tmpvel[tid].y = FPvv[k].y;

		cell_vx += tmpvel[tid].x;
		cell_vy += tmpvel[tid].y;

		fkn_en += tmpvel[tid].x*tmpvel[tid].x + tmpvel[tid].y*tmpvel[tid].y;
	}

	double inv_total_mass = 1.0/(double)total_mass;

	double del_vx, del_vy;
	double scale_fac = 1.0;

	cell_vx *= inv_total_mass;
	cell_vy *= inv_total_mass;

	fkn_en -= total_mass*(cell_vx*cell_vx + cell_vy*cell_vy);

	if (fkn_en > 0.00000000001){
		scale_fac = sqrt(2*rgamma(fgseed,i,total_cpart)/fkn_en);
	}

	const double rot_direc = my_sign(curand_uniform(&fgseed[i])-0.5);
	const double rot11 = cos_theta;
	const double rot12 = rot_direc*sin_theta;

	for (int j=startIndex; j<endIndex; j++) {
		int tid = j - startIndex;
		int k = GridParticleIndex[j];

		del_vx = tmpvel[tid].x - cell_vx;
		del_vy = tmpvel[tid].y - cell_vy;

		tmpvelf.x = cell_vx + (rot11*del_vx + rot12*del_vy)*scale_fac;
		tmpvelf.y = cell_vy + (-rot12*del_vx + rot11*del_vy)*scale_fac;

		if (k >= Frcount) {
			int ig = k-Frcount;
			int ic = (ig/n_gbead);
			float2 dd;
			double2 mom;
			double momR;

			dd.x = tmppos[tid].x + Pa[0].rshift.x - Prr[ic].x;
			dd.y = tmppos[tid].y + Pa[0].rshift.y - Prr[ic].y;

			dd.x -= S.lx*round(dd.x/S.lx);
			dd.y -= S.ly*round(dd.y/S.ly);

			mom.x = tmpvelf.x - tmpvel[tid].x;
			mom.y = tmpvelf.y - tmpvel[tid].y;

			momR = cross_product2(dd, mom);

			FGmom[ig].x = mom.x;
			FGmom[ig].y = mom.y;

			FGmomR[ig] = momR;
		}

		FPvv[k].x = tmpvelf.x;
		FPvv[k].y = tmpvelf.y;
	}
}


}



__global__ void collision_ang(float2* Prr, float2* FPrr, double2* FPvv, double2* FGmom, double* FGmomR,
		unsigned int *GridParticleIndex, unsigned int *cellStart, unsigned int *cellEnd,
		PARA* Pa, const unsigned int Cpcount, const unsigned int Frcount, SYS S, curandState* fgseed) {

int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i >= Cpcount) return;

uint startIndex = cellStart[i];
if (startIndex == 0xffffffff) return;

// iterate over particles in this cell
uint endIndex = cellEnd[i];
int total_cpart = endIndex - startIndex;

double fkn_en = 0.0;
double cell_vx = 0.0, cell_vy = 0.0;
double cm_rx = 0.0, cm_ry = 0.0;
double2 tmppos[max_part];
double2 tmpvel[max_part], tmpvelf;
double total_mass = 0.0;

if (total_cpart > 2){ 

	for (int j=startIndex; j<endIndex; j++) {
		int tid = j - startIndex;
		int k = GridParticleIndex[j];

		total_mass++;

		tmppos[tid].x = FPrr[k].x;
		tmppos[tid].y = FPrr[k].y;

		cm_rx += tmppos[tid].x;
		cm_ry += tmppos[tid].y;

		tmpvel[tid].x = FPvv[k].x;
		tmpvel[tid].y = FPvv[k].y;

		cell_vx += tmpvel[tid].x;
		cell_vy += tmpvel[tid].y;

		fkn_en += tmpvel[tid].x*tmpvel[tid].x + tmpvel[tid].y*tmpvel[tid].y;
	}

	double inv_total_mass = 1.0/(double)total_mass;

	double rel_rx[max_part], rel_ry[max_part];
	double rvx[max_part], rvy[max_part];
	double ang_facz;
	double del_vx, del_vy;
	double scale_fac = 1.0;
	double rxx, ryy;

	cell_vx *= inv_total_mass;
	cell_vy *= inv_total_mass;

	cm_rx *= inv_total_mass;
	cm_ry *= inv_total_mass;

	fkn_en -= total_mass*(cell_vx*cell_vx + cell_vy*cell_vy);

	if (fkn_en > 0.00000000001){
		scale_fac = sqrt(2*rgamma(fgseed,i,total_cpart)/fkn_en);
	}

	const double rot_direc = my_sign(curand_uniform(&fgseed[i])-0.5);
	const double rot11 = cos_theta;
	const double rot12 = rot_direc*sin_theta;


	double rot_vz = 0.0;
	double Izz = 0.0;
	double xx, yy;

	for (int j=startIndex; j<endIndex; j++) {
		int tid = j - startIndex;

		rel_rx[tid] = tmppos[tid].x - cm_rx;
		rel_ry[tid] = tmppos[tid].y - cm_ry;

		del_vx = tmpvel[tid].x - cell_vx;
		del_vy = tmpvel[tid].y - cell_vy;

		rvx[tid] = rot11*del_vx + rot12*del_vy;
		rvy[tid] = -rot12*del_vx + rot11*del_vy;

		rxx = del_vx - rvx[tid]*scale_fac;
		ryy = del_vy - rvy[tid]*scale_fac;

		rot_vz += rel_rx[tid]*ryy - rel_ry[tid]*rxx;

		xx = rel_rx[tid]*rel_rx[tid];
		yy = rel_ry[tid]*rel_ry[tid];

		Izz += xx + yy;
	}

	if (Izz < 0.00000000001) {ang_facz = 0.0;}
	else {ang_facz = rot_vz/Izz;}

	for (int j=startIndex; j<endIndex; j++) {
		int tid = j - startIndex;
		int k = GridParticleIndex[j];

		tmpvelf.x = cell_vx + rvx[tid]*scale_fac - ang_facz*rel_ry[tid];
		tmpvelf.y = cell_vy + rvy[tid]*scale_fac + ang_facz*rel_rx[tid];

		if (k >= Frcount) {
			int ig = k-Frcount;
			int ic = (ig/n_gbead);
			float2 dd;
			double2 mom;
			double momR;

			dd.x = tmppos[tid].x + Pa[0].rshift.x - Prr[ic].x;
			dd.y = tmppos[tid].y + Pa[0].rshift.y - Prr[ic].y;

			dd.x -= S.lx*round(dd.x/S.lx);
			dd.y -= S.ly*round(dd.y/S.ly);

			mom.x = tmpvelf.x - tmpvel[tid].x;
			mom.y = tmpvelf.y - tmpvel[tid].y;

			momR = cross_product2(dd, mom);

			FGmom[ig].x = mom.x;
			FGmom[ig].y = mom.y;

			FGmomR[ig] = momR;
		}

		FPvv[k].x = tmpvelf.x;
		FPvv[k].y = tmpvelf.y;
	}
}


}


// replace every 'X' in dest with a random alphanumeric character
void short_id(char *dest)
{
	int len = strlen(dest);
	const char charset[] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
	const int charset_size = sizeof(charset) - 1;

	for (int i = 0; i < len; i++)
	{
		dest[i] = (dest[i] == 'X') ? charset[rand() % charset_size] : dest[i];
	}
}


// Change into the folder holding this executable, so outputs land next to the code
// whatever directory the job was launched from
static void chdir_to_exe_dir(void)
{
	char exe[PATH_MAX];
	ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
	if (n <= 0) { perror("readlink /proc/self/exe"); exit(-1); }
	exe[n] = '\0';
	char *slash = strrchr(exe, '/');
	if (slash) *slash = '\0';
	if (chdir(exe) != 0) { perror("chdir to executable dir"); exit(-1); }
}

int main (int argc, char*argv[]) {

const char *cli_run_id = NULL;   // run id given on the command line (optional 6th arg)

if (argc == 6 || argc == 7) {
	peclet    = atof(argv[1]);
	beta      = atof(argv[2]);
	niter     = atoi(argv[3]);
	nskip     = atoi(argv[4]);
	init_seed = atoi(argv[5]);
	if (argc == 7) cli_run_id = argv[6];
} else if (argc == 1 || argc == 2) {
	const char *path = (argc == 2) ? argv[1] : "INPUT.txt";
	FILE *inputFile = fopen(path, "r");
	if (inputFile == NULL) {
		printf("Unable to open input file %s\n", path);
		printf("FORMAT\npeclet\nbeta\nniter\nnskip\ninit_seed\n\n");
		exit(-1);
	}
	if (fscanf(inputFile, "%lf %lf %d %d %d",
	           &peclet, &beta, &niter, &nskip, &init_seed) != 5) {
		printf("Malformed input file %s\n", path);
		printf("FORMAT\npeclet\nbeta\nniter\nnskip\ninit_seed\n\n");
		fclose(inputFile);
		exit(-1);
	}
	fclose(inputFile);
} else {
	printf("\nRUN THIS WAY:\n\n\\./executable peclet beta niter nskip init_seed [run_id]\n\nOR\n./executable <inputfilepath (default=INPUT.txt)>\nFORMAT:\npeclet\nbeta\nniter\nnskip\ninit_seed\n\n");
	exit(-1);
}
S.beta = beta;

unsigned int pcount = n_bead;
unsigned int Frcount = n_rfluid;
unsigned int Fgcount = n_gfluid;
unsigned int Fpcount = n_fluid;
unsigned int Cpcount = n_cell;

// everything written from here on goes into the executable's folder
chdir_to_exe_dir();

// unique id for this run, used to tag all output files
srand(time(NULL) ^ getpid());
char run_id[64] = "XXXXXX";
char runlog_str[128] = "run.log";
if (cli_run_id != NULL) {
	snprintf(run_id, sizeof run_id, "%s", cli_run_id);
	// slurm runs: per-run log goes to slurm_output/runlogs (merged into run.log by cleanup_slurm.py)
	mkdir("slurm_output", 0755);
	mkdir("slurm_output/runlogs", 0755);
	snprintf(runlog_str, sizeof runlog_str, "slurm_output/runlogs/run_%s.log", run_id);
} else {
	short_id(run_id);
}

time_t t = time(NULL);
struct tm *local = localtime(&t);

int year  = local->tm_year + 1900;
int month = local->tm_mon + 1;
int day   = local->tm_mday;
int hour  = local->tm_hour;
int min   = local->tm_min;
int sec   = local->tm_sec;

printf("%s\n", run_id);

// make sure output directories exist
mkdir("movies", 0755);
mkdir("thermo", 0755);
mkdir("last_snap", 0755);

snprintf(name1_str, sizeof name1_str, "movies/movie_%s.lammpstrj", run_id);
snprintf(name2_str, sizeof name2_str, "thermo/thermo_data_%s.dat", run_id);
snprintf(name3_str, sizeof name3_str, "last_snap/last_snap_%s.dat", run_id);

// Initialize Data
set_all();

// Error code to check return values for CUDA calls
cudaError_t err = cudaSuccess;

// Create memory buffer
float2 *Prr_gpu = NULL;
err = cudaMalloc(&Prr_gpu, n_bead * sizeof(float2));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector Prr_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

float2 *PVrr_gpu = NULL;
err = cudaMalloc(&PVrr_gpu, n_bead * sizeof(float2));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector PVrr_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

double2 *Pvv_gpu = NULL;
err = cudaMalloc(&Pvv_gpu, n_bead * sizeof(double2));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector Pvv_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

double2 *Pff_gpu = NULL;
err = cudaMalloc(&Pff_gpu, n_bead * sizeof(double2));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector Pff_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

double *Ptt_gpu = NULL;
err = cudaMalloc(&Ptt_gpu, n_bead * sizeof(double));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector Ptt_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

double *Ptheta_gpu = NULL;
err = cudaMalloc(&Ptheta_gpu, n_bead * sizeof(double));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector Ptheta_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

double *Pav_gpu = NULL;
err = cudaMalloc(&Pav_gpu, n_bead * sizeof(double));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector Pav_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

unsigned int *PNverl_gpu = NULL;
err = cudaMalloc(&PNverl_gpu, n_bead * sizeof(unsigned int));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector PNverl_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

PART *Pverl_gpu = NULL;
err = cudaMalloc(&Pverl_gpu, n_bead * sizeof(PART));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector Pverl_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

unsigned short *vflag;
err = cudaMallocManaged(&vflag, 1 * sizeof(unsigned short));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate unified memory vflag (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

float2 *FPrr_gpu = NULL;
err = cudaMalloc(&FPrr_gpu, n_fluid * sizeof(float2));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector FPrr_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

double2 *FPvv_gpu = NULL;
err = cudaMalloc(&FPvv_gpu, n_fluid * sizeof(double2));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector FPvv_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

double2 *FPmom_gpu = NULL;
err = cudaMalloc(&FPmom_gpu, n_rfluid * sizeof(double2));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector FPmom_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

double *FPmomR_gpu = NULL;
err = cudaMalloc(&FPmomR_gpu, n_rfluid * sizeof(double));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector FPmomR_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

double2 *FGmom_gpu = NULL;
err = cudaMalloc(&FGmom_gpu, n_gfluid * sizeof(double2));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector FGmom_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

double *FGmomR_gpu = NULL;
err = cudaMalloc(&FGmomR_gpu, n_gfluid * sizeof(double));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector FGmomR_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

PARA *pa_gpu = NULL;
err = cudaMalloc(&pa_gpu, 1 * sizeof(PARA));
if (err != cudaSuccess) {
        fprintf(stderr, "Failed to allocate device vector pa_gpu (error code %s)!\n", cudaGetErrorString(err));
        exit(EXIT_FAILURE);
}

unsigned int *GridParticleHash_gpu = NULL;
err = cudaMalloc(&GridParticleHash_gpu, n_fluid * sizeof(unsigned int));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector GridParticleHash_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

unsigned int *GridParticleIndex_gpu = NULL;
err = cudaMalloc(&GridParticleIndex_gpu, n_fluid * sizeof(unsigned int));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector GridParticleIndex_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

unsigned int *cellStart_gpu = NULL;
err = cudaMalloc(&cellStart_gpu, n_cell * sizeof(unsigned int));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector cellStart_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

unsigned int *cellEnd_gpu = NULL;
err = cudaMalloc(&cellEnd_gpu, n_cell * sizeof(unsigned int));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector cellEnd_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

unsigned int *CollParticleHash_gpu = NULL;
err = cudaMalloc(&CollParticleHash_gpu, n_rfluid * sizeof(unsigned int));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector CollParticleHash_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

unsigned int *CollParticleIndex_gpu = NULL;
err = cudaMalloc(&CollParticleIndex_gpu, n_rfluid * sizeof(unsigned int));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector CollParticleIndex_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

unsigned int *cellStartColl_gpu = NULL;
err = cudaMalloc(&cellStartColl_gpu, (n_bead+1) * sizeof(unsigned int));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector cellStartColl_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

unsigned int *cellEndColl_gpu = NULL;
err = cudaMalloc(&cellEndColl_gpu, (n_bead+1) * sizeof(unsigned int));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector cellEndColl_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

curandState *fgs_gpu;
err = cudaMalloc(&fgs_gpu, n_cell * sizeof(curandState));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector fgs_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

/* Transfer data to memory buffer */
err = cudaMemcpy(Prr_gpu, Prr, n_bead * sizeof(float2),cudaMemcpyHostToDevice);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to copy vector Prr_gpu from host to device (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaMemcpy(Pvv_gpu, Pvv, n_bead * sizeof(double2),cudaMemcpyHostToDevice);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to copy vector Pvv_gpu from host to device (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaMemcpy(Ptt_gpu, Ptt, n_bead * sizeof(double),cudaMemcpyHostToDevice);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to copy vector Ptt_gpu from host to device (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaMemcpy(Ptheta_gpu, Ptheta, n_bead * sizeof(double),cudaMemcpyHostToDevice);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to copy vector Ptheta_gpu from host to device (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaMemcpy(Pav_gpu, Pav, n_bead * sizeof(double),cudaMemcpyHostToDevice);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to copy vector Pav_gpu from host to device (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaMemcpy(FPrr_gpu, FPrr, n_fluid * sizeof(float2),cudaMemcpyHostToDevice);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to copy vector FPrr_gpu from host to device (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaMemcpy(FPvv_gpu, FPvv, n_fluid * sizeof(double2),cudaMemcpyHostToDevice);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to copy vector FPvv_gpu from host to device (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaMemcpy(pa_gpu, Pa, 1 * sizeof(PARA),cudaMemcpyHostToDevice);
if (err != cudaSuccess) {
        fprintf(stderr, "Failed to copy vector pa_gpu from host to device (error code %s)!\n", cudaGetErrorString(err));
        exit(EXIT_FAILURE);
}

	
/* Set kernel work size */
int blocksPerGrid =(n_bead + threadsPerBlock - 1) / threadsPerBlock;
int FrblocksPerGrid =(n_rfluid + threadsPerBlock - 1) / threadsPerBlock;
int FgblocksPerGrid =(n_gfluid + threadsPerBlock - 1) / threadsPerBlock;
int FblocksPerGrid =(n_fluid + threadsPerBlock - 1) / threadsPerBlock;
int CblocksPerGrid =(n_cell + threadsPerBlock - 1) / threadsPerBlock;
unsigned int smemSize = sizeof(unsigned int)*(threadsPerBlock+1);
	

int i, j, k, step, mstep;
FILE *fname1,*fname2,*fname3,*fname4;
double knen;
double2 mom, tvv;
float2 ovec;

fname1 = fopen(name1_str, "w");
fname2 = fopen(name2_str, "w");
fname4 = fopen(runlog_str, "a");

if (fname1 == NULL) {printf("fname1 (%s) could not be opened!\n", name1_str); exit(-2);}
if (fname2 == NULL) {printf("fname2 (%s) could not be opened!\n", name2_str); exit(-2);}
if (fname4 == NULL) {printf("fname4 (%s) could not be opened!\n", runlog_str); exit(-2);}

// one table per run: a header line, then one "name  value" row per parameter
{
char host[64] = "unknown";
gethostname(host, sizeof host);
host[sizeof host - 1] = '\0';

#define LOG_SEC(title)     fprintf(fname4, "  [%s]\n", title)
#define LOG_I(name, val)   fprintf(fname4, "    %-18s %d\n",    name, (int)(val))
#define LOG_D(name, val)   fprintf(fname4, "    %-18s %.10lg\n", name, (double)(val))
#define LOG_S(name, val)   fprintf(fname4, "    %-18s %s\n",    name, val)

fprintf(fname4, "==================================================\n");
fprintf(fname4, "RUN %s   %04d-%02d-%02d %02d:%02d:%02d   host: %s\n",
	run_id, year, month, day, hour, min, sec, host);
fprintf(fname4, "--------------------------------------------------\n");

LOG_SEC("files");
LOG_S("executable",   argv[0]);
LOG_S("movie",        name1_str);
LOG_S("thermo",       name2_str);
LOG_S("last_snap",    name3_str);

LOG_SEC("inputs");
LOG_D("peclet",       peclet);
LOG_D("beta",         beta);
LOG_I("niter",        niter);
LOG_I("nskip",        nskip);
LOG_I("init_seed",    init_seed);

LOG_SEC("box / cells");
LOG_D("LLx",          LLx);
LOG_D("LLy",          LLy);
LOG_I("n_cellx",      n_cellx);
LOG_I("n_celly",      n_celly);
LOG_I("n_cell",       n_cell);

LOG_SEC("MPC fluid");
LOG_I("fdensity",     fdensity);
LOG_I("n_rfluid",     n_rfluid);
LOG_I("n_gbead",      n_gbead);
LOG_I("n_gfluid",     n_gfluid);
LOG_I("n_fluid",      n_fluid);
LOG_I("n_total",      n_total);
LOG_D("kBT",          kBT);
LOG_D("cos_theta",    cos_theta);
LOG_D("sin_theta",    sin_theta);
LOG_D("rot_angle_deg", acos(cos_theta)*180.0/PI);
LOG_I("max_part",     max_part);

LOG_SEC("time stepping");
LOG_D("dtmpc",        dtmpc);
LOG_D("dtmd",         dtmd);
LOG_I("n_time",       n_time);
LOG_I("nsave",        nsave);

LOG_SEC("squirmer");
LOG_I("n_bead",       n_bead);
LOG_D("sigmaP",       sigmaP);
LOG_D("sigmaA",       sigmaA);
LOG_D("radiusA",      radiusA);
LOG_D("rshiftA",      rshiftA);
LOG_D("mass",         S.mass);
LOG_D("moI",          S.moI);
LOG_D("B1",           S.B1);

LOG_SEC("interactions");
LOG_D("Wrcut",        Wrcut);
LOG_D("Lrcut",        Lrcut);
LOG_D("Arcut",        S.Arcut);
LOG_D("Arverl",       sqrt(S.Arverl2));
LOG_I("maxneigh",     maxneigh);
LOG_D("SMALL",        SMALL);

LOG_SEC("gpu");
LOG_I("threadsPerBlock", threadsPerBlock);

fprintf(fname4, "==================================================\n\n");
fflush(fname4);
}

for (i=0; i<n_cell; i++) {

	cell_vv[i].x = 0;
	cell_vv[i].y = 0;
	cell_nof[i] = 0;
}



//GPU INITIALIZATION//
rnd_init<<<CblocksPerGrid, threadsPerBlock>>>(Cpcount,S,fgs_gpu);

checkCudaErrors(cudaMemset(FGmom_gpu, 0, n_gfluid * sizeof(double2)));
checkCudaErrors(cudaMemset(FGmomR_gpu, 0, n_gfluid * sizeof(double)));

MDcell_list<<<blocksPerGrid, threadsPerBlock>>>(Prr_gpu,PVrr_gpu,PNverl_gpu,Pverl_gpu,pa_gpu,pcount,S);
vflag[0] = 0;
MD_forces<<<blocksPerGrid, threadsPerBlock>>>(Prr_gpu,Pav_gpu,Pff_gpu,PNverl_gpu,Pverl_gpu,pa_gpu,pcount,S);
cudaDeviceSynchronize();


		cudaMemcpy(Pvv, Pvv_gpu, n_bead * sizeof(double2), cudaMemcpyDeviceToHost);
		cudaMemcpy(FPvv, FPvv_gpu, n_fluid * sizeof(double2), cudaMemcpyDeviceToHost);

		knen=0; mom.x=0; mom.y=0;
		for (i=0;i<n_rfluid;i++){
			mom.x += FPvv[i].x;
			mom.y += FPvv[i].y;
			knen += 0.5*(FPvv[i].x*FPvv[i].x + FPvv[i].y*FPvv[i].y);
		}
		for (i=0;i<n_bead;i++){
			mom.x += S.mass*Pvv[i].x;
			mom.y += S.mass*Pvv[i].y;
			knen += 0.5*S.mass*(Pvv[i].x*Pvv[i].x + Pvv[i].y*Pvv[i].y);
		}
		fprintf(fname2,"%d %lg %lg %lg\n",0,knen/((double)(n_rfluid+n_bead)),mom.x,mom.y);
		fflush(fname2);


		fprintf(fname1,"ITEM: TIMESTEP\n");
		fprintf(fname1,"%d\n", 0);
		fprintf(fname1,"ITEM: NUMBER OF ATOMS\n");
		fprintf(fname1,"%d\n",n_bead);
		fprintf(fname1,"ITEM: BOX BOUNDS pp pp pp\n");
		fprintf(fname1,"0 %lf\n",S.lx);
		fprintf(fname1,"0 %lf\n",S.ly);
		fprintf(fname1,"0 1\n");
		fprintf(fname1,"ITEM: ATOMS id type x y z mux muy muz\n");
		for (i=0;i<n_bead;i++) {
			ovec.x = cos(Ptheta[i]);
			ovec.y = sin(Ptheta[i]);

//			fprintf(fname1,"%d %d %f %f 0.5 %f %f 0\n",(i+1),1,Prr[i].x,Prr[i].y,ovec.x,ovec.y);
			fprintf(fname1,"%d %d %f %f 0.5 %f %f 0\n",(i+1),1,Pa[0].msdp[i].x,Pa[0].msdp[i].y,ovec.x,ovec.y);
		}
		fflush(fname1);


for (step=0; step < niter; step++) {

	MDyn1_first<<<blocksPerGrid, threadsPerBlock>>>(Prr_gpu,PVrr_gpu,Pvv_gpu,Pff_gpu,Pav_gpu,Ptt_gpu,Ptheta_gpu,FGmom_gpu,FGmomR_gpu,vflag,pa_gpu,pcount,S,fgs_gpu);
	cudaDeviceSynchronize();
	if (vflag[0] == 1) {
		MDcell_list<<<blocksPerGrid, threadsPerBlock>>>(Prr_gpu,PVrr_gpu,PNverl_gpu,Pverl_gpu,pa_gpu,pcount,S);
		vflag[0] = 0;
	}
	MD_forces<<<blocksPerGrid, threadsPerBlock>>>(Prr_gpu,Pav_gpu,Pff_gpu,PNverl_gpu,Pverl_gpu,pa_gpu,pcount,S);
	cudaDeviceSynchronize();
	MDyn2<<<blocksPerGrid, threadsPerBlock>>>(Pvv_gpu,Pff_gpu,Pav_gpu,Ptt_gpu,pcount,S);

	for (mstep=0; mstep < (n_time-1); mstep++) {
		MDyn1<<<blocksPerGrid, threadsPerBlock>>>(Prr_gpu,PVrr_gpu,Pvv_gpu,Pff_gpu,Pav_gpu,Ptt_gpu,Ptheta_gpu,vflag,pa_gpu,pcount,S);
		cudaDeviceSynchronize();
		if (vflag[0] == 1) {
			MDcell_list<<<blocksPerGrid, threadsPerBlock>>>(Prr_gpu,PVrr_gpu,PNverl_gpu,Pverl_gpu,pa_gpu,pcount,S);
			vflag[0] = 0;
		}
		MD_forces<<<blocksPerGrid, threadsPerBlock>>>(Prr_gpu,Pav_gpu,Pff_gpu,PNverl_gpu,Pverl_gpu,pa_gpu,pcount,S);
		cudaDeviceSynchronize();
		MDyn2<<<blocksPerGrid, threadsPerBlock>>>(Pvv_gpu,Pff_gpu,Pav_gpu,Ptt_gpu,pcount,S);
	}

	streaming<<<FrblocksPerGrid, threadsPerBlock>>>(Prr_gpu,Pvv_gpu,Pav_gpu,Ptheta_gpu,FPrr_gpu,FPvv_gpu,FPmom_gpu,FPmomR_gpu,pa_gpu,GridParticleHash_gpu,GridParticleIndex_gpu,CollParticleHash_gpu,CollParticleIndex_gpu,pcount,Frcount,S);
	cudaDeviceSynchronize();

	thrust::stable_sort_by_key(thrust::device_ptr<uint>(CollParticleHash_gpu),
			thrust::device_ptr<uint>(CollParticleHash_gpu + Frcount),
			thrust::device_ptr<uint>(CollParticleIndex_gpu));

	checkCudaErrors(cudaMemset(cellStartColl_gpu, 0xffffffff, (n_bead+1)*sizeof(unsigned int)));	// set all cells to empty
	reorderDataColloid<<<FrblocksPerGrid, threadsPerBlock, smemSize>>>(CollParticleHash_gpu,CollParticleIndex_gpu,cellStartColl_gpu,cellEndColl_gpu,Frcount);
	cudaDeviceSynchronize();

	colloid_update<<<blocksPerGrid, threadsPerBlock>>>(Pvv_gpu,Pav_gpu,FPmom_gpu,FPmomR_gpu,CollParticleIndex_gpu,cellStartColl_gpu,cellEndColl_gpu,pcount,S);
	ghost_sort<<<FgblocksPerGrid, threadsPerBlock>>>(Prr_gpu,Pvv_gpu,Pav_gpu,Ptheta_gpu,FPrr_gpu,FPvv_gpu,FGmom_gpu,FGmomR_gpu,pa_gpu,GridParticleHash_gpu,GridParticleIndex_gpu,Fgcount,Frcount,S,fgs_gpu);
	cudaDeviceSynchronize();

	thrust::stable_sort_by_key(thrust::device_ptr<uint>(GridParticleHash_gpu),
			thrust::device_ptr<uint>(GridParticleHash_gpu + Fpcount),
			thrust::device_ptr<uint>(GridParticleIndex_gpu));

	checkCudaErrors(cudaMemset(cellStart_gpu, 0xffffffff, n_cell*sizeof(unsigned int)));		// set all cells to empty
	reorderDataAndFindCellStartD<<<FblocksPerGrid, threadsPerBlock, smemSize>>>(GridParticleHash_gpu,GridParticleIndex_gpu,cellStart_gpu,cellEnd_gpu,Fpcount);
	cudaDeviceSynchronize();

//	collision<<<CblocksPerGrid, threadsPerBlock>>>(Prr_gpu,FPrr_gpu,FPvv_gpu,FGmom_gpu,FGmomR_gpu,GridParticleIndex_gpu,cellStart_gpu,cellEnd_gpu,pa_gpu,Cpcount,Frcount,S,fgs_gpu);
	collision_ang<<<CblocksPerGrid, threadsPerBlock>>>(Prr_gpu,FPrr_gpu,FPvv_gpu,FGmom_gpu,FGmomR_gpu,GridParticleIndex_gpu,cellStart_gpu,cellEnd_gpu,pa_gpu,Cpcount,Frcount,S,fgs_gpu);
	cudaDeviceSynchronize();

	if (step > nskip && (step+1) % nsave == 0){

		// Transfer result from the memory buffer //
		cudaMemcpy(Prr, Prr_gpu, n_bead * sizeof(float2), cudaMemcpyDeviceToHost);
		cudaMemcpy(Pvv, Pvv_gpu, n_bead * sizeof(double2), cudaMemcpyDeviceToHost);
//		cudaMemcpy(Pff, Pff_gpu, n_bead * sizeof(double2), cudaMemcpyDeviceToHost);
//		cudaMemcpy(Pav, Pav_gpu, n_bead * sizeof(double), cudaMemcpyDeviceToHost);
		cudaMemcpy(Ptheta, Ptheta_gpu, n_bead * sizeof(double), cudaMemcpyDeviceToHost);
//		cudaMemcpy(FPrr, FPrr_gpu, n_fluid * sizeof(float2), cudaMemcpyDeviceToHost);
//		cudaMemcpy(FPvv, FPvv_gpu, n_fluid * sizeof(double2), cudaMemcpyDeviceToHost);
//		cudaMemcpy(FGmom, FGmom_gpu, n_gfluid * sizeof(double2), cudaMemcpyDeviceToHost);
//		cudaMemcpy(GridParticleHash, GridParticleHash_gpu, n_fluid * sizeof(unsigned int), cudaMemcpyDeviceToHost);
//		cudaMemcpy(GridParticleIndex, GridParticleIndex_gpu, n_fluid * sizeof(unsigned int), cudaMemcpyDeviceToHost);
//		cudaMemcpy(cellStart, cellStart_gpu, n_cell * sizeof(unsigned int), cudaMemcpyDeviceToHost);
//		cudaMemcpy(cellEnd, cellEnd_gpu, n_cell * sizeof(unsigned int), cudaMemcpyDeviceToHost);
		cudaMemcpy(Pa, pa_gpu, 1 * sizeof(PARA), cudaMemcpyDeviceToHost);


		knen=0; mom.x=0; mom.y=0;
		for (i=0;i<n_rfluid;i++){
			mom.x += FPvv[i].x;
			mom.y += FPvv[i].y;
			knen += 0.5*(FPvv[i].x*FPvv[i].x + FPvv[i].y*FPvv[i].y);
		}
		for (i=0;i<n_bead;i++){
			tvv.x=0; tvv.y=0;
			for (j=0;j<n_gbead;j++){
				k = i*n_gbead + j;
				tvv.x += FGmom[k].x;
				tvv.y += FGmom[k].y;
			}
			tvv.x = tvv.x/S.mass + Pvv[i].x;
			tvv.y = tvv.y/S.mass + Pvv[i].y;
			mom.x += S.mass*tvv.x;
			mom.y += S.mass*tvv.y;
			knen += 0.5*S.mass*(tvv.x*tvv.x + tvv.y*tvv.y);
		}
		fprintf(fname2,"%d %lg %lg %lg\n",step,knen/((double)(n_rfluid+n_bead)),mom.x,mom.y);
		fflush(fname2);

		fprintf(fname1,"ITEM: TIMESTEP\n");
		fprintf(fname1,"%d\n", step);
		fprintf(fname1,"ITEM: NUMBER OF ATOMS\n");
		fprintf(fname1,"%d\n",n_bead);
		fprintf(fname1,"ITEM: BOX BOUNDS pp pp pp\n");
		fprintf(fname1,"0 %lf\n",S.lx);
		fprintf(fname1,"0 %lf\n",S.ly);
		fprintf(fname1,"0 1\n");
		fprintf(fname1,"ITEM: ATOMS id type x y z mux muy muz\n");
		for (i=0;i<n_bead;i++) {
			ovec.x = cos(Ptheta[i]);
			ovec.y = sin(Ptheta[i]);

//			fprintf(fname1,"%d %d %f %f 0.5 %f %f 0\n",(i+1),1,Prr[i].x,Prr[i].y,ovec.x,ovec.y);
			fprintf(fname1,"%d %d %f %f 0.5 %f %f 0\n",(i+1),1,Pa[0].msdp[i].x,Pa[0].msdp[i].y,ovec.x,ovec.y);
		}
		fflush(fname1);

	}

}


fclose(fname1);
fclose(fname2);

cudaMemcpy(FPrr, FPrr_gpu, n_fluid * sizeof(float2), cudaMemcpyDeviceToHost);
cudaMemcpy(FPvv, FPvv_gpu, n_fluid * sizeof(double2), cudaMemcpyDeviceToHost);
cudaMemcpy(Pa, pa_gpu, 1 * sizeof(PARA), cudaMemcpyDeviceToHost);

double2 fsp;

fname3 = fopen(name3_str, "w");
if (fname3 == NULL) {printf("fname3 (%s) could not be opened!\n", name3_str); exit(-2);}
for (i=0;i<n_fluid;i++) {

        fsp.x = FPrr[i].x + Pa[0].rshift.x;
        fsp.y = FPrr[i].y + Pa[0].rshift.y;

        fsp.x -= S.lx*round((fsp.x-S.lxby2)/S.lx);
        fsp.y -= S.ly*round((fsp.y-S.lyby2)/S.ly);

	fprintf(fname3,"%lg %lg %lg %lg\n",fsp.x,fsp.y,FPvv[i].x,FPvv[i].y);
}
fclose(fname3);
fclose(fname4);

err = cudaGetLastError();
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to launch kernel (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}


/* Finalization */
err = cudaFree(Prr_gpu);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector Prr_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaFree(PVrr_gpu);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector PVrr_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaFree(Pvv_gpu);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector Pvv_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaFree(Pff_gpu);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector Pff_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaFree(Ptt_gpu);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector Ptt_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaFree(Ptheta_gpu);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector Ptheta_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaFree(Pav_gpu);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector Pav_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaFree(PNverl_gpu);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector PNverl_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaFree(Pverl_gpu);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector Pverl_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaFree(vflag);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free unified memory vflag (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}
	
err = cudaFree(FPrr_gpu);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector FPrr_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaFree(FPvv_gpu);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector FPvv_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaFree(FPmom_gpu);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector FPmom_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaFree(FPmomR_gpu);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector FPmomR_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaFree(FGmom_gpu);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector FGmom_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaFree(FGmomR_gpu);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector FGmomR_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaFree(pa_gpu);
if (err != cudaSuccess) {
        fprintf(stderr, "Failed to free device vector pa_gpu (error code %s)!\n", cudaGetErrorString(err));
        exit(EXIT_FAILURE);
}

err = cudaFree(GridParticleHash_gpu);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector GridParticleHash_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaFree(GridParticleIndex_gpu);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector GridParticleIndex_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaFree(cellStart_gpu);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector cellStart_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaFree(cellEnd_gpu);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector cellEnd_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaFree(CollParticleHash_gpu);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector CollParticleHash_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaFree(CollParticleIndex_gpu);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector CollParticleIndex_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaFree(cellStartColl_gpu);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector cellStartColl_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaFree(cellEndColl_gpu);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector cellEndColl_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaFree(fgs_gpu);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector fgs_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

	

return 0;


}



void set_all(void){

srand48(init_seed);
S.ranSEED = init_seed;

S.lx = LLx;
S.ly = LLy;

S.lxby2 = S.lx*0.5;
S.lyby2 = S.ly*0.5;

S.mass = PI*radiusA2*fdensity;
S.moI = (1./2.)*S.mass*radiusA2;
S.dt = dtmd;
S.dtby2 = 0.5*dtmd;
S.dtby2m = S.dtby2/S.mass;

//double viscosity = 127.39;
//double trans_D = 1.0/(2.0*PI*viscosity*sigmaA);
double trans_D = 0.00116;
S.B1 = 2.0*peclet*trans_D/sigmaA;

printf("B1, beta, Peclet: %2.15lf %2.1lf %2.1lf\n",S.B1,S.beta,peclet);


S.epsi = 48.0*1.0;

float twice_Vgap = 2.0;
float Vgap = 0.5*twice_Vgap;
S.Vgap2 = Vgap*Vgap;

float rcut = Lrcut + rshiftA;
S.Arcut = rcut;
float rverl = (rcut + twice_Vgap);
S.Arverl2 = rverl*rverl;


//INITIAL RANDOM SHIFT
Pa[0].tmpshift.x = 0.0;
Pa[0].tmpshift.y = 0.0;

Pa[0].rshift.x = drand48() - 0.5;
Pa[0].rshift.y = drand48() - 0.5;


//INITIALIZE
init();
fluid_init();

}



//COLLOID PART
void init (void) {

int i, j, dummy;
double2 cm_v;
double scale_kBT=sqrt(kBT/S.mass);
double rtx, rty;
double dx, dy, dd;

////POSITION////

i = 0;
Prr[i].x = S.lxby2;
Prr[i].y = S.lyby2;

for (i=1;i<n_bead;i++) {

	dummy = 1;
	while (dummy==1) {

	        dummy = 0;

		rtx = S.lx*drand48();
		rty = S.ly*drand48();

		for (j=0;j<i;j++) {

			dx = rtx - Prr[j].x;
			dy = rty - Prr[j].y;

                        dx -= S.lx*round(dx/S.lx);
                        dy -= S.ly*round(dy/S.ly);

                        dd = sqrt(dx*dx + dy*dy);

                        if (dd < sigmaALJ) {
	                        dummy = 1;
                        }
                }
	}

	Prr[i].x = rtx;
	Prr[i].y = rty;
}


////VELOCITY////

cm_v.x=0.0; cm_v.y=0.0;
for (i=0;i<n_bead;i++){

	Pvv[i].x = scale_kBT*gasdev();
	cm_v.x += Pvv[i].x;
	Pvv[i].y = scale_kBT*gasdev();
	cm_v.y += Pvv[i].y;
}

cm_v.x /= ((double)n_bead);
cm_v.y /= ((double)n_bead);

for (i=0;i<n_bead;i++){

	Pvv[i].x -= cm_v.x;
	Pvv[i].y -= cm_v.y;

	Pa[0].msdp[i].x = Prr[i].x;
	Pa[0].msdp[i].y = Prr[i].y;
}


////ORIENTATION////

for (i=0;i<n_bead;i++) {
	
	Ptheta[i] = TWOPI*drand48();

	Pav[i] = 0;
	Ptt[i] = 0;
}


}


//FLUID PART
void fluid_init (void) {

int i, j, dummy;
double2 cm_v;
double scale_kBT=sqrt(kBT);
double dx, dy, dd;

for (i=0;i<n_rfluid;i++){

	dummy = 1;
	while (dummy==1) {

		dummy = 0;
	
		FPrr[i].x = S.lx*drand48();
		FPrr[i].y = S.ly*drand48();

		for (j=0;j<n_bead;j++) {
			dx = FPrr[i].x - Prr[j].x;
			dy = FPrr[i].y - Prr[j].y;

                        dx -= S.lx*round(dx/S.lx);
                        dy -= S.ly*round(dy/S.ly);

			dd = sqrt(dx*dx + dy*dy);

			if (dd < radiusA) {
				dummy = 1;
			}
		}
	}
}


cm_v.x=0.0; cm_v.y=0.0;
for (i=0;i<n_rfluid;i++){

	FPvv[i].x = scale_kBT*gasdev();
	cm_v.x += FPvv[i].x;
	FPvv[i].y = scale_kBT*gasdev();
	cm_v.y += FPvv[i].y;
}

cm_v.x /= ((double)n_rfluid);
cm_v.y /= ((double)n_rfluid);

for (i=0;i<n_rfluid;i++){

	FPvv[i].x -= cm_v.x;
	FPvv[i].y -= cm_v.y;
}


}


//##########################
double gasdev(void)
{
  static int iset=0;
  static double gset;
  double fac,rsq,v1,v2;

  if (iset == 0) {
    do {
      v1=2.0*drand48()-1.0;
      v2=2.0*drand48()-1.0;
      rsq=v1*v1+v2*v2;
    } while (rsq >= 1.0 || rsq == 0.0);
    fac=sqrt(-2.0*log(rsq)/rsq);
    gset=v1*fac;
    iset=1;
     return (double)(v2*fac);
  } else {
     iset=0;
    return (double)gset;
  }
}
//##########################

