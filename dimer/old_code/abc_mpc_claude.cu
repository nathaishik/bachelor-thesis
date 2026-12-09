#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <time.h>
#include <cuda.h>
#include "helper_cuda.h"
#include <curand_kernel.h>
#include <thrust/sort.h>
#include <thrust/device_ptr.h>

#include <cooperative_groups.h>

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

namespace cg = cooperative_groups;


#define  PI                     3.1415926535897932384626433832795028841971693993751
#define  TWOPI                  6.2831853071795864769252867665590057683943387987502

#define  my_max(x,y)		(((x) >= (y)) ? (x) : (y))
#define  my_min(x,y)		(((x) <= (y)) ? (x) : (y))
#define  my_sign(x)		(((x) >= 0) - ((x) < 0))

#define  LLx			64.0
#define  LLy			64.0

#define  n_cellx		((int)LLx)
#define  n_celly		((int)LLy)
#define  n_cell			(n_cellx*n_celly)

#define  fdensity		20
#define  n_fluid		(n_cell*fdensity)

#define  n_abp			1
#define  n_mono			2
#define  n_bead			(n_abp*n_mono)

#define  n_total		(n_fluid + n_bead)

#define  threadsPerBlock	256
#define  nsave			500

#define  cos_theta		-0.64278760968
#define  sin_theta		0.76604444311

#define  dtmpc			0.02
#define  half_dtmpc2		(0.5*dtmpc*dtmpc)
#define  max_part		128
#define  dtmd			0.01
#define  n_time			((int)round(dtmpc/dtmd))

#define  sigmaP			1.0
#define  sigmaA			(sigmaP)

#define  k_const		10000.0
#define  r0_link		(sigmaA)

#define  Wrcut			(pow(2.0,(1.0/6.0))*sigmaP)
#define  maxneigh		30

#define  kBT			1.0   

#define  SMALL			0.0001

typedef struct{
	unsigned int neighP[maxneigh];
} PART;
	
typedef struct{

	float2 rshift, tmpshift;
	short Nbond[n_mono], Bconn[n_mono][2];
	double r0_Aequi[2];
	double2 msdp[n_mono];
	double slip_vel[n_mono];

} PARA;

typedef struct{

        float lx, ly;
        float lxby2, lyby2;
        float dt, dtby2m, mass;
	double active_vel;
	float epsi, Vgap2;
	float Wrcut2, Wrverl2;
	int ranSEED;

} SYS;

PART Pverl[n_bead];
PARA Pa[1];
SYS S;

double2 Prr[n_bead];
double2 Pff[n_bead];
double2 Pvv[n_bead];
float2 PVrr[n_bead];
double2 Pavv[n_bead];
int PNverl[n_bead];
float2 FPrr[n_fluid];
double2 FPvv[n_fluid];
unsigned int GridParticleHash[n_total], GridParticleIndex[n_total];
unsigned int cellStart[n_cell], cellEnd[n_cell];
double2 cell_vv[n_cell];
int cell_nof[n_cell];

int niter, nskip, step, init_seed;
char name1_str[100],name2_str[100];
double peclet, beta;

double gasdev(void);
void set_all(void);
void init(void);
void fluid_init(void);
void flow_cal(void);

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call) do {                            \
    cudaError_t err = (call);                            \
    if (err != cudaSuccess) {                            \
        fprintf(stderr, "%s:%d: %s failed: %s\n",        \
                __FILE__, __LINE__, #call,               \
                cudaGetErrorString(err));               \
        std::exit(EXIT_FAILURE);                        \
    }                                                   \
} while (0)

// check a kernel launch AND its execution; pinpoints which kernel failed
#define KCHECK(name) do {                                  \
    CUDA_CHECK(cudaGetLastError());                        \
    CUDA_CHECK(cudaDeviceSynchronize());                   \
} while (0)


__global__ void rnd_init( const unsigned int Cpcount, SYS S, curandState* fgseed) {

int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i >= Cpcount) { return;}

curand_init(S.ranSEED, i, 0, &fgseed[i]); //    Initialize CURAND

}


// Marsaglia-Tsang algorithm of gamma random number
__device__ double rgamma(curandState* fgseed, int i, int Nc) {
        double d = 1.5*Nc - 1.833333333333333333333333333333333333333333333333333333333333333; // 3 (Nc - 1) / 2 - 1 / 3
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


// calculate position in uniform grid
__device__ int2 calcGridPos(float2 p) {

int2 gridPos;

gridPos.x = floor(p.x);
gridPos.y = floor(p.y);
	
return gridPos;

}

// calculate cell no in grid from position
__device__ uint calcGridHash(int2 gridPos) {

gridPos.x = (n_cellx+gridPos.x) % n_cellx;
gridPos.y = (n_celly+gridPos.y) % n_celly;

return gridPos.y*n_cellx + gridPos.x;

}



__global__ void MDyn1_first(double2* Prr, float2* PVrr, double2* Pvv, double2* Pavv, double2* Pff,
		unsigned short* vflag, PARA* Pa, const unsigned int pcount, SYS S, curandState* fgseed) {

int i = blockIdx.x * blockDim.x + threadIdx.x;

if (i >= pcount) {return;}

double2 tmppos;
double2 tmpfor;
double2 tmpvel;
double2 tmpavel;
double2 disp;

tmppos.x = Prr[i].x;
tmppos.y = Prr[i].y;

tmpvel.x = Pvv[i].x;
tmpvel.y = Pvv[i].y;

tmpfor.x = Pff[i].x;
tmpfor.y = Pff[i].y;

tmpavel.x = Pavv[i].x;
tmpavel.y = Pavv[i].y;

disp.x = S.dt*(tmpvel.x + tmpavel.x + tmpfor.x*S.dtby2m);
disp.y = S.dt*(tmpvel.y + tmpavel.y + tmpfor.y*S.dtby2m);

tmppos.x += disp.x;
tmppos.y += disp.y;

Pa[0].msdp[i].x += disp.x;
Pa[0].msdp[i].y += disp.y;

if (tmppos.x < 0) tmppos.x += S.lx;
if (tmppos.y < 0) tmppos.y += S.ly;

if (tmppos.x > S.lx) tmppos.x -= S.lx;
if (tmppos.y > S.ly) tmppos.y -= S.ly;

Prr[i].x = tmppos.x;
Prr[i].y = tmppos.y;

Pvv[i].x = tmpvel.x + tmpfor.x*S.dtby2m;
Pvv[i].y = tmpvel.y + tmpfor.y*S.dtby2m;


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
__syncthreads();


}



__global__ void MDyn1(double2* Prr, float2* PVrr, double2* Pvv, double2* Pavv, double2* Pff,
		unsigned short* vflag, PARA* Pa, const unsigned int pcount, SYS S) {

int i = blockIdx.x * blockDim.x + threadIdx.x;

if (i >= pcount) {return;}

double2 tmppos;
double2 tmpfor;
double2 tmpvel;
double2 tmpavel;
double2 disp;

tmppos.x = Prr[i].x;
tmppos.y = Prr[i].y;

tmpvel.x = Pvv[i].x;
tmpvel.y = Pvv[i].y;

tmpfor.x = Pff[i].x;
tmpfor.y = Pff[i].y;

tmpavel.x = Pavv[i].x;
tmpavel.y = Pavv[i].y;

disp.x = S.dt*(tmpvel.x + tmpavel.x + tmpfor.x*S.dtby2m);
disp.y = S.dt*(tmpvel.y + tmpavel.y + tmpfor.y*S.dtby2m);

tmppos.x += disp.x;
tmppos.y += disp.y;

Pa[0].msdp[i].x += disp.x;
Pa[0].msdp[i].y += disp.y;

if (tmppos.x < 0) tmppos.x += S.lx;
if (tmppos.y < 0) tmppos.y += S.ly;

if (tmppos.x > S.lx) tmppos.x -= S.lx;
if (tmppos.y > S.ly) tmppos.y -= S.ly;

Prr[i].x = tmppos.x;
Prr[i].y = tmppos.y;

Pvv[i].x = tmpvel.x + tmpfor.x*S.dtby2m;
Pvv[i].y = tmpvel.y + tmpfor.y*S.dtby2m;


float dx, dy, dd2;

dx = tmppos.x - PVrr[i].x;
dy = tmppos.y - PVrr[i].y;

dx -= S.lx*round(dx/S.lx);
dy -= S.ly*round(dy/S.ly);

dd2=(dx*dx+ dy*dy);
if (dd2 > S.Vgap2) {vflag[0]=1;}


}



__global__ void MDcell_list(double2* Prr, float2* PVrr, unsigned int* PNverl, PART* Pverl,
		PARA* Pa, const unsigned int pcount, SYS S) {

int i = blockIdx.x * blockDim.x + threadIdx.x;

if (i >= pcount) {return;}

float2 tmppos;

tmppos.x = Prr[i].x;
tmppos.y = Prr[i].y;

int j, j1;
float dx, dy, dd2;

int tmpNverl=0;
int i1=(i%n_mono);
int pid=(i/n_mono);

PVrr[i].x=tmppos.x;
PVrr[i].y=tmppos.y;


for (j=0; j<pcount; j++) {
	j1 = j%n_mono;
	if (!(abs(j1-i1)<=1 && (j/n_mono)==pid)) {
	
		dx = Prr[j].x - tmppos.x;
		dy = Prr[j].y - tmppos.y;
	
		dx -= S.lx*round(dx/S.lx);
		dy -= S.ly*round(dy/S.ly);

		dd2 = (dx*dx + dy*dy);

		if (dd2 < S.Wrverl2) {
		       	Pverl[i].neighP[tmpNverl]=j;
			tmpNverl++;
		}
	}
}

PNverl[i]=tmpNverl;


}



__global__ void MD_forces(double2* Prr, double2* Pavv, double2* Pff, unsigned int* PNverl, PART* Pverl,
		PARA* Pa, const unsigned int pcount, SYS S) {

int i = blockIdx.x * blockDim.x + threadIdx.x;

if (i >= pcount) {return;}
int i1=(i%n_mono);
int pid=(i/n_mono);
int n_start = pid*n_mono;

double2 tmppos;
double2 tmpfor;

tmppos.x = Prr[i].x;
tmppos.y = Prr[i].y;

tmpfor.x = 0.0;
tmpfor.y = 0.0;

int j;
double dx, dy, dd, dd2;
double f1, f2;
double frac, frac1, frac2;

/////////BOND FORCES/////////

int j1 = ((i1+1)%n_mono);
j = n_start + j1;

dx = tmppos.x - Prr[j].x;
dy = tmppos.y - Prr[j].y;

dx -= S.lx*round(dx/S.lx);
dy -= S.ly*round(dy/S.ly);

dd = sqrt(dx*dx + dy*dy);

frac = -k_const*(1-r0_link/dd);
f1 = frac*dx;
f2 = frac*dy;

tmpfor.x += f1;
tmpfor.y += f2;
		
Pavv[i].x = Pa[0].slip_vel[i1]*dx/dd;
Pavv[i].y = Pa[0].slip_vel[i1]*dy/dd;


//////////NON-BONDED FORCES//////////

for (int nn=0;nn<PNverl[i];nn++){
	j=Pverl[i].neighP[nn];

        dx = tmppos.x - Prr[j].x;
        dy = tmppos.y - Prr[j].y;

	dx -= S.lx*round(dx/S.lx);
	dy -= S.ly*round(dy/S.ly);

	dd2 = (dx*dx + dy*dy);

	if (dd2 <= S.Wrcut2) {

		frac = 1.0/dd2;
		frac1 = frac*frac*frac;
		frac2 = S.epsi*frac1*(frac1-0.5)*frac;

		f1 = frac2*dx;
		f2 = frac2*dy;

		tmpfor.x += f1;
		tmpfor.y += f2;
	}
}
__syncthreads();


Pff[i].x = tmpfor.x;
Pff[i].y = tmpfor.y;


}



__global__ void MDyn2(double2* Pvv, double2* Pff, const unsigned int pcount, SYS S) {

int i = blockIdx.x * blockDim.x + threadIdx.x;

if (i >= pcount) { return;}

Pvv[i].x += Pff[i].x*S.dtby2m;
Pvv[i].y += Pff[i].y*S.dtby2m;


}



__global__ void MD_sort(double2* Prr, float2* Nrr, unsigned int *GridParticleHash, unsigned int *GridParticleIndex,
		PARA* Pa, const unsigned int pcount, const unsigned int Fpcount, SYS S) {

int i = blockIdx.x * blockDim.x + threadIdx.x;

if (i >= pcount) {return;}

float2 tmppos;

tmppos.x = Prr[i].x - Pa[0].rshift.x;
tmppos.y = Prr[i].y - Pa[0].rshift.y;

if (tmppos.x < 0) tmppos.x += S.lx;
if (tmppos.y < 0) tmppos.y += S.ly;

if (tmppos.x > S.lx) tmppos.x -= S.lx;
if (tmppos.y > S.ly) tmppos.y -= S.ly;

Nrr[i].x = tmppos.x;
Nrr[i].y = tmppos.y;



int2 gridPos = calcGridPos(tmppos);
uint hash = calcGridHash(gridPos);

int j = Fpcount + i;
GridParticleHash[j] = hash;
GridParticleIndex[j] = j;


}



__global__ void streaming(float2* FPrr, double2* FPvv, PARA* Pa,
		unsigned int *GridParticleHash, unsigned int *GridParticleIndex, const unsigned int Fpcount, SYS S) {

int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i >= Fpcount) { return;}

float2 tmppos;

tmppos.x = FPrr[i].x + Pa[0].tmpshift.x - Pa[0].rshift.x;
tmppos.y = FPrr[i].y + Pa[0].tmpshift.y - Pa[0].rshift.y;

tmppos.x += FPvv[i].x*dtmpc;
tmppos.y += FPvv[i].y*dtmpc;

if (tmppos.x < 0) tmppos.x += S.lx;
if (tmppos.y < 0) tmppos.y += S.ly;

if (tmppos.x > S.lx) tmppos.x -= S.lx;
if (tmppos.y > S.ly) tmppos.y -= S.ly;

FPrr[i].x = tmppos.x;
FPrr[i].y = tmppos.y;


int2 gridPos = calcGridPos(tmppos);
uint hash = calcGridHash(gridPos);

GridParticleHash[i] = hash;
GridParticleIndex[i] = i;


}


// rearrange particle data into sorted order, and find the start of each cell
// in the sorted hash array
__global__
void reorderDataAndFindCellStartD(unsigned int *GridParticleHash, unsigned int *GridParticleIndex, 
                unsigned int *cellStart, unsigned int *cellEnd, const unsigned int Tcount) {

// Handle to thread block group
cg::thread_block cta = cg::this_thread_block();
extern __shared__ uint sharedHash[];    // blockSize + 1 elements
uint index = __umul24(blockIdx.x,blockDim.x) + threadIdx.x;

uint hash;

// handle case when no. of particles not multiple of block size
if (index < Tcount) {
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

if (index < Tcount) {
        // If this particle has a different cell index to the previous
        // particle then it must be the first particle in the cell,
        // so store the index of this particle in the cell.
        // As it isn't the first particle, it must also be the cell end of
        // the previous particle's cell

	if (index == 0 || hash != sharedHash[threadIdx.x]) {
		cellStart[hash] = index;

		if (index > 0) {cellEnd[sharedHash[threadIdx.x]] = index;}
	}

	if (index == Tcount - 1) {
		cellEnd[hash] = index + 1;
	}

}


}


__global__ void collision(double2* Pvv, double2* FPvv,
		unsigned int *GridParticleIndex, unsigned int *cellStart, unsigned int *cellEnd,
		const unsigned int Fpcount, const unsigned int Cpcount, SYS S, curandState* fgseed) {

int i = blockIdx.x * blockDim.x + threadIdx.x;
// get start of bucket for this cell
if (i >= Cpcount) {return;}
uint startIndex = cellStart[i];
if (startIndex == 0xffffffff) {return;}

// iterate over particles in this cell
uint endIndex = cellEnd[i];
int total_cpart = endIndex - startIndex;
// defensive: inconsistent cell range or too many particles for the per-thread buffers
if (startIndex >= n_total || endIndex > n_total || endIndex <= startIndex || total_cpart > max_part) {
	printf("collision: bad cell i=%d start=%u end=%u\n", i, startIndex, endIndex);
	return;
}

double fkn_en = 0.0;
double cell_vx = 0.0, cell_vy = 0.0;
double2 tmpvel[max_part];
double total_Fmass = 0.0;
double total_Pmass = 0.0;

if (total_cpart > 2){ 

	for (int j=startIndex; j<endIndex; j++) {
		int tid = j - startIndex;
		int k = GridParticleIndex[j];

		if (k < Fpcount) {

			total_Fmass++;

			tmpvel[tid].x = FPvv[k].x;
			tmpvel[tid].y = FPvv[k].y;

			cell_vx += tmpvel[tid].x;
			cell_vy += tmpvel[tid].y;

			fkn_en += tmpvel[tid].x*tmpvel[tid].x + tmpvel[tid].y*tmpvel[tid].y;
		}
		else {

			int k1 = k - Fpcount;
			total_Pmass += S.mass;

			tmpvel[tid].x = Pvv[k1].x;
			tmpvel[tid].y = Pvv[k1].y;

			cell_vx += S.mass*tmpvel[tid].x;
			cell_vy += S.mass*tmpvel[tid].y;

			fkn_en += S.mass*(tmpvel[tid].x*tmpvel[tid].x + tmpvel[tid].y*tmpvel[tid].y);
		}
	}

	double total_mass = total_Fmass + total_Pmass;
	double inv_total_mass = 1.0/total_mass;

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

		if (k < Fpcount) {

			del_vx = tmpvel[tid].x - cell_vx;
			del_vy = tmpvel[tid].y - cell_vy;

			FPvv[k].x = cell_vx + (rot11*del_vx + rot12*del_vy)*scale_fac;
			FPvv[k].y = cell_vy + (-rot12*del_vx + rot11*del_vy)*scale_fac;
		}
		else {

			del_vx = tmpvel[tid].x - cell_vx;
			del_vy = tmpvel[tid].y - cell_vy;

			int k1 = k - Fpcount;
			Pvv[k1].x = cell_vx + (rot11*del_vx + rot12*del_vy)*scale_fac;
			Pvv[k1].y = cell_vy + (-rot12*del_vx + rot11*del_vy)*scale_fac;
		}
	}
}
__syncthreads();


}



__global__ void collision_ang(float2* Nrr, double2* Pvv, float2* FPrr, double2* FPvv,
		unsigned int *GridParticleIndex, unsigned int *cellStart, unsigned int *cellEnd,
		const unsigned int Fpcount, const unsigned int Cpcount, SYS S, curandState* fgseed) {

int i = blockIdx.x * blockDim.x + threadIdx.x;
// get start of bucket for this cell
if (i >= Cpcount) {return;}
uint startIndex = cellStart[i];
if (startIndex == 0xffffffff) {return;}

// iterate over particles in this cell
uint endIndex = cellEnd[i];
int total_cpart = endIndex - startIndex;
// defensive: inconsistent cell range or too many particles for the per-thread buffers
if (startIndex >= n_total || endIndex > n_total || endIndex <= startIndex || total_cpart > max_part) {
	printf("collision: bad cell i=%d start=%u end=%u\n", i, startIndex, endIndex);
	return;
}

double fkn_en = 0.0;
double cell_vx = 0.0, cell_vy = 0.0;
double cm_rx = 0.0, cm_ry = 0.0;
double2 tmppos[max_part];
double2 tmpvel[max_part];
double total_Fmass = 0.0;
double total_Pmass = 0.0;

if (total_cpart > 2){ 

	for (int j=startIndex; j<endIndex; j++) {
		// if (blockIdx.x == 8 && threadIdx.x == 35)
		// {
		// 	printf("At the bug now.%d\n", j);
		// }
		int tid = j - startIndex;
		int k = GridParticleIndex[j];


		if (k < Fpcount) {

			total_Fmass++;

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
		else {

			int k1 = k - Fpcount;
			total_Pmass += S.mass;

			tmppos[tid].x = Nrr[k1].x;
			tmppos[tid].y = Nrr[k1].y;

			cm_rx += S.mass*tmppos[tid].x;
			cm_ry += S.mass*tmppos[tid].y;

			tmpvel[tid].x = Pvv[k1].x;
			tmpvel[tid].y = Pvv[k1].y;

			cell_vx += S.mass*tmpvel[tid].x;
			cell_vy += S.mass*tmpvel[tid].y;

			fkn_en += S.mass*(tmpvel[tid].x*tmpvel[tid].x + tmpvel[tid].y*tmpvel[tid].y);
		}
	}

	double total_mass = total_Fmass + total_Pmass;
	double inv_total_mass = 1.0/total_mass;

	double rel_rx[max_part], rel_ry[max_part];
	double rvx[max_part], rvy[max_part];
	double del_vx, del_vy;
	double scale_fac = 1.0;
	double rxx, ryy;
	double ang_facz;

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
		int k = GridParticleIndex[j];

		if (k < Fpcount) {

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
		else {

			rel_rx[tid] = tmppos[tid].x - cm_rx;
			rel_ry[tid] = tmppos[tid].y - cm_ry;

			del_vx = tmpvel[tid].x - cell_vx;
			del_vy = tmpvel[tid].y - cell_vy;

			rvx[tid] = rot11*del_vx + rot12*del_vy;
			rvy[tid] = -rot12*del_vx + rot11*del_vy;

			rxx = del_vx - rvx[tid]*scale_fac;
			ryy = del_vy - rvy[tid]*scale_fac;

			rot_vz += S.mass*(rel_rx[tid]*ryy - rel_ry[tid]*rxx);

			xx = rel_rx[tid]*rel_rx[tid];
			yy = rel_ry[tid]*rel_ry[tid];

			Izz += S.mass*(xx + yy);

		}
	}

	if (Izz < 0.00000000001) {ang_facz = 0.0;}
	else {ang_facz = rot_vz/Izz;}

	for (int j=startIndex; j<endIndex; j++) {
		int tid = j - startIndex;
		int k = GridParticleIndex[j];

		if (k < Fpcount) {

			FPvv[k].x = cell_vx + rvx[tid]*scale_fac - ang_facz*rel_ry[tid];
			FPvv[k].y = cell_vy + rvy[tid]*scale_fac + ang_facz*rel_rx[tid];
		}
		else {

			int k1 = k - Fpcount;
			Pvv[k1].x = cell_vx + rvx[tid]*scale_fac - ang_facz*rel_ry[tid];
			Pvv[k1].y = cell_vy + rvy[tid]*scale_fac + ang_facz*rel_rx[tid];
		}
	}
}
__syncthreads();


}



// int main (int argc, char*argv[]) {	
int main () {	

// if (argc!=6){printf("\nRUN THIS WAY:\n\n\\./executable peclet beta niter nskip init_seed \n\n");exit(-1);}

// peclet = atof(argv[1]);
// beta = atof(argv[2]);
// niter = atoi(argv[3]);
// nskip = atoi(argv[4]);
// init_seed = atoi(argv[5]);

	FILE* inputFile = fopen("INPUT.txt", "r");
	if (inputFile == NULL)
	{
		printf("Unable to open input file INPUT.txt\n");
		printf("FORMAT\npeclet\nbeta\nniter\nnskip\ninit_seed\n\n");
		exit(-1);
	}
	char buffer[100];

	if (fgets(buffer, sizeof(buffer), inputFile))
	{	
		peclet = atof(buffer);
	}
	if (fgets(buffer, sizeof(buffer), inputFile))
	{	
		beta = atof(buffer);
	}
	if (fgets(buffer, sizeof(buffer), inputFile))
	{	
		niter = atoi(buffer);
	}
	if (fgets(buffer, sizeof(buffer), inputFile))
	{	
		nskip = atoi(buffer);
	}
	if (fgets(buffer, sizeof(buffer), inputFile))
	{	
		init_seed = atoi(buffer);
	}
	
	fclose(inputFile);

unsigned int pcount = n_bead;
unsigned int Fpcount = n_fluid;
unsigned int Cpcount = n_cell;
unsigned int Tcount = n_total;

sprintf(name1_str,"movie.lammpstrj");
sprintf(name2_str,"thermo_data.dat");

// Initialize Data
set_all();

// Select and validate the GPU before any CUDA work
{
	int deviceCount = 0;
	cudaError_t e = cudaGetDeviceCount(&deviceCount);
	if (e != cudaSuccess || deviceCount < 1) {
		fprintf(stderr, "No usable CUDA device (%s). Check nvidia-smi / CUDA_VISIBLE_DEVICES / driver.\n", cudaGetErrorString(e));
		return EXIT_FAILURE;
	}
	CUDA_CHECK(cudaSetDevice(0));
	cudaDeviceProp prop;
	CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
	printf("GPU 0: %s, compute capability %d.%d (%d device(s) visible)\n", prop.name, prop.major, prop.minor, deviceCount);
	// Force the binary's kernel image to load now: fails here with a clear message if the
	// -arch/-gencode used at compile time does not match this GPU
	rnd_init<<<1,1>>>(0, S, NULL);
	CUDA_CHECK(cudaGetLastError());
	CUDA_CHECK(cudaDeviceSynchronize());
}

// ! TESTING

// CUDA_CHECK(cudaGetLastError());
// CUDA_CHECK(cudaDeviceSynchronize());

// int device = -1;
// CUDA_CHECK(cudaGetDevice(&device));
// printf("Device before sort: %d\n", device);

// cudaSetDevice(0);
// int deviceCount = 0;
// int deviceID = 0;
// cudaGetDeviceCount(&deviceCount);
// cudaGetDevice(&deviceID);
// printf("cudaGetDeviceCount(): %d cudaGetDevice(): %d\n", deviceCount, deviceID);

// Error code to check return values for CUDA calls
cudaError_t err = cudaSuccess;

// Create memory buffer
double2 *Prr_gpu = NULL;
err = cudaMalloc(&Prr_gpu, n_bead * sizeof(double2));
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

double2 *Pavv_gpu = NULL;
err = cudaMalloc(&Pavv_gpu, n_bead * sizeof(double2));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector Pavv_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

double2 *Pff_gpu = NULL;
err = cudaMalloc(&Pff_gpu, n_bead * sizeof(double2));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector Pff_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

float2 *Nrr = NULL;
err = cudaMalloc(&Nrr, n_bead * sizeof(float2));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector Nrr (error code %s)!\n", cudaGetErrorString(err));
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

float2 *FPrr_gpu = NULL;
err = cudaMalloc(&FPrr_gpu, n_fluid * sizeof(float2));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector FPrr_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

unsigned short *vflag;
err = cudaMallocManaged(&vflag, 1 * sizeof(unsigned short));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate unified memory vflag (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

double2 *FPvv_gpu = NULL;
err = cudaMalloc(&FPvv_gpu, n_fluid * sizeof(double2));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector FPvv_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

PARA *pa_gpu = NULL;
err = cudaMalloc(&pa_gpu, 1 * sizeof(PARA));
if (err != cudaSuccess) {
        fprintf(stderr, "Failed to allocate device vector pa_gpu (error code %s)!\n", cudaGetErrorString(err));
        exit(EXIT_FAILURE);
}

unsigned int *GridParticleHash_gpu = NULL;
err = cudaMalloc(&GridParticleHash_gpu, n_total * sizeof(unsigned int));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector GridParticleHash_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

unsigned int *GridParticleIndex_gpu = NULL;
err = cudaMalloc(&GridParticleIndex_gpu, n_total * sizeof(unsigned int));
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

curandState *fgs_gpu;
err = cudaMalloc(&fgs_gpu, n_cell * sizeof(curandState));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector fgs_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

/* Transfer data to memory buffer */
err = cudaMemcpy(Prr_gpu, Prr, n_bead * sizeof(double2),cudaMemcpyHostToDevice);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to copy vector Prr_gpu from host to device (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaMemcpy(Pvv_gpu, Pvv, n_bead * sizeof(double2),cudaMemcpyHostToDevice);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to copy vector Pvv_gpu from host to device (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaMemcpy(Pavv_gpu, Pavv, n_bead * sizeof(double2),cudaMemcpyHostToDevice);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to copy vector Pavv_gpu from host to device (error code %s)!\n", cudaGetErrorString(err));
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
int FblocksPerGrid =(n_fluid + threadsPerBlock - 1) / threadsPerBlock;
int TblocksPerGrid =(n_total + threadsPerBlock - 1) / threadsPerBlock;
int CblocksPerGrid =(n_cell + threadsPerBlock - 1) / threadsPerBlock;
unsigned int smemSize = sizeof(unsigned int)*(threadsPerBlock+1);
	

int i, j, k, step, mstep;
FILE *fname1,*fname2,*fname3,*fname4;
double knen;
double2 mom;

fname1 = fopen(name1_str, "w");
fname2 = fopen(name2_str, "w");
fname3 = fopen("flow_data.dat", "w");

for (i=0; i<n_cell; i++) {

	cell_vv[i].x = 0;
	cell_vv[i].y = 0;
	cell_nof[i] = 0;
}



//GPU INITIALIZATION//
rnd_init<<<CblocksPerGrid, threadsPerBlock>>>(Cpcount,S,fgs_gpu);

MDcell_list<<<blocksPerGrid, threadsPerBlock>>>(Prr_gpu,PVrr_gpu,PNverl_gpu,Pverl_gpu,pa_gpu,pcount,S);
CUDA_CHECK(cudaDeviceSynchronize());
vflag[0] = 0;
MD_forces<<<blocksPerGrid, threadsPerBlock>>>(Prr_gpu,Pavv_gpu,Pff_gpu,PNverl_gpu,Pverl_gpu,pa_gpu,pcount,S);
KCHECK("init");

		cudaMemcpy(Pvv, Pvv_gpu, n_bead * sizeof(double2), cudaMemcpyDeviceToHost);
		cudaMemcpy(FPvv, FPvv_gpu, n_fluid * sizeof(double2), cudaMemcpyDeviceToHost);

		knen=0; mom.x=0; mom.y=0;
		for (i=0;i<n_fluid;i++){
			mom.x += FPvv[i].x;
			mom.y += FPvv[i].y;
			knen += 0.5*(FPvv[i].x*FPvv[i].x + FPvv[i].y*FPvv[i].y);
		}

		for (j=0;j<n_abp;j++){
			for (k=0;k<n_mono;k++){
				i = j*n_mono + k;

				mom.x += S.mass*(Pvv[i].x);
				mom.y += S.mass*(Pvv[i].y);
				knen += 0.5*S.mass*(Pvv[i].x*Pvv[i].x + Pvv[i].y*Pvv[i].y);
			}
		}
		fprintf(fname2,"%d %lg %lg %lg\n",0,knen/((double)n_total),mom.x,mom.y);
		fflush(fname2);


		fprintf(fname1,"ITEM: TIMESTEP\n");
		fprintf(fname1,"%d\n", 0);
		fprintf(fname1,"ITEM: NUMBER OF ATOMS\n");
		fprintf(fname1,"%d\n",n_bead);
		fprintf(fname1,"ITEM: BOX BOUNDS pp pp pp\n");
		fprintf(fname1,"0 %lf\n",S.lx);
		fprintf(fname1,"0 %lf\n",S.ly);
		fprintf(fname1,"-1 1\n");
		fprintf(fname1,"ITEM: ATOMS id type x y z\n");
		for (i=0;i<n_abp;i++) {
			k = i*n_mono;
			fprintf(fname1,"%d 1 %f %f 0\n",k+1,Pa[0].msdp[k].x,Pa[0].msdp[k].y);
			for (j=1;j<n_mono;j++) {
				fprintf(fname1,"%d 2 %f %f 0\n",k+j+1,Pa[0].msdp[k+j].x,Pa[0].msdp[k+j].y);
			}
		}
		fflush(fname1);


for (step=0; step < niter; step++) {

	MDyn1_first<<<blocksPerGrid, threadsPerBlock>>>(Prr_gpu,PVrr_gpu,Pvv_gpu,Pavv_gpu,Pff_gpu,vflag,pa_gpu,pcount,S,fgs_gpu);
	KCHECK("md");
	if (vflag[0] == 1) {
		MDcell_list<<<blocksPerGrid, threadsPerBlock>>>(Prr_gpu,PVrr_gpu,PNverl_gpu,Pverl_gpu,pa_gpu,pcount,S);
		CUDA_CHECK(cudaDeviceSynchronize());
		vflag[0] = 0;
	}
	MD_forces<<<blocksPerGrid, threadsPerBlock>>>(Prr_gpu,Pavv_gpu,Pff_gpu,PNverl_gpu,Pverl_gpu,pa_gpu,pcount,S);
	KCHECK("md");
	MDyn2<<<blocksPerGrid, threadsPerBlock>>>(Pvv_gpu,Pff_gpu,pcount,S);
	KCHECK("MDyn2");

	for (mstep=0; mstep < (n_time-1); mstep++) {
		MDyn1<<<blocksPerGrid, threadsPerBlock>>>(Prr_gpu,PVrr_gpu,Pvv_gpu,Pavv_gpu,Pff_gpu,vflag,pa_gpu,pcount,S);
		KCHECK("md");
		if (vflag[0] == 1) {
			MDcell_list<<<blocksPerGrid, threadsPerBlock>>>(Prr_gpu,PVrr_gpu,PNverl_gpu,Pverl_gpu,pa_gpu,pcount,S);
			vflag[0] = 0;
		}
		MD_forces<<<blocksPerGrid, threadsPerBlock>>>(Prr_gpu,Pavv_gpu,Pff_gpu,PNverl_gpu,Pverl_gpu,pa_gpu,pcount,S);
		KCHECK("md");
		MDyn2<<<blocksPerGrid, threadsPerBlock>>>(Pvv_gpu,Pff_gpu,pcount,S);
	}


	MD_sort<<<blocksPerGrid, threadsPerBlock>>>(Prr_gpu,Nrr,GridParticleHash_gpu,GridParticleIndex_gpu,pa_gpu,pcount,Fpcount,S);
	streaming<<<FblocksPerGrid, threadsPerBlock>>>(FPrr_gpu,FPvv_gpu,pa_gpu,GridParticleHash_gpu,GridParticleIndex_gpu,Fpcount,S);
	KCHECK("sort/streaming");

	thrust::stable_sort_by_key(
		thrust::device_ptr<uint>(GridParticleHash_gpu),
		thrust::device_ptr<uint>(GridParticleHash_gpu + Tcount),
		thrust::device_ptr<uint>(GridParticleIndex_gpu)
	);

	checkCudaErrors(cudaMemset(cellStart_gpu, 0xffffffff, n_cell*sizeof(unsigned int)));		// set all cells to empty
	reorderDataAndFindCellStartD<<<TblocksPerGrid, threadsPerBlock, smemSize>>>(GridParticleHash_gpu,GridParticleIndex_gpu,cellStart_gpu,cellEnd_gpu,Tcount);
	KCHECK("md");

//	collision<<<CblocksPerGrid, threadsPerBlock>>>(Pvv_gpu,FPvv_gpu,GridParticleIndex_gpu,cellStart_gpu,cellEnd_gpu,Fpcount,Cpcount,S,fgs_gpu);
	collision_ang<<<CblocksPerGrid, threadsPerBlock>>>(Nrr,Pvv_gpu,FPrr_gpu,FPvv_gpu,GridParticleIndex_gpu,cellStart_gpu,cellEnd_gpu,Fpcount,Cpcount,S,fgs_gpu);
	KCHECK("collision_ang");


	if (step > nskip && (step+1) % nsave == 0){

		// Transfer result from the memory buffer //
		cudaMemcpy(Prr, Prr_gpu, n_bead * sizeof(double2), cudaMemcpyDeviceToHost);
		cudaMemcpy(Pvv, Pvv_gpu, n_bead * sizeof(double2), cudaMemcpyDeviceToHost);
//		cudaMemcpy(PavCM, Pavv_gpu, n_bead * sizeof(double2), cudaMemcpyDeviceToHost);
//		cudaMemcpy(Pff, Pff_gpu, n_bead * sizeof(double2), cudaMemcpyDeviceToHost);
//		cudaMemcpy(FPrr, FPrr_gpu, n_fluid * sizeof(float2), cudaMemcpyDeviceToHost);
//		cudaMemcpy(FPvv, FPvv_gpu, n_fluid * sizeof(double2), cudaMemcpyDeviceToHost);
//		cudaMemcpy(GridParticleHash, GridParticleHash_gpu, n_total * sizeof(unsigned int), cudaMemcpyDeviceToHost);
//		cudaMemcpy(GridParticleIndex, GridParticleIndex_gpu, n_total * sizeof(unsigned int), cudaMemcpyDeviceToHost);
//		cudaMemcpy(cellStart, cellStart_gpu, n_cell * sizeof(unsigned int), cudaMemcpyDeviceToHost);
//		cudaMemcpy(cellEnd, cellEnd_gpu, n_cell * sizeof(unsigned int), cudaMemcpyDeviceToHost);
		cudaMemcpy(Pa, pa_gpu, 1 * sizeof(PARA), cudaMemcpyDeviceToHost);


		knen=0; mom.x=0; mom.y=0;
		for (i=0;i<n_fluid;i++){
			mom.x += FPvv[i].x;
			mom.y += FPvv[i].y;
			knen += 0.5*(FPvv[i].x*FPvv[i].x + FPvv[i].y*FPvv[i].y);
		}

		for (j=0;j<n_abp;j++){
			for (k=0;k<n_mono;k++){
				i = j*n_mono + k;

				mom.x += S.mass*(Pvv[i].x);
				mom.y += S.mass*(Pvv[i].y);
				knen += 0.5*S.mass*(Pvv[i].x*Pvv[i].x + Pvv[i].y*Pvv[i].y);
			}
		}
		fprintf(fname2,"%d %lg %lg %lg\n",step,knen/((double)n_total),mom.x,mom.y);
		fflush(fname2);


		fprintf(fname1,"ITEM: TIMESTEP\n");
		fprintf(fname1,"%d\n",step);
		fprintf(fname1,"ITEM: NUMBER OF ATOMS\n");
		fprintf(fname1,"%d\n",n_bead);
		fprintf(fname1,"ITEM: BOX BOUNDS pp pp pp\n");
		fprintf(fname1,"0 %lf\n",S.lx);
		fprintf(fname1,"0 %lf\n",S.ly);
		fprintf(fname1,"-1 1\n");
		fprintf(fname1,"ITEM: ATOMS id type x y z\n");
		for (i=0;i<n_abp;i++) {
			k = i*n_mono;
			fprintf(fname1,"%d 1 %lf %lf 0\n",k+1,Pa[0].msdp[k].x,Pa[0].msdp[k].y);
			for (j=1;j<n_mono;j++) {
				fprintf(fname1,"%d 2 %lf %lf 0\n",k+j+1,Pa[0].msdp[k+j].x,Pa[0].msdp[k+j].y);
			}
		}
		fflush(fname1);

//		flow_cal();
	}

}

/*
double c_rx, c_ry, c_vx, c_vy, n_vv;

for (i=0; i<n_cell; i++){

	c_rx = (i/n_celly) + 1;
	c_ry = i - (c_rx-1)*n_celly + 1;

	if (cell_nof[i] > 0) {

		c_vx = cell_vv[i].x/((float)cell_nof[i]);
		c_vy = cell_vv[i].y/((float)cell_nof[i]);
		n_vv = sqrt(c_vx*c_vx + c_vy*c_vy);

		c_vx *= n_vv;
		c_vy *= n_vv;

		fprintf(fname3,"%2.15lf %2.15lf %2.15lf %2.15lf %2.15lf\n",c_rx,c_ry,c_vx,c_vy,n_vv);
	}
	else {
		fprintf(fname3,"%2.15lf %2.15lf %2.15lf %2.15lf %2.15lf\n",c_rx,c_ry,0.0,0.0,0.0);
	}

}
*/


//fname4 = fopen("last_snap.dat", "w");
//for (i=0;i<n_fluid;i++) {
//	fprintf(fname4,"%lg %lg %lg %lg %lg %lg\n",FPrr[i].x,FPrr[i].y,FPrr[i].z,FPvv[i].x,FPvv[i].y,FPvv[i].z);
//}
//fclose(fname4);

fclose(fname1);
fclose(fname2);
fclose(fname3);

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

err = cudaFree(Pavv_gpu);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector Pavv_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaFree(Pff_gpu);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector Pff_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

err = cudaFree(Nrr);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector Nrr (error code %s)!\n", cudaGetErrorString(err));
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

err = cudaFree(fgs_gpu);
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to free device vector fgs_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

	

return 0;


}



void set_all(void){

srand48(init_seed);
S.ranSEED=init_seed;

S.lx=LLx;
S.ly=LLy;

S.lxby2=S.lx*0.5;
S.lyby2=S.ly*0.5;

S.mass=fdensity;
S.dt=dtmd;
S.dtby2m=0.5*dtmd/S.mass;

double trans_D = 0.004157;
S.active_vel = peclet*trans_D/(2*sigmaA);

printf("Active Velocity, Peclet: %2.15lf %2.1lf\n",S.active_vel,peclet);


S.epsi = 48.0*1.0;

float twice_Vgap = 1.6;
float Vgap = 0.5*twice_Vgap;
S.Vgap2 = Vgap*Vgap;

float rcut = Wrcut;
S.Wrcut2 = rcut*rcut;
float rverl = (rcut + twice_Vgap);
S.Wrverl2 = rverl*rverl;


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

int i, j, m, nn;
double2 cm_v;
double scale_kBT=sqrt(kBT/S.mass);
double rtx, rty;
double2 mrp[n_mono];
double angle;
//double upper_vel = surface_vel*(1.5+beta);
//double lower_vel = surface_vel*(1.5-beta);

for (i=0;i<n_mono;i++) {

	Pa[0].slip_vel[i] = 2.0*S.active_vel*(0.75 + (0.5-i)*beta);
}

for (i=0;i<1;i++) {
	for (j=0;j<1;j++) {
		nn = (i*1 + j)*n_mono;
		
		rtx = S.lxby2;
		rty = S.lyby2;

		angle = TWOPI*drand48();
		for (m=0;m<n_mono;m++) {

			mrp[m].x = (0.5-m)*r0_link*cos(angle);
			mrp[m].y = (0.5-m)*r0_link*sin(angle);

			Prr[nn+m].x = rtx + mrp[m].x;
			Prr[nn+m].y = rty + mrp[m].y;
		}
	}
}

for (i=0;i<n_bead;i++){

	Pavv[i].x = 0;
	Pavv[i].y = 0;

	Prr[i].x -= S.lx*round((Prr[i].x-S.lxby2)/S.lx);
	Prr[i].y -= S.ly*round((Prr[i].y-S.lyby2)/S.ly);

	Pa[0].msdp[i].x = Prr[i].x;
	Pa[0].msdp[i].y = Prr[i].y;
}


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

}



}



//FLUID PART
void fluid_init (void) {

int i;
double2 cm_v;
double scale_kBT=sqrt(kBT);

for (i=0;i<n_fluid;i++){

	FPrr[i].x = S.lx*drand48();
	FPrr[i].y = S.ly*drand48();
}


cm_v.x=0.0; cm_v.y=0.0;
for (i=0;i<n_fluid;i++){

	FPvv[i].x = scale_kBT*gasdev();
	cm_v.x += FPvv[i].x;
	FPvv[i].y = scale_kBT*gasdev();
	cm_v.y += FPvv[i].y;
}

cm_v.x /= ((double)n_fluid);
cm_v.y /= ((double)n_fluid);

for (i=0;i<n_fluid;i++){

	FPvv[i].x -= cm_v.x;
	FPvv[i].y -= cm_v.y;
}



}


void flow_cal(void){

int i;
double ox1, oy1;
int cell_no;

for (i=0;i<n_fluid;i++){

	ox1 = FPrr[i].x + Pa[0].rshift.x - Prr[0].x + S.lxby2;
	oy1 = FPrr[i].y + Pa[0].rshift.y - Prr[0].y + S.lyby2;

	ox1 -= S.lx*round((ox1-S.lxby2)/S.lx);
        oy1 -= S.ly*round((oy1-S.lyby2)/S.ly);

	cell_no = n_celly*((int)ox1) + ((int)oy1);

	cell_vv[cell_no].x += FPvv[i].x;
	cell_vv[cell_no].y += FPvv[i].y;
	cell_nof[cell_no]++;;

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

