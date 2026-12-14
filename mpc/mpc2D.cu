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

namespace cg = cooperative_groups;


#define  PI                     3.1415926535897932384626433832795028841971693993751
#define  TWOPI                  6.2831853071795864769252867665590057683943387987502

#define  my_max(x,y)		(((x) >= (y)) ? (x) : (y))
#define  my_min(x,y)		(((x) <= (y)) ? (x) : (y))

#define  LLx			40.0
#define  LLy			40.0

#define  n_cellx		((int)LLx)
#define  n_celly		((int)LLy)
#define  n_cell			(n_cellx*n_celly)

#define  fdensity		10
#define  n_fluid		(n_cell*fdensity)

#define  threadsPerBlock	256
#define  nsave			10

#define  cos_theta		-0.64278760968
#define  sin_theta		0.76604444311

#define  dtmpc			0.02
#define  half_dtmpc2		(0.5*dtmpc*dtmpc)
#define  max_part		50

#define  kBT			1.0   

#define  SMALL			0.0001


typedef struct{

	float2 rshift, tmpshift;
} PARA;

typedef struct{

        float lx, ly;
        float lxby2, lyby2;
        float dt, dtby2m, mass;
	int ranSEED;

} SYS;

PARA Pa[1];
SYS S;

float2 FPrr[n_fluid];
double2 FPvv[n_fluid];
unsigned int GridParticleHash[n_fluid], GridParticleIndex[n_fluid];
unsigned int cellStart[n_cell], cellEnd[n_cell];
double2 cell_vv[n_cell];
int cell_nof[n_cell];

int niter, nskip, step, init_seed;
char name1_str[100],name2_str[100];

double gasdev(void);
void set_all(void);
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
void reorderDataAndFindCellStartD(PARA* Pa, unsigned int *GridParticleHash, unsigned int *GridParticleIndex, 
                unsigned int *cellStart, unsigned int *cellEnd, const unsigned int Tcount, curandState* fgseed) {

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

//Random Shift vector
if (index == 0) {
	Pa[0].tmpshift.x = Pa[0].rshift.x;
	Pa[0].tmpshift.y = Pa[0].rshift.y;

	Pa[0].rshift.x = curand_uniform(&fgseed[index]) - 0.5;
	Pa[0].rshift.y = curand_uniform(&fgseed[index]) - 0.5;
}


}


__global__ void collision(double2* FPvv,
		unsigned int *GridParticleIndex, unsigned int *cellStart, unsigned int *cellEnd,
		const unsigned int Fpcount, const unsigned int Cpcount, SYS S, curandState* fgseed) {

int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i >= Cpcount) {return;}

// get start of bucket for this cell
uint startIndex = cellStart[i];
if (startIndex == 0xffffffff) {return;}

// iterate over particles in this cell
uint endIndex = cellEnd[i];
int total_cpart = endIndex - startIndex;

double fkn_en = 0.0;
double cell_vx = 0.0, cell_vy = 0.0;
double2 tmpvel[max_part];
double total_Fmass = 0.0;

if (total_cpart > 1){ 

	for (int j=startIndex; j<endIndex; j++) {
		int tid = j - startIndex;
		int k = GridParticleIndex[j];

		total_Fmass++;

		tmpvel[tid].x = FPvv[k].x;
		tmpvel[tid].y = FPvv[k].y;

		cell_vx += tmpvel[tid].x;
		cell_vy += tmpvel[tid].y;

		fkn_en += tmpvel[tid].x*tmpvel[tid].x + tmpvel[tid].y*tmpvel[tid].y;
	}

	double total_mass = total_Fmass;
	double inv_total_mass = 1.0/total_mass;

	double del_vx, del_vy;
	double scale_fac = 1.0;

	cell_vx *= inv_total_mass;
	cell_vy *= inv_total_mass;

	fkn_en -= total_mass*(cell_vx*cell_vx + cell_vy*cell_vy);

	if (fkn_en > 0.00000000001){
		scale_fac = sqrt(2*rgamma(fgseed,i,total_cpart)/fkn_en);
//		scale_fac = sqrt(2*(total_cpart-1)/fkn_en);
	}

	const double rot_direc = my_sign(curand_uniform(&fgseed[i])-0.5);
	const double rot11 = cos_theta;
	const double rot12 = rot_direc*sin_theta;

	for (int j=startIndex; j<endIndex; j++) {
		int tid = j - startIndex;
		int k = GridParticleIndex[j];

		del_vx = tmpvel[tid].x - cell_vx;
		del_vy = tmpvel[tid].y - cell_vy;

		FPvv[k].x = cell_vx + (rot11*del_vx + rot12*del_vy)*scale_fac;
		FPvv[k].y = cell_vy + (-rot12*del_vx + rot11*del_vy)*scale_fac;
	}
}


}



__global__ void collision_ang(float2* FPrr, double2* FPvv,
		unsigned int *GridParticleIndex, unsigned int *cellStart, unsigned int *cellEnd,
		const unsigned int Fpcount, const unsigned int Cpcount, SYS S, curandState* fgseed) {

int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i >= Cpcount) {return;}

// get start of bucket for this cell
uint startIndex = cellStart[i];
if (startIndex == 0xffffffff) {return;}

// iterate over particles in this cell
uint endIndex = cellEnd[i];
int total_cpart = endIndex - startIndex;

double fkn_en = 0.0;
double cell_vx = 0.0, cell_vy = 0.0;
double cm_rx = 0.0, cm_ry = 0.0;
double2 tmppos[max_part];
double2 tmpvel[max_part];
double total_Fmass = 0.0;

if (total_cpart > 2){ 

	for (int j=startIndex; j<endIndex; j++) {
		int tid = j - startIndex;
		int k = GridParticleIndex[j];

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

	double total_mass = total_Fmass;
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

		FPvv[k].x = cell_vx + rvx[tid]*scale_fac - ang_facz*rel_ry[tid];
		FPvv[k].y = cell_vy + rvy[tid]*scale_fac + ang_facz*rel_rx[tid];

	}
}


}



int main (int argc, char*argv[]) {	

if (argc!=4){printf("\nRUN THIS WAY:\n\n\\./executable niter nskip init_seed \n\n");exit(-1);}

niter = atoi(argv[1]);
nskip = atoi(argv[2]);
init_seed = atoi(argv[3]);

unsigned int Fpcount = n_fluid;
unsigned int Cpcount = n_cell;
unsigned int Tcount = n_fluid;

sprintf(name1_str,"movie.lammpstrj");
sprintf(name2_str,"thermo_data.dat");

// Initialize Data
set_all();

// Error code to check return values for CUDA calls
cudaError_t err = cudaSuccess;

// Create memory buffer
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

curandState *fgs_gpu;
err = cudaMalloc(&fgs_gpu, n_cell * sizeof(curandState));
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to allocate device vector fgs_gpu (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}

/* Transfer data to memory buffer */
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
int FblocksPerGrid =(n_fluid + threadsPerBlock - 1) / threadsPerBlock;
int TblocksPerGrid =(n_fluid + threadsPerBlock - 1) / threadsPerBlock;
int CblocksPerGrid =(n_cell + threadsPerBlock - 1) / threadsPerBlock;
unsigned int smemSize = sizeof(unsigned int)*(threadsPerBlock+1);
	

int i, step;
FILE *fname1,*fname2;
double knen;
double2 mom;

fname1 = fopen(name1_str, "w");
fname2 = fopen(name2_str, "w");

//GPU INITIALIZATION//
rnd_init<<<CblocksPerGrid, threadsPerBlock>>>(Cpcount,S,fgs_gpu);

		cudaMemcpy(FPvv, FPvv_gpu, n_fluid * sizeof(double2), cudaMemcpyDeviceToHost);

		knen=0; mom.x=0; mom.y=0;
		for (i=0;i<n_fluid;i++){
			mom.x += FPvv[i].x;
			mom.y += FPvv[i].y;
			knen += 0.5*(FPvv[i].x*FPvv[i].x + FPvv[i].y*FPvv[i].y);
		}
		fprintf(fname2,"%d %lg %lg %lg\n",0,knen/((double)n_fluid),mom.x,mom.y);
		fflush(fname2);

for (step=0; step < niter; step++) {

	streaming<<<FblocksPerGrid, threadsPerBlock>>>(FPrr_gpu,FPvv_gpu,pa_gpu,GridParticleHash_gpu,GridParticleIndex_gpu,Fpcount,S);
	cudaDeviceSynchronize();

	thrust::stable_sort_by_key(thrust::device_ptr<uint>(GridParticleHash_gpu),
			thrust::device_ptr<uint>(GridParticleHash_gpu + Tcount),
			thrust::device_ptr<uint>(GridParticleIndex_gpu));

	checkCudaErrors(cudaMemset(cellStart_gpu, 0xffffffff, n_cell*sizeof(unsigned int)));		// set all cells to empty
	reorderDataAndFindCellStartD<<<TblocksPerGrid, threadsPerBlock, smemSize>>>(pa_gpu,GridParticleHash_gpu,GridParticleIndex_gpu,cellStart_gpu,cellEnd_gpu,Tcount,fgs_gpu);
	cudaDeviceSynchronize();

	collision<<<CblocksPerGrid, threadsPerBlock>>>(FPvv_gpu,GridParticleIndex_gpu,cellStart_gpu,cellEnd_gpu,Fpcount,Cpcount,S,fgs_gpu);
//	collision_ang<<<CblocksPerGrid, threadsPerBlock>>>(FPrr_gpu,FPvv_gpu,GridParticleIndex_gpu,cellStart_gpu,cellEnd_gpu,Fpcount,Cpcount,S,fgs_gpu);

	fprintf(fname2,"STEP knen mom.x mom.y\n");

	if (step > nskip && (step+1) % nsave == 0){

		// Transfer result from the memory buffer //
//		cudaMemcpy(FPrr, FPrr_gpu, n_fluid * sizeof(float2), cudaMemcpyDeviceToHost);
		cudaMemcpy(FPvv, FPvv_gpu, n_fluid * sizeof(double2), cudaMemcpyDeviceToHost);
//		cudaMemcpy(GridParticleHash, GridParticleHash_gpu, n_fluid * sizeof(unsigned int), cudaMemcpyDeviceToHost);
//		cudaMemcpy(GridParticleIndex, GridParticleIndex_gpu, n_fluid * sizeof(unsigned int), cudaMemcpyDeviceToHost);
//		cudaMemcpy(cellStart, cellStart_gpu, n_cell * sizeof(unsigned int), cudaMemcpyDeviceToHost);
//		cudaMemcpy(cellEnd, cellEnd_gpu, n_cell * sizeof(unsigned int), cudaMemcpyDeviceToHost);
		cudaMemcpy(Pa, pa_gpu, 1 * sizeof(PARA), cudaMemcpyDeviceToHost);


		knen=0; mom.x=0; mom.y=0;
		for (i=0;i<n_fluid;i++){
			mom.x += FPvv[i].x;
			mom.y += FPvv[i].y;
			knen += 0.5*(FPvv[i].x*FPvv[i].x + FPvv[i].y*FPvv[i].y);
		}
		fprintf(fname2,"%d %lg %lg %lg\n",step,knen/((double)n_fluid),mom.x,mom.y);
		fflush(fname2);
	}

}

fclose(fname1);
fclose(fname2);

//fname3 = fopen("last_snap.dat", "w");
//for (i=0;i<n_fluid;i++) {
//	fprintf(fname3,"%lg %lg %lg %lg %lg %lg\n",FPrr[i].x,FPrr[i].y,FPrr[i].z,FPvv[i].x,FPvv[i].y,FPvv[i].z);
//}
//fclose(fname3);

err = cudaGetLastError();
if (err != cudaSuccess) {
	fprintf(stderr, "Failed to launch kernel (error code %s)!\n", cudaGetErrorString(err));
	exit(EXIT_FAILURE);
}


/* Finalization */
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

//INITIAL RANDOM SHIFT
Pa[0].tmpshift.x = 0.0;
Pa[0].tmpshift.y = 0.0;

Pa[0].rshift.x = drand48() - 0.5;
Pa[0].rshift.y = drand48() - 0.5;


//INITIALIZE
fluid_init();

printf("DONE\n");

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

