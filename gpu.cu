#include "grid.hpp"
#include <cuda_runtime.h>

const int block_size = 256;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

double* device_array(size_t count) {
    double* data;
    check(cudaMalloc(&data, count * sizeof(double)));
    return data;
}

__device__ void warp_sum(double value, double* sums) {
    int lane = threadIdx.x % 32;
    for (int shift = 16; shift > 0; shift /= 2) {
        value += __shfl_down_sync(0xffffffff, value, shift);
    }
    if (lane == 0) {
        sums[blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32] = value;
    }
}

__device__ int node(int index, int ny) {
    return (index / ny + 1) * (ny + 2) + index % ny + 1;
}

__global__ void apply(const double* p, double* ap, const double* diagonal,
                      int count, int ny, double ax, double ay, double* sums) {
    double dot = 0;
    int stride = ny + 2;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        int k = node(i, ny);
        ap[k] = diagonal[k] * p[k] - ax * (p[k - stride] + p[k + stride])
                                  - ay * (p[k - 1] + p[k + 1]);
        dot += p[k] * ap[k];
    }
    if (sums != nullptr) {
        warp_sum(dot, sums);
    }
}

__global__ void reset(const double* b, const double* ap, const double* diagonal,
                      double* r, double* p, int count, int ny, double* sums, int pitch) {
    double rho = 0, norm = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        int k = node(i, ny);
        r[k] = b[k] - ap[k];
        p[k] = r[k] / diagonal[k];
        rho += r[k] * p[k];
        norm += b[k] * b[k];
    }
    warp_sum(rho, sums);
    warp_sum(norm, sums + pitch);
}

__global__ void update(double* w, double* r, const double* p, const double* ap,
                       const double* diagonal, const double* b, double alpha,
                       int count, int ny, double* sums, int pitch) {
    double norm = 0, rho = 0, energy = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        int k = node(i, ny);
        double change = alpha * p[k];
        w[k] += change;
        r[k] -= alpha * ap[k];
        norm += change * change;
        rho += r[k] * (r[k] / diagonal[k]);
        energy += -0.5 * (b[k] + r[k]) * w[k];
    }
    warp_sum(norm, sums);
    warp_sum(rho, sums + pitch);
    warp_sum(energy, sums + 2 * pitch);
}

__global__ void direction(double* p, const double* r, const double* diagonal,
                          double beta, int count, int ny) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        int k = node(i, ny);
        p[k] = r[k] / diagonal[k] + beta * p[k];
    }
}

__global__ void undo(double* w, const double* p, double alpha, int count, int ny) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        int k = node(i, ny);
        w[k] -= alpha * p[k];
    }
}

__global__ void residual(const double* b, const double* ap, int count, int ny, double* sums) {
    double norm = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        int k = node(i, ny);
        double value = b[k] - ap[k];
        norm += value * value;
    }
    warp_sum(norm, sums);
}

__global__ void reduce_warps(const double* in, double* out, int pitch) {
    double sum = 0;
    for (int i = threadIdx.x; i < pitch; i += blockDim.x) {
        sum += in[blockIdx.x * pitch + i];
    }
    warp_sum(sum, out);
}

__global__ void pack(const double* data, double* buffer, int start, int stride, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        buffer[i] = data[start + i * stride];
    }
}

__global__ void unpack(double* data, const double* buffer, int start, int stride, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        data[start + i * stride] = buffer[i];
    }
}

void sync(double start, double& time) {
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    time += MPI_Wtime() - start;
}

void upload(double* gpu, const double* host, int count, double& time) {
    double start = MPI_Wtime();
    check(cudaMemcpy(gpu, host, count * sizeof(double), cudaMemcpyHostToDevice));
    time += MPI_Wtime() - start;
}

void download(double* host, const double* gpu, int count, double& time) {
    double start = MPI_Wtime();
    check(cudaMemcpy(host, gpu, count * sizeof(double), cudaMemcpyDeviceToHost));
    time += MPI_Wtime() - start;
}

struct Halo {
    const Grid& g;
    double* buffer;
    double* send;
    double* recv;
    double layout_time = 0, to_host = 0, to_gpu = 0, mpi_time = 0;

    Halo(const Grid& grid) : g(grid) {
        int size = std::max(g.nx, g.ny);
        buffer = device_array(size);
        check(cudaMallocHost(&send, size * sizeof(double)));
        check(cudaMallocHost(&recv, size * sizeof(double)));
    }

    void transfer(double* data, int source, int target, int stride, int size,
                  int send_rank, int recv_rank, int tag) {
        if (send_rank == MPI_PROC_NULL && recv_rank == MPI_PROC_NULL) {
            return;
        }
        int blocks = (size + block_size - 1) / block_size;
        if (send_rank != MPI_PROC_NULL) {
            double start = MPI_Wtime();
            pack<<<blocks, block_size>>>(data, buffer, source, stride, size);
            sync(start, layout_time);
            download(send, buffer, size, to_host);
        }
        double start = MPI_Wtime();
        MPI_Sendrecv(send, size, MPI_DOUBLE, send_rank, tag,
                     recv, size, MPI_DOUBLE, recv_rank, tag, g.comm, MPI_STATUS_IGNORE);
        mpi_time += MPI_Wtime() - start;
        if (recv_rank != MPI_PROC_NULL) {
            upload(buffer, recv, size, to_gpu);
            start = MPI_Wtime();
            unpack<<<blocks, block_size>>>(data, buffer, target, stride, size);
            sync(start, layout_time);
        }
    }

    void exchange(double* data) {
        transfer(data, g.id(1,1), g.id(g.nx+1,1), 1, g.ny, g.left, g.right, 10);
        transfer(data, g.id(g.nx,1), g.id(0,1), 1, g.ny, g.right, g.left, 11);
        transfer(data, g.id(1,1), g.id(1,g.ny+1), g.ny+2, g.nx, g.down, g.up, 12);
        transfer(data, g.id(1,g.ny), g.id(1,0), g.ny+2, g.nx, g.up, g.down, 13);
    }

    void release() {
        check(cudaFree(buffer));
        check(cudaFreeHost(send));
        check(cudaFreeHost(recv));
    }
};

void global_sums(const Grid& g, const double* partial, double* small, int pitch,
                 int count, double* values, double& reduce_time, double& to_host) {
    double start = MPI_Wtime();
    reduce_warps<<<count, block_size>>>(partial, small, pitch);
    sync(start, reduce_time);
    double host[24];
    int warps = block_size / 32;
    download(host, small, count * warps, to_host);
    double local[3] = {};
    start = MPI_Wtime();
    for (int k = 0; k < count; k++) {
        for (int j = 0; j < warps; j++) {
            local[k] += host[k * warps + j];
        }
    }
    reduce_time += MPI_Wtime() - start;
    g.reduce(local, values, count);
}

int run(int argc, char** argv) {
    double begin = MPI_Wtime();
    if (argc < 3) {
        throw std::runtime_error("Usage: gpu M N [delta] [solution.csv or -] [fixed iterations]");
    }
    int m = std::atoi(argv[1]), n = std::atoi(argv[2]);
    double delta = 1e-10;
    std::string output;
    if (argc > 3) {
        delta = std::atof(argv[3]);
    }
    if (argc > 4) {
        if (std::string(argv[4]) != "-") {
            output = argv[4];
        }
    }
    if (m < 3 || n < 3 || !std::isfinite(delta) || delta <= 0 ||
        (m + 1LL) * (n + 1LL) > std::numeric_limits<int>::max()) {
        throw std::runtime_error("Invalid arguments");
    }
    int limit = (m - 1) * (n - 1);
    bool fixed = argc > 5;
    if (fixed) {
        limit = std::min(limit, std::atoi(argv[5]));
        if (limit < 1) {
            throw std::runtime_error("Invalid iteration limit");
        }
    }
    Grid g(m, n);
    MPI_Comm local_comm;
    MPI_Comm_split_type(g.comm, MPI_COMM_TYPE_SHARED, g.rank, MPI_INFO_NULL, &local_comm);
    int local_rank, local_count, devices;
    MPI_Comm_rank(local_comm, &local_rank);
    MPI_Comm_size(local_comm, &local_count);
    MPI_Comm_free(&local_comm);
    check(cudaGetDeviceCount(&devices));
    if (local_count > devices) {
        throw std::runtime_error("One visible GPU is required for each local process");
    }
    check(cudaSetDevice(local_rank));

    size_t free_memory, total_memory;
    check(cudaMemGetInfo(&free_memory, &total_memory));
    int count = g.nx * g.ny;
    int blocks = std::min(1024, (count - 1) / block_size + 1);
    int pitch = blocks * (block_size / 32);
    size_t bytes = (6ULL * g.size() + 3 * pitch + 24 + std::max(g.nx,g.ny)) * sizeof(double);
    if (bytes > free_memory) {
        throw std::runtime_error("The subdomain does not fit in GPU memory");
    }
    double* w = device_array(g.size());
    double* r = device_array(g.size());
    double* p = device_array(g.size());
    double* ap = device_array(g.size());
    double* b = device_array(g.size());
    double* diagonal = device_array(g.size());
    double* partial = device_array(3 * pitch);
    double* small = device_array(24);
    check(cudaMemset(w, 0, g.size() * sizeof(double)));
    check(cudaMemset(p, 0, g.size() * sizeof(double)));
    check(cudaMemset(ap, 0, g.size() * sizeof(double)));
    double to_gpu = 0, to_host = 0, reduce_time = 0;
    Halo halo(g);
    {
        std::vector<double> host_b(g.size()), host_diagonal(g.size());
        prepare(g, host_b, host_diagonal);
        upload(b, host_b.data(), g.size(), to_gpu);
        upload(diagonal, host_diagonal.data(), g.size(), to_gpu);
    }
    double area = g.hx * g.hy;
    double start = MPI_Wtime(), init_kernel = 0;
    reset<<<blocks, block_size>>>(b, ap, diagonal, r, p, count, g.ny, partial, pitch);
    sync(start, init_kernel);
    double values[3];
    global_sums(g, partial, small, pitch, 2, values, reduce_time, to_host);
    double rho = values[0] * area, bnorm = std::sqrt(values[1] * area);
    double step = 0, functional = 0, previous = 0;
    double apply_time = 0, update_time = 0, direction_time = 0, undo_time = 0;
    bool converged = false;
    int iterations = 0, restarts = 0;

    g.barrier();
    double solve_start = MPI_Wtime();
    for (int it = 1; it <= limit; it++) {
        halo.exchange(p);
        start = MPI_Wtime();
        apply<<<blocks, block_size>>>(p, ap, diagonal, count, g.ny, g.ax, g.ay, partial);
        sync(start, apply_time);
        global_sums(g, partial, small, pitch, 1, values, reduce_time, to_host);
        double pap = values[0] * area;
        if (!(pap > 0) || !std::isfinite(pap)) {
            throw std::runtime_error("CG breakdown");
        }
        double alpha = rho / pap;
        start = MPI_Wtime();
        update<<<blocks, block_size>>>(w, r, p, ap, diagonal, b, alpha, count, g.ny, partial, pitch);
        sync(start, update_time);
        global_sums(g, partial, small, pitch, 3, values, reduce_time, to_host);
        step = std::sqrt(values[0] * area);
        double next_rho = values[1] * area;
        functional = values[2] * area;
        iterations = it;
        double allowance = std::max(128.0, 4.0 * m * n) * std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(previous));
        if (functional > previous + allowance) {
            start = MPI_Wtime();
            undo<<<blocks, block_size>>>(w, p, alpha, count, g.ny);
            sync(start, undo_time);
            halo.exchange(w);
            start = MPI_Wtime();
            apply<<<blocks, block_size>>>(w, ap, diagonal, count, g.ny, g.ax, g.ay, nullptr);
            sync(start, apply_time);
            start = MPI_Wtime();
            reset<<<blocks, block_size>>>(b, ap, diagonal, r, p, count, g.ny, partial, pitch);
            sync(start, undo_time);
            global_sums(g, partial, small, pitch, 1, values, reduce_time, to_host);
            rho = values[0] * area;
            functional = previous;
            restarts++;
            continue;
        }
        previous = functional;
        if (!fixed && step < delta) {
            converged = true;
            break;
        }
        start = MPI_Wtime();
        direction<<<blocks, block_size>>>(p, r, diagonal, next_rho / rho, count, g.ny);
        sync(start, direction_time);
        rho = next_rho;
    }

    double finish_start = MPI_Wtime();
    halo.exchange(w);
    start = MPI_Wtime();
    double final_kernels = 0;
    apply<<<blocks, block_size>>>(w, ap, diagonal, count, g.ny, g.ax, g.ay, nullptr);
    residual<<<blocks, block_size>>>(b, ap, count, g.ny, partial);
    sync(start, final_kernels);
    global_sums(g, partial, small, pitch, 1, values, reduce_time, to_host);
    double error = std::sqrt(values[0] * area) / bnorm;
    if (!output.empty()) {
        std::vector<double> host(g.size());
        download(host.data(), w, g.size(), to_host);
        g.save(host, output);
    }
    halo.release();
    check(cudaFree(w));
    check(cudaFree(r));
    check(cudaFree(p));
    check(cudaFree(ap));
    check(cudaFree(b));
    check(cudaFree(diagonal));
    check(cudaFree(partial));
    check(cudaFree(small));
    double finish = MPI_Wtime() - finish_start;
    double times[] = {finish_start - solve_start, solve_start - begin, finish, apply_time,
                      update_time, direction_time, undo_time, reduce_time, g.reduce_time,
                      halo.layout_time, halo.mpi_time, to_gpu + halo.to_gpu,
                      to_host + halo.to_host, init_kernel, final_kernels,
                      double(bytes) / total_memory};
    double max_times[16];
    MPI_Reduce(times, max_times, 16, MPI_DOUBLE, MPI_MAX, 0, g.comm);
    if (g.rank == 0) {
        std::cout << "mode,M,N,processes,threads,px,py,iterations,update_norm,relative_residual,functional,restarts,converged,epsilon,fixed,"
                  << "seconds,init,finish,multiply_dot,update,direction,restart,gpu_reduce,reduce,pack,halo,h2d,d2h,init_kernel,final_kernels,gpu_fraction\n";
        std::cout << std::setprecision(17) << "gpu," << m << ',' << n << ',' << g.processes
                  << ",1," << g.px << ',' << g.py << ',' << iterations << ',' << step
                  << ',' << error << ',' << functional << ',' << restarts << ',' << converged
                  << ',' << g.epsilon << ',' << fixed;
        for (int k = 0; k < 16; k++) {
            std::cout << ',' << max_times[k];
        }
        std::cout << '\n';
    }
    if (converged || fixed) {
        return 0;
    }
    return 2;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int status = 0;
    try {
        status = run(argc, argv);
    }
    catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Finalize();
    return status;
}
