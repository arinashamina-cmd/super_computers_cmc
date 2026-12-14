#include "grid.hpp"

int run(int argc, char** argv) {
    if (argc < 3) {
        throw std::runtime_error("Usage: mpi M N [delta] [solution.csv or -]");
    }
    int M = std::atoi(argv[1]), N = std::atoi(argv[2]);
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
    if (M < 3 || N < 3 || !std::isfinite(delta) || delta <= 0 ||
        (M + 1LL) * (N + 1LL) > std::numeric_limits<int>::max()) {
        throw std::runtime_error("Invalid arguments");
    }
    double begin = MPI_Wtime();
    Grid g(M,N);
    int threads = 1;
    const char* mode = "mpi";
#ifdef _OPENMP
    mode = "hybrid";
#pragma omp parallel
    {
#pragma omp master
        threads = omp_get_num_threads();
    }
#endif
    std::vector<double> w(g.size(),0), r(g.size(),0), z(g.size(),0), p(g.size(),0);
    std::vector<double> ap(g.size(),0), b(g.size(),0), diagonal(g.size(),0);
    double area = g.hx * g.hy;
    prepare(g, b, diagonal);

    double rho_local=0, bnorm_local=0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:rho_local,bnorm_local)
#endif
    for(int i=1;i<=g.nx;++i)
        for(int j=1;j<=g.ny;++j) {
            int k = g.id(i, j);
            r[k] = b[k];
            z[k] = r[k] / diagonal[k];
            p[k] = z[k];
            rho_local += r[k] * z[k];
            bnorm_local += b[k] * b[k];
        }
    double rho=g.sum(rho_local)*area, bnorm=std::sqrt(g.sum(bnorm_local)*area);
    double update=0, functional=0, previous=0;
    int iterations=0, restarts=0;
    bool converged=false;
    int maxiter = (M-1)*(N-1);
    bool fixed = argc > 5;
    if (fixed) {
        maxiter = std::min(maxiter, std::atoi(argv[5]));
        if (maxiter < 1) {
            throw std::runtime_error("Invalid iteration limit");
        }
    }
    double dot_time = 0, update_time = 0, direction_time = 0, restart_time = 0;
    g.barrier();
    double start=MPI_Wtime();
    double init = start - begin;
    for(int it=1;it<=maxiter;++it) {
        g.apply(p,ap,diagonal);
        double pap_local=0;
        double phase = MPI_Wtime();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:pap_local)
#endif
        for(int i=1;i<=g.nx;++i)
            for(int j=1;j<=g.ny;++j) {
                int k=g.id(i,j);
                pap_local+=p[k]*ap[k];
            }
        dot_time += MPI_Wtime() - phase;
        double pap=g.sum(pap_local)*area;
        if(!(pap>0) || !std::isfinite(pap)) {
            throw std::runtime_error("CG breakdown");
        }
        double alpha=rho/pap, norm_local=0, next_local=0, energy_local=0;
        phase = MPI_Wtime();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:norm_local,next_local,energy_local)
#endif
        for(int i=1;i<=g.nx;++i)
            for(int j=1;j<=g.ny;++j) {
                int k = g.id(i, j);
                double dw = alpha * p[k];
                w[k] += dw;
                r[k] -= alpha * ap[k];
                z[k] = r[k] / diagonal[k];
                norm_local += dw * dw;
                next_local += r[k] * z[k];
                energy_local+=-0.5*(b[k]+r[k])*w[k];
            }
        update_time += MPI_Wtime() - phase;
        double scalars[3]={norm_local*area,next_local*area,energy_local*area};
        double total[3]; g.reduce(scalars,total,3);
        std::copy(total,total+3,scalars);
        update=std::sqrt(scalars[0]); functional=scalars[2]; iterations=it;
        double allowance=std::max(128.0, 4.0 * M * N) * std::numeric_limits<double>::epsilon()*std::max(1.0,std::abs(previous));
        if(functional>previous+allowance) {
            double restart_start = MPI_Wtime();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for(int i=1;i<=g.nx;++i)
                for(int j=1;j<=g.ny;++j) {
                    int k=g.id(i,j);
                    w[k]-=alpha*p[k];
                }
            g.apply(w,ap,diagonal);
            rho_local=0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:rho_local)
#endif
            for(int i=1;i<=g.nx;++i)
                for(int j=1;j<=g.ny;++j) {
                    int k = g.id(i, j);
                    r[k] = b[k] - ap[k];
                    z[k] = r[k] / diagonal[k];
                    p[k] = z[k];
                    rho_local += r[k] * z[k];
                }
            rho = g.sum(rho_local) * area;
            restarts++;
            functional = previous;
            restart_time += MPI_Wtime() - restart_start;
            continue;
        }
        previous=functional;
        if(!fixed && update<delta) {
            converged=true;
            break;
        }
        double beta=scalars[1]/rho;
        phase = MPI_Wtime();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for(int i=1;i<=g.nx;++i)
            for(int j=1;j<=g.ny;++j) {
                int k=g.id(i,j);
                p[k]=z[k]+beta*p[k];
            }
        direction_time += MPI_Wtime() - phase;
        rho=scalars[1];
    }
    double elapsed = MPI_Wtime() - start;
    double finish_start = MPI_Wtime();
    double times[] = {init, elapsed, g.multiply_time, dot_time, update_time,
                      direction_time, restart_time, g.halo_time, g.reduce_time, 0};

    g.apply(w,ap,diagonal);
    double residual_local=0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:residual_local)
#endif
    for(int i=1;i<=g.nx;++i)
        for(int j=1;j<=g.ny;++j) {
            int k = g.id(i, j);
            double rr = b[k] - ap[k];
            residual_local += rr * rr;
        }
    double residual=std::sqrt(g.sum(residual_local)*area);
    g.save(w,output);
    times[9] = MPI_Wtime() - finish_start;
    double result[10];
    MPI_Reduce(times, result, 10, MPI_DOUBLE, MPI_MAX, 0, g.comm);
    if(g.rank==0) {
        double relative_residual = residual;
        if (bnorm > 0) {
            relative_residual /= bnorm;
        }
        std::cout<<"mode,M,N,processes,threads,px,py,iterations,seconds,update_norm,relative_residual,functional,restarts,converged,epsilon,init,multiply,dot,update,direction,restart,halo,reduce,finish,fixed\n";
        std::cout<<std::setprecision(17)<<mode<<','<<M<<','<<N<<','<<g.processes<<','
                 <<threads<<','<<g.px<<','<<g.py<<','<<iterations<<','<<result[1]<<','
                 <<update<<','<<relative_residual<<','<<functional<<','
                 <<restarts<<','<<converged<<','<<g.epsilon;
        for (int k = 0; k < 10; k++) {
            if (k != 1) {
                std::cout << ',' << result[k];
            }
        }
        std::cout << ',' << fixed << '\n';
    }
    if (converged || fixed) {
        return 0;
    }
    return 2;
}

int main(int argc,char** argv) {
#ifdef _OPENMP
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) {
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
#else
    MPI_Init(&argc, &argv);
#endif
    int status=0;
    try {
        status=run(argc,argv);
    }
    catch(const std::exception& e) {
        std::cerr<<"Error: "<<e.what()<<'\n'; status=1;
        MPI_Abort(MPI_COMM_WORLD,status);
    }
    MPI_Finalize();
    return status;
}
