#!/usr/bin/env python

""" Module of processes to set up the retrieval"""
from __future__ import print_function
import time
import numpy as np
import scipy as sp
import emcee
import os
import sys
import pickle
from builtins import str
from builtins import range
import utils
from schwimmbad import MPIPool
import pymultinest as mn
import mpi4py
from mpi4py import MPI
import test_module
import settings
import Priors


__author__ = "Fei Wang"
__copyright__ = "Copyright 2024 - Fei Wang"
__credits__ = ["Fei Wang", "Ben Burningham"]
__license__ = "GPL"
__version__ = "0.2"  
__maintainer__ = ""
__email__ = ""
__status__ = "Development"


def tolerance_parameter_customized_distribution(x):
    args_instance=settings.runargs
    return np.log10((np.random.rand(x)* (max(args_instance.obspec[2,:]**2)*(0.1 - 0.01))) + (0.01*min(args_instance.obspec[2,10::3]**2))) 


# emcee iterations at which the chain snapshot and last positions are saved
SNAPSHOT_ITERATIONS = frozenset([10, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000,
                                 6000, 7000, 8000, 9000, 10000, 11000, 12000, 15000, 18000,
                                 19000, 20000, 21000, 22000, 23000, 24000, 25000, 26000,
                                 27000, 28000, 29000, 30000, 35000, 40000, 45000, 50000,
                                 55000, 60000, 65000])


def progress_report_due(k):
    """Whether to write the runtimes and status-ball files after iteration k
    (1-based): each of the first 10 iterations, every 100th up to 999, then
    with the chain snapshots."""
    return k <= 10 or (k < 1000 and k % 100 == 0) or k in SNAPSHOT_ITERATIONS


def write_runtimes(rfile, k, cycles):
    """Append the iteration times since the last entry: one entry per
    iteration for the first 10, then the mean over the iterations since the
    previous entry."""
    if not cycles:
        return
    with open(rfile, "a") as times:
        if k <= 10:
            for t in cycles:
                times.write("*****TIME FOR CYCLE*****\n%s\n" % t)
        else:
            times.write("*****MEAN TIME PER CYCLE, CYCLES %d-%d*****\n%s\n"
                        % (k - len(cycles) + 1, k, float(np.mean(cycles))))


def write_status_ball(statfile, k, result, sampler, args_instance):
    """Overwrite the status-ball file with the current state of the sampler."""
    with open(statfile, "w") as f:
        f.write("****Iteration*****")
        f.write(str(k))
        f.write("****Reduced Chi2*****")
        f.write(str(result.log_prob * -2.0/(args_instance.obspec.shape[1] / 3.0)))
        f.write("****Accept Fraction*****")
        f.write(str(sampler.acceptance_fraction))
        f.write("*****Values****")
        f.write(str(result.coords))


class _ChunkRunner:
    """Evaluate a function on a list of walkers (one MPI task per chunk)."""

    def __init__(self, func):
        self.func = func

    def __call__(self, chunk):
        return [self.func(x) for x in chunk]


class ChunkedPool:
    """Wraps an MPI pool so each task sent to a worker is a few walkers.

    schwimmbad's MPIPool sends one walker per message and rank 0 handles
    every send and receive itself. In the W0415 R-file run (432 walkers, 15
    workers) the workers were busy only ~45% of the time although each
    likelihood took 30 ms as in the benchmark, i.e. they were waiting on
    rank 0. Sending chunks cuts the messages per iteration by the chunk size;
    chunks small enough for several per worker keep the load balanced.

    chunk: walkers per task; 1 (default for now, = one walker per task as
    without the wrapper); 0 = automatic, about 6 tasks per worker per map.
    $BREWSTER_POOL_CHUNK overrides it. (Default to be chosen from
    benchmarks/gpu_w0415_pool_slurm.sh.) Every $BREWSTER_POOL_STATS map calls
    (default 2000; 0 = off) rank 0 prints the mean wall time of a map call.
    """

    def __init__(self, pool, chunk=None):
        self.pool = pool
        env = os.environ.get("BREWSTER_POOL_CHUNK", "")
        self.chunk = int(env) if env.strip() else int(1 if chunk is None else chunk)
        self.nworkers = max(1, int(getattr(pool, "size", 1) or 1))
        self.stats_every = int(os.environ.get("BREWSTER_POOL_STATS", "2000") or 0)
        self._n = 0
        self._t = 0.0
        self._iv = []                 # (map wall time, time since the previous map ended)
        self._end = None

    def chunk_size(self, ntasks):
        if self.chunk > 0:
            return self.chunk
        return max(1, int(np.ceil(ntasks / (6.0 * self.nworkers))))

    def map(self, func, iterable):
        tasks = list(iterable)
        t0 = time.perf_counter()
        between = 0.0 if self._end is None else t0 - self._end
        k = self.chunk_size(len(tasks))
        if k == 1:
            out = list(self.pool.map(func, tasks))
        else:
            chunks = [tasks[i:i + k] for i in range(0, len(tasks), k)]
            out = [r for res in self.pool.map(_ChunkRunner(func), chunks) for r in res]
        self._end = time.perf_counter()
        self._n += 1
        self._t += self._end - t0
        self._iv.append((self._end - t0, between))
        if self.stats_every > 0 and self._n % self.stats_every == 0:
            m = np.array(self._iv) * 1e3
            print(f"[pool stats] {self._n} map calls, mean {1e3 * self._t / self._n:.0f} ms "
                  f"per call ({len(tasks)} walkers in tasks of {k}, "
                  f"{self.nworkers} workers) | last {len(m)}: map mean {m[:, 0].mean():.0f} / "
                  f"median {np.median(m[:, 0]):.0f} / max {m[:, 0].max():.0f} ms, rank 0 "
                  f"between maps mean {m[:, 1].mean():.1f} / max {m[:, 1].max():.0f} ms",
                  flush=True)
            self._iv = []
        return out

    def close(self):
        return self.pool.close()

    def is_master(self):
        return self.pool.is_master()


def run_sampler(sampler, p0, niter, io_config_instance, args_instance):
    """Run emcee for niter iterations, writing the progress files (runtimes,
    status ball) at progress_report_due() iterations and the chain snapshot
    and last positions at SNAPSHOT_ITERATIONS."""
    k = 0
    # Progress files (runtimes, status ball) are written only now and then:
    # each write opens/closes a file on (often network) home storage. See
    # progress_report_due() for when.
    cycles = []             # cycle times since the last runtimes entry
    last = time.perf_counter()
    result = None
    for result in sampler.sample(p0, iterations=niter):
        now = time.perf_counter()
        k = k+1
        cycles.append(now - last)
        last = now
        if progress_report_due(k):
            write_runtimes(io_config_instance.rfile, k, cycles)
            cycles = []
            write_status_ball(io_config_instance.statfile, k, result, sampler, args_instance)

        if k in SNAPSHOT_ITERATIONS:
            chain=sampler.chain
            lnprob=sampler.lnprobability
            output=[chain,lnprob]
            pickle.dump(output,open(io_config_instance.outdir+io_config_instance.picdump,"wb"),protocol=4)
            pickle.dump(chain[:,k-1,:], open(io_config_instance.chaindump,'wb'))

    # final state, if the last iteration wasn't a report point
    if result is not None and not progress_report_due(k):
        write_runtimes(io_config_instance.rfile, k, cycles)
        write_status_ball(io_config_instance.statfile, k, result, sampler, args_instance)


def brewster_reterieval_run(re_params,model_config_instance,io_config_instance):
    """
    Main driver routine for running a Brewster atmospheric retrieval.

    This function sets up shared-memory MPI infrastructure, loads opacities
    and cloud data, initializes samplers, and runs either an MCMC (emcee)
    or MultiNest retrieval depending on `re_params.samplemode`.

    Parameters
    ----------
    re_params : object
        Retrieval parameter container holding model dictionary, priors, and sample mode.
    model_config_instance : object
        Configuration object controlling sampler dimensions, walkers, iterations, etc.
    io_config_instance : object
        I/O configuration (output directory, run name, pickle options, filenames).
    # instrument_instance : object
    #     Configuration object controlling observational data, R_file, etc.
      

    Notes
    -----
    - Uses MPI shared memory to distribute large opacity and CIA arrays efficiently.
    - Supports two sampling modes:
        * 'mcmc'     → emcee EnsembleSampler with MPIPool
        * 'multinest' → PyMultiNest nested sampling
    - Writes periodic snapshots and diagnostics during MCMC runs.
    """


    args_instance=settings.runargs
    all_params,all_params_values =utils.get_all_parametres(re_params.dictionary)

    # ------------------------------------------------------------------
    # MPI INITIALIZATION AND SHARED MEMORY SETUP
    # ------------------------------------------------------------------
    # Now we set up the MPI bits
    world_comm = MPI.COMM_WORLD
    node_comm = world_comm.Split_type(MPI.COMM_TYPE_SHARED)
    rank = node_comm.Get_rank()

    # set up shared memory array for cia
    settings.cia, _ = utils.shared_memory_array(rank, node_comm, (4,args_instance.ciatemps.size,args_instance.nwave), datatype='f')

    if (rank == 0):
        # cia = np.asfortranarray(np.empty((4,ciatemps.size,nwave)),dtype='float32')
        settings.cia[:,:,:] = args_instance.cia
    delattr(args_instance, 'cia')



    # set up shared memory array for linelist
    ngas = len(args_instance.gaslist)
    npress= args_instance.press.size
    ntemps = args_instance.inlinetemps.size
    settings.linelist, _ = utils.shared_memory_array(rank, node_comm, (ngas,npress,ntemps,args_instance.nwave), datatype='f')

    if (rank == 0):
    # Now we'll get the opacity files into an array
        settings.linelist[:,:,:,:] = utils.get_opacities(args_instance.gaslist,args_instance.w1,args_instance.w2,args_instance.press,args_instance.xpath,args_instance.xlist,args_instance.malk)

    #send empty clouddata (clear atmosphere) to settings for model_spec calculation
    settings.cloudata=args_instance.cloudata

    # set up shared memory array for clouddata
    if hasattr(args_instance, "cloudata") and args_instance.cloudata.size > 0:
        ncloud = len(args_instance.cloudname_set)
        nmiewave= args_instance.miewave.size
        nmierad= args_instance.mierad.size
        settings.cloudata, _ = utils.shared_memory_array(rank, node_comm, (ncloud,3,nmiewave,nmierad))

        if (rank == 0):
        # Now we'll get the opacity files into an array
            settings.cloudata[:,:,:,:] = args_instance.cloudata
        delattr(args_instance, 'cloudata')


    world_comm.Barrier()


    if rank == 0:
        if not os.path.exists(f"{io_config_instance.outdir}"):
            os.makedirs(f"{io_config_instance.outdir}", exist_ok=True)

        # Write the arguments to a pickle if needed
        if (io_config_instance.make_arg_pickle > 0):
            pickle.dump(args_instance,open(io_config_instance.outdir+io_config_instance.runname+"_runargs.pic","wb"))
            pickle.dump((settings.linelist,settings.cia),open(io_config_instance.outdir+io_config_instance.runname+"_opacities.pic","wb"))

            # if hasattr(args_instance, "cloudata") and args_instance.cloudata.size > 0:
            if hasattr(settings, "cloudata") and settings.cloudata.size > 0:
                pickle.dump((settings.cloudata),open(io_config_instance.outdir+io_config_instance.runname+"_cloudata.pic","wb"))

            with open(io_config_instance.outdir+io_config_instance.runname+'_configs.pic', 'wb') as file:
                pickle.dump({
                    're_params': re_params,
                    'model_config': model_config_instance,
                    'io_config': io_config_instance
                }, file)

            if(io_config_instance.make_arg_pickle == 1):
                sys.exit()
                
    world_comm.Barrier()

        
    # ------------------------------------------------------------------
    # MCMC MODE (emcee)
    # ------------------------------------------------------------------

    if re_params.samplemode=='mcmc':

        model_config_instance.ndim=len(all_params)
        model_config_instance.nwalkers=len(all_params)*16

        r2d2 = (71492e3)**2. / (model_config_instance.dist * 3.086e+16)**2.
        re_params.dictionary['refinement_params']['params']['r2d2']['MC_init_dis']=['normal', r2d2, 0.1*r2d2]

        for i in range(len(all_params)):
            if all_params[i].startswith('tolerance_parameter'):
                re_params.dictionary['refinement_params']['params'][all_params[i]]['MC_init_dis']=['customized',tolerance_parameter_customized_distribution]

        if model_config_instance.fresh == 0:
            p0=utils.MC_P0_gen(re_params.dictionary,model_config_instance,args_instance)

        elif (model_config_instance.fresh!= 0):
            fname=io_config_instance.chaindump
            pic=pickle.load(open(fname,'rb'))
            p0=pic
            # if (model_config_instance.fresh == 2):
            #     gaslist = list(re_params.dictionary['gas'].keys())
            #     gastype_values = [info['gastype'] for key, info in re_params.dictionary['gas'].items() if 'gastype' in info]
            #     gas=[]
            #     for i in range(len(gaslist)):
            #         gas.append(gaslist[i])
            #         if  gastype_values[i]=='N':
            #             gas.append("p_ref_%s"%gaslist[i])
            #             gas.append("alpha_%s"%gaslist[i])
            #     for i in range(len(gas)):
            #         p0[:,i] = (np.random.rand(model_config_instance.nwalkers).reshape(model_config_instance.nwalkers)*0.5) + p0[:,i]
                    
                    
        # Every rank has built the same re_params by now; the workers read it
        # from settings instead of receiving a pickled copy with every task
        # (test_module.lnprob_shared).
        settings.re_params = re_params

        # Now we set up the MPI bits
        pool = MPIPool()
        if not pool.is_master():
            pool.wait()
            sys.exit()

        sampler = emcee.EnsembleSampler(model_config_instance.nwalkers, model_config_instance.ndim,test_module.lnprob_shared,pool=ChunkedPool(pool))
        # '''
        # run the sampler
        print("running the sampler")
        times = open(io_config_instance.rfile, "w")
        times.close()
        if io_config_instance.runtest == 0 and model_config_instance.fresh == 0:
            pos, prob, state = sampler.run_mcmc(p0,model_config_instance.nburn)
            sampler.reset()
            p0 = pos
        run_sampler(sampler, p0, model_config_instance.niter, io_config_instance, args_instance)

        # get rid of problematic bit of sampler object
        del sampler.__dict__['pool']


        def save_object(obj, filename):
            with open(filename, "wb") as output:
                pickle.dump(obj, output, pickle.HIGHEST_PROTOCOL)

        pool.close()
        save_object(sampler, io_config_instance.outdir+io_config_instance.finalout)

    # ------------------------------------------------------------------
    # MULTINEST MODE
    # ------------------------------------------------------------------
    if re_params.samplemode=='multinest':

        model_config_instance.ndim=len(all_params)
        model_config_instance.nparam=len(all_params)
        
        def initialize_mnest():
            mnest_args = {'LogLikelihood':'',
                            'Prior':'',
                            'n_dims':0,
                            'n_params':0,
                            'n_clustering_params':None,
                            'wrapped_params':None,
                            'importance_nested_sampling':True,
                            'multimodal':True,
                            'const_efficiency_mode':False,
                            'n_live_points':400,
                            'evidence_tolerance':0.5,
                            'sampling_efficiency':0.8,
                            'n_iter_before_update':100,
                            'null_log_evidence':-1.e90,
                            'max_modes':100,
                            'mode_tolerance':-1.e90,
                            'outputfiles_basename':'',
                            'seed':-1,
                            'verbose':True,
                            'resume':True,
                            'context':0,
                            'write_output':True,
                            'log_zero':-1.e100,
                            'max_iter':0,
                            'init_MPI':False,
                            'dump_callback':None}
            return mnest_args


        # Create the LogLikelihood function with additional parameters
        def log_likelihood_call(re_params):
            def log_likelihood(cube, ndim, nparams):
                theta=cube[:ndim]
                lnLik=test_module.lnlike(theta,re_params)
                return lnLik
            return log_likelihood


        def prior_call(re_params):
            def prior(cube, ndim, nparams):
                theta = cube[:ndim]
                Priors_instance =Priors.Priors(theta,re_params,args_instance)
                phi = Priors_instance.priors 
                for i in range(ndim):
                    cube[i] = phi[i]  # Update cube with transformed values
            return prior



        mnest_args = initialize_mnest()
        mnest_args['n_params'] = model_config_instance.nparam
        mnest_args['n_dims'] = model_config_instance.ndim
        mnest_args['n_live_points'] = model_config_instance.n_live_points
        mnest_args['outputfiles_basename'] = io_config_instance.outdir+io_config_instance.runname
        
        mnest_args['LogLikelihood']= log_likelihood_call(re_params)
        mnest_args['Prior'] = prior_call(re_params)

        mnest_args['multimodal'] = model_config_instance.multimodal
        mnest_args['log_zero'] = model_config_instance.log_zero
        mnest_args['importance_nested_sampling']= model_config_instance.importance_nested_sampling
        mnest_args['sampling_efficiency']= model_config_instance.sampling_efficiency
        mnest_args['const_efficiency_mode']= model_config_instance.const_efficiency_mode
        mnest_args['evidence_tolerance']= model_config_instance.evidence_tolerance
        
        # ``pymultinest.run`` writes results to disk and normally returns None.
        # Read those files through Analyzer before reporting the evidence and
        # posterior parameter summaries.
        mn.run(**mnest_args)

        analyzer = mn.Analyzer(
            n_params=model_config_instance.nparam,
            outputfiles_basename=mnest_args['outputfiles_basename'],
        )
        stats = analyzer.get_stats()
        posterior = analyzer.get_equal_weighted_posterior()
        samples = posterior[:, :model_config_instance.ndim]

        print()
        print(
            'evidence: %.1f +- %.1f'
            % (stats['global evidence'], stats['global evidence error'])
        )
        print()
        print('parameter values:')
        for col in samples.T:
            print('%.3f +- %.3f' % (col.mean(), col.std()))
