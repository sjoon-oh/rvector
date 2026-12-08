// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "inc/Helper/AsyncFileReader.h"

namespace SPTAG
{
namespace Helper
{
void SetThreadAffinity(int threadID, std::thread &thread, NumaStrategy socketStrategy, OrderStrategy idStrategy)
{
#ifdef NUMA
    int numGroups = numa_num_task_nodes();
    int numCpus = numa_num_task_cpus() / numGroups;

    int group = threadID / numCpus;
    int cpuid = threadID % numCpus;
    if (socketStrategy == NumaStrategy::SCATTER)
    {
        group = threadID % numGroups;
        cpuid = (threadID / numGroups) % numCpus;
    }

    struct bitmask *cpumask = numa_allocate_cpumask();
    if (!numa_node_to_cpus(group, cpumask))
    {
        unsigned int nodecpu = 0;
        for (unsigned int i = 0; i < cpumask->size; i++)
        {
            if (numa_bitmask_isbitset(cpumask, i))
            {
                if (cpuid == nodecpu)
                {
                    cpu_set_t cpuset;
                    CPU_ZERO(&cpuset);
                    CPU_SET(i, &cpuset);
                    int rc = pthread_setaffinity_np(thread.native_handle(), sizeof(cpu_set_t), &cpuset);
                    if (rc != 0)
                    {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                                     "Error calling pthread_setaffinity_np for thread %d: %d\n", threadID, rc);
                    }
                    break;
                }
                nodecpu++;
            }
        }
    }
#else
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(threadID, &cpuset);
    int rc = pthread_setaffinity_np(thread.native_handle(), sizeof(cpu_set_t), &cpuset);
    if (rc != 0)
    {
        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Error calling pthread_setaffinity_np for thread %d: %d\n", threadID,
                     rc);
    }
#endif
}

struct timespec AIOTimeout
{
    0, 30000
};
bool BatchReadFileAsync(std::vector<std::shared_ptr<Helper::DiskIO>> &handlers, AsyncReadRequest *readRequests, int num)
{
    std::vector<struct iocb> myiocbs(num);
    std::vector<std::vector<struct iocb *>> iocbs(handlers.size());
    std::vector<int> submitted(handlers.size(), 0);
    std::vector<int> done(handlers.size(), 0);
    int totalToSubmit = 0, iocp = 0;

    memset(myiocbs.data(), 0, num * sizeof(struct iocb));
    for (int i = 0; i < num; i++)
    {
        AsyncReadRequest *readRequest = &(readRequests[i]);

        iocp = readRequest->m_status & 0xffff;
        int fileid = (readRequest->m_status >> 16);

        struct iocb *myiocb = &(myiocbs[totalToSubmit++]);
        myiocb->aio_data = reinterpret_cast<uintptr_t>(readRequest);
        myiocb->aio_lio_opcode = IOCB_CMD_PREAD;
        myiocb->aio_fildes = ((AsyncFileIO *)(handlers[fileid].get()))->GetFileHandler();
        myiocb->aio_buf = (std::uint64_t)(readRequest->m_buffer);
        myiocb->aio_nbytes = readRequest->m_readSize;
        myiocb->aio_offset = static_cast<std::int64_t>(readRequest->m_offset);

        iocbs[fileid].emplace_back(myiocb);
    }

    std::vector<struct io_event> events(totalToSubmit);
    int totalDone = 0, totalSubmitted = 0, totalQueued = 0;
    while (totalDone < totalToSubmit)
    {
        if (totalSubmitted < totalToSubmit)
        {
            for (int i = 0; i < handlers.size(); i++)
            {
                if (submitted[i] < iocbs[i].size())
                {
                    AsyncFileIO *handler = (AsyncFileIO *)(handlers[i].get());
                    int s = syscall(__NR_io_submit, handler->GetIOCP(iocp), iocbs[i].size() - submitted[i],
                                    iocbs[i].data() + submitted[i]);
                    if (s > 0)
                    {
                        submitted[i] += s;
                        totalSubmitted += s;
                    }
                    else
                    {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "fid:%d channel %d, to submit:%d, submitted:%s\n", i,
                                     iocp, iocbs[i].size() - submitted[i], strerror(-s));
                        return false;
                    }
                }
            }
        }

        for (int i = totalQueued; i < totalDone; i++)
        {
            AsyncReadRequest *req = reinterpret_cast<AsyncReadRequest *>((events[i].data));
            if (nullptr != req)
            {
                req->m_callback(true);
            }
        }
        totalQueued = totalDone;

        for (int i = 0; i < handlers.size(); i++)
        {
            if (done[i] < submitted[i])
            {
                int wait = submitted[i] - done[i];
                AsyncFileIO *handler = (AsyncFileIO *)(handlers[i].get());
                auto d = syscall(__NR_io_getevents, handler->GetIOCP(iocp), wait, wait, events.data() + totalDone,
                                 &AIOTimeout);
                if (d > 0)
                {
                    done[i] += d;
                    totalDone += d;
                }
            }
        }
    }

    for (int i = totalQueued; i < totalDone; i++)
    {
        AsyncReadRequest *req = reinterpret_cast<AsyncReadRequest *>((events[i].data));
        if (nullptr != req)
        {
            req->m_callback(true);
        }
    }
    return true;
}
} // namespace Helper
} // namespace SPTAG
