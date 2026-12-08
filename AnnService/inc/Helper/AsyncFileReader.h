// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifndef _SPTAG_HELPER_ASYNCFILEREADER_H_
#define _SPTAG_HELPER_ASYNCFILEREADER_H_

#include "inc/Helper/DiskIO.h"
#include "inc/Helper/ConcurrentSet.h"
#include "inc/Core/Common.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>
#include <thread>
#include <stdint.h>

#include <fcntl.h>
#include <sys/syscall.h>
#include <linux/aio_abi.h>
#ifdef NUMA
#include <numa.h>
#endif

#define ASYNC_READ 1
#define BATCH_READ 1

namespace SPTAG
{
    namespace Helper
    {
        struct AsyncReadRequest
        {
            std::uint64_t m_offset;
            std::uint64_t m_readSize;
            char* m_buffer;
            std::function<void(bool)> m_callback;
            int m_status;

            // Carry items like counter for callback to process.
            void* m_payload;
            bool m_success;

            // Carry exension metadata needed by some DiskIO implementations
            void* m_extension;
            void* m_ctrl;

            struct iocb myiocb;

            AsyncReadRequest() : m_offset(0), m_readSize(0), m_buffer(nullptr), m_status(0), m_payload(nullptr), m_success(false), m_extension(nullptr) {}
        };

        void SetThreadAffinity(int threadID, std::thread& thread, NumaStrategy socketStrategy = NumaStrategy::LOCAL, OrderStrategy idStrategy = OrderStrategy::ASC);
        extern struct timespec AIOTimeout;

        using RequestQueue = Helper::Concurrent::ConcurrentQueue<Helper::AsyncReadRequest*>;

        class AsyncFileIO : public DiskIO
        {
        public:
            AsyncFileIO(DiskIOScenario scenario = DiskIOScenario::DIS_UserRead) {}

            virtual ~AsyncFileIO() {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "AsyncFileReader: Destroying fd=%d!\n", m_fileHandle);
                ShutDown(); 
            }

            virtual bool Available()
            {
                return !m_shutdown;
            }

            virtual bool NewFile(const char* filePath, uint64_t maxFileSize) {
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "AsyncFileIO: Create a file\n");
                m_fileHandle = open(filePath, O_CREAT | O_WRONLY, 0666);
                if (m_fileHandle == -1) {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "AsyncFileIO::InitializeFileIo failed\n");
                    return false;
                }

                if (fallocate(m_fileHandle, 0, 0, maxFileSize) == -1) {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "AsyncFileIO::InitializeFileIo failed: fallocate failed\n");
                    m_fileHandle = -1;
                    return false;
                }
                close(m_fileHandle);
                m_currSize = filesize(filePath);
                if (m_currSize != maxFileSize) SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "Cannot fallocate enough space actural size (%llu) < max size (%llu)\n", m_currSize, maxFileSize);
                return true;
            }

            virtual bool ExpandFile(uint64_t expandSize) {
                if (fallocate(m_fileHandle, 0, m_currSize, expandSize) != 0) {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error,
                        "AsyncFileReader:[ExpandFile] fallocate failed at offset %lld for size %lld bytes: %s\n",
                        static_cast<long long>(m_currSize),
                        static_cast<long long>(expandSize),
                        strerror(errno));
                    return false;
                }
                m_currSize += expandSize;
                return true;
            }

            virtual bool Initialize(const char* filePath, int openMode,
                std::uint64_t maxNumBlocks = (1 << 20),
                std::uint32_t maxReadRetries = 2,
                std::uint32_t maxWriteRetries = 2,
                std::uint16_t threadPoolSize = 4,
                std::uint64_t maxFileSize = (300ULL << 30))
            {
                if (!fileexists(filePath)) {
                    if (openMode == (O_RDONLY | O_DIRECT)) {
                        SPTAGLIB_LOG(LogLevel::LL_Error, "Failed to open file handle: %s\n", filePath);
                        return false;
                    }
                    if (!NewFile(filePath, maxFileSize)) return false;
                }
                else {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "AsyncFileIO::Open a file\n");
                    m_currSize = filesize(filePath);
                    if (openMode == (O_RDONLY | O_DIRECT) || m_currSize >= maxFileSize) {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "AsyncFileIO::InitializeFileIo: file has been created with enough space.\n");
                    } else {
                        SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "AsyncFileIO::Open failed! currSize(%llu) < maxFileSize(%llu)\n", m_currSize, maxFileSize);
                        if (!NewFile(filePath, maxFileSize)) return false;
                   }
                }
                m_fileHandle = open(filePath, O_RDWR | O_DIRECT);
                if (m_fileHandle == -1) {
                    auto err_str = strerror(errno);
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "AsyncFileIO::Open failed: %s\n", err_str);
                    return false;
                }
                SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "AsyncFileIO::InitializeFileIo: file %s opened, fd=%d threads=%d maxNumBlocks=%d\n", filePath, m_fileHandle, threadPoolSize, maxNumBlocks);
                m_iocps.resize(threadPoolSize);
                memset(m_iocps.data(), 0, sizeof(aio_context_t) * threadPoolSize);
                for (int i = 0; i < threadPoolSize; i++) {
                    auto ret = syscall(__NR_io_setup, (int)maxNumBlocks, &(m_iocps[i]));
                    if (ret < 0) {
                        SPTAGLIB_LOG(LogLevel::LL_Error, "Cannot setup aio: %s\n", strerror(errno));
                        // Initialization has not marked the file open yet. Release
                        // earlier contexts explicitly so a failed capacity request
                        // cannot exhaust the process/system AIO quota on retry.
                        for (auto context : m_iocps)
                            if (context)
                                syscall(__NR_io_destroy, context);
                        m_iocps.clear();
                        close(m_fileHandle);
                        m_fileHandle = -1;
                        return false;
                    }
                }
                m_shutdown = false;

#ifndef BATCH_READ
                for (int i = 0; i < threadPoolSize; ++i)
                {
                    m_fileIocpThreads.emplace_back(std::thread(std::bind(&AsyncFileIO::ListionIOCP, this, i)));
                }
#endif
                return true;
            }

            virtual std::uint64_t ReadBinary(std::uint64_t readSize, char* buffer, std::uint64_t offset = UINT64_MAX)
            {
                return pread(m_fileHandle, (void*)buffer, readSize, offset);
            }

            virtual std::uint64_t WriteBinary(std::uint64_t writeSize, const char* buffer, std::uint64_t offset = UINT64_MAX)
            {
                return 0;
            }

            virtual std::uint64_t ReadString(std::uint64_t& readSize, std::unique_ptr<char[]>& buffer, char delim = '\n', std::uint64_t offset = UINT64_MAX)
            {
                return 0;
            }

            virtual std::uint64_t WriteString(const char* buffer, std::uint64_t offset = UINT64_MAX)
            {
                return 0;
            }

            virtual std::uint32_t BatchReadFile(AsyncReadRequest* readRequests, std::uint32_t requestCount, const std::chrono::microseconds& timeout, int batchSize = -1)
            {
                if (requestCount <= 0) return 0;

                auto t1 = std::chrono::high_resolution_clock::now();
                if (batchSize < 0 || batchSize > requestCount) batchSize = requestCount;
                std::vector<struct iocb*> iocbs(batchSize);
                std::vector<struct io_event> events(batchSize);
                if (readRequests[0].m_status < 0)
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "The iocp number is not enough! Please increase iothread number.\n");
                    return 0;
                }
                int iocp = readRequests[0].m_status % m_iocps.size();
                //struct timespec timeout_ts {0, 0};
                //while (syscall(__NR_io_getevents, m_iocps[iocp], batchSize, batchSize, events.data(), &timeout_ts) > 0);
 
                uint32_t realCount = 0;
                for (int i = 0; i < requestCount; i++) {
                    AsyncReadRequest* readRequest = readRequests + i;
                    struct iocb* myiocb = &(readRequest->myiocb);
                    memset(myiocb, 0, sizeof(struct iocb));
                    myiocb->aio_data = reinterpret_cast<uintptr_t>(&readRequest);
                    myiocb->aio_lio_opcode = IOCB_CMD_PREAD;
                    myiocb->aio_fildes = m_fileHandle;
                    myiocb->aio_buf = (std::uint64_t)(readRequest->m_buffer);
                    myiocb->aio_nbytes = PageSize;
                    myiocb->aio_offset = static_cast<std::int64_t>(readRequest->m_offset);
                    if (readRequest->m_readSize > 0) realCount++;
                }
                uint32_t batchTotalDone = 0;
                uint32_t reqidx = 0;
                for (int currSubIoStartId = 0; currSubIoStartId < realCount; currSubIoStartId += batchSize) {
                    int currSubIoEndId = (currSubIoStartId + batchSize) > realCount ? realCount : currSubIoStartId + batchSize;
                    int totalToSubmit = currSubIoEndId - currSubIoStartId;
                    int totalSubmitted = 0, totalDone = 0;
                    for (int i = 0; i < totalToSubmit; i++) {
                        while (reqidx < requestCount && readRequests[reqidx].m_readSize == 0) reqidx++;
                        if (reqidx >= requestCount) SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "AsyncFileReader::ReadBlocks: error reqidx(%d) >= requestCount(%d)\n", reqidx, requestCount);
                        else {                                                     
                            iocbs[i] = &(readRequests[reqidx].myiocb);   
                            reqidx++;
                        }
                    }

                    //SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "AsyncFileReader::ReadBlocks: iocp:%d totalToSubmit:%d\n", iocp, totalToSubmit);
                    while (totalDone < totalToSubmit) {
                        // Submit all I/Os
                        if (totalSubmitted < totalToSubmit) {
                            int s = syscall(__NR_io_submit, m_iocps[iocp], totalToSubmit - totalSubmitted, iocbs.data() + totalSubmitted);
                            if (s > 0) {
                                totalSubmitted += s;
                            } else {
                                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "AsyncFileReader::ReadBlocks: io_submit failed\n");
                                return batchTotalDone;
                            } 
                        }
                        int wait = totalSubmitted - totalDone;
                        auto d = syscall(__NR_io_getevents, m_iocps[iocp], wait, wait, events.data() + totalDone, &AIOTimeout);
                        if (d >= 0) {
                            totalDone += d;
                        }
                        else
                        {
                            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "AsyncFileReader::ReadBlocks: io_getevents failed\n");
                            return batchTotalDone;
                        }
                    }
                    batchTotalDone += totalDone;
                    auto t2 = std::chrono::high_resolution_clock::now();
                    if (std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1) > timeout) {
                        if (batchTotalDone < requestCount) {
                            SPTAGLIB_LOG(Helper::LogLevel::LL_Warning, "AsyncFileReader::ReadBlocks (batch[%d:%d]) : timeout, continue for next batch...\n", currSubIoStartId, currSubIoEndId);
                        }
                        //break;
                    }
                }
                //SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "AsyncFileReader::ReadBlocks: finish\n");
                return batchTotalDone;
            }

            virtual std::uint32_t BatchWriteFile(AsyncReadRequest* readRequests, std::uint32_t requestCount, const std::chrono::microseconds& timeout, int batchSize = -1)
            {
                if (requestCount <= 0) return 0;

                auto t1 = std::chrono::high_resolution_clock::now();
                if (batchSize < 0 || batchSize > requestCount) batchSize = requestCount;
        
                std::vector<struct iocb*> iocbs(batchSize);
                std::vector<struct io_event> events(batchSize);
                if (readRequests[0].m_status < 0)
                {
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "The iocp number is not enough! Please increase iothread number.\n");
                    return 0;
                }
                int iocp = readRequests[0].m_status % m_iocps.size();
                //struct timespec timeout_ts {0, 0};
                //while (syscall(__NR_io_getevents, m_iocps[iocp], batchSize, batchSize, events.data(), &timeout_ts) > 0);
        
 
                for (int i = 0; i < requestCount; i++) {
                    AsyncReadRequest* readRequest = readRequests + i;
                    struct iocb* myiocb = &(readRequest->myiocb);
                    memset(myiocb, 0, sizeof(struct iocb));
                    myiocb->aio_data = reinterpret_cast<uintptr_t>(&readRequest);
                    myiocb->aio_lio_opcode = IOCB_CMD_PWRITE;
                    myiocb->aio_fildes = m_fileHandle;
                    myiocb->aio_buf = (std::uint64_t)(readRequest->m_buffer);
                    //myiocb->aio_nbytes = readRequest->m_readSize;
                    myiocb->aio_nbytes = PageSize;
                    myiocb->aio_offset = static_cast<std::int64_t>(readRequest->m_offset);
                }

                uint32_t batchTotalDone = 0;
                for (int currSubIoStartId = 0; currSubIoStartId < requestCount; currSubIoStartId += batchSize) {
                    int currSubIoEndId = (currSubIoStartId + batchSize) > requestCount ? requestCount : currSubIoStartId + batchSize;
                    int totalToSubmit = currSubIoEndId - currSubIoStartId;
                    int totalSubmitted = 0, totalDone = 0;
                    for (int i = 0; i < totalToSubmit; i++) {
                        iocbs[i] = &(readRequests[currSubIoStartId + i].myiocb);
                    }

                    //SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "AsyncFileReader::WriteBlocks: iocp:%d totalToSubmit:%d\n", iocp, totalToSubmit);
                    while (totalDone < totalToSubmit) {
                        // Submit all I/Os
                        if (totalSubmitted < totalToSubmit) {
                            int s = syscall(__NR_io_submit, m_iocps[iocp], totalToSubmit - totalSubmitted, iocbs.data() + totalSubmitted);
                            if (s > 0) {
                                totalSubmitted += s;
                            } else {
                                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "AsyncFileReader::WriteBlocks: io_submit failed\n");
                                return batchTotalDone;
                            }
                        }
                        int wait = totalSubmitted - totalDone;
                        auto d = syscall(__NR_io_getevents, m_iocps[iocp], wait, wait, events.data() + totalDone, &AIOTimeout);
                        if (d >= 0) {
                            totalDone += d;
                        }
                        else
                        {
                            SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "AsyncFileReader::WriteBlocks: io_getevents failed\n");
                            return batchTotalDone;
                        }
                    }
                    batchTotalDone += totalDone;
                    auto t2 = std::chrono::high_resolution_clock::now();
                    if (std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1) > timeout) {
                        if (batchTotalDone < requestCount) {
                            SPTAGLIB_LOG(Helper::LogLevel::LL_Warning, "AsyncFileReader::WriteBlocks (batch[%d:%d]) : timeout, continue for next batch...\n", currSubIoStartId, currSubIoEndId);
                        }
                        //break;
                    }
                }
                //SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "AsyncFileReader::WriteBlocks: %d reqs finish\n", requestCount);
                return batchTotalDone;
            }

            virtual bool ReadFileAsync(AsyncReadRequest& readRequest)
            {
                struct iocb *myiocb = &(readRequest.myiocb);
                myiocb->aio_data = reinterpret_cast<uintptr_t>(&readRequest);
                myiocb->aio_lio_opcode = IOCB_CMD_PREAD;
                myiocb->aio_fildes = m_fileHandle;
                myiocb->aio_buf = (std::uint64_t)(readRequest.m_buffer);
                myiocb->aio_nbytes = readRequest.m_readSize;
                myiocb->aio_offset = static_cast<std::int64_t>(readRequest.m_offset);

                int iocp = (readRequest.m_status & 0xffff) % m_iocps.size();
                struct iocb* iocbs[1] = { myiocb };
                int curTry = 0, maxTry = 10;
                while (curTry < maxTry && syscall(__NR_io_submit, m_iocps[iocp], 1, iocbs) < 1) {
                    usleep(AIOTimeout.tv_nsec / 1000);
                    curTry++;
                }
                if (curTry == maxTry) return false;
                return true;
            }

            virtual std::uint64_t TellP() { return 0; }

            virtual void ShutDown()
            {
                if (m_shutdown) return;

                m_shutdown = true;
                for (int i = 0; i < m_iocps.size(); i++) syscall(__NR_io_destroy, m_iocps[i]);
                close(m_fileHandle);
        SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "AsyncFileReader: ShutDown!\n");
#ifndef BATCH_READ
                for (auto& th : m_fileIocpThreads)
                {
                    if (th.joinable())
                    {
                        th.join();
                    }
                }
#endif
            }

            aio_context_t& GetIOCP(int i) { return m_iocps[i % m_iocps.size()]; }

            // Number of native AIO contexts created by Open (one per I/O thread slot); GetIOCP(i)
            // wraps around this count.
            std::size_t GetIOCPCount() const
            {
                return m_iocps.size();
            }

            int GetFileHandler() { return m_fileHandle; }

        private:
#ifndef BATCH_READ
            void ListionIOCP(int i) {
                int b = 10;
                std::vector<struct io_event> events(b);
                while (!m_shutdown)
                {
                    int numEvents = syscall(__NR_io_getevents, m_iocps[i], b, b, events.data(), &AIOTimeout);

                    for (int r = 0; r < numEvents; r++) {
                        AsyncReadRequest* req = reinterpret_cast<AsyncReadRequest*>((events[r].data));
                        if (nullptr != req)
                        {
                            req->m_callback(true);
                        }
                    }
                }
            }

            std::vector<std::thread> m_fileIocpThreads;
#endif
            bool m_shutdown = true;

            int m_fileHandle;

            uint64_t m_currSize;

            std::vector<aio_context_t> m_iocps;

        };
        bool BatchReadFileAsync(std::vector<std::shared_ptr<Helper::DiskIO>>& handlers, AsyncReadRequest* readRequests, int num);
    }
}

#endif // _SPTAG_HELPER_ASYNCFILEREADER_H_
