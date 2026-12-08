// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifndef _SPTAG_HELPER_THREADPOOL_H_
#define _SPTAG_HELPER_THREADPOOL_H_

#include <atomic>
#include <queue>
#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <string>

#include "inc/Helper/ThreadName.h"

namespace SPTAG
{
    namespace Helper
    {
        class ThreadPool
        {
        public:
            class Abort : public IAbortOperation
            {
            private:
                bool m_stopped;

            public:
                Abort(bool p_status = true) { m_stopped = p_status; }
                ~Abort() {}
                virtual bool ShouldAbort() { return m_stopped; }
                void SetAbort(bool p_status) { m_stopped = p_status; }
            };

            class Job
            {
            public:
                virtual ~Job() {}
                virtual void exec(IAbortOperation* p_abort) = 0;

                virtual void exec(void* p_workspace, IAbortOperation* p_abort) = 0;
            };

            ThreadPool() {}

            ~ThreadPool() 
            {
                m_abort.SetAbort(true);
                m_cond.notify_all();
                for (auto&& t : m_threads) t.join();
                m_threads.clear();
            }

            // `name` (optional) is the thread-name prefix: pool thread i shows up as "<name>-NN"
            // (NN = i, two digits) in ps/top/pidstat; Linux keeps at most 15 characters (see
            // ThreadName.h). A null name leaves the threads with the name they inherit.
            void init(int numberOfThreads = 1, const char *name = nullptr)
            {
                // Copied so that the threads never depend on the caller's string lifetime.
                const std::string threadNamePrefix = (name != nullptr) ? name : "";
                m_abort.SetAbort(false);
                for (int i = 0; i < numberOfThreads; i++)
                {
                    m_threads.emplace_back([this, threadNamePrefix, i] {
                        // Display label only, set once before the first job runs.
                        SetCurrentThreadName(threadNamePrefix.c_str(), i);
                        Job *j;
                        while (get(j))
                        {
                            try
                            {
                                j->exec(&m_abort);
                            }
                            catch (std::exception &e)
                            {
                                SPTAGLIB_LOG(Helper::LogLevel::LL_Error, "ThreadPool: exception in %s %s\n",
                                             typeid(*j).name(), e.what());
                            }
                            delete j;
                            currentJobs--;
                        }   
                    });
                }
            }

            void add(Job* j)
            {
                {
                    std::lock_guard<std::mutex> lock(m_lock);
                    m_jobs.push(j);
                }
                m_cond.notify_one();
            }

            bool get(Job*& j)
            {
                std::unique_lock<std::mutex> lock(m_lock);
                while (m_jobs.empty() && !m_abort.ShouldAbort()) m_cond.wait(lock);
                if (!m_abort.ShouldAbort()) {
                    j = m_jobs.front();
                    currentJobs++;
                    m_jobs.pop();
                    return true;
                }
                return false;
            }

            size_t jobsize()
            {
                std::lock_guard<std::mutex> lock(m_lock);
                return m_jobs.size();
            }

            inline uint32_t runningJobs() { return currentJobs; }

            inline bool allClear() {
                size_t totaljobs = jobsize();
                if (totaljobs % 10000 == 0)
                    SPTAGLIB_LOG(Helper::LogLevel::LL_Info, "jobsize: %zu\n", totaljobs);
                return currentJobs == 0 && totaljobs == 0; 
            }

        protected:
            std::atomic_uint32_t currentJobs{ 0 };
            std::queue<Job*> m_jobs;
            Abort m_abort;
            std::mutex m_lock;
            std::condition_variable m_cond;
            std::vector<std::thread> m_threads;
        };
    }
}

#endif // _SPTAG_HELPER_THREADPOOL_H_