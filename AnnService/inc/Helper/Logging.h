// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifndef _SPTAG_HELPER_LOGGING_H_
#define _SPTAG_HELPER_LOGGING_H_

#include <stdarg.h>
#include <string.h>
#include <stdio.h>
#include <fstream>
#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace SPTAG
{
    namespace Helper
    {
        enum class LogLevel
        {
            LL_Debug = 0,
            LL_Info,
            LL_Status,
            LL_Warning,
            LL_Error,
            LL_Assert,
            LL_Count,
            LL_Empty
        };

        class Logger 
        {
        public:
            virtual void Logging(const char* title, LogLevel level, const char* file, int line, const char* func, const char* format, ...) = 0;
        };

        class LoggerHolder
        {
        // The C++20 path uses `std::atomic<std::shared_ptr<Logger>>`, which the
        // libc++ shipped with ClickHouse rejects (it requires the value type to
        // be trivially copyable). The pre-C++20 path with `std::atomic_load` /
        // `std::atomic_store` works under both standards, so force it
        // unconditionally — same workaround SPTAG-cmake uses for `_sptag` via
        // `-std=c++17`, but applied at the header so consumers compiled at
        // higher standards (e.g. ClickHouse's `dbms` at C++23) are unaffected.
#if 0
        private:
            std::atomic<std::shared_ptr<Logger>> m_logger;
        public:
            LoggerHolder(std::shared_ptr<Logger> logger) : m_logger(logger) {}

            void SetLogger(std::shared_ptr<Logger> p_logger)
            {
                m_logger = p_logger;
            }

            std::shared_ptr<Logger> GetLogger()
            {
                return m_logger;
            }
#else
        private:
            std::shared_ptr<Logger> m_logger;
        public:
            LoggerHolder(std::shared_ptr<Logger> logger) : m_logger(logger) {}

            void SetLogger(std::shared_ptr<Logger> p_logger)
            {
                std::atomic_store(&m_logger, p_logger);
            }

            std::shared_ptr<Logger> GetLogger()
            {
                return std::atomic_load(&m_logger);
            }
#endif
        };


        class SimpleLogger : public Logger {
        public:
            SimpleLogger(LogLevel level) : m_level(level) {}

            virtual void Logging(const char* title, LogLevel level, const char* file, int line, const char* func, const char* format, ...)
            {
                if (level < m_level) return;

                if (level != LogLevel::LL_Empty) printf("[%d] ", (int)level);

                va_list args;
                va_start(args, format);
                
                vprintf(format, args);
                fflush(stdout);

                va_end(args);
            }
        private:
            LogLevel m_level;
        };

        class FileLogger : public Logger {
        public:
            FileLogger(LogLevel level, const char* file) : m_level(level)
            {
                m_handle.reset(new std::fstream(file, std::ios::out));
            }

            ~FileLogger()
            {
                if (m_handle != nullptr) m_handle->close();
            }

            virtual void Logging(const char* title, LogLevel level, const char* file, int line, const char* func, const char* format, ...)
            {
                if (level < m_level || m_handle == nullptr || !m_handle->is_open()) return;

                va_list args;
                va_start(args, format);
                // Second argument list for a long message: the first vsnprintf pass consumes
                // `args`.
                va_list retry;
                va_copy(retry, args);

                // Format into the stack buffer when the message fits; vsnprintf never writes past
                // it. A longer message (the QueryCache stage summary exceeds 1 KiB with stage
                // timing on) is formatted again into a heap buffer of its exact size.
                char buffer[1024];
                int ret = vsnprintf(buffer, sizeof(buffer), format, args);
                if (ret > 0 && static_cast<size_t>(ret) < sizeof(buffer))
                {
                    m_handle->write(buffer, ret);
                }
                else if (ret > 0)
                {
                    std::vector<char> large(static_cast<size_t>(ret) + 1);
                    vsnprintf(large.data(), large.size(), format, retry);
                    m_handle->write(large.data(), ret);
                }
                else
                {
                    std::string msg("Buffer size is not enough!\n");
                    m_handle->write(msg.c_str(), msg.size());
                }

                m_handle->flush();
                va_end(retry);
                va_end(args);
            }
        private:
            LogLevel m_level;
            std::unique_ptr<std::fstream> m_handle;
        };
    } // namespace Helper
} // namespace SPTAG

#endif // _SPTAG_HELPER_LOGGING_H_
