// Resumable CPU ChildTasks of the service: the row job and the Demand Push preparation job.
// Members of Service::Impl (they hold `Impl &`); included by ServiceCpu.cpp and ServiceDemand.cpp.
#pragma once

#include "inc/Core/RVector/Pipeline/ChildTask.h"
#include "src/Core/RVector/Core/Service/ServiceImpl.h"

namespace SPTAG
{
namespace RVECTOR
{

// One row's CPU phase: Start() prepares the posting search and evaluation child, Finish()
// validates its Top-K, OnEnd() hands the row to the dispatcher exactly once. Failure or cancel
// fails the row after the child has drained; the job owns its ServiceBatch until then.
class Service::Impl::RowJob final : public ChildTask
{
  public:
    Impl &service;
    ServiceCpuJob::Row work;

    // Row status captured by OnEnd() at hand-off; afterwards the dispatcher owns the row and
    // FinishCpu may rewrite cpuStatus, so Status() reports this copy.
    ErrorCode finalStatus = ErrorCode::Fail;

    RowJob(Impl &owner, ServiceCpuJob::Row job) : service(owner), work(std::move(job))
    {
    }

    // Before the end the running worker is the only writer of the row's CPU status.
    ErrorCode Status() const noexcept override
    {
        return Ended() ? finalStatus : JobRow().cpuStatus;
    }

  protected:
    std::unique_ptr<CpuSearchTask> Start() override;
    void Finish() override;
    void OnEnd(ChildTaskEnd end) noexcept override;

    // A cancelled batch cancels the job at its next step.
    bool StopRequested() const noexcept override
    {
        return work.batch->canceled->load(std::memory_order_acquire);
    }

    void OnError(const char *what) noexcept override;

    // A cancelled or failed job fails its row.
    void OnCancel() noexcept override
    {
        JobRow().cpuStatus = ErrorCode::Fail;
    }

    const char *ChildFailure() const noexcept override
    {
        return "CPU pipeline evaluation failed";
    }

  private:
    ServiceRow &JobRow() const noexcept
    {
        return work.batch->rows[std::size_t(work.rowIndex)];
    }
};

// One Demand Push preparation: the native child reads and decodes the ticket's wanted postings
// (no scoring); OnEnd() publishes Ready, Stopped or Failed exactly once, after the child drained.
// The job holds the ticket until the end.
class Service::Impl::DemandPreparationJob final : public ChildTask
{
  public:
    Impl &service;
    ServiceCpuJob::Demand work;

    DemandPreparationJob(Impl &owner, ServiceCpuJob::Demand job);

  protected:
    std::unique_ptr<CpuSearchTask> Start() override;
    
    // A successful native child is the whole preparation.
    void Finish() override
    {
    }

    void OnEnd(ChildTaskEnd end) noexcept override;

    // A stopping service stops the preparation at its next step.
    bool StopRequested() const noexcept override
    {
        return service.stopRequested.load(std::memory_order_acquire);
    }
};

} // namespace RVECTOR
} // namespace SPTAG
