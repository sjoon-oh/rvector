#pragma once

#include "inc/Core/RVector/Pipeline/CpuSearchPipeline.h"

#include <exception>
#include <memory>
#include <stdexcept>

namespace SPTAG::RVECTOR
{

// How a ChildTask ended: post-work ran, cancelled, or a step or the child failed.
enum class ChildTaskEnd
{
    Succeeded,
    Canceled,
    Failed
};

// Runs Start() -> child -> Finish(), one step per Advance(): the first call runs Start() and the
// child's first step, later calls step the child once each, a Done child is checked (failure fails
// the task) and released, and the last call runs Finish() (with Start() when there is no child).
// A cancel or a step exception cancels the child and keeps stepping it until Done (its async I/O
// may borrow this task's storage); only then does OnEnd run, exactly once and last.
class ChildTask : public CpuSearchTask
{
  public:
    bool Advance() noexcept final
    {
        if (done_)
            return false;

        try
        {
            // An external stop becomes a cancel.
            if (!canceled_ && StopRequested())
                Cancel();
            if (!canceled_)
                return Step();
        }
        catch (const std::exception &error)
        {
            OnError(error.what());
            Fail();
        }
        catch (...)
        {
            OnError(nullptr);
            Fail();
        }

        // Cancel/failure path: drain the child before ending.
        if (child_ && child_->State() != CpuSearchState::Done)
            return child_->Advance();

        End(failed_ ? ChildTaskEnd::Failed : ChildTaskEnd::Canceled);
        return true;
    }

    // Fails the task and cancels the child; it must still be advanced until Done.
    void Cancel() noexcept final
    {
        if (done_ || canceled_)
            return;

        canceled_ = true;
        status_ = ErrorCode::Fail;

        OnCancel();
        if (child_)
            child_->Cancel();
    }

    // Done once ended; Score when the child is Done or gone; else the child's state or Submitting.
    CpuSearchState State() const noexcept override
    {
        if (done_)
            return CpuSearchState::Done;
        if (!child_)
            return started_ ? CpuSearchState::Score : CpuSearchState::Submitting;

        const CpuSearchState childState = child_->State();
        return childState == CpuSearchState::Done ? CpuSearchState::Score : childState;
    }

    // Success until a cancel or failure.
    ErrorCode Status() const noexcept override
    {
        return status_;
    }

  protected:
    // Pre-work; returns the child to drive (null: none).
    virtual std::unique_ptr<CpuSearchTask> Start() = 0;

    virtual void Finish() = 0;

    virtual void OnEnd(ChildTaskEnd) noexcept
    {
    }

    virtual bool StopRequested() const noexcept
    {
        return false;
    }

    virtual void OnError(const char *) noexcept
    {
    }

    virtual const char *ChildFailure() const noexcept
    {
        return "child task failed";
    }

    virtual void OnCancel() noexcept
    {
    }

    bool Ended() const noexcept
    {
        return done_;
    }

  private:
    // One normal step; throws on any failure.
    bool Step()
    {
        if (!started_)
        {
            child_ = Start();
            started_ = true;
        }

        if (child_)
        {
            const bool progress = child_->Advance();
            if (child_->State() != CpuSearchState::Done)
                return progress;
            if (child_->Status() != ErrorCode::Success)
                throw std::runtime_error(ChildFailure());

            // Child drained; post-work runs at the next step.
            child_.reset();
            return true;
        }

        Finish();
        End(ChildTaskEnd::Succeeded);
        
        return true;
    }

    // Records a failed step and cancels; Advance then drains the child.
    void Fail() noexcept
    {
        failed_ = true;
        Cancel();
        status_ = ErrorCode::Fail;
    }

    // Releases the child (Done or never started) and reports the end once.
    void End(ChildTaskEnd end) noexcept
    {
        child_.reset();
        done_ = true;
        OnEnd(end);
    }

    // Null before Start, after the child finished, or without a child.
    std::unique_ptr<CpuSearchTask> child_;
    ErrorCode status_ = ErrorCode::Success;
    
    bool started_ = false;
    bool canceled_ = false;
    bool failed_ = false;
    bool done_ = false;
};

} // namespace SPTAG::RVECTOR
