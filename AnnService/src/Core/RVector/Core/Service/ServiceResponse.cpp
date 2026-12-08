// Service: joining the GPU and CPU branches into public responses.
#include "src/Core/RVector/Core/Service/ServiceImpl.h"

namespace SPTAG
{
namespace RVECTOR
{

// Settles one row: forwards a batch cancellation and claims its single response.
// Claiming is idempotent, so a row visited twice settles once.
void Service::Impl::RespondRow(ServiceBatch &batch, int rowIndex)
{
    auto &row = batch.rows[rowIndex];
    if (batch.canceled->load(std::memory_order_acquire))
        row.join.RequestCancel();

    // Count the row once; TryClaimResponse fails after the first claim.
    QueryResponseCompletion completion;
    if (!row.join.TryClaimResponse(completion))
        return;
    ++batch.respondedRows;
}

// Publishes the batch result once all rows responded (at most once, via publicDone).
// Returns true when this call published.
bool Service::Impl::PublishResponses(ServiceBatch &batch)
{
    if (batch.publicDone || batch.respondedRows != batch.rows.size())
        return false;

    ServiceResult result;
    result.results.resize(Multiply(batch.rows.size(), batch.settings.k));
    result.completions.reserve(batch.rows.size());
    for (std::size_t index = 0; index < batch.rows.size(); ++index)
    {
        auto &row = batch.rows[index];

        // All rows claimed, so Completion() is final.
        const QueryResponseCompletion &completion = row.join.Completion();
        result.completions.push_back(completion);

        // CpuDemand rows publish the CPU Top-K; others the GPU's.
        const bool cpuBranch = completion.outcome == QueryResponseOutcome::CpuDemand;
        const auto &branch = cpuBranch ? row.cpuResult.topK : row.gpuResults;

        if (completion.error != ErrorCode::Success)
            result.status = completion.error;

        // Fill [originalQuery,K] and pad absent ranks; a failed row exposes no partial results.
        int written = 0;
        for (std::size_t source = 0; completion.error == ErrorCode::Success &&
                                     source < branch.size() && written < batch.settings.k;
             ++source)
        {
            result.results[index * batch.settings.k + written++] = branch[source];
        }

        for (; written < batch.settings.k; ++written)
        {
            auto &value = result.results[index * batch.settings.k + written];
            value.VID = -1;
            value.Dist = MaxDist;
        }
    }

    // Publish once; child reclamation continues afterwards.
    if (result.status != ErrorCode::Success)
        ++failed;

    batch.promise.set_value(std::move(result));
    NotifySettled(batch);
    batch.publicDone = true;
    ++settled;
    return true;
}

// The row's immutable one-row query copy, built on first use; a delayed promotion candidate
// retains it instead of the caller's batch.
std::shared_ptr<const ServiceRowQuery> Service::Impl::RowQuery(ServiceBatch &batch, int rowIndex)
{
    auto &row = batch.rows[rowIndex];
    if (!row.rowQuery)
    {
        // Own one-row block, so the copy never keeps the batch's other rows alive.
        const QueryBlock &queries = *batch.queries;
        const std::size_t rowBytes = GpuVectorBytes(queries.valueType, queries.dimension);
        const std::size_t first = std::size_t(rowIndex) * rowBytes;

        auto query = std::make_shared<QueryBlock>();
        query->valueType = queries.valueType;
        query->dimension = queries.dimension;
        query->count = 1;
        query->values.assign(queries.values.begin() + first,
                             queries.values.begin() + first + rowBytes);

        auto rowQuery = std::make_shared<ServiceRowQuery>();
        rowQuery->settings = batch.settings;
        rowQuery->query = std::move(query);
        row.rowQuery = std::move(rowQuery);
    }

    return row.rowQuery;
}

} // namespace RVECTOR
} // namespace SPTAG
