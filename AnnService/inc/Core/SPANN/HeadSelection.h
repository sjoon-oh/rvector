// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
// Head-selection threshold search: for each select threshold, binary-searches a split threshold so
// that the number of selected head vectors is as close as possible to ratio * vectorCount. It
// reproduces the original sequential selector's trial sequence and tie rules, but computes the
// tree walk once per select threshold and runs select thresholds in parallel (OpenMP).
#pragma once

#include <algorithm>
#include <cmath>
#include <exception>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include <omp.h>

namespace SPTAG
{
namespace SPANN
{
namespace HeadSelection
{

// Inputs of the search: vector count, target head ratio, upper bounds of the two thresholds and
// the split factor (the lower bound for the split search).
struct Parameters
{
    int vectorCount;
    double ratio;
    int selectThreshold;
    int splitThreshold;
    int splitFactor;
};

// One evaluated (select, split) pair: the number of head vectors it selects and diff, the
// selection fraction minus the target ratio (positive = too many).
struct Trial
{
    int selectThreshold;
    int splitThreshold;
    size_t count;
    double diff;
};

// Search outcome: the best thresholds, every trial in evaluation order, the number of tree passes
// and the OpenMP worker count actually used. Starts as the input thresholds (unchanged when the
// search is skipped).
struct SearchResult
{
    int selectThreshold;
    int splitThreshold;
    std::vector<Trial> trials;
    size_t treePasses = 0;
    int workers = 1;
};

// Appends the node ids of the subtree rooted at nodeID in postorder (children before parent).
// Tree needs operator[] and size(), with nodes carrying childStart, childEnd and centerid.
// Negative childStart represents a duplicate group. The original selector treats
// it as a leaf, even though more vector IDs follow it in the serialized tree.
template <typename Tree> void AppendPostorder(const Tree &tree, int nodeID, std::vector<int> &order)
{
    const auto &node = tree[nodeID];
    if (node.childStart >= 0)
    {
        for (int child = node.childStart; child < node.childEnd; ++child)
        {
            AppendPostorder(tree, child, order);
        }
    }
    // Append after descendants so residual counts are already available when this node is
    // evaluated.
    order.push_back(nodeID);
}

// Per-worker scratch buffers reused across select thresholds (never shared between threads).
// residual[node] is the number of unselected vectors the node passes up to its parent.
struct Workspace
{
    std::vector<int> residual;
    std::vector<int> baseIDs;
    std::vector<std::pair<int, int>> extraIDs;
    std::vector<std::pair<int, int>> children;
    std::vector<int> activations;
};

// The residual returned by the original recursion depends only on select, not
// on split. For an extra ID, the largest residual that emits it is sufficient:
// that ID is present exactly when maximumActivation > split. This also preserves
// deduplication across different nodes and overlap with the base selection.
// Single bottom-up pass for one select threshold. Fills workspace.baseIDs (sorted unique center ids
// selected regardless of split) and workspace.activations (sorted thresholds; an extra center
// is selected for a split value strictly below its activation). Walks nodes in the given postorder.
template <typename Tree>
void PrepareCounts(const Tree &tree, const std::vector<int> &order, int select, int splitFactor, Workspace &workspace)
{
    auto &base = workspace.baseIDs;
    auto &extra = workspace.extraIDs;
    base.clear();
    extra.clear();

    // Phase 1: walk nodes bottom-up, computing residuals and recording base and candidate extra
    // centers.
    // Compute one residual pass for this select threshold. Changing split later only
    // changes which recorded extra centers activate, so repeated full tree walks are unnecessary.
    for (int nodeID : order)
    {
        const auto &node = tree[nodeID];
        int size = 1;
        if (node.childStart >= 0)
        {
            for (int child = node.childStart; child < node.childEnd; ++child)
            {
                size += workspace.residual[child];
            }
        }
        // A selected subtree contributes zero residual upward; an unselected one contributes
        // its full remaining size, exactly matching the original recursive selector.
        workspace.residual[nodeID] = size >= select ? 0 : size;
        if (size < select)
        {
            continue;
        }
        if (node.centerid < tree[0].centerid)
        {
            base.push_back(node.centerid);
        }
        // Every split tested by the original binary search is >= splitFactor+1.
        if (size <= static_cast<long long>(splitFactor) + 1)
        {
            continue;
        }
        auto &children = workspace.children;
        children.clear();
        if (node.childStart >= 0)
        {
            for (int child = node.childStart; child < node.childEnd; ++child)
            {
                if (workspace.residual[child] > 0)
                {
                    children.emplace_back(child, workspace.residual[child]);
                }
            }
        }
        // Keep the original input order, comparator and std::sort tie behavior.
        std::sort(children.begin(), children.end(), [](const auto &a, const auto &b) { return a.second > b.second; });
        // Preserve the original rounding expression and child order. These determine which
        // representatives activate when multiple children have equal residual sizes.
        size_t count = static_cast<size_t>(std::ceil(size * 1.0 / splitFactor) + 0.5);
        for (size_t i = 0; i < count && i < children.size(); ++i)
        {
            extra.emplace_back(tree[children[i].first].centerid, size);
        }
    }

    // Phase 2: dedupe the base centers and sort the extra candidates by center id.
    std::sort(base.begin(), base.end());
    base.erase(std::unique(base.begin(), base.end()), base.end());
    std::sort(extra.begin(), extra.end());
    auto &activations = workspace.activations;
    activations.clear();
    size_t basePosition = 0;

    // Phase 3: reduce the extra candidates to one activation threshold per center that is not
    // already a base center.
    // Collapse repeated extra center IDs to their largest activation threshold. A center
    // already in base contributes no extra count for any split.
    for (size_t i = 0; i < extra.size();)
    {
        int id = extra[i].first;
        int maximum = extra[i].second;
        size_t next = i + 1;
        while (next < extra.size() && extra[next].first == id)
        {
            maximum = std::max(maximum, extra[next].second);
            ++next;
        }
        // Both ID arrays are sorted, so a monotone cursor checks overlap without restarting
        // a scan of all base centers for every extra ID.
        while (basePosition < base.size() && base[basePosition] < id)
        {
            ++basePosition;
        }
        if (basePosition == base.size() || base[basePosition] != id)
        {
            activations.push_back(maximum);
        }
        i = next;
    }
    std::sort(activations.begin(), activations.end());
}

// Runs the search over all select thresholds in [2, selectThreshold] using up to `threads` workers
// and returns the trials plus the best (select, split) pair. Throws std::invalid_argument for
// non-positive vectorCount, splitFactor or threads. Returns the inputs unchanged when the target
// ratio selects every vector or the threshold ranges are degenerate.
template <typename Tree> SearchResult Search(const Tree &tree, const Parameters &parameters, int threads)
{
    if (parameters.vectorCount < 1 || parameters.splitFactor < 1 || threads < 1)
    {
        throw std::invalid_argument("Invalid head selection parameters");
    }
    SearchResult result{parameters.selectThreshold, parameters.splitThreshold, {}};
    // Nothing to search when the target ratio selects every vector or the threshold ranges are degenerate.
    if (static_cast<int>(std::round(parameters.ratio * parameters.vectorCount)) >= parameters.vectorCount ||
        parameters.selectThreshold < 2 || parameters.splitFactor >= parameters.splitThreshold - 1)
    {
        return result;
    }

    // Prepare: postorder of the tree and per-select result slots (index = select threshold).
    std::vector<int> order;
    AppendPostorder(tree, 0, order);
    std::vector<std::vector<Trial>> trials(parameters.selectThreshold + 1);
    std::vector<std::exception_ptr> errors(parameters.selectThreshold + 1);
    const int workers = std::min(threads, parameters.selectThreshold - 1);

// Phase 1 (parallel): one binary-search trial sequence per select threshold, dynamically scheduled.
// Private reusable buffers prevent shared mutation. Join before reducing
// results: a completion-order reduction would change the original tie rule.
#pragma omp parallel num_threads(workers)
    {
        // Each OpenMP worker owns reusable residual and selection buffers. Trial/output
        // slots are indexed by select threshold, so workers never mutate another trial's slot.
        Workspace workspace;
        std::exception_ptr allocationError;
        try
        {
            workspace.residual.resize(tree.size());
        }
        catch (...)
        {
            allocationError = std::current_exception();
        }
#pragma omp single
        result.workers = omp_get_num_threads();
#pragma omp for schedule(dynamic, 1)
        for (int select = 2; select <= parameters.selectThreshold; ++select)
        {
            try
            {
                if (allocationError)
                {
                    std::rethrow_exception(allocationError);
                }
                PrepareCounts(tree, order, select, parameters.splitFactor, workspace);
                // The activations are final after PrepareCounts, so bind them once for all trials.
                const auto &activations = workspace.activations;
                int left = parameters.splitFactor;
                int right = parameters.splitThreshold;
                // Run the same binary-search trial sequence as the original algorithm. upper_bound
                // counts only activations strictly greater than split, matching its selection
                // condition.
                while (left < right - 1)
                {
                    int split = (left + right) / 2;
                    size_t count =
                        workspace.baseIDs.size() +
                        (activations.end() - std::upper_bound(activations.begin(), activations.end(), split));
                    double diff = static_cast<double>(count) / parameters.vectorCount - parameters.ratio;
                    trials[select].push_back({select, split, count, diff});
                    if (diff > 0)
                    {
                        left = split;
                    }
                    else
                    {
                        right = split;
                    }
                }
            }
            catch (...)
            {
                // Exceptions cannot escape the OpenMP region safely. Save them per trial and
                // rethrow after the join, when all worker-owned buffers have finished being used.
                errors[select] = std::current_exception();
            }
        }
    }

    // Phase 2 (sequential, after the join): pick the trial closest to the target ratio.
    // Reduce in original select/trial order after joining. Strict improvement keeps the
    // first equal-error trial, independent of parallel completion order.
    double minimum = 100;
    for (int select = 2; select <= parameters.selectThreshold; ++select)
    {
        if (errors[select])
        {
            std::rethrow_exception(errors[select]);
        }
        ++result.treePasses;
        for (const Trial &trial : trials[select])
        {
            if (minimum > std::fabs(trial.diff))
            {
                minimum = std::fabs(trial.diff);
                result.selectThreshold = trial.selectThreshold;
                result.splitThreshold = trial.splitThreshold;
            }
            result.trials.push_back(trial);
        }
    }
    return result;
}

} // namespace HeadSelection
} // namespace SPANN
} // namespace SPTAG
