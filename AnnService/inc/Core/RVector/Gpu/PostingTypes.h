// Types shared by the QueryCache service and its GPU backend, and the GPU numeric contract.

#ifndef _SPTAG_RVECTOR_GPUPOSTING_H_
#define _SPTAG_RVECTOR_GPUPOSTING_H_

#include "inc/Core/Common.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace SPTAG
{
namespace RVECTOR
{

// Query vectors of one request: `count` contiguous row-major rows of `dimension` values in the
// original dtype. Shared by the batch, its GPU group and row owners, so copied once per request.
struct QueryBlock
{
    VectorValueType valueType = VectorValueType::Undefined;
    int dimension = 0;
    int count = 0;
    std::vector<unsigned char> values;
};

struct GpuPostingResult
{
    int vectorID = -1;
    float distance = MaxDist;
};

static_assert(sizeof(GpuPostingResult) == 8, "GPU Posting result must be eight bytes");
static_assert(std::is_trivially_copyable<GpuPostingResult>::value,
              "GPU Posting result must be a plain transferable record");

enum class GpuSubmitStatus
{
    Accepted,
    Busy,
    InvalidInput,
    RuntimeFailure
};

// Result of Poll: nothing in flight, work pending, a completion ready, or failure.
enum class GpuPollStatus
{
    Idle,
    Pending,
    Ready,
    RuntimeFailure
};

// Largest GPU query dimension (HeadMatrixMaxDimension: one FP32 row in 48 KiB shared memory).
constexpr int GpuMaxQueryDimension = 12288;

// Relative CPU/GPU FP32 score tolerance when scores are not bit-identical (different sum order).
constexpr float GpuInexactScoreTolerance = 1e-4f;

struct GpuNumericContract
{
    bool supported = false;

    bool exactScores = false;
    float scoreTolerance = 0.0f;
};

inline std::size_t GpuVectorBytes(VectorValueType valueType, int dimension)
{
    return std::size_t(dimension) * GetValueTypeSize(valueType);
}

GpuNumericContract MakeGpuNumericContract(VectorValueType valueType, int dimension);

bool GpuMetricSupported(DistCalcMethod metric);

inline bool GpuDotMetric(DistCalcMethod metric)
{
    return metric == DistCalcMethod::Cosine || metric == DistCalcMethod::InnerProduct;
}

float GpuDotBaseSquare(VectorValueType valueType);

} // namespace RVECTOR
} // namespace SPTAG

#endif // _SPTAG_RVECTOR_GPUPOSTING_H_
