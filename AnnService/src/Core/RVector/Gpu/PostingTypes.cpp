// Host-side numeric contract of the GPU path: supported value types and dimensions, exact scores.

#include "inc/Core/RVector/Gpu/PostingTypes.h"
#include "inc/Core/RVector/HeadMatrix/HeadMatrixRouter.h"

namespace SPTAG
{
namespace RVECTOR
{

static_assert(GpuMaxQueryDimension == HeadMatrixMaxDimension,
              "the GPU path serves exactly the dimensions the head-matrix router serves");

// uint8, int8 and float up to the router's dimension limit. Scores are exact only for byte
// vectors whose squared-distance sums stay <= 2^24; others agree within GpuInexactScoreTolerance.
GpuNumericContract MakeGpuNumericContract(VectorValueType valueType, int dimension)
{
    GpuNumericContract contract;
    const bool byteType = valueType == VectorValueType::UInt8 || valueType == VectorValueType::Int8;
    const bool servedType = byteType || valueType == VectorValueType::Float;
    contract.supported = servedType && dimension > 0 && dimension <= GpuMaxQueryDimension;

    // Max squared byte difference 255^2; a sum <= 2^24 converts to FP32 exactly in any order.
    contract.exactScores =
        byteType && dimension > 0 && static_cast<std::uint64_t>(dimension) * 65025 <= (1u << 24);
    contract.scoreTolerance = contract.exactScores ? 0.0f : GpuInexactScoreTolerance;
    return contract;
}

bool GpuMetricSupported(DistCalcMethod metric)
{
    return metric == DistCalcMethod::L2 || GpuDotMetric(metric);
}

float GpuDotBaseSquare(VectorValueType valueType)
{
    // SPTAG scales integer vectors to the type's maximum (the base) and floats to 1.
    switch (valueType)
    {
    case VectorValueType::UInt8:
        return 255.0f * 255.0f;
    case VectorValueType::Int8:
        return 127.0f * 127.0f;
    default:
        return 1.0f;
    }
}

} // namespace RVECTOR
} // namespace SPTAG
