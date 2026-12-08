// Host-side support check of the GPU head matrix router, callable before any CUDA code runs.
#include "inc/Core/RVector/HeadMatrix/HeadMatrixRouter.h"

namespace SPTAG
{
namespace RVECTOR
{

bool HeadMatrixRouterSupports(VectorValueType valueType, int dimension)
{
    // Stage 2 keeps one query row in shared memory as 4-byte values (48 KiB static limit).
    if (dimension <= 0 || dimension > HeadMatrixMaxDimension)
        return false;

    // Byte types accumulate squared differences in int32: dimension * 255^2 must stay below 2^31.
    if (valueType == VectorValueType::UInt8 || valueType == VectorValueType::Int8)
        return std::int64_t(dimension) * 65025 < (std::int64_t(1) << 31);

    // Float accumulates in fp32 within the same dimension limit.
    return valueType == VectorValueType::Float;
}

} // namespace RVECTOR
} // namespace SPTAG
