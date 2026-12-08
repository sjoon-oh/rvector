// Typed dispatch on a runtime VectorValueType.

#ifndef _SPTAG_RVECTOR_VALUETYPEDISPATCH_H_
#define _SPTAG_RVECTOR_VALUETYPEDISPATCH_H_

#include "inc/Core/Common.h"

#include <stdexcept>
#include <string>

namespace SPTAG
{
namespace RVECTOR
{

template <typename... Values, typename Fn>
void DispatchValueType(VectorValueType valueType, const char *owner, Fn &&fn)
{
    // Fold over the listed types: the first match calls fn and stops the evaluation.
    const bool matched =
        ((GetEnumValueType<Values>() == valueType ? (fn(Values{}), true) : false) || ...);
    if (!matched)
        throw std::invalid_argument(std::string(owner) + ": unsupported value type");
}

} // namespace RVECTOR
} // namespace SPTAG

#endif // _SPTAG_RVECTOR_VALUETYPEDISPATCH_H_
