// ServiceRowQuery: the Service's owned copy of one query row and its search settings.
#pragma once

#include "inc/Core/RVector/Core/SearchSettings.h"
#include "inc/Core/RVector/Gpu/PostingTypes.h"

#include <memory>

namespace SPTAG
{
namespace RVECTOR
{

// Lets promotion and Demand Push read the row after its batch retired, borrowing nothing.
struct ServiceRowQuery
{
    // Settings of the source request.
    SearchSettings settings;
    
    // One-row block (count == 1) with the row's own query copy; the CPU side reads it as row 0.
    std::shared_ptr<const QueryBlock> query;
};

} // namespace RVECTOR
} // namespace SPTAG
