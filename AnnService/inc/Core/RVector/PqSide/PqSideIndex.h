// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Host-memory PQ side index of a FILEIO SPANN index.
//
// Holds the PQ codebook, the VID-indexed code table and the per-posting member lists exactly as
// pqsidebuilder wrote them. 
#ifndef _SPTAG_RVECTOR_PQSIDEINDEX_H_
#define _SPTAG_RVECTOR_PQSIDEINDEX_H_

#include "inc/Core/Common.h"
#include "inc/Core/RVector/PqSide/PqSideFiles.h"
#include "inc/Core/RVector/PqSide/PqSideFormat.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace SPTAG
{
namespace RVECTOR
{
namespace PqSide
{

class PqSideIndex
{
  public:
    struct Expectations
    {
        std::string directory;
        std::uint32_t subspaces = 0;
        std::uint32_t dimension = 0;
        VectorValueType valueType = VectorValueType::Undefined;
        std::uint64_t vectorCount = 0;              // VIDs of the index
        std::vector<std::int32_t> postingRowCounts;
        FileIoIndexFiles indexFiles;
    };

    static ErrorCode Load(const Expectations &expect, std::unique_ptr<PqSideIndex> &out, std::string &error);

    std::uint32_t Subspaces() const noexcept
    {
        return m_header.subspaces;
    }

    // Host bytes of the code table and of the member lists (offsets + VIDs).
    std::uint64_t CodeBytes() const noexcept
    {
        return m_codes.size();
    }

    std::uint64_t ListBytes() const noexcept
    {
        return m_lists.offsets.size() * sizeof(std::uint64_t) + m_lists.vids.size() * sizeof(std::int32_t);
    }

    std::uint64_t VectorCount() const noexcept
    {
        return m_header.vectorCount;
    }

    std::uint64_t PostingCount() const noexcept
    {
        return m_header.postingCount;
    }

    std::uint64_t TotalRows() const noexcept
    {
        return m_header.totalRows;
    }

    std::uint32_t Dimension() const noexcept
    {
        return m_header.dimension;
    }

    std::uint32_t SubDimension() const noexcept
    {
        return m_subDimension;
    }

    VectorValueType ValueType() const noexcept
    {
        return m_valueType;
    }

    // Code table: VectorCount() * Subspaces() bytes in VID order.
    const std::vector<std::uint8_t> &CodeTable() const noexcept
    {
        return m_codes;
    }

    const std::vector<std::uint64_t> &ListOffsets() const noexcept
    {
        return m_lists.offsets;
    }

    const std::vector<std::int32_t> &ListVids() const noexcept
    {
        return m_lists.vids;
    }

    // Float codebook, [subspace][coordinate][centroid] (Subspaces() * SubDimension() * 256 values).
    const std::vector<float> &CodebookByCoordinate() const noexcept
    {
        return m_codebookByCoordinate;
    }

    std::string Diagnostics() const;

  private:
    PqSideIndex() = default;

    SideFileHeader m_header{};
    std::vector<std::uint8_t> m_codes; // header vectorCount * Subspaces() bytes

    // The codebook as floats, [subspace][coordinate][centroid] (Subspaces() * m_subDimension * 256
    // values), unpacked once by Load. The 256 centroid values of one coordinate are contiguous: the
    // GPU copy keeps this layout, so the selection kernel's threads read neighbouring centroids of
    // one coordinate from neighbouring addresses. m_valueType is the value type of the index
    // vectors.
    std::vector<float> m_codebookByCoordinate;
    std::uint32_t m_subDimension = 0;
    VectorValueType m_valueType = VectorValueType::Undefined;

    MemberLists m_lists; 
    double m_loadMilliseconds = 0;
};

} // namespace PqSide
} // namespace RVECTOR
} // namespace SPTAG

#endif // _SPTAG_RVECTOR_PQSIDEINDEX_H_
