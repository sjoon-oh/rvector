// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Loading and checking of the PQ side files.
#include "inc/Core/RVector/PqSide/PqSideIndex.h"

#include "inc/Core/Common/IQuantizer.h"
#include "inc/Core/VectorIndex.h"
#include "inc/Helper/DiskIO.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace SPTAG
{
namespace RVECTOR
{
namespace PqSide
{
namespace
{
// Codebook rows and GPU ADC table rows both hold 256 centroids.
static_assert(kCentroidsPerSubspace == 256, "the codebook layout assumes 256 centroids");

// Memory kept free beyond the side files during the load.
constexpr std::uint64_t kMemoryMarginBytes = 1ULL << 30;

// ToFloats copies `count` values of `type` to floats (exactly); false for an unsupported type.
template <typename Value> void CopyAsFloats(const void *values, std::size_t count, float *out)
{
    const auto *typed = static_cast<const Value *>(values);
    for (std::size_t index = 0; index < count; ++index)
        out[index] = static_cast<float>(typed[index]);
}

bool ToFloats(VectorValueType type, const void *values, std::size_t count, float *out)
{
    switch (type)
    {
    case VectorValueType::UInt8:
        CopyAsFloats<std::uint8_t>(values, count, out);
        return true;
    case VectorValueType::Int8:
        CopyAsFloats<std::int8_t>(values, count, out);
        return true;
    case VectorValueType::Int16:
        CopyAsFloats<std::int16_t>(values, count, out);
        return true;
    case VectorValueType::Float:
        CopyAsFloats<float>(values, count, out);
        return true;
    default:
        return false;
    }
}

// MemAvailable of /proc/meminfo in bytes; false when it cannot be read (the check is then skipped).
bool AvailableMemoryBytes(std::uint64_t &bytes)
{
    std::ifstream meminfo("/proc/meminfo");
    std::string key;
    std::uint64_t kilobytes = 0;
    std::string unit;

    while (meminfo >> key >> kilobytes >> unit)
    {
        if (key == "MemAvailable:")
        {
            bytes = kilobytes * 1024;
            return true;
        }
    }

    return false;
}

// The fields both side files must agree on (everything except the magic).
bool SameIndexFields(const SideFileHeader &left, const SideFileHeader &right)
{
    return left.subspaces == right.subspaces && left.dimension == right.dimension &&
           left.valueType == right.valueType && left.vectorCount == right.vectorCount &&
           left.postingCount == right.postingCount && left.totalRows == right.totalRows &&
           left.indexDigest == right.indexDigest;
}
} // namespace

ErrorCode PqSideIndex::Load(const Expectations &expect, std::unique_ptr<PqSideIndex> &out, std::string &error)
{
    const std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
    out.reset();

    if (expect.directory.empty())
    {
        error = "no PQ side-file directory";
        return ErrorCode::Fail;
    }

    const std::string codesPath = expect.directory + FolderSep + kCodesFileName;
    const std::string listsPath = expect.directory + FolderSep + kListsFileName;
    const std::string codebookPath = expect.directory + FolderSep + kCodebookFileName;

    // Check 1: both headers (magic, version, size) describe the same index state.
    SideFileHeader codesHeader;
    SideFileHeader listsHeader;
    std::uint64_t codesFileBytes = 0;
    std::uint64_t listsFileBytes = 0;
    if (ReadSideFileHeader(codesPath, kCodesMagic, codesHeader, codesFileBytes, error) != ErrorCode::Success ||
        ReadSideFileHeader(listsPath, kListsMagic, listsHeader, listsFileBytes, error) != ErrorCode::Success)
        return ErrorCode::Fail;

    if (!SameIndexFields(codesHeader, listsHeader))
    {
        error = "pq_codes.bin and pq_lists.bin were not written for the same index state";
        return ErrorCode::Fail;
    }

    // Check 2: quantization settings and vector shape of the index.
    if (codesHeader.subspaces != expect.subspaces)
    {
        error = "side files use " + std::to_string(codesHeader.subspaces) + " subspaces, PqSideSubspaces is " +
                std::to_string(expect.subspaces);
        return ErrorCode::Fail;
    }
    
    if (codesHeader.dimension != expect.dimension ||
        codesHeader.valueType != static_cast<std::uint32_t>(expect.valueType) ||
        codesHeader.vectorCount != expect.vectorCount)
    {
        error = "side files describe " + std::to_string(codesHeader.vectorCount) + " vectors of dimension " +
                std::to_string(codesHeader.dimension) + ", the index has " + std::to_string(expect.vectorCount) +
                " of dimension " + std::to_string(expect.dimension) + " (or the value type differs)";
        return ErrorCode::Fail;
    }

    // Check 3: posting count and total rows against the loaded posting sizes.
    std::uint64_t indexRows = 0;
    for (const auto rows : expect.postingRowCounts)
        indexRows += static_cast<std::uint64_t>(rows < 0 ? 0 : rows);

    if (listsHeader.postingCount != expect.postingRowCounts.size() || listsHeader.totalRows != indexRows)
    {
        error = "side files list " + std::to_string(listsHeader.postingCount) + " postings / " +
                std::to_string(listsHeader.totalRows) + " rows, the index has " +
                std::to_string(expect.postingRowCounts.size()) + " / " + std::to_string(indexRows);
        return ErrorCode::Fail;
    }

    // Check 4: digest of the index files the lists were exported from.
    std::uint64_t digest = 0;
    if (DigestIndexFiles(expect.indexFiles, digest, error) != ErrorCode::Success)
        return ErrorCode::Fail;

    if (digest != codesHeader.indexDigest)
    {
        error = "side files were made from a different index state (ssdinfo/checksum digest differs)";
        return ErrorCode::Fail;
    }

    // Check 5: enough free memory for both payloads (the loader allocates them in full).
    std::uint64_t available = 0;
    const std::uint64_t needed = codesFileBytes + listsFileBytes + kMemoryMarginBytes;

    if (AvailableMemoryBytes(available) && available < needed)
    {
        error = "side files need " + std::to_string(needed >> 20) + " MiB, only " + std::to_string(available >> 20) +
                " MiB are available";
        return ErrorCode::Fail;
    }

    // Check 6: the codebook must be an L2 PQ codebook of the same shape and value type.
    std::shared_ptr<Helper::DiskIO> codebookFile = f_createIO();
    if (codebookFile == nullptr || !codebookFile->Initialize(codebookPath.c_str(), std::ios::binary | std::ios::in))
    {
        error = "cannot open " + codebookPath;
        return ErrorCode::FailedOpenFile;
    }

    std::shared_ptr<COMMON::IQuantizer> quantizer = COMMON::IQuantizer::LoadIQuantizer(codebookFile);
    if (!quantizer || quantizer->GetQuantizerType() != QuantizerType::PQQuantizer ||
        static_cast<std::uint32_t>(quantizer->GetNumSubvectors()) != codesHeader.subspaces ||
        quantizer->GetKsPerSubvector() != static_cast<SizeType>(kCentroidsPerSubspace) ||
        static_cast<std::uint32_t>(quantizer->ReconstructDim()) != codesHeader.dimension ||
        quantizer->GetReconstructType() != expect.valueType || quantizer->GetDistCalcMethod() != DistCalcMethod::L2)
    {
        error = codebookPath + " is not an L2 PQ codebook matching the side files";
        return ErrorCode::Fail;
    }

    // The quantizer is only checked and unpacked below; it is not kept after Load.

    // Payloads, then the per-posting check: every list length must equal the posting's live rows.
    std::unique_ptr<PqSideIndex> index(new PqSideIndex());
    SideFileHeader reread;
    if (ReadCodesFile(codesPath, reread, index->m_codes, error) != ErrorCode::Success ||
        ReadListsFile(listsPath, reread, index->m_lists, error) != ErrorCode::Success)
        return ErrorCode::Fail;

    for (std::size_t posting = 0; posting < expect.postingRowCounts.size(); ++posting)
    {
        const std::uint64_t listed = index->m_lists.offsets[posting + 1] - index->m_lists.offsets[posting];
        if (listed != static_cast<std::uint64_t>(expect.postingRowCounts[posting]))
        {
            error = "posting " + std::to_string(posting) + " has " + std::to_string(expect.postingRowCounts[posting]) +
                    " rows, its member list has " + std::to_string(listed);
            return ErrorCode::Fail;
        }
    }

    // Unpack the codebook into floats for the GPU ADC table. Reconstructing a code whose bytes
    // are all c yields centroid c of every subspace.
    float probe = 0;
    if (codesHeader.subspaces == 0 || codesHeader.dimension % codesHeader.subspaces != 0 ||
        !ToFloats(expect.valueType, &probe, 0, &probe))
    {
        error = "unsupported PQ shape or value type for the ADC table";
        return ErrorCode::Fail;
    }

    const std::uint32_t subDimension = codesHeader.dimension / codesHeader.subspaces;
    index->m_subDimension = subDimension;
    index->m_valueType = expect.valueType;
    index->m_codebookByCoordinate.assign(
        static_cast<std::size_t>(codesHeader.subspaces) * subDimension * kCentroidsPerSubspace, 0);

    std::vector<std::uint8_t> sameCode(codesHeader.subspaces);
    std::vector<std::uint8_t> centroids(static_cast<std::size_t>(codesHeader.dimension) *
                                        GetValueTypeSize(expect.valueType));
    std::vector<float> coordinates(codesHeader.dimension);
    for (std::uint32_t centroid = 0; centroid < kCentroidsPerSubspace; ++centroid)
    {
        std::fill(sameCode.begin(), sameCode.end(), static_cast<std::uint8_t>(centroid));
        quantizer->ReconstructVector(sameCode.data(), centroids.data());
        
        ToFloats(expect.valueType, centroids.data(), codesHeader.dimension, coordinates.data());

        // Coordinate d of subspace s is stored at [s * subDimension + d][centroid].
        for (std::uint32_t coordinate = 0; coordinate < codesHeader.dimension; ++coordinate)
            index->m_codebookByCoordinate[static_cast<std::size_t>(coordinate) * kCentroidsPerSubspace + centroid] =
                coordinates[coordinate];
    }

    index->m_header = codesHeader;
    index->m_loadMilliseconds =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();

    out = std::move(index);
    return ErrorCode::Success;
}

std::string PqSideIndex::Diagnostics() const
{
    std::ostringstream text;
    text << "pq_side_enabled=1 pq_side_subspaces=" << m_header.subspaces << " pq_side_vectors=" << m_header.vectorCount
         << " pq_side_postings=" << m_header.postingCount << " pq_side_rows=" << m_header.totalRows
         << " pq_side_code_bytes=" << CodeBytes() << " pq_side_list_bytes=" << ListBytes()
         << " pq_side_load_ms=" << static_cast<std::uint64_t>(m_loadMilliseconds);
    return text.str();
}

} // namespace PqSide
} // namespace RVECTOR
} // namespace SPTAG
