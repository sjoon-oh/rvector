// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// On-disk format of the PQ side files.
//
// The side files sit next to an unchanged FILEIO SPANN index. 
//   pq_codebook.bin  PQ codebook in the PQQuantizer::SaveQuantizer format;
//   pq_codes.bin     SideFileHeader, then one m-byte PQ code per vector in VID order;
//   pq_lists.bin     SideFileHeader, then postingCount + 1 offsets (uint64) and the member VIDs
//                    (int32) of every posting in the order of its rows on the SSD.
#ifndef _SPTAG_RVECTOR_PQSIDEFORMAT_H_
#define _SPTAG_RVECTOR_PQSIDEFORMAT_H_

#include <cstddef>
#include <cstdint>
#include <vector>

namespace SPTAG
{
namespace RVECTOR
{
namespace PqSide
{

// Fixed file names inside a side-file directory.
constexpr const char *kCodebookFileName = "pq_codebook.bin";
constexpr const char *kCodesFileName = "pq_codes.bin";
constexpr const char *kListsFileName = "pq_lists.bin";
constexpr const char *kManifestFileName = "manifest.txt";

// Magic values (8 bytes, no terminator) that identify the two data files.
constexpr char kCodesMagic[8] = {'T', 'C', 'N', 'P', 'Q', 'C', 'O', 'D'};
constexpr char kListsMagic[8] = {'T', 'C', 'N', 'P', 'Q', 'L', 'S', 'T'};

constexpr std::uint32_t kFormatVersion = 1;
constexpr std::uint32_t kCentroidsPerSubspace = 256;

constexpr std::size_t kPostingRowMetaBytes = sizeof(std::int32_t) + sizeof(std::uint8_t);

// Fixed-layout header at the start of pq_codes.bin and pq_lists.bin. Both files carry the same
// header (except the magic), so either one tells which index state it belongs to.
struct SideFileHeader
{
    char magic[8];
    std::uint32_t version;

    std::uint32_t subspaces;
    std::uint32_t dimension; 
    std::uint32_t valueType;
    std::uint64_t vectorCount;
    std::uint64_t postingCount;
    std::uint64_t totalRows;

    std::uint64_t indexDigest;
    std::uint64_t reserved[3];
};

static_assert(sizeof(SideFileHeader) == 80, "SideFileHeader is written to disk as raw bytes");

struct MemberLists
{
    std::vector<std::uint64_t> offsets; // postingCount + 1 entries, offsets[0] == 0
    std::vector<std::int32_t> vids;     // offsets.back() entries
};

} // namespace PqSide
} // namespace RVECTOR
} // namespace SPTAG

#endif // _SPTAG_RVECTOR_PQSIDEFORMAT_H_
