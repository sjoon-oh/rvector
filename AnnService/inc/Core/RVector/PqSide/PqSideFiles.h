// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Building blocks of the PQ side files.
#ifndef _SPTAG_RVECTOR_PQSIDEFILES_H_
#define _SPTAG_RVECTOR_PQSIDEFILES_H_

#include "inc/Core/Common.h"
#include "inc/Core/Common/IQuantizer.h"
#include "inc/Core/RVector/PqSide/PqSideFormat.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace SPTAG
{
namespace RVECTOR
{
namespace PqSide
{

// Paths of the FILEIO index files the side files are derived from and checked against.
struct FileIoIndexFiles
{
    std::string mapping;
    std::string postings;
    std::string sizes;
    std::string checksums;
};

FileIoIndexFiles IndexFilesIn(const std::string &indexDirectory, const std::string &mappingName = "ssdmapping",
                              const std::string &sizesName = "ssdinfo", const std::string &checksumName = "checksum");

ErrorCode DigestIndexFiles(const FileIoIndexFiles &files, std::uint64_t &digest, std::string &error);

// Reads ssdinfo: int32 rows, int32 columns (1), then one int32 row count per posting.
ErrorCode ReadPostingRowCounts(const std::string &sizesPath, std::vector<std::int32_t> &counts, std::string &error);

// What one member-list export read.
struct ExportStats
{
    std::uint64_t postings = 0;
    std::uint64_t emptyPostings = 0;
    std::uint64_t rows = 0;
    std::uint64_t bytesRead = 0;
    double seconds = 0;
};

// Exports the member lists of every posting by reading ssdmapping, ssdinfo and the posting blocks
// directly.
ErrorCode ExportMemberLists(const FileIoIndexFiles &files, std::size_t rowBytes, int threads, MemberLists &lists,
                            ExportStats &stats, std::string &error);

std::vector<SizeType> EvenSampleIds(SizeType count, SizeType samples);

// Encodes `count` vectors (row-major, `vectorBytes` bytes each) into codes of
// quantizer.GetNumSubvectors() bytes with nearest-centroid encoding, split over `threads` threads.
void EncodeVectors(const COMMON::IQuantizer &quantizer, const std::uint8_t *vectors, std::size_t vectorBytes,
                   std::size_t count, std::uint8_t *codes, int threads);

// A header with the given magic and fields; reserved words are zero.
SideFileHeader MakeHeader(const char (&magic)[8], std::uint32_t subspaces, std::uint32_t dimension,
                          std::uint32_t valueType, std::uint64_t vectorCount, std::uint64_t postingCount,
                          std::uint64_t totalRows, std::uint64_t indexDigest);

// Writers: header followed by the payload. The code payload must hold vectorCount * subspaces
// bytes; the lists must hold postingCount + 1 offsets ending at totalRows.
ErrorCode WriteCodesFile(const std::string &path, const SideFileHeader &header, const std::vector<std::uint8_t> &codes,
                         std::string &error);
ErrorCode WriteListsFile(const std::string &path, const SideFileHeader &header, const MemberLists &lists,
                         std::string &error);

// Reads only the header and checks magic, version and that the file size matches the header.
ErrorCode ReadSideFileHeader(const std::string &path, const char (&magic)[8], SideFileHeader &header,
                             std::uint64_t &fileBytes, std::string &error);

// Readers: header checks as above, then the payload; the lists reader also checks that the
// offsets start at 0, never decrease and end at totalRows.
ErrorCode ReadCodesFile(const std::string &path, SideFileHeader &header, std::vector<std::uint8_t> &codes,
                        std::string &error);
ErrorCode ReadListsFile(const std::string &path, SideFileHeader &header, MemberLists &lists, std::string &error);

} // namespace PqSide
} // namespace RVECTOR
} // namespace SPTAG

#endif // _SPTAG_RVECTOR_PQSIDEFILES_H_
