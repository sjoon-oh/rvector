// Fair rotation of cache publication kinds; Control runs at most one publication at a time.
#pragma once

#include <array>
#include <cstddef>

namespace SPTAG
{
namespace RVECTOR
{

// Removal, or the Demand Push kind that adds new rows. Values are fixed: the diagnostics keys
// transaction_kind_<value>_* carry them.
enum class PublishKind : unsigned
{
    Removal = 0,
    Replacement = 3
};

// Size of the per-kind counter arrays.
inline constexpr std::size_t publishKindCount = 2;

// Dense index into the per-kind counter arrays.
constexpr std::size_t PublishKindSlot(PublishKind kind) noexcept
{
    return kind == PublishKind::Removal ? 0 : 1;
}

// Only successful publication starts advance fairness. Blocked classes are skipped.
class PublishOrder
{
  public:
    // Kinds in try order: removal first when it is due, otherwise last.
    std::array<PublishKind, publishKindCount> Order() const noexcept
    {
        if (removalNext_)
            return {PublishKind::Removal, PublishKind::Replacement};
        return {PublishKind::Replacement, PublishKind::Removal};
    }

    // Records the kind that started; removal is due next unless it just started.
    void Started(PublishKind kind) noexcept
    {
        removalNext_ = kind != PublishKind::Removal;
    }

  private:
    // True while a removal is due before the content kind.
    bool removalNext_ = true;
};

} // namespace RVECTOR
} // namespace SPTAG
