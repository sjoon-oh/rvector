#!/usr/bin/env bash
# Build the Wikipedia DPR 21M (TriviaQA paraphrase groups) workload families of variant s1, one
# stage after the other:
#   base     base set wiki_21m: all 21,015,324 passage vectors of Wikipedia-DPR-21M-Norm
#            (768-d float32, unit length, about 65 GB copied); reused when it exists
#   main     wiki_21m_s1_trivia_workload: external groups (second generation),
#            stream and eval ground truth on the 21M base
#   prefill  wiki_21m_s1_trivia_prefill: external groups (first generation), 5M requests,
#            no stream ground truth
# Like SPHERE, there is one variant only: in external mode the [seeds] seed is not used (the
# groups and their members are given), so other seeds would build the same families.
#
# Usage:  script/build_specific_wiki21m_s1.sh [-n|--dry-run] [base] [main] [prefill]
#   no stage named = all three. -n checks the inputs and prints the commands only.
#
# The log goes to script/log/<date>/wiki21m_s1_<time>.log (and to the screen). The shared
# logic (log, stages) is in script/build_specific_common.sh; run it in tmux:
#     tmux new -s wiki21m_s1
#     script/build_specific_wiki21m_s1.sh
# An interrupted run is continued by running the SAME command again (workload stages resume;
# a half-built base set is removed and starts over).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_DIR="$(cd "${SCRIPT_DIR}/../config" && pwd)"

# Name used in the log file and the three configuration files of this data set.
DATASET=wiki21m_s1
BASE_INI="${CONFIG_DIR}/wiki21m_base_set.ini"
MAIN_INI="${CONFIG_DIR}/wiki21m_s1_trivia_workload.ini"
PREFILL_INI="${CONFIG_DIR}/wiki21m_s1_trivia_prefill_workload.ini"

source "${SCRIPT_DIR}/build_specific_common.sh"
build_specific_main "$@"
