# Copyright 2025 The MPMD Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Shardy MPMD JAX API."""


from .jit import jit
from .jit import MpmdWrapped
from .ops import broadcast
from .ops import call
from .ops import enumerated_for
from .ops import fori_loop
from .ops import named_computation
from .ops import named_tensor
from .ops import reduce
from .stages import MpmdCompiled as Compiled
from .stages import MpmdExecutable as Executable
from .stages import MpmdJitShardingInfo
from .stages import MpmdLowered as Lowered
from .types import FragmentInfo
from .types import FragmentMergeRule
from .types import FragmentMergeRules
from .types import FragmentOrigin
from .types import FunctionIOMeshAssignment
from .types import make_config
from .types import mesh_names
from .types import MpmdConfig as Config
from .types import NameToMeshAssignment
from .types import PartitioningOptions
from .types import Topology
from .utils import FunctionNamedShardings


__all__ = (
    "Compiled",
    "Config",
    "Executable",
    "FragmentInfo",
    "FragmentMergeRule",
    "FragmentMergeRules",
    "FragmentOrigin",
    "FunctionIOMeshAssignment",
    "FunctionNamedShardings",
    "Lowered",
    "MpmdWrapped",
    "MpmdJitShardingInfo",
    "NameToMeshAssignment",
    "PartitioningOptions",
    "Topology",
    "broadcast",
    "call",
    "enumerated_for",
    "fori_loop",
    "jit",
    "make_config",
    "mesh_names",
    "named_computation",
    "named_tensor",
    "reduce",
)
