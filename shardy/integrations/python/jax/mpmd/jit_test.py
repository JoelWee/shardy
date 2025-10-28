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
"""Tests for mpmd.jit user API that uses sdy propagation code path."""

from collections.abc import Sequence
import functools

from absl.testing import absltest
from absl.testing import parameterized
import chex
from flax.core import scope
import jax
from jax import sharding
import jax.numpy as jnp
import jaxtyping
import numpy as np

from . import mpmd
from . import stages
from . import test_utils
from . import types as mpmd_types


PyTree = jaxtyping.PyTree
VariableDict = scope.VariableDict


def _replicated(
    mesh: sharding.Mesh | sharding.AbstractMesh,
) -> sharding.NamedSharding:
  """For readability. Makes it clear the tensor is fully replicated."""
  return test_utils.named_sharding(mesh)


def get_2_stage_mpmd_config(
    options: mpmd_types.PartitioningOptions | None = None,
):
  return mpmd_types.make_config(
      test_utils.get_two_mesh_topology(),
      {'stage1': 'mesh1', 'stage2': 'mesh2'},
      partitioning_options=options,
  )


class SdyPropagationTest(parameterized.TestCase):

  def test_mpmd_hello_world(self):
    def mpmd_fn(w1, w2, x):
      stage1 = mpmd.named_computation(lambda a: a @ w1, name='stage1')(x)
      stage2 = mpmd.named_computation(lambda a: a @ w2, name='stage2')(stage1)
      return stage2

    mpmd_config = get_2_stage_mpmd_config()
    topology = mpmd_config.topology
    lowered: stages.MpmdLowered = mpmd.jit(mpmd_fn, mpmd_config).lower(
        np.ones((3, 5), dtype=jnp.float32),
        np.ones((5, 7), dtype=jnp.float32),
        np.ones((10, 3), dtype=jnp.float32),
    )

    self.assertIn('mpmd.sdy_lowered', lowered.as_text('mpmd'))
    self.assertIn('ifrt.Call', lowered.as_text('ifrt'))
    self.assertEqual(
        lowered.function_named_shardings.input_specs,
        (
            _replicated(topology['mesh1']),
            _replicated(topology['mesh2']),
            _replicated(topology['mesh1']),
        ),
    )
    self.assertEqual(
        lowered.function_named_shardings.output_specs,
        _replicated(topology['mesh2']),
    )

if __name__ == '__main__':
  chex.set_n_cpu_devices(8)
  # We need `jax_legacy_prng_key='allow'`` because we create a PRNG key with
  # integer seed.
  jax.config.update('jax_legacy_prng_key', 'allow')
  jax.config.update('jax_numpy_dtype_promotion', 'standard')
  absltest.main()
