"""
Copyright (C) 2024 The ONNXIFIER Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

# pylint: disable=missing-function-docstring

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from openvino import Model, serialize
from openvino.opset1 import constant, parameter
from openvino.opset12 import group_normalization

from onnxifier import convert_graph

from . import convert_xml

CHANNELS = 8
NUM_GROUPS = 2
EPSILON = 1e-5


def _group_norm_model(shape=None):
    shape = shape or [1, CHANNELS, 4, 4]
    scales = np.linspace(-1, 1, CHANNELS).astype(np.float32)
    bias = np.linspace(0.5, -0.5, CHANNELS).astype(np.float32)
    param = parameter(shape)
    gn = group_normalization(
        param,
        constant(scales),
        constant(bias),
        num_groups=NUM_GROUPS,
        epsilon=EPSILON,
    )
    return Model([gn], [param]), scales, bias


def _expected_group_norm(x, scales, bias):
    grouped = x.reshape(1, NUM_GROUPS, CHANNELS // NUM_GROUPS, 4, 4)
    mean = grouped.mean(axis=(2, 3, 4), keepdims=True)
    var = ((grouped - mean) ** 2).mean(axis=(2, 3, 4), keepdims=True)
    normed = ((grouped - mean) / np.sqrt(var + EPSILON)).reshape(1, CHANNELS, 4, 4)
    return normed * scales.reshape(1, CHANNELS, 1, 1) + bias.reshape(1, CHANNELS, 1, 1)


def _group_norm_affine_shapes(model):
    gn = next(n for n in model.graph.node if n.op_type == "GroupNormalization")
    shapes = {}
    for name in gn.input[1:3]:
        const = next(
            n
            for n in model.graph.node
            if n.op_type == "Constant" and n.output[0] == name
        )
        shapes[name] = tuple(onnx.numpy_helper.to_array(const.attribute[0].t).shape)
    return shapes


@pytest.mark.parametrize(
    "opset_version, expected_affine",
    [(None, NUM_GROUPS), (21, CHANNELS)],
    ids=["default-opset-20", "opset-21"],
)
def test_group_normalization_compatibility(opset_version, expected_affine):
    model, scales, bias = _group_norm_model()
    # GroupNormalization v18 is marked deprecated in ONNX opset 20, so the
    # checker is only usable for the opset-21 model.
    onnx_model = convert_xml(
        model, opset_version=opset_version, check=opset_version is not None
    )

    assert [
        opset.version
        for opset in onnx_model.opset_import
        if opset.domain in ("", "ai.onnx")
    ] == [opset_version or 20]
    assert all(
        shape == (expected_affine,)
        for shape in _group_norm_affine_shapes(onnx_model).values()
    )

    x = np.random.default_rng(0).standard_normal((1, CHANNELS, 4, 4)).astype(np.float32)
    sess = ort.InferenceSession(
        onnx_model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    output = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    np.testing.assert_allclose(
        output, _expected_group_norm(x, scales, bias), rtol=1e-4, atol=1e-4
    )


def test_group_normalization_convert_graph_target_opset(tmp_path):
    model, _, _ = _group_norm_model()
    xml_path = tmp_path / "model.xml"
    serialize(model, xml_path, tmp_path / "model.bin")

    graph = convert_graph(xml_path, passes=[], target_opset=21, print_passes=False)
    assert graph.opset_version == 21
    shapes = _group_norm_affine_shapes(graph.model)
    assert all(shape == (CHANNELS,) for shape in shapes.values())


def test_group_normalization_dynamic_channels():
    model, _, _ = _group_norm_model([1, -1, 4, 4])

    # opset 18-20 uses num_groups for scale/bias, which is known statically.
    onnx_model = convert_xml(model, check=False)
    assert all(
        shape == (NUM_GROUPS,)
        for shape in _group_norm_affine_shapes(onnx_model).values()
    )

    # opset 21 needs the static channel count; do not guess num_groups.
    with pytest.raises(ValueError, match="static positive channel dimension"):
        convert_xml(model, opset_version=21, check=False)
