"""
Copyright (C) 2026 The ONNXIFIER Authors.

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

import numpy as np
import onnx
from onnx.helper import make_graph, make_node, make_tensor_value_info

from onnxifier import ONNXIFIER_IR_VERSION, ONNXIFIER_OPSET, OnnxGraph, PassManager


def _external_model(tmp_path, elem_type, array):
    model = onnx.helper.make_model(
        make_graph(
            [make_node("Add", ["x", "w"], ["y"], name="add")],
            "test",
            [make_tensor_value_info("x", elem_type, [1, 3])],
            [make_tensor_value_info("y", elem_type, [1, 3])],
            initializer=[onnx.numpy_helper.from_array(array, "w")],
        ),
        ir_version=ONNXIFIER_IR_VERSION,
        opset_imports=[ONNXIFIER_OPSET],
    )
    path = tmp_path / "model.onnx"
    onnx.save_model(
        model,
        path,
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="model.onnx.data",
        size_threshold=0,
    )
    loaded = onnx.load_model(path, load_external_data=False)
    return OnnxGraph(loaded, base_dir=tmp_path)


def test_initializer_to_constant_external_data(tmp_path):
    expected = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    graph = _external_model(tmp_path, onnx.TensorProto.FLOAT, expected)
    graph = PassManager(["initializer_to_constant"]).optimize(graph, strict=True)

    assert len(graph.initializer) == 0
    constants = [
        graph.nodes[name]["pb"].attribute[0].t
        for name in graph
        if graph.nodes[name]["pb"].op_type == "Constant"
    ]
    assert len(constants) == 1
    np.testing.assert_array_equal(onnx.numpy_helper.to_array(constants[0]), expected)


def test_half_to_float_external_data(tmp_path):
    expected = np.array([[1.0, 2.0, 3.0]], dtype=np.float16)
    graph = _external_model(tmp_path, onnx.TensorProto.FLOAT16, expected)
    graph = PassManager(["half_to_float"]).optimize(graph, strict=True)

    initializers = list(graph.initializer)
    assert len(initializers) == 1
    assert initializers[0].data_type == onnx.TensorProto.FLOAT
    assert not onnx.external_data_helper.uses_external_data(initializers[0])
    np.testing.assert_array_equal(
        onnx.numpy_helper.to_array(initializers[0]), expected.astype(np.float32)
    )


def test_to_array_falls_back_without_base_dir_support(monkeypatch):
    from onnxifier.passes import utils

    tensor = onnx.numpy_helper.from_array(np.array([1.0], dtype=np.float32), "w")

    def legacy_to_array(t):
        assert t == tensor
        return np.array([1.0], dtype=np.float32)

    monkeypatch.setattr(utils, "_TO_ARRAY_SUPPORTS_BASE_DIR", False)
    monkeypatch.setattr(utils.numpy_helper, "to_array", legacy_to_array)
    np.testing.assert_array_equal(utils.to_array(tensor, "/ignored"), [1.0])
