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

from copy import deepcopy

import ml_dtypes
import numpy as np
import onnx
import pytest
from onnx.external_data_helper import uses_external_data
from onnx.helper import (
    make_function,
    make_graph,
    make_model,
    make_node,
    make_operatorsetid,
    make_tensor_value_info,
)
from onnx.numpy_helper import from_array, to_array
from onnx.onnx_pb import NodeProto

from onnxifier import ONNXIFIER_IR_VERSION, ONNXIFIER_OPSET, OnnxGraph, PassManager
from onnxifier.passes.pattern import SingleNodePattern
from onnxifier.passes.rewriter import Rewriter


def _external_graph(model, tmp_path, *, convert_attribute=False, name="model"):
    path = tmp_path / f"{name}.onnx"
    onnx.save_model(
        deepcopy(model),
        path,
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=f"{name}.onnx.data",
        size_threshold=0,
        convert_attribute=convert_attribute,
    )
    loaded = onnx.load_model(path, load_external_data=False)
    return OnnxGraph(loaded, base_dir=tmp_path)


def _validate_and_run(graph: OnnxGraph, inputs: dict[str, np.ndarray]):
    if graph.external_base:
        graph.restore_tensors_from_external()
    onnx.checker.check_model(graph.model, full_check=True)
    ref = onnx.reference.ReferenceEvaluator(graph.model)
    return ref.run(None, inputs)


def _make_add_model(dtype, elem_type, values, *, use_constant=False):
    tensor = from_array(np.array(values, dtype=dtype), "w")
    if use_constant:
        nodes = [
            make_node("Constant", [], ["w"], name="const_w", value=tensor),
            make_node("Add", ["x", "w"], ["y"], name="add"),
        ]
        initializers = []
    else:
        nodes = [make_node("Add", ["x", "w"], ["y"], name="add")]
        initializers = [tensor]
    graph = make_graph(
        nodes,
        "test",
        [make_tensor_value_info("x", elem_type, [1, 3])],
        [make_tensor_value_info("y", elem_type, [1, 3])],
        initializer=initializers,
    )
    return make_model(
        graph, ir_version=ONNXIFIER_IR_VERSION, opset_imports=[ONNXIFIER_OPSET]
    )


def _weight_tensor(graph: OnnxGraph, use_constant: bool):
    if use_constant:
        for name in graph:
            pb = graph.nodes[name]["pb"]
            if pb.op_type == "Constant":
                return pb.attribute[0].t
        raise AssertionError("Constant node not found")
    return next(iter(graph.initializer))


def test_initializer_to_constant_external_data(tmp_path):
    expected = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    model = make_model(
        make_graph(
            [
                make_node("Add", ["x", "w"], ["t"], name="add1"),
                make_node("Add", ["t", "w"], ["y"], name="add2"),
            ],
            "test",
            [make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 3])],
            [make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 3])],
            initializer=[from_array(expected, "w")],
        ),
        ir_version=ONNXIFIER_IR_VERSION,
        opset_imports=[ONNXIFIER_OPSET],
    )
    graph = _external_graph(model, tmp_path)
    # The initializer is used twice, exercising initializer_unique too.
    assert any(uses_external_data(init) for init in graph.initializer)
    graph = PassManager(["initializer_to_constant"]).optimize(graph, strict=True)

    assert len(graph.initializer) == 0
    constants = [
        graph.nodes[name]["pb"]
        for name in graph
        if graph.nodes[name]["pb"].op_type == "Constant"
    ]
    assert len(constants) == 2
    x = np.ones([1, 3], dtype=np.float32)
    (result,) = _validate_and_run(graph, {"x": x})
    np.testing.assert_array_equal(result, x + 2 * expected)


@pytest.mark.parametrize(
    "pass_name, src_dtype, src_elem, dst_dtype, dst_elem",
    [
        (
            "half_to_float",
            np.float16,
            onnx.TensorProto.FLOAT16,
            np.float32,
            onnx.TensorProto.FLOAT,
        ),
        (
            "float_to_half",
            np.float32,
            onnx.TensorProto.FLOAT,
            np.float16,
            onnx.TensorProto.FLOAT16,
        ),
        (
            "bfloat16_to_half",
            ml_dtypes.bfloat16,
            onnx.TensorProto.BFLOAT16,
            np.float16,
            onnx.TensorProto.FLOAT16,
        ),
    ],
)
@pytest.mark.parametrize("use_constant", [False, True], ids=["init", "constant"])
def test_data_conversion_external_data(
    tmp_path, pass_name, src_dtype, src_elem, dst_dtype, dst_elem, use_constant
):
    values = [[1.0, 2.0, 3.0]]
    model = _make_add_model(src_dtype, src_elem, values, use_constant=use_constant)
    graph = _external_graph(model, tmp_path, convert_attribute=use_constant)
    assert uses_external_data(_weight_tensor(graph, use_constant))

    graph = PassManager([pass_name]).optimize(graph, strict=True)
    weight = _weight_tensor(graph, use_constant)
    assert weight.data_type == dst_elem
    assert not uses_external_data(weight)
    expected_weight = np.array(values, dtype=dst_dtype)
    np.testing.assert_array_equal(to_array(weight), expected_weight)

    x = np.array(values, dtype=dst_dtype)
    (result,) = _validate_and_run(graph, {"x": x})
    np.testing.assert_array_equal(result, x + expected_weight)


def _reshape_batch_model():
    a = make_node("Transpose", ["a"], ["at"], perm=[0, 2, 1], name="at")
    b = make_node("Reshape", ["b", "bs"], ["br"], name="br")
    c = make_node("Squeeze", ["c", "ca"], ["cs"], name="cs")
    d = make_node("Unsqueeze", ["d", "da"], ["du"], name="du")
    e = make_node("Gather", ["e", "ei"], ["eg"], axis=3, name="eg")
    add = make_node("Sum", ["at", "br", "cs", "du", "eg"], ["y"], name="add")
    graph = make_graph(
        [a, b, c, d, e, add],
        "test",
        [
            make_tensor_value_info("a", onnx.TensorProto.FLOAT, [1, 128, 32]),
            make_tensor_value_info("b", onnx.TensorProto.FLOAT, [1, 32 * 128]),
            make_tensor_value_info("c", onnx.TensorProto.FLOAT, [1, 1, 1, 128]),
            make_tensor_value_info("d", onnx.TensorProto.FLOAT, [1, 1]),
            make_tensor_value_info("e", onnx.TensorProto.FLOAT, [1, 32, 1, 2]),
        ],
        [make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 32, 128])],
        [
            from_array(np.array([1, 32, 128], np.int64), "bs"),
            from_array(np.array([1], np.int64), "ca"),
            from_array(np.array([-1], np.int64), "da"),
            from_array(np.array(0, np.int64), "ei"),
        ],
        value_info=[
            make_tensor_value_info("at", onnx.TensorProto.FLOAT, [1, 32, 128]),
            make_tensor_value_info("br", onnx.TensorProto.FLOAT, [1, 32, 128]),
            make_tensor_value_info("cs", onnx.TensorProto.FLOAT, [1, 1, 128]),
            make_tensor_value_info("du", onnx.TensorProto.FLOAT, [1, 1, 1]),
            make_tensor_value_info("eg", onnx.TensorProto.FLOAT, [1, 32, 1]),
        ],
    )
    return make_model(
        graph, ir_version=ONNXIFIER_IR_VERSION, opset_imports=[ONNXIFIER_OPSET]
    )


def test_reset_reshape_batch_external_data(tmp_path):
    model = _reshape_batch_model()
    rng = np.random.default_rng(0)
    inputs = {
        "a": rng.standard_normal((1, 128, 32)).astype(np.float32),
        "b": rng.standard_normal((1, 32 * 128)).astype(np.float32),
        "c": rng.standard_normal((1, 1, 1, 128)).astype(np.float32),
        "d": rng.standard_normal((1, 1)).astype(np.float32),
        "e": rng.standard_normal((1, 32, 1, 2)).astype(np.float32),
    }
    (expected,) = onnx.reference.ReferenceEvaluator(model).run(None, inputs)

    graph = _external_graph(model, tmp_path)
    assert len(list(graph.initializer)) >= 4
    assert all(uses_external_data(init) for init in graph.initializer)
    graph = PassManager(["reset_reshape_batch"]).optimize(graph, strict=True)

    br = graph.nodes["br"]["pb"]
    shape_cst = next(
        graph.nodes[name]["pb"]
        for name in graph
        if graph.nodes[name]["pb"].op_type == "Constant"
        and graph.nodes[name]["pb"].output[0] == br.input[1]
    )
    assert to_array(shape_cst.attribute[0].t)[0] == -1
    (result,) = _validate_and_run(graph, inputs)
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("use_constant", [False, True], ids=["init", "constant"])
def test_widen_subnormal_scaling_external_data(tmp_path, use_constant):
    c = np.array([0.02333, 3.576e-07], dtype=np.float16).reshape(1, 1, 2)
    if use_constant:
        nodes = [
            make_node("Constant", [], ["c"], name="c", value=from_array(c, "c")),
            make_node("Div", ["x", "c"], ["y"], name="div"),
        ]
        initializers = []
    else:
        nodes = [make_node("Div", ["x", "c"], ["y"], name="div")]
        initializers = [from_array(c, "c")]
    model = make_model(
        make_graph(
            nodes,
            "test",
            [make_tensor_value_info("x", onnx.TensorProto.FLOAT16, [1, 1, 2])],
            [make_tensor_value_info("y", onnx.TensorProto.FLOAT16, [1, 1, 2])],
            initializer=initializers,
        ),
        ir_version=ONNXIFIER_IR_VERSION,
        opset_imports=[ONNXIFIER_OPSET],
    )
    graph = _external_graph(model, tmp_path, convert_attribute=use_constant)
    assert uses_external_data(_weight_tensor(graph, use_constant))
    graph = PassManager(["widen_subnormal_scaling"]).optimize(graph, strict=True)

    ops = [n.op_type for n in graph.model.graph.node]
    assert ops.count("Div") == 1 and ops.count("Mul") == 1
    x = np.array([[[1.2e-06, 0.0]]], dtype=np.float16)
    (result,) = _validate_and_run(graph, {"x": x})
    expected = (x.astype(np.float32) / c.astype(np.float32)).astype(np.float16)
    np.testing.assert_array_equal(result, expected)
    assert not np.isinf(result).any() and not np.isnan(result).any()


def test_widen_subnormal_scaling_external_function_data(tmp_path):
    c = np.array([0.02333, 3.576e-07], dtype=np.float16).reshape(1, 1, 2)
    body = [
        make_node("Constant", [], ["c"], name="c", value=from_array(c, "c")),
        make_node("Div", ["x", "c"], ["y"], name="div"),
    ]
    model = make_model(
        make_graph(
            [make_node("MyDiv", ["x"], ["y"], name="call", domain="test")],
            "test",
            [make_tensor_value_info("x", onnx.TensorProto.FLOAT16, [1, 1, 2])],
            [make_tensor_value_info("y", onnx.TensorProto.FLOAT16, [1, 1, 2])],
        ),
        ir_version=ONNXIFIER_IR_VERSION,
        opset_imports=[ONNXIFIER_OPSET, make_operatorsetid("test", 1)],
        functions=[
            make_function(
                "test",
                "MyDiv",
                ["x"],
                ["y"],
                body,
                opset_imports=[ONNXIFIER_OPSET],
            )
        ],
    )
    graph = _external_graph(model, tmp_path, convert_attribute=True)
    assert uses_external_data(
        next(
            n.attribute[0].t
            for f in graph.model.functions
            for n in f.node
            if n.op_type == "Constant"
        )
    )
    graph = PassManager(["widen_subnormal_scaling"]).optimize(graph, strict=True)

    if graph.external_base:
        graph.restore_tensors_from_external()
    onnx.checker.check_model(graph.model, full_check=True)
    func = graph.model.functions[0]
    ops = [n.op_type for n in func.node]
    assert ops.count("Div") == 1 and ops.count("Mul") == 1
    body_model = make_model(
        make_graph(
            list(func.node),
            "body",
            [make_tensor_value_info("x", onnx.TensorProto.FLOAT16, [1, 1, 2])],
            [make_tensor_value_info("y", onnx.TensorProto.FLOAT16, [1, 1, 2])],
        ),
        ir_version=ONNXIFIER_IR_VERSION,
        opset_imports=[ONNXIFIER_OPSET],
    )
    x = np.array([[[0.0, 0.0]]], dtype=np.float16)
    (result,) = _validate_and_run(OnnxGraph(body_model), {"x": x})
    np.testing.assert_array_equal(result, x)


class _ExternalProbeRewriter(Rewriter):
    def __init__(self):
        super().__init__(SingleNodePattern("Add"))
        self.init_value = None
        self.const_value = None

    def rewrite(self, graph: OnnxGraph, nodes: list[NodeProto]):
        self.init_value = self.get_value("w")
        self.const_value = self.get_value("c")
        for name in graph:
            pb = graph.nodes[name]["pb"]
            if pb.op_type == "Constant":
                attr_value = self.get_attribute(pb, "value")
                assert attr_value is not None
        return None


def test_rewriter_external_data_getters(tmp_path):
    w = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    c = np.array([[4.0, 5.0, 6.0]], dtype=np.float32)
    model = make_model(
        make_graph(
            [
                make_node("Constant", [], ["c"], name="c", value=from_array(c, "c")),
                make_node("Add", ["x", "w"], ["t"], name="add1"),
                make_node("Add", ["t", "c"], ["y"], name="add2"),
            ],
            "test",
            [make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 3])],
            [make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 3])],
            initializer=[from_array(w, "w")],
        ),
        ir_version=ONNXIFIER_IR_VERSION,
        opset_imports=[ONNXIFIER_OPSET],
    )
    graph = _external_graph(model, tmp_path, convert_attribute=True)
    assert any(uses_external_data(init) for init in graph.initializer)
    assert any(
        uses_external_data(pb.attribute[0].t)
        for name in graph
        if (pb := graph.nodes[name]["pb"]).op_type == "Constant"
    )

    probe = _ExternalProbeRewriter()
    probe(graph)
    np.testing.assert_array_equal(probe.init_value, w)
    np.testing.assert_array_equal(probe.const_value, c)
    x = np.ones([1, 3], dtype=np.float32)
    (result,) = _validate_and_run(graph, {"x": x})
    np.testing.assert_array_equal(result, x + w + c)
