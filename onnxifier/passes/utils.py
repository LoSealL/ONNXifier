"""
Copyright (C) 2023-2026 The ONNXIFIER Authors.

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

import inspect
import tempfile
from collections.abc import Iterable, Sequence
from copy import deepcopy
from pathlib import Path

import networkx as nx
import numpy as np
import onnx
from onnx import AttributeProto, NodeProto, TensorProto, numpy_helper, save_model
from onnx.helper import (
    make_graph,
    make_model,
    make_node,
    make_tensor_type_proto,
    make_value_info,
)

from ..graph import OnnxGraph
from ..logger import debug

_TO_ARRAY_SUPPORTS_BASE_DIR = (
    "base_dir" in inspect.signature(numpy_helper.to_array).parameters
)


def to_array(tensor: TensorProto, base_dir: str | None = None) -> np.ndarray:
    """Convert a tensor to a numpy array, resolving external data.

    ONNX 1.24 requires an explicit ``base_dir`` for external tensors. Older
    versions default it to the current directory, and some releases do not
    accept the argument at all.
    """
    if not _TO_ARRAY_SUPPORTS_BASE_DIR:
        return numpy_helper.to_array(tensor)
    return numpy_helper.to_array(tensor, base_dir or "")


def make_constant(name: str, value: np.ndarray) -> "NodeProto":
    """Make a Constant node according to given value."""
    node = make_node(
        op_type="Constant",
        name=name,
        inputs=[],
        outputs=[f"{name}_output_0"],
        value=numpy_helper.from_array(value),
    )
    return node


def attribute_value(attr: AttributeProto, base_dir: str | None = None):
    """Get the value of an onnx attribute."""
    match attr.type:
        case AttributeProto.FLOAT:
            return float(attr.f)
        case AttributeProto.INT:
            return int(attr.i)
        case AttributeProto.STRING:
            return attr.s.decode("utf-8")
        case AttributeProto.TENSOR:
            return to_array(attr.t, base_dir)
        case AttributeProto.TYPE_PROTO:
            return attr.tp
        case AttributeProto.FLOATS:
            return [float(f) for f in attr.floats]
        case AttributeProto.INTS:
            return [int(i) for i in attr.ints]
        case AttributeProto.STRINGS:
            return [s.decode("utf-8") for s in attr.strings]
        case AttributeProto.TENSORS:
            return [to_array(t, base_dir) for t in attr.tensors]
        case AttributeProto.GRAPHS:
            return [g for g in attr.graphs]
        case AttributeProto.TYPE_PROTOS:
            return [tp for tp in attr.type_protos]
    raise ValueError(f"Unsupported attribute type {attr.type}")


def canonical_node_name(name: str) -> str:
    """Canonicalize a node name by replacing illegal characters with '_'."""

    return name.replace(".", "_").replace(":", "_").replace("/", "_")


def is_elewise(node: NodeProto | str) -> bool:
    """Return True if the node type is an element-wise operation."""

    if isinstance(node, NodeProto):
        node = node.op_type
    return node in {
        "Abs",
        "Acos",
        "Acosh",
        "Add",
        "And",
        "Asin",
        "Asinh",
        "Atan",
        "Atanh",
        "BatchNormalization",
        "Bernoulli",
        "BitShift",
        "BitwiseAnd",
        "BitwiseNot",
        "BitwiseOr",
        "BitwiseXor",
        "Cast",
        "CastLike",
        "Ceil",
        "Celu",
        "Clip",
        "Cos",
        "Cosh",
        "CumSum",
        "Div",
        "Einsum",
        "Elu",
        "Equal",
        "Erf",
        "Exp",
        "Floor",
        "Gelu",
        "Greater",
        "GreaterOrEqual",
        "HardSigmoid",
        "HardSwish",
        "Hardmax",
        "Identity",
        "LeakyRelu",
        "Less",
        "LessOrEqual",
        "Log",
        "LogSoftmax",
        "LpNormalization",
        "Max",
        "Mean",
        "Min",
        "Mish",
        "Mod",
        "Mul",
        "Neg",
        "Not",
        "Or",
        "PRelu",
        "Pow",
        "Reciprocal",
        "Relu",
        "Round",
        "Selu",
        "Sigmoid",
        "Sign",
        "Sin",
        "Sinh",
        "Softmax",
        "Softplus",
        "Softsign",
        "Sqrt",
        "Sub",
        "Sum",
        "Tan",
        "Tanh",
        "Xor",
    }


def evaluate_on_node(
    graph, node: NodeProto, output_name: str | None = None
) -> np.ndarray | None:
    """Evaluate an output of a given node in the graph.

    Args:
        graph (OnnxGraph): the model graph.
        node (NodeProto): specify a node to evaluate its output.
        output_name (Optional[str], optional): specify the output name of the node.
            Defaults to None to use the first output of the node.

    Returns:
        Optional[np.ndarray]: a constant array value if succeed, None otherwise.
    """
    all_preds = nx.traversal.dfs_predecessors(graph.reverse(), node.name)
    all_preds = set(all_preds)
    all_preds.add(node.name)  # include self
    h = deepcopy(graph.onnx_subgraph(all_preds))
    try:
        # pylint: disable=import-outside-toplevel
        from onnxifier import convert_graph

        sub_model = h.model
        # extend current value_info due to ``h.model`` cleared it.
        # it's needed because shape inference can not work for custom domains.
        # pylint: disable=protected-access
        sub_model.graph.value_info.extend(h._value_info)
        sub_model = convert_graph(
            sub_model,
            [],
            print_passes=False,
            target_opset=graph.opset_version,
        ).model
    except Exception:  # pylint: disable=broad-except
        debug(f"convert subgraph failed on {node.name}: [{all_preds}]")
        return
    if output_name is None:
        output_name = sub_model.graph.output[0].name
    # pylint: disable=import-outside-toplevel
    from onnxifier.evaluator import Evaluator

    try:
        runner = Evaluator(sub_model)
        return runner([output_name], {})[0]
    except Exception:  # pylint: disable=broad-except
        # try onnx backend again
        # onnxruntime/openvino doesn't work with bfloat16
        try:
            runner = Evaluator(sub_model, backend="onnx")
            return runner([output_name], {})[0]
        except Exception:  # pylint: disable=broad-except
            pass
        node_name = canonical_node_name(node.name)
        temp_save = Path(tempfile.gettempdir()) / f"{node_name}.onnx"
        save_model(sub_model, temp_save)
        debug(f"evaluate subgraph failed on {node.name}: {temp_save}")
        return


def cast_in(node: NodeProto, index: int, to: int) -> NodeProto:
    """Insert a Cast node before the index-th input of the node.

    Args:
        node (NodeProto): specify a node to insert a Cast node.
        index (int): the index of the input to insert the Cast node.
        to (int): the data type of the Cast node.

    Note:
        You should pass in a `Rewriter` object if it is called inside a `rewrite`
        method.
    """

    if index < 0:
        index += len(node.input)
    assert index <= len(node.input)
    assert to != TensorProto.UNDEFINED
    cast_node = make_node(
        "Cast",
        inputs=[node.input[index]],
        outputs=[f"{node.name}/cast_i{index}_output0"],
        name=f"{node.name}/cast_i{index}",
        to=to,
    )
    node.input[index] = cast_node.output[0]
    return cast_node


def cast_out(node: NodeProto, index: int, to: int) -> NodeProto:
    """Insert a Cast node after the index-th output of the node.

    Args:
        node (NodeProto): specify a node to insert a Cast node.
        index (int): the index of the output to insert the Cast node.
        to (int): the data type of the Cast node.

    Note:
        You should pass in a `Rewriter` object if it is called inside a `rewrite`
        method.
    """

    if index < 0:
        index += len(node.output)
    assert index <= len(node.output)
    assert to != TensorProto.UNDEFINED
    cast_node = make_node(
        "Cast",
        inputs=[f"{node.name}/cast_o{index}_input0"],
        outputs=[node.output[index]],
        name=f"{node.name}/cast_o{index}",
        to=to,
    )
    node.output[index] = cast_node.input[0]
    return cast_node


def _populate_functions(
    nodes_type: set[str], function_map: dict[str, onnx.FunctionProto]
) -> Iterable[onnx.FunctionProto]:
    """find all used functions"""
    used_functions = {}
    while nodes_type:
        node_type = nodes_type.pop()
        if node_type not in function_map and node_type not in used_functions:
            continue
        used_functions[node_type] = function_map[node_type]
        nodes_type.update({node.op_type for node in function_map[node_type].node})
    return used_functions.values()


def extract_function(
    graph: OnnxGraph,
    nodes: Sequence[onnx.NodeProto],
    inputs: Sequence[tuple[str, str]],
    outputs: Sequence[tuple[str, str]],
) -> OnnxGraph:
    """Create a new onnx graph from nodes"""

    # pylint: disable=protected-access
    subonnx = make_graph(nodes, f"subgraph of {graph.name}", inputs=[], outputs=[])
    # inherit initializers and value infos
    subonnx.value_info.extend(graph._value_info)
    initializer_map = {i.name: i for i in graph.initializer}
    for node in nodes:
        for output_name in node.output:
            if output_name in initializer_map:
                initializer_map.pop(output_name)
    for node in nodes:
        for input_name in node.input:
            if input_name in initializer_map:
                subonnx.initializer.append(initializer_map[input_name])
                initializer_map.pop(input_name)

    # append input/output
    for node_name, func_name in inputs:
        shape, dtype = graph.tensor_info(node_name)
        subonnx.input.append(
            make_value_info(func_name, make_tensor_type_proto(dtype, shape))
        )
    for node_name, func_name in outputs:
        shape, dtype = graph.tensor_info(node_name)
        subonnx.output.append(
            make_value_info(func_name, make_tensor_type_proto(dtype, shape))
        )
    sub_model = make_model(
        subonnx,
        doc_string=graph._model.doc_string,
        domain=graph._model.domain,
        model_version=graph._model.model_version,
        ir_version=graph._model.ir_version,
        opset_imports=graph._model.opset_import,
        producer_name=graph._model.producer_name,
        producer_version=graph._model.producer_version,
        functions=_populate_functions(
            {node.op_type for node in nodes}, graph.functions
        ),
    )
    return OnnxGraph(sub_model, base_dir=graph.external_base)


def expand_constants(
    graph: OnnxGraph, nodes: Sequence[onnx.NodeProto]
) -> list[onnx.NodeProto]:
    """Expand constant nodes from a list of given nodes.

    Args:
        graph (OnnxGraph): the model graph.
        nodes (Sequence[onnx.NodeProto]): the nodes to be expanded from.

    Returns:
        list[onnx.NodeProto]: the expanded nodes with constant nodes included.
    """

    node_with_constants: list[onnx.NodeProto] = []
    for node in nodes:
        if node in node_with_constants:
            continue
        for _, input_name in enumerate(node.input):
            if input_name in graph.initializers:
                continue
            if input_name in graph.inputs:
                continue
            # pylint: disable=protected-access
            up_name = graph._out_to_node[input_name]
            up_node: onnx.NodeProto = graph.nodes[up_name]["pb"]
            if up_node in node_with_constants:
                continue
            ancestors = list(nx.ancestors(graph, up_name)) + [up_name]
            if any([graph.nodes[i]["has_input"] for i in ancestors]):
                try:
                    # can be evaluated to constant
                    assert evaluate_on_node(graph, up_node, input_name) is not None
                except Exception:  # pylint: disable=broad-except
                    continue
            debug("Expand nodes: %s", ancestors)
            node_with_constants.extend([graph.nodes[i]["pb"] for i in ancestors])
        node_with_constants.append(node)
    return node_with_constants
