"""Debug helper: print ONNX nodes that consume initializers (to map anonymous MatMul weights)."""

import onnx

from common import ONNX_FP32, OUT

m = onnx.load(OUT / ONNX_FP32)
inits = {i.name for i in m.graph.initializer}
consumers = {}
for n in m.graph.node:
    for i in n.input:
        consumers.setdefault(i, []).append(n)
for n in m.graph.node:
    if any(i in inits for i in n.input) and n.op_type not in ("Constant",):
        outs = [(c.op_type, [x for x in c.input if x in inits]) for c in consumers.get(n.output[0], [])]
        print(n.op_type, n.name, list(n.input), "->", outs)
