"""The one Triton kernel tensor_cores.py compiles. Triton reads its source from this file."""

import triton
import triton.language as tl


@triton.jit
def matmul_tile(A, B, C, M: tl.constexpr):
    idx = tl.arange(0, M)[:, None] * M + tl.arange(0, M)[None, :]
    tl.store(C + idx, tl.dot(tl.load(A + idx), tl.load(B + idx)).to(tl.float16))
