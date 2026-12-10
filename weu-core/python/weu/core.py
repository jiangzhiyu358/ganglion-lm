"""ctypes bindings for the WEU native FFN kernels (see ../native/weu.h)."""
import ctypes
import os
import platform

_cache = {}


def _dir():
    return os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "native"))


def _name(base):
    if platform.system() == "Windows":
        return base + ".dll"
    if platform.system() == "Darwin":
        return "lib" + base + ".dylib"
    return "lib" + base + ".so"


def load_native(prefer_avx2=True):
    key = (prefer_avx2, platform.machine())
    if key in _cache:
        return _cache[key]
    order = ["weu_avx2", "weu"] if prefer_avx2 else ["weu"]
    last_err = None
    for base in order:
        path = os.path.join(_dir(), _name(base))
        if not os.path.isfile(path):
            continue
        try:
            lib = ctypes.CDLL(path)
        except OSError as e:
            last_err = e
            continue
        for fn, nargs in (("weu_ffn_f32", 11), ("weu_ffn_i4", 14), ("weu_quantize_i4", 5)):
            getattr(lib, fn).argtypes = [ctypes.c_void_p] * nargs
            getattr(lib, fn).restype = ctypes.c_int if fn != "weu_quantize_i4" else None
        lib.weu_backend = base
        _cache[key] = lib
        return lib
    raise FileNotFoundError("no WEU native library built in %s (%s)" % (_dir(), last_err))


def _buf(arr):
    return ctypes.cast(arr.ctypes.data, ctypes.c_void_p)


class WeuFFN:
    """Single emission-gated FFN layer bound to native weights.

    mode="f32": q, k, v are (nh, dim) float32.
    mode="i4":  q4, k4, v4 are (nh, dim//2) uint8 nibble-packed;
                sq, sk, sv are (nh,) float32 per-row scales.
    call(x, fired=None) with x float32 (dim,) -> y = x + SwiGLU_emit(x).
    """

    def __init__(self, dim, nh, block=128, mode="f32", threads=8, lib=None,
                 q=None, k=None, v=None, q4=None, k4=None, v4=None,
                 sq=None, sk=None, sv=None):
        self.dim, self.nh, self.block = dim, nh, block
        self.mode = mode
        self.threads = threads
        self.lib = lib or load_native(prefer_avx2=(mode == "i4"))
        if mode == "i4":
            self.w = (q4, k4, v4, sq, sk, sv)
        elif mode == "f32":
            self.w = (q, k, v)
        else:
            raise ValueError(mode)
        import numpy as np
        self._y = np.empty(dim, dtype=np.float32)
        self._scratch = np.zeros(threads * dim, dtype=np.float32)

    def __call__(self, x, fired=None):
        import numpy as np
        x = np.ascontiguousarray(x, dtype=np.float32)
        if fired is None:
            f = None
        else:
            f = np.ascontiguousarray(fired, dtype=np.uint8)
            if f.size * self.block != self.nh:
                raise ValueError("fired size %d != nh/block" % f.size)
        if self.mode == "f32":
            q, k, v = self.w
            rc = self.lib.weu_ffn_f32(_buf(q), _buf(k), _buf(v), _buf(x), _buf(self._y),
                                      _buf(self._scratch), self.dim, self.nh, self.block,
                                      self.threads, _buf(f) if f is not None else None)
        else:
            q4, k4, v4, sq, sk, sv = self.w
            rc = self.lib.weu_ffn_i4(_buf(q4), _buf(k4), _buf(v4), _buf(sq), _buf(sk), _buf(sv),
                                     _buf(x), _buf(self._y), _buf(self._scratch),
                                     self.dim, self.nh, self.block, self.threads,
                                     _buf(f) if f is not None else None)
        if rc != 0:
            raise RuntimeError("weu_ffn_%s failed rc=%d" % (self.mode, rc))
        return self._y
