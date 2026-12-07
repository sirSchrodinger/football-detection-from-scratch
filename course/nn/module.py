"""Parameter / Module base classes with explicit, hand-written backprop.

Contract every layer follows:
  forward(x)     computes the output and caches what backward needs;
  backward(dout) receives dL/d(output), ADDS dL/d(param) into param.grad and
                 returns dL/d(input).
Gradients accumulate (+=), so call zero_grad() before every step. There is no
graph and no autograd: a model's backward calls its layers' backward in
reverse order by hand, which is the point of the exercise.
"""
import numpy as np

from course import backend as B


class Parameter:
    __slots__ = ("data", "grad", "decay")

    def __init__(self, data, decay=True):
        self.data = data
        self.grad = B.xp_of(data).zeros_like(data)
        self.decay = decay  # weight decay applies (False for biases and BN affine)

    def zero_grad(self):
        self.grad[...] = 0

    @property
    def shape(self):
        return self.data.shape


class Module:
    training = True
    _buffers = ()  # names of non-trainable arrays saved in state_dict (e.g. BN stats)

    def forward(self, x):
        raise NotImplementedError

    def backward(self, dout):
        raise NotImplementedError

    def __call__(self, x):
        return self.forward(x)

    # traversal (attribute definition order; lists/tuples of modules are walked)
    def named_children(self):
        for k, v in vars(self).items():
            if isinstance(v, Module):
                yield k, v
            elif isinstance(v, (list, tuple)):
                for i, m in enumerate(v):
                    if isinstance(m, Module):
                        yield f"{k}.{i}", m

    def named_parameters(self, prefix=""):
        for k, v in vars(self).items():
            if isinstance(v, Parameter):
                yield prefix + k, v
        for k, m in self.named_children():
            yield from m.named_parameters(prefix + k + ".")

    def parameters(self):
        return [p for _, p in self.named_parameters()]

    def named_buffers(self, prefix=""):
        for k in self._buffers:
            yield prefix + k, getattr(self, k)
        for k, m in self.named_children():
            yield from m.named_buffers(prefix + k + ".")

    def train(self, mode=True):
        self.training = mode
        for _, m in self.named_children():
            m.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()

    def astype(self, dtype):
        """Cast parameters, grads and buffers (gradcheck runs in float64)."""
        for p in self.parameters():
            p.data = p.data.astype(dtype)
            p.grad = p.grad.astype(dtype)
        for k in self._buffers:
            setattr(self, k, getattr(self, k).astype(dtype))
        for _, m in self.named_children():
            m.astype(dtype)
        return self

    def to_backend(self):
        """Move parameters and buffers to the current default backend."""
        for p in self.parameters():
            p.data = B.asarray(p.data)
            p.grad = B.asarray(p.grad)
        for k in self._buffers:
            setattr(self, k, B.asarray(getattr(self, k)))
        for _, m in self.named_children():
            m.to_backend()
        return self

    def state_dict(self):
        sd = {k: B.to_numpy(p.data) for k, p in self.named_parameters()}
        sd.update({k: B.to_numpy(v) for k, v in self.named_buffers()})
        return sd

    def load_state_dict(self, sd):
        params = dict(self.named_parameters())
        missing = [k for k in params if k not in sd]
        if missing:
            raise KeyError(f"missing keys: {missing}")
        for k, p in params.items():
            if tuple(sd[k].shape) != tuple(p.data.shape):
                raise ValueError(f"{k}: shape {sd[k].shape} != {p.data.shape}")
            p.data = B.asarray(sd[k]).astype(p.data.dtype)
        self._load_buffers(sd, "")

    def _load_buffers(self, sd, prefix):
        for k in self._buffers:
            if prefix + k in sd:
                setattr(self, k, B.asarray(sd[prefix + k]).astype(getattr(self, k).dtype))
        for k, m in self.named_children():
            m._load_buffers(sd, prefix + k + ".")

    def save(self, path):
        np.savez(path, **self.state_dict())

    def load(self, path):
        with np.load(path) as f:
            self.load_state_dict({k: f[k] for k in f.files})

    def num_params(self):
        return int(sum(p.data.size for p in self.parameters()))


class Sequential(Module):
    def __init__(self, *layers):
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, dout):
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
        return dout

    def __getitem__(self, i):
        return self.layers[i]

    def __len__(self):
        return len(self.layers)
