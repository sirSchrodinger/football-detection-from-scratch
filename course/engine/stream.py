"""Making the next batch while the current step computes.

The pitch-line augmentation runs on the GPU (course/pitchlines/data.py, a few hundred small CuPy operations per
batch, mostly launch-bound). Prefetch issues batch i+1 on a side CUDA stream after step i's kernels are queued and
before the step's host synchronisation, so the CPU queues the augmentation while the GPU runs the backward pass,
and the GPU interleaves the two streams. The batches are the same, in the same order (the same generators are
drawn in the same sequence; only the stream differs). PyTorch's DataLoader gets the same overlap from worker
processes.

Memory: a batch is allocated on the side stream and freed only after the step that read it has synchronised, so
the pool never hands its memory to the side stream while the main stream still reads it.
"""


class Prefetch:
    def __init__(self, make):
        import cupy
        self.make, self.side, self.ready = make, cupy.cuda.Stream(non_blocking=True), None

    def issue(self):
        """Start making the next batch (call once the current step's kernels are queued)."""
        with self.side:
            batch = self.make()
            ev = self.side.record()
        self.ready = (batch, ev)

    def get(self):
        """The batch of the last issue() (made now if there is none), ordered after it on the current stream."""
        import cupy
        if self.ready is None:
            self.issue()
        batch, ev = self.ready
        self.ready = None
        cupy.cuda.get_current_stream().wait_event(ev)
        return batch
